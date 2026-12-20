"""Điều phối validation, checkpoint và replay test trên giao thức đã khóa."""

from __future__ import annotations

import json
import logging
from copy import deepcopy
from hashlib import file_digest
from time import perf_counter
from uuid import uuid4

import numpy as np
import pandas as pd

from src.common.config import REPO_ROOT, resolve_path
from src.common.io import load_id_maps
from src.pipeline import protocol
from src.pipeline.checkpoint import prepare_seed, read_seed, seed_path
from src.pipeline.make_demo_data import final_sample, publish_final
from src.pipeline.ranking import DEFAULT_MODELS, check_steps
from src.pipeline.replay import run_models

LOG = logging.getLogger(__name__)


def _record(out, message):
    LOG.info("%s", message)
    with (out / "runtime_log.txt").open("a", encoding="utf-8") as stream:
        print(message, file=stream)


def _record_models(out, results, seed, strategy):
    for name, res in results.items():
        prefix = f"seed={seed} strategy={strategy} model={name}"
        for T, steps in res.timings.items():
            detail = " ".join(
                f"{k}={v:.6f}" if isinstance(v, float) else f"{k}={v}" for k, v in steps.items()
            )
            _record(
                out,
                f"{prefix} T={T} {detail} day_s={steps['predict_s'] + steps['evaluate_s']:.6f} sha256={res.rank_digests[T]}",
            )
        _record(out, f"{prefix} model_total_s={res.elapsed_s:.6f}")


def _fingerprint(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _params(cfg):
    replay = cfg["replay"]
    return {
        "model": cfg["model"],
        "rho": cfg["rerank"]["rho"],
        "a": cfg["rerank"].get("a"),
        "N": cfg["eval"]["N"],
        "popularity_days": replay["popularity_days"],
        "repeat_tau": replay["repeat_tau"],
        "score_memory_mb": replay["score_memory_mb"],
    }


def _comparison(frame, folder):
    table = frame.groupby(["strategy", "seed", "group", "metric"], sort=False, as_index=False).agg(
        mean=("value", "mean"),
        std_days=("value", "std"),
        days=("value", "count"),
        elapsed_sec=("elapsed_sec", "first"),
    )
    table.to_csv(folder / "update_strategies_summary_val.csv", index=False)
    lines = [
        "# Chiến lược cập nhật trên validation",
        "",
        "Mỗi hàng tóm tắt các ngày có nhãn của cùng seed. Thời gian gồm cả khởi tạo và xuất dữ liệu.",
        "",
        "| Chiến lược | Seed | Nhóm | Chỉ số | TB ngày | Độ lệch chuẩn ngày | Số ngày | Giây |",
        "|---|---:|---|---|---:|---:|---:|---:|",
    ]
    for row in table.itertuples(index=False):
        lines.append(
            f"| {row.strategy} | {row.seed} | {row.group} | {row.metric} | {row.mean:.6f} | {row.std_days:.6f} | {row.days} | {row.elapsed_sec:.2f} |"
        )
    (folder / "update_strategies_val.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def summarize(frame):
    """Trung bình theo seed cho từng ngày. Độ lệch chuẩn mẫu, không gộp lượt nghe."""
    keys = ["T", "model", "group", "metric"]
    if frame.duplicated(keys + ["seed"]).any():
        raise ValueError("Trùng khóa chỉ số theo seed")
    groups = frame.groupby(keys, sort=False)
    if (groups.size() != frame.seed.nunique()).any() or (groups.n_users.nunique() != 1).any():
        raise ValueError("Thiếu seed hoặc khác số người đánh giá")
    out = groups.agg(
        value=("value", "mean"),
        std=("value", "std"),
        n_seeds=("value", "count"),
        n_users=("n_users", "first"),
        active_users=("active_users", "first"),
        fold_in_count=("fold_in_count", "first"),
    ).reset_index()
    if (out.loc[out.n_users > 0, "n_seeds"] != frame.seed.nunique()).any():
        raise ValueError("Thiếu chỉ số trong một seed")
    return out


def _verify_val(events, cfg, users, models, api, shape, embeddings, first, workers):
    """Kiểm tra lại trên validation, không tiêu thụ lượt chạy test."""
    kw = {
        "api": api,
        "shape": shape,
        "embeddings": embeddings,
        "workers": workers,
        "demo_users": [],
    }
    second = run_models(events, models, cfg, users, **kw)
    for name in models:
        if second[name].rank_digests != first[name].rank_digests:
            raise AssertionError(f"Sai hash tái lập {name}")
        pd.testing.assert_frame_equal(first[name].metrics, second[name].metrics, check_exact=True)
    T = cfg["replay"]["replay_start"]
    u = int(users[0])
    extra = pd.DataFrame({"user_idx": [u], "track_idx": [shape[1]], "day_index": [T + 1]})
    changed = pd.concat([events, extra], ignore_index=True)
    new, fam = api.build_targets(events, T, W=cfg["eval"]["W"])
    new.setdefault(u, set()).add(shape[1])
    if api.build_targets(changed, T, W=cfg["eval"]["W"]) != (new, fam):
        raise AssertionError("Lượt nghe giả chưa tạo đúng target")
    altered = run_models(changed, models, cfg, users, T_end=T, **kw)
    for name in models:
        if altered[name].rank_digests[T] != first[name].rank_digests[T]:
            raise AssertionError(f"Rò rỉ ở {name}")


def _settings(cfg, args):
    test = args.split == "test"
    if args.compare_updates and args.split != "val":
        raise ValueError("--compare-updates chỉ dùng với --split val")
    if args.workers < 1 or args.limit_users is not None and args.limit_users < 1:
        raise ValueError("workers và limit-users phải dương")
    if args.demo_users is not None and not 20 <= args.demo_users <= 50:
        raise ValueError("demo-users cần nằm trong 20..50")
    if args.train_missing and not args.prepare_checkpoints:
        raise ValueError("Chỉ dùng --train-missing với --prepare-checkpoints")
    if args.retry_reason and not test:
        raise ValueError("--retry-reason chỉ dùng khi chạy lại do lỗi test")
    if args.prepare_checkpoints and (test or args.compare_updates or args.verify):
        raise ValueError("Chuẩn bị checkpoint riêng bằng train+val")
    if args.all_modes or args.checkpoint_day is not None or args.check_day is not None:
        raise ValueError("Không dùng cờ chế độ cũ trong giao thức final")
    seeds = args.seeds or (protocol.SEEDS if test or args.prepare_checkpoints else [cfg["seed"]])
    if len(set(seeds)) != len(seeds) or min(seeds) < 0:
        raise ValueError("Seed phải không âm và không trùng")
    cfg["replay"]["strict_contracts"] = True
    cfg["replay"]["split"] = args.split
    if test:
        if (
            not args.strict
            or seeds != protocol.SEEDS
            or args.config is not None
            or args.verify
            or args.limit_users
            or args.model
            or args.models
            or args.retrain is not None
            or any(x is not None for x in (args.rho, args.rho_a, args.repeat_tau, args.item_knn))
        ):
            raise ValueError("Test yêu cầu --official, đủ seed 42 43 44 và chỉ dùng khóa trong Git")
        lock = protocol.read_lock(REPO_ROOT, cfg)
        models = lock["models"]
        cfg["rerank"].update(rho=lock["rho"] if lock["rho"] is not None else 0.5, a=lock["a"])
        cfg["replay"]["repeat_tau"] = lock["repeat_tau"]
        if "item_knn" in models:
            cfg["replay"]["knn_tau"] = lock["knn_tau"]
        return lock, models, seeds
    if args.prepare_checkpoints:
        protocol.check_config(cfg)
        if not set(seeds) <= set(protocol.SEEDS):
            raise ValueError("Checkpoint final chỉ nhận seed 42, 43, 44")
    start = cfg["time"]["train_end"]
    cfg["replay"].update(replay_start=start, replay_end=cfg["time"]["val_end"] - cfg["eval"]["W"])
    if args.rho_a is not None and (args.rho_a < 0 or not np.isfinite(args.rho_a)):
        raise ValueError("rho-a phải hữu hạn và không âm")
    if args.repeat_tau is not None and (args.repeat_tau <= 0 or not np.isfinite(args.repeat_tau)):
        raise ValueError("repeat-tau phải hữu hạn và dương")
    if args.rho is not None:
        if not 0 <= args.rho <= 1:
            raise ValueError("rho phải nằm trong [0,1]")
        cfg["rerank"]["rho"] = args.rho
    if args.rho_a is not None:
        cfg["rerank"]["a"] = args.rho_a
    if args.repeat_tau is not None:
        cfg["replay"]["repeat_tau"] = args.repeat_tau
    models = args.models or ([args.model] if args.model else list(DEFAULT_MODELS))
    models = ["recent_popularity" if m == "popularity" else m for m in models]
    if args.item_knn and "item_knn" not in models:
        models.append("item_knn")
    if not args.compare_updates and (not models or len(set(models)) != len(models)):
        raise ValueError("Danh sách mô hình trống hoặc trùng alias")
    if args.compare_updates:
        if args.verify or args.model or args.models or args.item_knn or args.retrain is not None:
            raise ValueError("So sánh 4.8 dùng riêng als_rerank trên validation")
        models = ["als_rerank"]
    return None, models, seeds


def execute(cfg, args, api, read_splits):
    start_wall = perf_counter()
    cfg = deepcopy(cfg)
    out = resolve_path(cfg["paths"]["outputs"])
    root = resolve_path(cfg["paths"]["processed"])
    if args.seal:
        if (
            args.config
            or args.split == "test"
            or args.prepare_checkpoints
            or args.compare_updates
            or args.verify
            or args.model
            or args.models
            or args.check
            or args.retrain is not None
            or args.train_missing
            or args.seeds
        ):
            raise ValueError("Khóa bằng config.yaml của repo, không chạy mô hình cùng lệnh")
        payload = protocol.seal(
            REPO_ROOT, cfg, args.item_knn, args.repeat_tau, args.rho, args.rho_a
        )
        LOG.info("Đã ghi khóa. Hãy commit riêng docs/decision_log.md. %s", payload)
        return
    lock, models, seeds = _settings(cfg, args)
    check_steps(api, models, cfg)
    LOG.info("split=%s models=%s seeds=%s tham số=%s", args.split, models, seeds, _params(cfg))
    if args.check:
        return
    maps = load_id_maps(root)
    shape = int(maps["n_users"]), int(maps["n_items"])
    del maps
    events = read_splits(cfg, api.load_events, "val")
    if int(events.user_idx.max()) >= shape[0] or int(events.track_idx.max()) >= shape[1]:
        raise ValueError("ID ngoài phạm vi id_maps.json")
    if args.prepare_checkpoints:
        if resolve_path(cfg["paths"]["checkpoint"]).is_file():
            LOG.warning("Không tự nhận als_final.npz dùng chung. Chỉ đọc als_final_seed{seed}.npz.")
        for seed in seeds:
            cfg["seed"] = seed
            t0 = perf_counter()
            if not seed_path(cfg).exists() and args.train_missing:
                LOG.warning("Thiếu %s. Tự huấn luyện từ train+val đến 162.", seed_path(cfg).name)
            data, source = prepare_seed(cfg, api, events, shape, args.workers, args.train_missing)
            _record(
                out,
                f"seed={seed} source={source} path={seed_path(cfg).name} checkpoint_s={perf_counter() - t0:.6f} meta={data['meta']}",
            )
            del data
        _record(out, f"prepare_total_s={perf_counter() - start_wall:.6f}")
        return
    embeddings = None
    if "item_knn" in models:
        embeddings = np.load(root / "embeddings.npy", allow_pickle=False, mmap_mode="r")
        if embeddings.ndim != 2 or len(embeddings) != shape[1] or not np.isfinite(embeddings).all():
            raise ValueError("embeddings.npy không khớp id_maps.json hoặc chứa NaN/Inf")
    run_id = uuid4().hex
    checkpoints = {}
    groups = {}
    if lock:
        for seed in seeds:
            cfg["seed"] = seed
            ckpt, source = read_seed(cfg, events, shape)
            checkpoints[str(seed)] = {
                "source": source,
                "meta": ckpt["meta"],
                "sha256": _fingerprint(seed_path(cfg)),
            }
            del ckpt
        cfg["seed"] = seeds[0]
        groups = final_sample(events, cfg, args.demo_users or 30)
        folder = protocol.claim(out, lock, args.retry_reason)
        _record(
            out,
            f"run={run_id} attempt={folder.name} retry_reason={args.retry_reason} code={lock['code_commit']} checkpoints={checkpoints}",
        )
        # Chỉ mở phân vùng test một lần sau khi đã kiểm tra khóa.
        test = read_splits(cfg, api.load_events, "test_only")
        events = pd.concat([events, test], ignore_index=True)
        del test
        if (
            events.day_index.max() != cfg["time"]["test_end"]
            or events.user_idx.max() >= shape[0]
            or events.track_idx.max() >= shape[1]
        ):
            raise ValueError("Dữ liệu test không phủ hết cửa sổ hoặc ID sai ánh xạ")
    else:
        folder = out / "validation" / run_id
        folder.mkdir(parents=True)
    LOG.info("Thư mục chạy %s", folder)
    _record(
        out,
        f"run={run_id} split={args.split} models={models} seeds={seeds} "
        "shared stages included in each model_total_s, use wall_total_s for total",
    )
    users = np.arange(shape[0], dtype=np.int64)
    cap = args.limit_users or (5000 if args.compare_updates else None)
    if cap:
        # Không chọn người theo lịch sử tương lai hay theo đáp án.
        pool = np.sort(
            events.loc[events.day_index <= cfg["replay"]["replay_start"], "user_idx"].unique()
        )
        users = np.sort(
            np.random.default_rng(cfg["seed"]).choice(pool, min(cap, len(pool)), replace=False)
        )
    np.save(folder / "users.npy", users, allow_pickle=False)
    live = folder / "live" if args.live_cache and lock else None
    if live:
        live.mkdir()

    def anchor(day, mode, X, Y):
        np.savez(live / f"{mode}_{day}.npz", X=X, Y=Y, day=day, mode=mode, run_id=run_id)

    strategies = (
        ["no_update", "daily_fold_in", "fold_in_retrain"]
        if args.compare_updates
        else ["fold_in_retrain" if cfg["replay"]["retrain"] else "daily_fold_in"]
    )
    frames = []
    selected = None
    index = []
    for seed in seeds:
        t_seed = perf_counter()
        cfg["seed"] = seed
        ckpt = None
        if lock:
            if _fingerprint(seed_path(cfg)) != checkpoints[str(seed)]["sha256"]:
                raise RuntimeError("Checkpoint thay đổi giữa lần kiểm tra và lần nạp")
            ckpt, source = read_seed(
                cfg, events.loc[events.day_index <= cfg["time"]["val_end"]], shape
            )
            _record(
                out, f"seed={seed} checkpoint_source={source} load_s={perf_counter() - t_seed:.6f}"
            )
        for strategy in strategies:
            t0 = perf_counter()
            base = folder / strategy if args.compare_updates else folder
            destination = base / "recommendations"
            demo_seed = bool(lock) and seed == seeds[0]
            results = run_models(
                events,
                models,
                cfg,
                users,
                demo_users=groups if demo_seed else [],
                api=api,
                checkpoint=ckpt,
                shape=shape,
                embeddings=embeddings,
                directory=destination,
                strategy=strategy,
                workers=args.workers,
                on_fit=anchor if demo_seed and live else None,
            )
            total = perf_counter() - t0
            _record_models(out, results, seed, strategy)
            if demo_seed:
                selected = results
            frame = pd.concat([v.metrics for v in results.values()], ignore_index=True).assign(
                seed=seed
            )
            if args.compare_updates:
                frame = frame.assign(strategy=strategy, elapsed_sec=total)
            frame.to_csv(destination / f"seed{seed}" / "metrics_by_day.csv", index=False)
            frames.append(frame)
            for model, result in results.items():
                for day, key in result.rank_digests.items():
                    path = destination / f"seed{seed}" / model / f"T{day}.npz"
                    index.append(
                        {
                            "seed": seed,
                            "model": model,
                            "T": day,
                            "strategy": strategy,
                            "file": path.relative_to(folder).as_posix(),
                            "rank_sha256": key,
                        }
                    )
            if args.verify:
                _verify_val(
                    events, cfg, users, models, api, shape, embeddings, results, args.workers
                )
                _record(out, f"PASS reproducibility + leakage seed={seed} validation")
        del ckpt
        _record(out, f"seed={seed} seed_total_s={perf_counter() - t_seed:.6f}")
    detail = pd.concat(frames, ignore_index=True)
    detail.to_csv(folder / "metrics_by_seed.csv", index=False)
    pd.DataFrame(index).to_csv(folder / "recommendations.csv", index=False)
    (folder / "run.json").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "split": args.split,
                "seeds": seeds,
                "models": models,
                "shape": shape,
                "parameters": _params(cfg),
                "checkpoints": checkpoints,
                "workers": args.workers,
                "lock": lock,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    if args.compare_updates:
        _comparison(detail, folder)
    else:
        metrics = summarize(detail)
        per_seed = detail.groupby(["model", "group", "metric", "seed"], as_index=False).agg(
            mean_days=("value", "mean"), valid_days=("value", "count")
        )
        per_seed.to_csv(folder / "means_by_seed.csv", index=False)
        per_seed.groupby(["model", "group", "metric"], as_index=False).agg(
            mean=("mean_days", "mean"), std=("mean_days", "std"), n_seeds=("mean_days", "count")
        ).to_csv(folder / "summary_across_seeds.csv", index=False)
        metrics.to_csv(folder / "metrics_by_day.csv", index=False)
        if lock:
            mode = cfg["model"]["mode"]
            manifest = {
                "run_id": run_id,
                "label": f"test_{run_id}",
                "split": "test",
                "models": models,
                "modes": [mode],
                "primary": mode,
                "seed": seeds[0],
                "seeds": seeds,
                "references": [],
                "retrain": True,
                "start": cfg["replay"]["replay_start"],
                "end": cfg["replay"]["replay_end"],
                "W": cfg["eval"]["W"],
                "K_list": cfg["eval"]["K_list"],
                "live_cache": bool(live),
                "parameters": _params(cfg),
                "checkpoints": checkpoints,
                "code_commit": lock["code_commit"],
                "shape": shape,
                "als_initialization": {mode: "checkpoint"},
            }
            publish_final(events, cfg, groups, selected, metrics, out, manifest, live)
            (folder / "SUCCESS").write_text(run_id, encoding="utf-8")
    _record(
        out,
        f"run={run_id} folder={folder.relative_to(out)} wall_total_s={perf_counter() - start_wall:.6f}",
    )
