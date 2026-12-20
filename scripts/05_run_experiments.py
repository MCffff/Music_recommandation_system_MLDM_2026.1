"""Validation experiments (C + B): baselines, ablation, sensitivity, seeds, learning curves.

Chỉ chạy trên validation (mặc định T = 140; [N] thêm 147, 154). Không bao giờ đọc events_test.

Ví dụ (từ thư mục gốc):
    python scripts/05_run_experiments.py --suite baselines prelim compare   # quét sơ bộ f, lam
    python scripts/05_run_experiments.py --suite ablation compare --workers 8
    python scripts/05_run_experiments.py --suite baselines ablation compare
    python scripts/05_run_experiments.py --suite sensitivity curves
    python scripts/05_run_experiments.py --suite seeds compare
    python scripts/05_run_experiments.py --dev --suite baselines ablation compare --limit 2

Đầu ra:
    experiments/results/results.csv               một dòng cho mỗi (model, config, seed, T, K, group, metric)
    experiments/results/runs.csv                  tham số, J cuối, thời gian huấn luyện mỗi lần chạy ALS
    experiments/results/learning_curves.csv       J và chỉ số theo vòng lặp (suite curves)
    experiments/results/cohort_<split>_T<T>.json  số người và mã băm tập đánh giá (khóa một lần)
    experiments/results/selection_<split>_T<T>.csv cấu hình tốt nhất, cấu hình hòa, cấu hình được chọn
    experiments/results/ablation_<split>_T<T>.csv cấu hình được chọn mỗi chế độ + baseline, có CI
    experiments/results/paired_<split>_T<T>.csv   so sánh cặp (bootstrap hiệu theo từng người)
    experiments/results/seeds_<split>_T<T>.csv    trung bình và độ lệch chuẩn qua các seed
    outputs/per_user/<split>_T<T>/*.parquet       chỉ số theo từng người (cho so sánh cặp)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.common.io import load_events, load_id_maps
from src.eval.evaluate import (
    append_results_csv,
    evaluate_recommendations,
    load_results_csv,
)
from src.eval.experiments import (
    ALSConfig,
    RunKey,
    als_recommendations,
    build_confidence,
    expand_ablation,
    expand_prelim,
    expand_sensitivity,
    item_popularity_share,
    iterate_als,
    load_per_user,
    paired_compare,
    per_user_long,
    per_user_path,
    save_per_user,
    select_simplest_near_best,
    train_and_recommend,
)
from src.eval.metrics import evaluate, paired_bootstrap_ci
from src.eval.targets import build_targets, get_eval_cohorts
from src.rec.rerank import compute_user_rhos, rerank_users
from src.models.baselines import (
    popularity_scores,
    recommend_item_knn,
    recommend_popularity,
    recommend_random,
    recommend_repeat,
)

LOG = logging.getLogger("run_experiments")
SUITES = ("baselines", "prelim", "ablation", "sensitivity", "seeds", "curves", "rerank", "knn", "compare")


@dataclass
class Context:
    events: pd.DataFrame
    T: int
    split: str
    n_users: int
    n_items: int
    targets_new: dict[int, set[int]]
    targets_fam: dict[int, set[int]]
    cohorts: dict[str, list[int]]
    catalog: np.ndarray
    popular: list[int]
    item_pop: np.ndarray
    N: int
    K_list: list[int]
    n_boot: int
    seed: int
    pop_days: int
    tau_repeat: float
    results_path: Path
    results_dir: Path
    per_user_root: Path
    force: bool
    n_workers: int = 1
    done: set[tuple[str, str, int]] = field(default_factory=set)


# --------------------------------------------------------------------------- setup


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8-sig") as fh:
        return yaml.safe_load(fh) or {}


def _load_val_events(processed_dir: Path, use_dev: bool) -> pd.DataFrame:
    if use_dev:
        return load_events("dev", processed_dir=processed_dir)
    frames = [load_events(s, processed_dir=processed_dir) for s in ("train", "val")]
    return pd.concat(frames, ignore_index=True)


def _dimensions(processed_dir: Path, events: pd.DataFrame) -> tuple[int, int]:
    try:
        maps = load_id_maps(processed_dir)
        return int(maps["n_users"]), int(maps["n_items"])
    except (FileNotFoundError, KeyError):
        return int(events["user_idx"].max()) + 1, int(events["track_idx"].max()) + 1


def _existing_runs(path: Path, split: str, T: int) -> set[tuple[str, str, int]]:
    if not path.is_file():
        return set()
    df = load_results_csv(path)
    df = df[(df["split"] == split) & (df["T"] == T)]
    return {(str(m), str(c), int(s)) for m, c, s in df[["model", "config_id", "seed"]].drop_duplicates().to_numpy()}


def _ids_hash(users: Any) -> str:
    return hashlib.sha256(np.asarray(sorted(int(u) for u in users), dtype=np.int64).tobytes()).hexdigest()


def lock_cohorts(results_dir: Path, split: str, T: int, W: int, cohorts: dict[str, list[int]]) -> None:
    """Fix the evaluation users once: save counts and a hash, abort if a later run differs.

    Every configuration must be scored on exactly the same users, so a changed cohort
    (different data, different targets code) must stop the run instead of mixing results.
    """
    info = {"split": split, "T": T, "W": W,
            **{f"n_{g}": len(cohorts[g]) for g in ("new", "fam", "all")},
            **{f"sha256_{g}": _ids_hash(cohorts[g]) for g in ("new", "fam")}}
    path = results_dir / f"cohort_{split}_T{T}.json"
    if path.is_file():
        old = json.loads(path.read_text(encoding="utf-8"))
        if old != info:
            raise SystemExit(
                f"Tập người dùng đánh giá khác lần trước ({path}):\n  đã lưu: {old}\n  hiện tại: {info}\n"
                "Xóa tệp này chỉ khi chắc chắn dữ liệu đã đổi và mọi kết quả cũ sẽ chạy lại."
            )
        return
    results_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(info, indent=2), encoding="utf-8")
    LOG.info("Đã khóa tập người dùng đánh giá: new=%d fam=%d (%s)", info["n_new"], info["n_fam"], path.name)


def build_context(args: argparse.Namespace, cfg: dict[str, Any]) -> Context:
    processed_dir = args.processed_dir or (ROOT / cfg["paths"]["processed"])
    T = int(args.T)
    W = int(cfg["eval"]["W"])
    val_end = int(cfg["time"]["val_end"])
    if T + W > val_end:
        raise SystemExit(f"T + W = {T + W} vượt val_end = {val_end}: 05 chỉ dùng validation.")

    events = _load_val_events(Path(processed_dir), args.dev)
    events = events.loc[events["day_index"] <= T + W]  # không cần dữ liệu sau cửa sổ đáp án
    n_users, n_items = _dimensions(Path(processed_dir), events)
    split = "dev_val" if args.dev else "val"

    targets_new, targets_fam = build_targets(events, T, W=W)
    cohorts = get_eval_cohorts(targets_new, targets_fam)
    LOG.info(
        "split=%s T=%d | n_users=%d n_items=%d | eval users: new=%d fam=%d all=%d",
        split, T, n_users, n_items, len(cohorts["new"]), len(cohorts["fam"]), len(cohorts["all"]),
    )

    results_dir = args.results_dir or (ROOT / cfg["paths"]["results"])
    lock_cohorts(Path(results_dir), split, T, W, cohorts)

    pop_days = int(cfg["replay"]["popularity_days"])
    hist = events.loc[events["day_index"] <= T]
    catalog = np.unique(hist["track_idx"].to_numpy(dtype=np.int64))
    pop = popularity_scores(events, T, n_items, days=pop_days)
    order = catalog[np.lexsort((catalog, -pop[catalog]))]
    results_path = Path(results_dir) / "results.csv"

    return Context(
        events=events,
        T=T,
        split=split,
        n_users=n_users,
        n_items=n_items,
        targets_new=targets_new,
        targets_fam=targets_fam,
        cohorts=cohorts,
        catalog=catalog,
        popular=[int(i) for i in order[: int(cfg["eval"]["N"])]],
        item_pop=item_popularity_share(events, T, n_items),
        N=int(cfg["eval"]["N"]),
        K_list=[int(k) for k in cfg["eval"]["K_list"]],
        n_boot=int(args.n_boot if args.n_boot is not None else cfg["eval"]["n_boot"]),
        seed=int(args.seed if args.seed is not None else cfg["seed"]),
        pop_days=pop_days,
        tau_repeat=float(cfg["model"]["tau"]),
        results_path=results_path,
        results_dir=Path(results_dir),
        per_user_root=args.per_user_dir or (ROOT / cfg["paths"]["outputs"] / "per_user"),
        force=bool(args.force),
        n_workers=int(args.workers),
        done=_existing_runs(results_path, split, T),
    )


# --------------------------------------------------------------------------- recording


def _is_done(ctx: Context, model: str, config_id: str, seed: int) -> bool:
    if ctx.force:
        return False
    pu = per_user_path(ctx.per_user_root, ctx.split, ctx.T, model, config_id, seed)
    return (model, config_id, seed) in ctx.done and pu.is_file()


def record(
    ctx: Context, model: str, config_id: str, seed: int, recs_by_group: dict[str, dict[int, list[int]]]
) -> pd.DataFrame:
    """Score one run, append to results.csv (once) and save per-user metrics."""
    summary, tables = evaluate_recommendations(
        recs_by_group,
        ctx.targets_new,
        ctx.targets_fam,
        ctx.K_list,
        model=model,
        config_id=config_id,
        seed=seed,
        split=ctx.split,
        T=ctx.T,
        n_items=ctx.n_items,
        item_pop=ctx.item_pop,
        n_boot=ctx.n_boot,
        boot_seed=ctx.seed,
    )
    key = (model, config_id, seed)
    if key not in ctx.done or ctx.force:
        append_results_csv(summary, ctx.results_path)
        ctx.done.add(key)
    long = per_user_long(tables)
    save_per_user(long, per_user_path(ctx.per_user_root, ctx.split, ctx.T, model, config_id, seed))
    headline = summary[(summary["metric"] == f"NDCG@{max(ctx.K_list)}")]
    LOG.info(
        "%s %s s%d | %s", model, config_id, seed,
        ", ".join(f"{g}: {v:.4f}" for g, v in zip(headline["group"], headline["value"])),
    )
    return long


def _append_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = not path.is_file() or path.stat().st_size == 0
    df.to_csv(path, mode="a", header=header, index=False, encoding="utf-8")


# --------------------------------------------------------------------------- suites


def run_baselines(ctx: Context) -> None:
    tau = ctx.tau_repeat
    runs = {
        ("random", f"random_seed{ctx.seed}"): lambda: {
            # Same candidate set as ALS and replay: tracks seen by anyone up to T.
            g: recommend_random(ctx.events, ctx.T, ctx.cohorts[g], ctx.n_items, topn=ctx.N,
                                base_seed=ctx.seed, valid_items=ctx.catalog, group=g)
            for g in ("new", "fam")
        },
        ("recent_popularity", f"pop_{ctx.pop_days}d"): lambda: {
            "new": recommend_popularity(ctx.events, ctx.T, ctx.cohorts["new"], ctx.n_items,
                                        topn=ctx.N, days=ctx.pop_days, group="new")
        },
        ("pure_repeat", f"repeat_tau{tau:g}"): lambda: {
            "fam": recommend_repeat(ctx.events, ctx.T, ctx.cohorts["fam"], tau=tau,
                                    n_users=ctx.n_users, n_items=ctx.n_items, topn=ctx.N)
        },
    }
    for (model, config_id), make in runs.items():
        if _is_done(ctx, model, config_id, ctx.seed):
            LOG.info("Bỏ qua %s (đã có)", config_id)
            continue
        record(ctx, model, config_id, ctx.seed, make())


def run_als_configs(ctx: Context, configs: list[ALSConfig], seeds: list[int], limit: int | None) -> None:
    jobs = [(c, s) for c in configs for s in seeds]
    if limit is not None:
        jobs = jobs[:limit]
    LOG.info("%d lần chạy ALS", len(jobs))
    for n, (cfg, seed) in enumerate(jobs, 1):
        if _is_done(ctx, "als", cfg.config_id, seed):
            LOG.info("[%d/%d] Bỏ qua %s s%d (đã có)", n, len(jobs), cfg.config_id, seed)
            continue
        LOG.info("[%d/%d] %s s%d", n, len(jobs), cfg.config_id, seed)
        t0 = time.perf_counter()
        recs, hist = train_and_recommend(
            ctx.events, ctx.T, cfg, seed, ctx.n_users, ctx.n_items,
            ctx.cohorts["new"], ctx.cohorts["fam"], ctx.catalog, ctx.popular, ctx.N,
            n_workers=ctx.n_workers,
        )
        train_sec = time.perf_counter() - t0
        record(ctx, "als", cfg.config_id, seed, recs)
        _append_csv(
            pd.DataFrame([{
                "split": ctx.split, "T": ctx.T, "model": "als", "config_id": cfg.config_id,
                "seed": seed, **cfg.to_dict(), "J_final": hist[-1] if hist else np.nan,
                "n_iter_run": len(hist), "train_sec": round(train_sec, 2),
            }]),
            ctx.results_dir / "runs.csv",
        )


def run_curves(ctx: Context, base: ALSConfig, curves: dict[str, Any]) -> None:
    n_iter = int(curves.get("n_iter", base.n_iter))
    every = max(1, int(curves.get("eval_every", 1)))
    out = ctx.results_dir / "learning_curves.csv"
    for overrides in curves.get("configs", []):
        cfg = ALSConfig.from_mapping({**base.to_dict(), **overrides, "n_iter": n_iter})
        LOG.info("Đường học %s", cfg.config_id)
        C = build_confidence(ctx.events, ctx.T, cfg, ctx.n_users, ctx.n_items)
        rows = []
        for it, X, Y, J in iterate_als(C, cfg.f, cfg.lam, n_iter, ctx.seed, n_workers=ctx.n_workers):
            row_base = {"split": ctx.split, "T": ctx.T, "config_id": cfg.config_id,
                        "seed": ctx.seed, "iter": it, "J": J}
            if it % every and it != n_iter:
                rows.append({**row_base, "group": "", "K": np.nan, "metric": "", "value": np.nan})
                continue
            recs = als_recommendations(X, Y, C, ctx.cohorts["new"], ctx.cohorts["fam"],
                                       ctx.catalog, ctx.popular, ctx.N)
            for group, targets in (("new", ctx.targets_new), ("fam", ctx.targets_fam)):
                for k in ctx.K_list:
                    per_user = evaluate(recs[group], targets, k)
                    for m in (f"Recall@{k}", f"NDCG@{k}"):
                        rows.append({**row_base, "group": group, "K": k, "metric": m,
                                     "value": float(per_user[m].mean())})
            LOG.info("  iter %d J=%.4g", it, J)
        _append_csv(pd.DataFrame(rows), out)


def _same_users_per_group(res: pd.DataFrame) -> dict[str, int]:
    """Every ranking-metric row of a group must have the same number of users."""
    rank = res[res["metric"].str.match(r"^(Recall|NDCG|HitRate)@")]
    counts = rank.groupby("group")["n_users"].agg(["min", "max"])
    bad = counts[counts["min"] != counts["max"]]
    if not bad.empty:
        raise SystemExit(f"Các dòng cùng nhóm có số người khác nhau, không so sánh được:\n{bad}")
    return {g: int(r["min"]) for g, r in counts.iterrows()}


# Thứ tự "đơn giản hơn" của Item-kNN: binary < freq < recency; recency với tau lớn gần freq hơn.
def knn_variants(grid: dict[str, Any]) -> list[tuple[str, str, float]]:
    """(config_id, weighting, tau) cho mỗi cấu hình Item-kNN, xếp từ đơn giản tới phức tạp."""
    out = [(f"knn_{w}", w, 14.0) for w in ("binary", "freq") if w in grid.get("weighting", [])]
    taus = sorted((float(t) for t in grid.get("recency_tau", [])), reverse=True)
    out += [(f"knn_recency_tau{t:g}", "recency", t) for t in taus]
    return out


def run_knn(ctx: Context, grid: dict[str, Any], embeddings_path: Path) -> None:
    """Item-kNN (nhóm bài mới) trên validation cho mọi cấu hình của lưới."""
    variants = [v for v in knn_variants(grid) if not _is_done(ctx, "item_knn", v[0], ctx.seed)]
    if not variants:
        LOG.info("Item-kNN: mọi cấu hình đã có")
        return
    emb = np.load(embeddings_path)
    if emb.shape[0] != ctx.n_items:
        raise SystemExit(f"embeddings có {emb.shape[0]} hàng, khác n_items = {ctx.n_items}")
    for config_id, weighting, tau in variants:
        t0 = time.perf_counter()
        recs = recommend_item_knn(ctx.events, ctx.T, ctx.cohorts["new"], emb, tau=tau, topn=ctx.N,
                                  valid_items=ctx.catalog, weighting=weighting)
        # Người chưa có lịch sử không có hồ sơ: dùng Phổ biến như ALS.
        recs = {u: (r if r else list(ctx.popular)) for u, r in recs.items()}
        record(ctx, "item_knn", config_id, ctx.seed, {"new": recs})
        LOG.info("  %s xong sau %.0fs", config_id, time.perf_counter() - t0)


def run_rerank(ctx: Context, final: ALSConfig, grid: dict[str, Any]) -> None:
    """ALS cộng rerank trên validation: ghép bài mới (ALS) và bài quen (Nghe lặp) theo tỷ lệ rho.

    Một danh sách N bài cho mỗi người, chấm trên đáp án gộp (nhóm ``all``) và riêng từng nhóm
    ``new``, ``fam``. rho = 0 là chỉ ALS bài mới, rho = 1 là chỉ Nghe lặp.
    """
    rhos = [float(r) for r in grid.get("rhos", [0.0, 0.3, 0.5, 0.7, 1.0])]
    shrink = [float(a) for a in grid.get("shrink_a", [])]
    # rho cố định cho mọi người, hoặc rho_u riêng từng người co về tỷ lệ nghe lặp chung (độ co a).
    variants = [(f"rho{r:g}", "fixed", r) for r in rhos] + [(f"rhou_a{a:g}", "user", a) for a in shrink]
    todo = [(tag, kind, v) for tag, kind, v in variants
            if not _is_done(ctx, "als_rerank", f"{final.config_id}__{tag}", ctx.seed)]
    if not todo:
        LOG.info("Rerank: mọi biến thể đã có")
        return
    users = ctx.cohorts["all"]
    LOG.info("Rerank: huấn luyện %s cho %d người", final.config_id, len(users))
    recs, _ = train_and_recommend(ctx.events, ctx.T, final, ctx.seed, ctx.n_users, ctx.n_items,
                                  users, [], ctx.catalog, ctx.popular, ctx.N, n_workers=ctx.n_workers)
    new_lists = recs["new"]
    fam_lists = recommend_repeat(ctx.events, ctx.T, users, tau=ctx.tau_repeat, n_users=ctx.n_users,
                                 n_items=ctx.n_items, topn=ctx.N)
    targets_all = {u: ctx.targets_new.get(u, set()) | ctx.targets_fam.get(u, set()) for u in users}
    for tag, kind, v in todo:
        config_id = f"{final.config_id}__{tag}"
        rho = v if kind == "fixed" else compute_user_rhos(ctx.events, ctx.T, a=v, users=users)
        lists = rerank_users(new_lists, fam_lists, rho, N=ctx.N)
        kw = dict(model="als_rerank", config_id=config_id, seed=ctx.seed, split=ctx.split, T=ctx.T,
                  n_items=ctx.n_items, item_pop=ctx.item_pop, n_boot=ctx.n_boot, boot_seed=ctx.seed)
        groups, tables = evaluate_recommendations({"new": lists, "fam": lists}, ctx.targets_new,
                                                  ctx.targets_fam, ctx.K_list, **kw)
        union, union_tables = evaluate_recommendations({"new": lists}, targets_all, {}, ctx.K_list, **kw)
        union["group"] = "all"
        tables.update({("all", k): t for (_, k), t in union_tables.items()})
        if ("als_rerank", config_id, ctx.seed) not in ctx.done or ctx.force:
            append_results_csv(pd.concat([groups, union], ignore_index=True), ctx.results_path)
            ctx.done.add(("als_rerank", config_id, ctx.seed))
        save_per_user(per_user_long(tables),
                      per_user_path(ctx.per_user_root, ctx.split, ctx.T, "als_rerank", config_id, ctx.seed))
        head = union[union["metric"] == f"NDCG@{max(ctx.K_list)}"]["value"]
        LOG.info("Rerank %s | NDCG@%d gộp: %.4f", tag, max(ctx.K_list), float(head.iloc[0]))


def run_compare(ctx: Context, ablation_cfgs: list[ALSConfig], prelim_cfgs: list[ALSConfig],
                base: ALSConfig, seeds: list[int], knn_grid: dict[str, Any] | None = None) -> None:
    """Config selection, ablation table, paired comparisons, and multi-seed summary."""
    if not ctx.results_path.is_file():
        LOG.warning("Chưa có results.csv, bỏ qua compare")
        return
    res = load_results_csv(ctx.results_path)
    res = res[(res["split"] == ctx.split) & (res["T"] == ctx.T)]
    K = max(ctx.K_list)
    main_metric = f"NDCG@{K}"
    LOG.info("Số người mỗi nhóm (mọi dòng khớp): %s", _same_users_per_group(res))

    def loader(cfg: ALSConfig) -> pd.DataFrame | None:
        p = per_user_path(ctx.per_user_root, ctx.split, ctx.T, "als", cfg.config_id, ctx.seed)
        return load_per_user(p) if p.is_file() else None

    decisions: list[dict[str, Any]] = []

    def decide(stage: str, cfgs: list[ALSConfig]) -> ALSConfig | None:
        """Best by NDCG@K of the new group; among configs tied with it, the simplest."""
        sub = res[(res["model"] == "als") & (res["seed"] == ctx.seed) & (res["metric"] == main_metric)
                  & (res["group"] == "new") & res["config_id"].isin({c.config_id for c in cfgs})]
        scores = dict(zip(sub["config_id"], sub["value"]))
        if not scores:
            return None
        chosen, tied = select_simplest_near_best(cfgs, scores, loader, group="new", K=K,
                                                 n_boot=ctx.n_boot, boot_seed=ctx.seed)
        best_id = max(scores, key=scores.get)
        tied_ids = {c.config_id for c in tied}
        for c in cfgs:
            if c.config_id in scores:
                decisions.append({"stage": stage, "config_id": c.config_id, "f": c.f, "lam": c.lam,
                                  "alpha": c.alpha, "tau": c.tau, main_metric: scores[c.config_id],
                                  "best": c.config_id == best_id, "tied_with_best": c.config_id in tied_ids,
                                  "chosen": c.config_id == chosen.config_id})
        LOG.info("%s: chọn %s (tốt nhất %s, hòa với tốt nhất: %d cấu hình)",
                 stage, chosen.config_id, best_id, len(tied))
        return chosen

    if prelim_cfgs:
        pre = decide("prelim", prelim_cfgs)
        if pre is not None:
            LOG.info("Quét sơ bộ: đóng băng f=%d, lam=%g cho ablation (ghi vào base của val_grid.yaml)",
                     pre.f, pre.lam)
    best_ids: dict[str, str] = {}
    for mode in ("binary", "freq", "freq_recency"):
        chosen = decide(f"ablation_{mode}", [c for c in ablation_cfgs if c.mode == mode])
        if chosen is not None:
            best_ids[mode] = chosen.config_id
    if decisions:
        pd.DataFrame(decisions).to_csv(ctx.results_dir / f"selection_{ctx.split}_T{ctx.T}.csv",
                                       index=False, encoding="utf-8")
    LOG.info("Cấu hình chọn mỗi chế độ (%s, nhóm new): %s", main_metric, best_ids)

    knn_ids = [cid for cid, _, _ in knn_variants(knn_grid or {})]
    knn_scores = res[(res["model"] == "item_knn") & (res["metric"] == main_metric) & (res["group"] == "new")
                     & res["config_id"].isin(knn_ids)].set_index("config_id")["value"].to_dict()
    knn_best = None
    if knn_scores:
        best = max(knn_scores, key=knn_scores.get)
        pu = lambda cid: load_per_user(per_user_path(ctx.per_user_root, ctx.split, ctx.T, "item_knn", cid,
                                                     ctx.seed))
        ref = pu(best)
        ref = ref[(ref["group"] == "new") & (ref["K"] == K)].set_index("user_idx")["NDCG"]
        tied = [best]
        for cid in knn_scores:
            if cid == best:
                continue
            other = pu(cid)
            other = other[(other["group"] == "new") & (other["K"] == K)].set_index("user_idx")["NDCG"]
            r = paired_bootstrap_ci(ref, other, n_boot=ctx.n_boot, seed=ctx.seed)
            if r["ci_low"] <= 0 <= r["ci_high"]:
                tied.append(cid)
        knn_best = min(tied, key=knn_ids.index)  # cấu hình đơn giản nhất trong nhóm hòa
        for cid, v in knn_scores.items():
            decisions.append({"stage": "item_knn", "config_id": cid, main_metric: v, "best": cid == best,
                              "tied_with_best": cid in tied, "chosen": cid == knn_best})
        LOG.info("item_knn: chọn %s (tốt nhất %s, hòa: %d)", knn_best, best, len(tied))
        pd.DataFrame(decisions).to_csv(ctx.results_dir / f"selection_{ctx.split}_T{ctx.T}.csv",
                                       index=False, encoding="utf-8")

    baseline_keys = {
        "random": RunKey("random", f"random_seed{ctx.seed}", ctx.seed),
        "recent_popularity": RunKey("recent_popularity", f"pop_{ctx.pop_days}d", ctx.seed),
        "pure_repeat": RunKey("pure_repeat", f"repeat_tau{ctx.tau_repeat:g}", ctx.seed),
    }
    keys = {f"als_{m}": RunKey("als", cid, ctx.seed) for m, cid in best_ids.items()}
    keys.update(baseline_keys)
    if knn_best is not None:
        keys["item_knn"] = RunKey("item_knn", knn_best, ctx.seed)

    table = res[
        res.apply(lambda r: (r["model"], r["config_id"], r["seed"]) in
                  {(k.model, k.config_id, k.seed) for k in keys.values()}, axis=1)
    ].copy()
    label = {(k.model, k.config_id): name for name, k in keys.items()}
    table.insert(0, "label", [label[(m, c)] for m, c in zip(table["model"], table["config_id"])])
    table = table.sort_values(["group", "K", "metric", "label"])
    table.to_csv(ctx.results_dir / f"ablation_{ctx.split}_T{ctx.T}.csv", index=False, encoding="utf-8")

    def per_user(k: RunKey) -> pd.DataFrame | None:
        p = per_user_path(ctx.per_user_root, ctx.split, ctx.T, k.model, k.config_id, k.seed)
        if not p.is_file():
            LOG.warning("Thiếu chỉ số theo người cho %s (%s); chạy lại suite tương ứng", k.config_id, p)
            return None
        return load_per_user(p)

    pairs = [
        ("als_freq_recency", "als_freq"),
        ("als_freq_recency", "als_binary"),
        ("als_freq", "als_binary"),
    ]
    pairs += [(m, b) for m in ("als_freq_recency", "als_freq", "als_binary")
              for b in ("recent_popularity", "pure_repeat", "random")]
    pairs += [("recent_popularity", "random"), ("pure_repeat", "random")]  # baseline hơn ngẫu nhiên?
    pairs += [("als_freq_recency", "item_knn"), ("item_knn", "recent_popularity"), ("item_knn", "random")]
    frames = []
    for a, b in pairs:
        if a not in keys or b not in keys:
            continue
        da, db = per_user(keys[a]), per_user(keys[b])
        if da is None or db is None:
            continue
        frames.append(paired_compare(da, db, keys[a], keys[b], split=ctx.split, T=ctx.T,
                                     n_boot=ctx.n_boot, boot_seed=ctx.seed))
    if frames:
        paired = pd.concat(frames, ignore_index=True)
        paired.to_csv(ctx.results_dir / f"paired_{ctx.split}_T{ctx.T}.csv", index=False, encoding="utf-8")
        show = paired[(paired["metric"] == main_metric)]
        LOG.info("So sánh cặp (%s):\n%s", main_metric, show[
            ["group", "model_a", "config_a", "model_b", "config_b", "mean_diff", "ci_low", "ci_high",
             "significant"]].to_string(index=False))

    multi = res[(res["model"] == "als") & (res["config_id"] == base.config_id) & res["seed"].isin(seeds)]
    if multi["seed"].nunique() > 1:
        agg = (multi.groupby(["config_id", "group", "K", "metric"])["value"]
               .agg(mean="mean", std="std", n_seeds="count").reset_index())
        agg.to_csv(ctx.results_dir / f"seeds_{ctx.split}_T{ctx.T}.csv", index=False, encoding="utf-8")
        LOG.info("Nhiều seed:\n%s", agg[agg["metric"] == main_metric].to_string(index=False))


# --------------------------------------------------------------------------- main


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Validation experiments (ablation, sensitivity, seeds)")
    p.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    p.add_argument("--grid", type=Path, default=ROOT / "experiments" / "configs" / "val_grid.yaml")
    p.add_argument("--processed-dir", type=Path, default=None)
    p.add_argument("--results-dir", type=Path, default=None)
    p.add_argument("--per-user-dir", type=Path, default=None)
    p.add_argument("--dev", action="store_true", help="Dùng events_dev.parquet (split ghi là dev_val)")
    p.add_argument("--T", type=int, default=None, help="Mặc định time.train_end (140)")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--n-boot", type=int, default=None)
    p.add_argument("--workers", type=int, default=1, help="Số tiến trình huấn luyện ALS (B dùng 8)")
    p.add_argument("--suite", nargs="+", choices=SUITES, default=["baselines", "ablation", "compare"])
    p.add_argument("--limit", type=int, default=None, help="Chỉ chạy N lần ALS đầu (thử nhanh)")
    p.add_argument("--force", action="store_true", help="Chạy lại cả lần đã có kết quả")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):  # log tiếng Việt trên console Windows
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args(argv)
    if args.workers > 1:
        # Mỗi tiến trình con chỉ dùng 1 luồng BLAS. Mặc định OpenBLAS giữ bộ đệm cho mọi lõi, nên
        # 8 tiến trình trên mẫu chính vượt bộ nhớ ảo của Windows (WinError 1455, BrokenProcessPool).
        for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ.setdefault(var, "1")
    cfg = _load_yaml(args.config)
    grid = _load_yaml(args.grid) if args.grid.is_file() else {}
    if args.T is None:
        args.T = int(cfg["time"]["train_end"])

    base = ALSConfig.from_mapping({**cfg["model"], **(grid.get("base") or {})})
    seeds = [int(s) for s in grid.get("seeds", [cfg["seed"]])]
    prelim_cfgs = expand_prelim(base, grid.get("preliminary") or grid.get("prelim") or {})
    ablation_cfgs = expand_ablation(base, grid.get("ablation") or {})
    # Cấu hình ứng viên cuối (mục final): tâm của độ nhạy, nhiều seed và đường học.
    # Không có mục final thì dùng base như trước.
    final = ALSConfig.from_mapping({**base.to_dict(), **(grid.get("final") or {})})
    sensitivity_cfgs = expand_sensitivity(final, grid.get("sensitivity") or {})

    ctx = build_context(args, cfg)
    if "baselines" in args.suite:
        run_baselines(ctx)
    if "prelim" in args.suite:
        run_als_configs(ctx, prelim_cfgs, [ctx.seed], args.limit)
    if "ablation" in args.suite:
        run_als_configs(ctx, ablation_cfgs, [ctx.seed], args.limit)
    if "sensitivity" in args.suite:
        run_als_configs(ctx, sensitivity_cfgs, [ctx.seed], args.limit)
    if "seeds" in args.suite:
        run_als_configs(ctx, [final], seeds, args.limit)
    if "curves" in args.suite:
        run_curves(ctx, final, grid.get("curves") or {})
    if "rerank" in args.suite:
        run_rerank(ctx, final, grid.get("rerank") or {})
    if "knn" in args.suite:
        run_knn(ctx, grid.get("item_knn") or {}, Path(args.processed_dir or ROOT / cfg["paths"]["processed"])
                / "embeddings.npy")
    if "compare" in args.suite:
        run_compare(ctx, ablation_cfgs, prelim_cfgs, final, seeds, grid.get("item_knn") or {})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
