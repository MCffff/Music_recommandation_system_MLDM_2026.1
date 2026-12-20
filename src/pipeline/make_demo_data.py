"""Lấy mẫu để trình diễn sau khi xác định tập đánh giá độc lập."""

from __future__ import annotations

import json
import logging
from hashlib import file_digest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from src.pipeline.replay import run_replay

LOG = logging.getLogger(__name__)


def select_demo_users(ev, cfg, count=None):
    """Chia ba phân vị theo 1 - số bài khác nhau / số lượt trong 162..184."""
    start = cfg["replay"]["replay_start"]
    end = cfg["time"]["test_end"]
    test_start = cfg["time"]["val_end"] + 1
    settings = cfg["demo"]
    sample = ev.loc[ev.day_index.between(start, end)]
    stats = sample.groupby("user_idx").agg(
        listens=("track_idx", "size"),
        distinct=("track_idx", "nunique"),
        active_days=("day_index", "nunique"),
        last=("day_index", "max"),
    )
    stats = stats.loc[
        (stats["last"] >= test_start)
        & (stats.listens >= settings["min_events"])
        & (stats.active_days >= settings["min_active_days"])
    ].copy()
    if count is not None and not 20 <= count <= 50:
        raise ValueError("Số người demo phải từ 20 đến 50")
    total = 3 * settings["per_group"] if count is None else count
    if total < 3 or len(stats) < total:
        raise ValueError(
            f"Chỉ có {len(stats)} user test đủ hoạt động, cần {total}. "
            "Kiểm tra dữ liệu hoặc điều chỉnh demo.min_events, min_active_days, per_group."
        )
    rng = np.random.default_rng(cfg["seed"])
    stats["repeat_rate"] = 1 - stats.distinct / stats.listens
    stats["tie"] = rng.random(len(stats))
    ordered = stats.sort_values(["repeat_rate", "tie"])
    groups = {}
    pools = np.array_split(ordered.index.to_numpy(), 3)
    for i, (name, pool) in enumerate(zip(("Thấp", "Trung bình", "Cao"), pools)):
        per = total // 3 + int(i < total % 3)
        chosen = rng.choice(pool, size=per, replace=False)
        groups.update({int(u): name for u in chosen})
        LOG.info(
            "Demo %s: %d user, tỷ lệ lặp %.3f..%.3f",
            name,
            per,
            stats.loc[chosen, "repeat_rate"].min(),
            stats.loc[chosen, "repeat_rate"].max(),
        )
    return groups


def make_demo_data(
    ev,
    cfg,
    api,
    checkpoint=None,
    *,
    include_als=True,
    modes=None,
    count=None,
    split="main",
    on_result=None,
    on_fit=None,
):
    """Chạy popularity một lần. Chỉ lấy nhóm demo để xuất, luôn chấm toàn bộ user."""
    users = np.sort(ev.user_idx.unique())
    groups = select_demo_users(ev, cfg) if count is None else select_demo_users(ev, cfg, count)
    samples = {str(u): {} for u in groups}
    history = ev.loc[ev.user_idx.isin(groups)].copy()
    history["repeat_group"] = history.user_idx.map(groups)
    references = tuple(getattr(api, "reference_functions", ()))
    history["uses_reference"] = any(
        include_als or not ref.endswith(".rerank") for ref in references
    )
    history["data_split"] = split
    if "art_id" not in history:
        history["art_id"] = pd.array([pd.NA] * len(history), dtype="Int64")
    history = history.sort_values(["user_idx", "day_index", "ts"], kind="stable")
    primary = cfg["model"]["mode"]
    if modes is None:
        modes = cfg["model"]["modes"]
    if not include_als:
        modes = [primary]
    if primary not in modes or len(set(modes)) != len(modes):
        raise ValueError("model.modes cần chứa mode chính và không được trùng")
    baseline = run_replay(ev, "popularity", cfg, users, demo_users=groups, api=api)
    if on_result is not None:
        on_result("popularity", primary, baseline)
    metrics = {}
    for mode in modes:
        frames = [baseline.metrics]
        als = None
        if include_als:
            args = {} if on_fit is None else {"on_fit": on_fit}
            als = run_replay(
                ev,
                "als",
                cfg,
                users,
                demo_users=groups,
                mode=mode,
                checkpoint=checkpoint if mode == primary else None,
                api=api,
                **args,
            )
            if on_result is not None:
                on_result("als", mode, als)
            frames.append(als.metrics)
        metrics[mode] = pd.concat(frames, ignore_index=True)
        for day, by_user in baseline.demo.items():
            for u, details in by_user.items():
                slot = samples[str(u)].setdefault(str(day), {"popularity": {}})
                slot["popularity"][mode] = details
                if als is not None:
                    slot.setdefault("als", {})[mode] = als.demo[day][u]
    return samples, history, metrics


def save_demo_data(samples, history, metrics, outputs, primary, *, manifest=None, live_dir=None):
    """Ghi xong cả bộ vào thư mục tạm trước khi công bố từng tệp."""
    outputs = Path(outputs)
    outputs.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=outputs) as tmp:
        dest = Path(tmp)
        history.to_parquet(dest / "demo_history.parquet", index=False)
        with (dest / "demo_recs.json").open("w", encoding="utf-8") as stream:
            json.dump(samples, stream, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        for mode, frame in metrics.items():
            name = "metrics_by_day.csv" if mode == primary else f"metrics_by_day_{mode}.csv"
            frame.to_csv(dest / name, index=False, float_format="%.12g")
        if manifest is not None:
            manifest = dict(manifest)
            manifest["sha256"] = {}
            for path in dest.iterdir():
                with path.open("rb") as stream:
                    manifest["sha256"][path.name] = file_digest(stream, "sha256").hexdigest()
            archive = outputs / "runs" / manifest["label"]
            archive.mkdir(parents=True, exist_ok=True)
            for path in dest.glob("metrics_by_day*.csv"):
                archived = dest / ("archive_" + path.name)
                archived.write_bytes(path.read_bytes())
                archived.replace(archive / path.name)
            if live_dir is not None:
                folder = outputs / "live" / manifest["split"]
                folder.mkdir(parents=True, exist_ok=True)
                for anchor in live_dir.glob("*.npz"):
                    anchor.replace(folder / anchor.name)
                    LOG.info("Đã lưu checkpoint trình diễn %s", folder / anchor.name)
        for path in list(dest.iterdir()):
            path.replace(outputs / path.name)
        if manifest is not None:
            marker = dest / "demo_manifest.json"
            marker.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
            marker.replace(outputs / marker.name)
    LOG.info(
        "Đã xuất %d user, %d sự kiện demo và %d dòng CSV chính vào %s",
        len(samples),
        len(history),
        len(metrics[primary]),
        outputs,
    )


def final_sample(events, cfg, count=30):
    """Chốt người minh họa chỉ từ lịch sử trước ngày test. Không xem trúng/trượt."""
    start = cfg["replay"]["replay_start"]
    past = events.loc[events.day_index <= start]
    stats = past.groupby("user_idx").agg(
        n=("track_idx", "size"), unique=("track_idx", "nunique"), days=("day_index", "nunique")
    )
    stats = stats[
        (stats.n >= cfg["demo"]["min_events"]) & (stats.days >= cfg["demo"]["min_active_days"])
    ].copy()
    if not 20 <= count <= 50 or len(stats) < count:
        raise ValueError(f"Cần 20–50 người demo đủ lịch sử. Hiện có {len(stats)} người.")
    rng = np.random.default_rng(cfg["seed"])
    stats["rate"] = 1 - stats.unique / stats.n
    stats["tie"] = rng.random(len(stats))
    pools = np.array_split(stats.sort_values(["rate", "tie"]).index.to_numpy(), 3)
    groups = {}
    for i, label in enumerate(("Thấp", "Trung bình", "Cao")):
        chosen = rng.choice(pools[i], size=count // 3 + int(i < count % 3), replace=False)
        groups.update({int(u): label for u in chosen})
    return groups


def publish_final(events, cfg, groups, results, metrics, output, manifest, live):
    mode = cfg["model"]["mode"]
    samples = {str(u): {} for u in groups}
    for model, result in results.items():
        for day, by_user in result.demo.items():
            for u in groups:
                samples[str(u)].setdefault(str(day), {})[model] = {mode: by_user[u]}
    history = events.loc[
        events.user_idx.isin(groups), ["user_idx", "track_idx", "day_index", "ts"]
    ].copy()
    history["repeat_group"] = history.user_idx.map(groups)
    history["uses_reference"] = False
    history["data_split"] = "test"
    history.sort_values(["user_idx", "day_index", "ts"], kind="stable", inplace=True)
    save_demo_data(
        samples, history, {mode: metrics}, output, mode, manifest=manifest, live_dir=live
    )
