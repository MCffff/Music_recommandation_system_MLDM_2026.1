"""Lấy mẫu để trình diễn sau khi xác định tập đánh giá độc lập."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from src.pipeline.replay import run_replay

LOG = logging.getLogger(__name__)


def select_demo_users(ev, cfg):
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
    per = settings["per_group"]
    if per < 1 or len(stats) < 3 * per:
        raise ValueError(
            f"Chỉ có {len(stats)} user test đủ hoạt động, cần {3 * per}. "
            "Kiểm tra dữ liệu hoặc điều chỉnh demo.min_events, min_active_days, per_group."
        )
    rng = np.random.default_rng(cfg["seed"])
    stats["repeat_rate"] = 1 - stats.distinct / stats.listens
    stats["tie"] = rng.random(len(stats))
    ordered = stats.sort_values(["repeat_rate", "tie"])
    groups = {}
    for name, pool in zip(
        ("Thấp", "Trung bình", "Cao"), np.array_split(ordered.index.to_numpy(), 3)
    ):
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


def make_demo_data(ev, cfg, api, checkpoint=None):
    """Chạy baseline một lần và ALS độc lập cho từng chế độ trọng số."""
    users = np.sort(ev.user_idx.unique())
    groups = select_demo_users(ev, cfg)
    samples = {str(u): {} for u in groups}
    history = ev.loc[ev.user_idx.isin(groups)].copy()
    history["repeat_group"] = history.user_idx.map(groups)
    history["uses_reference"] = bool(getattr(api, "reference_functions", ()))
    if "art_id" not in history:
        history["art_id"] = pd.array([pd.NA] * len(history), dtype="Int64")
    history = history.sort_values(["user_idx", "day_index", "ts"], kind="stable")
    modes = cfg["model"]["modes"]
    primary = cfg["model"]["mode"]
    if primary not in modes or len(set(modes)) != len(modes):
        raise ValueError("model.modes cần chứa mode chính và không được trùng")
    baseline = run_replay(ev, "popularity", cfg, users, demo_users=groups, api=api)
    metrics = {}
    for mode in modes:
        als = run_replay(
            ev,
            "als",
            cfg,
            users,
            demo_users=groups,
            mode=mode,
            checkpoint=checkpoint if mode == primary else None,
            api=api,
        )
        metrics[mode] = pd.concat([baseline.metrics, als.metrics], ignore_index=True)
        for day, by_user in als.demo.items():
            for u, details in by_user.items():
                slot = samples[str(u)].setdefault(str(day), {"popularity": {}, "als": {}})
                # Popularity không phụ thuộc trọng số ALS.
                slot["popularity"][mode] = baseline.demo[day][u]
                slot["als"][mode] = details
    return samples, history, metrics


def save_demo_data(samples, history, metrics, outputs, primary):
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
        for path in dest.iterdir():
            path.replace(outputs / path.name)
    LOG.info(
        "Đã xuất %d user, %d sự kiện demo và %d dòng CSV chính vào %s",
        len(samples),
        len(history),
        len(metrics[primary]),
        outputs,
    )
