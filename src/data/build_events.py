"""Merge interim sampled events, assign day_index, map IDs, and split by time."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.common.io import load_events, load_id_maps
from src.data.sampling import TOTAL_DATASET_USERS, list_session_files, user_hash_bucket

EVENT_COLUMNS = ["user_idx", "track_idx", "day_index", "ts", "session_id"]


def list_interim_parts(interim_dir: str | Path) -> list[Path]:
    """Return sorted interim ``part_*.parquet`` files."""
    parts = sorted(Path(interim_dir).glob("part_*.parquet"))
    if not parts:
        raise FileNotFoundError(f"No part_*.parquet files found in: {interim_dir}")
    return parts


def load_canonical_track_ids(raw_dir: str | Path) -> np.ndarray:
    """Load sorted unique canonical ``track_id`` values from ``track_embeddings``."""
    te_dir = Path(raw_dir) / "track_embeddings"
    if not te_dir.is_dir():
        raise FileNotFoundError(f"track_embeddings directory not found: {te_dir}")

    files = sorted(
        p for p in te_dir.iterdir()
        if p.is_file() and not p.name.startswith(".")
    )
    if not files:
        raise FileNotFoundError(f"No track_embeddings files found in: {te_dir}")

    frames = [pd.read_parquet(p, columns=["track_id"]) for p in files]
    track_df = pd.concat(frames, ignore_index=True)
    return np.sort(track_df["track_id"].unique().astype(np.int64))


def compute_day_index(
    ts: pd.Series | np.ndarray,
    start_date: str = "2022-03-01",
) -> np.ndarray:
    """Compute UTC 1-based ``day_index`` relative to ``start_date``."""
    t0_sec = int(pd.Timestamp(start_date, tz="UTC").timestamp())
    return ((np.asarray(ts, dtype=np.int64) - t0_sec) // 86400 + 1).astype(np.int16)


def build_id_maps(
    sorted_user_ids: np.ndarray,
    sorted_track_ids: np.ndarray,
) -> dict[str, Any]:
    """Create forward and reverse ID mappings for users and canonical tracks."""
    return {
        "n_users": int(len(sorted_user_ids)),
        "n_items": int(len(sorted_track_ids)),
        "user_id_to_idx": {str(int(uid)): i for i, uid in enumerate(sorted_user_ids)},
        "idx_to_user_id": [int(uid) for uid in sorted_user_ids],
        "track_id_to_idx": {str(int(tid)): i for i, tid in enumerate(sorted_track_ids)},
        "idx_to_track_id": [int(tid) for tid in sorted_track_ids],
    }


def map_ids_sorted(
    values: np.ndarray,
    sorted_ids: np.ndarray,
    name: str,
) -> np.ndarray:
    """Map raw IDs to dense ``0..n-1`` indices using binary search."""
    idx = np.searchsorted(sorted_ids, values)
    valid = (idx < len(sorted_ids))
    if not valid.all() or not (sorted_ids[idx] == values).all():
        raise ValueError(f"Found {name} values missing from canonical ID list.")
    return idx.astype(np.int32)


def build_and_save_events(
    raw_dir: str | Path,
    interim_dir: str | Path,
    processed_dir: str | Path,
    start_date: str = "2022-03-01",
    n_days: int = 184,
    train_range: tuple[int, int] = (1, 140),
    val_range: tuple[int, int] = (141, 162),
    test_range: tuple[int, int] = (163, 184),
    hash_mod: int = 1000,
    dev_threshold: int = 6,
    limit_parts: int | None = None,
) -> dict[str, Any]:
    """Merge interim parts, compute day_index, map IDs, split, and save to processed_dir."""
    t_start = time.perf_counter()

    parts = list_interim_parts(interim_dir)
    if limit_parts is not None:
        parts = parts[:limit_parts]

    print(f"Reading {len(parts)} interim parquet files...")
    ev = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)

    print(f"Sorting {len(ev):,} events by (user_id, ts)...")
    ev = ev.sort_values(["user_id", "ts"], kind="mergesort").reset_index(drop=True)

    day_index = compute_day_index(ev["ts"].to_numpy(), start_date=start_date)
    day_min = int(day_index.min())
    day_max = int(day_index.max())
    if day_min < 1 or day_max > n_days:
        raise ValueError(
            f"day_index out of expected range [1, {n_days}]: min={day_min}, max={day_max}"
        )

    print("Building ID maps from canonical track_embeddings and sampled users...")
    sorted_track_ids = load_canonical_track_ids(raw_dir)
    sorted_user_ids = np.sort(ev["user_id"].unique().astype(np.int64))

    user_idx = map_ids_sorted(
        ev["user_id"].to_numpy(dtype=np.int64), sorted_user_ids, "user_id"
    )
    track_idx = map_ids_sorted(
        ev["track_id"].to_numpy(dtype=np.int64), sorted_track_ids, "track_id"
    )
    ts_arr = ev["ts"].to_numpy(dtype=np.int64)
    session_arr = ev["session_id"].to_numpy(dtype=np.int64)
    del ev

    dev_user_mask = (
        user_hash_bucket(pd.Series(sorted_user_ids), mod=hash_mod).to_numpy()
        < dev_threshold
    )
    dev_mask = dev_user_mask[user_idx]

    clean = pd.DataFrame(
        {
            "user_idx": user_idx,
            "track_idx": track_idx,
            "day_index": day_index,
            "ts": ts_arr,
            "session_id": session_arr,
        },
        columns=EVENT_COLUMNS,
    )

    print("Computing Stage 1.5 sanity-check statistics...")
    n_events = len(clean)
    n_users = len(sorted_user_ids)
    n_dev_users = int(dev_user_mask.sum())
    n_items = len(sorted_track_ids)
    repeat_rate = float(clean.duplicated(["user_idx", "track_idx"]).mean())
    median_events_per_user = float(clean.groupby("user_idx").size().median())

    print("Splitting into train, val, test, and dev...")
    train = clean[
        (clean["day_index"] >= train_range[0]) & (clean["day_index"] <= train_range[1])
    ]
    val = clean[
        (clean["day_index"] >= val_range[0]) & (clean["day_index"] <= val_range[1])
    ]
    test = clean[
        (clean["day_index"] >= test_range[0]) & (clean["day_index"] <= test_range[1])
    ]
    dev = clean.loc[dev_mask]

    assert len(train) > 0 and len(val) > 0 and len(test) > 0, "Empty split detected"
    assert len(train) + len(val) + len(test) == len(clean), (
        "Train/val/test splits do not partition all events cleanly"
    )
    train_ts_min, train_ts_max = int(train["ts"].min()), int(train["ts"].max())
    val_ts_min, val_ts_max = int(val["ts"].min()), int(val["ts"].max())
    test_ts_min, test_ts_max = int(test["ts"].min()), int(test["ts"].max())
    assert train_ts_max < val_ts_min and val_ts_max < test_ts_min, (
        "Temporal order violated across splits"
    )

    out_dir = Path(processed_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Writing processed outputs to {out_dir}...")
    id_maps = build_id_maps(sorted_user_ids, sorted_track_ids)
    with open(out_dir / "id_maps.json", "w", encoding="utf-8") as f:
        json.dump(id_maps, f)

    train.to_parquet(out_dir / "events_train.parquet", index=False)
    val.to_parquet(out_dir / "events_val.parquet", index=False)
    test.to_parquet(out_dir / "events_test.parquet", index=False)
    dev.to_parquet(out_dir / "events_dev.parquet", index=False)

    elapsed_sec = time.perf_counter() - t_start
    return {
        "n_parts": len(parts),
        "n_events": n_events,
        "n_users": n_users,
        "user_ratio": n_users / TOTAL_DATASET_USERS,
        "n_dev_users": n_dev_users,
        "dev_user_ratio": n_dev_users / TOTAL_DATASET_USERS,
        "n_items": n_items,
        "repeat_rate": repeat_rate,
        "median_events_per_user": median_events_per_user,
        "day_min": day_min,
        "day_max": day_max,
        "split_counts": {
            "train": len(train),
            "val": len(val),
            "test": len(test),
            "dev": len(dev),
        },
        "ts_bounds": {
            "train": (train_ts_min, train_ts_max),
            "val": (val_ts_min, val_ts_max),
            "test": (test_ts_min, test_ts_max),
        },
        "elapsed_sec": elapsed_sec,
    }


def spot_check_users_against_raw(
    raw_dir: str | Path,
    processed_dir: str | Path,
    n_users: int = 5,
    seed: int = 0,
    hash_mod: int = 1000,
    dev_threshold: int = 6,
) -> list[dict[str, Any]]:
    """Verify exact listen counts of sampled users against all raw session files."""
    id_maps = load_id_maps(processed_dir)
    idx_to_uid = np.asarray(id_maps["idx_to_user_id"], dtype=np.int64)
    all_user_idx = np.arange(len(idx_to_uid), dtype=np.int64)
    buckets = user_hash_bucket(pd.Series(idx_to_uid), mod=hash_mod).to_numpy()
    is_dev_user = buckets < dev_threshold

    rng = np.random.default_rng(seed)
    dev_candidates = all_user_idx[is_dev_user]
    non_dev_candidates = all_user_idx[~is_dev_user]

    chosen: list[int] = []
    n_dev_pick = min(2, n_users, len(dev_candidates))
    if n_dev_pick > 0:
        chosen.extend(rng.choice(dev_candidates, size=n_dev_pick, replace=False).tolist())
    n_rem = n_users - len(chosen)
    if n_rem > 0 and len(non_dev_candidates) > 0:
        n_non_dev_pick = min(n_rem, len(non_dev_candidates))
        chosen.extend(rng.choice(non_dev_candidates, size=n_non_dev_pick, replace=False).tolist())
    if len(chosen) < n_users:
        remaining = np.setdiff1d(all_user_idx, np.asarray(chosen, dtype=np.int64))
        extra = min(n_users - len(chosen), len(remaining))
        if extra > 0:
            chosen.extend(rng.choice(remaining, size=extra, replace=False).tolist())

    chosen_idx = sorted(int(u) for u in chosen)
    chosen_uids = [int(idx_to_uid[u]) for u in chosen_idx]
    target_uid_arr = np.asarray(chosen_uids, dtype=np.int64)

    processed_all = load_events("all", processed_dir=processed_dir)
    sub = processed_all[processed_all["user_idx"].isin(chosen_idx)]
    proc_counts = sub.groupby("user_idx").size().to_dict()

    raw_counts: dict[int, int] = {uid: 0 for uid in chosen_uids}
    raw_files = list_session_files(raw_dir)
    print(f"Spot-checking {len(chosen_uids)} users across {len(raw_files)} raw session files...")
    for path in raw_files:
        df = pd.read_parquet(path, columns=["user_id"])
        uids = df["user_id"].to_numpy(dtype=np.int64)
        hits = uids[np.isin(uids, target_uid_arr)]
        if len(hits) > 0:
            uniq, cnts = np.unique(hits, return_counts=True)
            for u, c in zip(uniq.tolist(), cnts.tolist()):
                raw_counts[int(u)] += int(c)

    results: list[dict[str, Any]] = []
    for u_idx, uid in zip(chosen_idx, chosen_uids):
        r_cnt = raw_counts[uid]
        p_cnt = int(proc_counts.get(u_idx, 0))
        results.append({
            "user_id": uid,
            "user_idx": u_idx,
            "in_dev": bool(is_dev_user[u_idx]),
            "raw_count": r_cnt,
            "processed_count": p_cnt,
            "match": r_cnt == p_cnt,
        })

    assert all(r["match"] for r in results), f"Spot-check mismatch detected: {results}"
    return results


def _summarize_event_frame(df: pd.DataFrame) -> dict[str, Any]:
    ordered = df.sort_values(["user_idx", "ts"], kind="mergesort")
    per_user = ordered.groupby("user_idx").size()
    n_users = int(len(per_user))
    return {
        "n_users": n_users,
        "user_ratio": n_users / TOTAL_DATASET_USERS,
        "n_events": int(len(ordered)),
        "n_active_tracks": int(ordered["track_idx"].nunique()),
        "repeat_rate": float(ordered.duplicated(["user_idx", "track_idx"]).mean()),
        "median_events_per_user": float(per_user.median()),
        "mean_events_per_user": float(per_user.mean()),
        "day_min": int(ordered["day_index"].min()),
        "day_max": int(ordered["day_index"].max()),
        "ts_min": int(ordered["ts"].min()),
        "ts_max": int(ordered["ts"].max()),
    }


def compute_dataset_stats(processed_dir: str | Path) -> dict[str, Any]:
    """Compute Stage 1.5 summary statistics for main, dev, and each time split."""
    id_maps = load_id_maps(processed_dir)
    train = load_events("train", processed_dir=processed_dir)
    val = load_events("val", processed_dir=processed_dir)
    test = load_events("test", processed_dir=processed_dir)
    dev = load_events("dev", processed_dir=processed_dir)

    main_all = pd.concat([train, val, test], ignore_index=True)
    temporal_order_ok = (
        int(train["ts"].max()) < int(val["ts"].min())
        and int(val["ts"].max()) < int(test["ts"].min())
    )

    return {
        "n_canonical_tracks": int(id_maps["n_items"]),
        "temporal_order_ok": temporal_order_ok,
        "main": _summarize_event_frame(main_all),
        "dev": _summarize_event_frame(dev),
        "train": _summarize_event_frame(train),
        "val": _summarize_event_frame(val),
        "test": _summarize_event_frame(test),
    }


def _fmt_utc(ts: int) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def write_data_stats_report(
    report_path: str | Path,
    dataset_stats: dict[str, Any],
    embedding_stats: dict[str, Any],
    spot_checks: list[dict[str, Any]],
) -> None:
    """Write Stage 1.5 & 1.9 verification statistics to a Markdown report."""
    m = dataset_stats["main"]
    d = dataset_stats["dev"]

    lines = [
        "# Thống kê dữ liệu và kiểm tra mẫu (Stage 1.5 & 1.9)",
        "",
        "Tài liệu này được tạo tự động từ `scripts/02_build_events.py --verify-report` trên dữ liệu đã xử lý trong `data/processed/`.",
        "",
        "## 1. So sánh toàn bộ dữ liệu gốc, mẫu chính (3%) và mẫu dev (0.6%)",
        "",
        "| Chỉ tiêu | Toàn bộ dữ liệu gốc (tham chiếu) | Mẫu chính (`train+val+test`) | Mẫu dev (`events_dev`) |",
        "| --- | --- | --- | --- |",
        f"| Số người dùng | 3,444,027 (100%) | {m['n_users']:,} ({m['user_ratio']:.2%}) | {d['n_users']:,} ({d['user_ratio']:.2%}) |",
        f"| Tổng lượt nghe | > 700,000,000 | {m['n_events']:,} | {d['n_events']:,} |",
        f"| Số bài hát chuẩn | 50,000 | {dataset_stats['n_canonical_tracks']:,} (hoạt động: {m['n_active_tracks']:,}) | {dataset_stats['n_canonical_tracks']:,} (hoạt động: {d['n_active_tracks']:,}) |",
        f"| Tỷ lệ nghe lặp | ~53.55% | {m['repeat_rate']:.2%} | {d['repeat_rate']:.2%} |",
        f"| Trung vị lượt nghe / người | ~80 | {m['median_events_per_user']:.1f} | {d['median_events_per_user']:.1f} |",
        f"| Trung bình lượt nghe / người | — | {m['mean_events_per_user']:.2f} | {d['mean_events_per_user']:.2f} |",
        f"| Khoảng `day_index` | 1 .. 184 | {m['day_min']} .. {m['day_max']} | {d['day_min']} .. {d['day_max']} |",
        "",
        "## 2. Thống kê từng tập chia theo thời gian",
        "",
        "| Tập dữ liệu | Khoảng ngày (`day_index`) | Số lượt nghe | Số người dùng | Số bài hoạt động | `ts` nhỏ nhất | `ts` lớn nhất |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]

    for name in ("train", "val", "test", "dev"):
        s = dataset_stats[name]
        lines.append(
            f"| `events_{name}.parquet` | {s['day_min']} .. {s['day_max']} | {s['n_events']:,} | {s['n_users']:,} | {s['n_active_tracks']:,} | {s['ts_min']} ({_fmt_utc(s['ts_min'])}) | {s['ts_max']} ({_fmt_utc(s['ts_max'])}) |"
        )

    lines.extend([
        "",
        f"- **Kiểm tra thứ tự thời gian (`train.ts.max < val.ts.min < val.ts.max < test.ts.min`):** `{'PASSED' if dataset_stats['temporal_order_ok'] else 'FAILED'}`",
        "",
        "## 3. Xử lý embedding bài hát (Stage 1.9)",
        "",
        f"- **Kích thước và kiểu dữ liệu (`data/processed/embeddings.npy`):** `{tuple(embedding_stats['shape'])}`, `dtype={embedding_stats['dtype']}`",
        f"- **Số vector toàn `0` trong dữ liệu gốc:** `{embedding_stats['n_zero_rows']}` / `{embedding_stats['n_tracks']:,}`",
        f"- **Số vector bù theo trung bình `art_id` / trung bình toàn cục:** `{embedding_stats['n_imputed_by_artist']}` / `{embedding_stats['n_imputed_by_global']}`",
        f"- **Chính sách xử lý fallback:** Nếu có hàng toàn `0`, thay bằng trung bình các vector khác `0` cùng `art_id`; nếu nghệ sĩ không có vector nào khác `0`, thay bằng trung bình toàn cục rồi chuẩn hóa L2.",
        f"- **Chuẩn L2 trước chuẩn hóa (min / median / max):** `{embedding_stats['norm_before_min']:.6g}` / `{embedding_stats['norm_before_median']:.6f}` / `{embedding_stats['norm_before_max']:.6f}`",
        f"- **Chuẩn L2 sau chuẩn hóa (min / max):** `{embedding_stats['norm_after_min']:.6f}` / `{embedding_stats['norm_after_max']:.6f}` (số hàng còn bằng 0: `{embedding_stats['n_still_zero']}`)",
        "",
        "## 4. Đối chiếu tay 5 người dùng ngẫu nhiên giữa dữ liệu gốc (`data/raw/user_sessions/`) và mẫu đã xử lý",
        "",
        "| `user_id` | `user_idx` | Thuộc `dev` | Số lượt ở dữ liệu gốc (500 tệp) | Số lượt ở mẫu đã xử lý | Khớp |",
        "| --- | --- | --- | --- | --- | --- |",
    ])

    for row in spot_checks:
        lines.append(
            f"| `{row['user_id']}` | `{row['user_idx']}` | {'Có' if row['in_dev'] else 'Không'} | {row['raw_count']:,} | {row['processed_count']:,} | {'Khớp' if row['match'] else 'Lệch'} |"
        )

    out_path = Path(report_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
