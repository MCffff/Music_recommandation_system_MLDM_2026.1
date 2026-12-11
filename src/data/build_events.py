"""Merge interim sampled events, assign day_index, map IDs, and split by time."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data.sampling import TOTAL_DATASET_USERS, user_hash_bucket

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
