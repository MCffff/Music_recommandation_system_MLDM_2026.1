"""Tests for Stage 1 sampling, event building, temporal splits, and IO helpers."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.common.io import EVENT_COLUMNS, load_events, load_id_maps
from src.data.build_events import (
    build_and_save_events,
    compute_day_index,
    map_ids_sorted,
)
from src.data.embeddings import process_embeddings
from src.data.sampling import TOTAL_DATASET_USERS, user_hash_bucket

PROCESSED_DIR = REPO_ROOT / "data" / "processed"
PROCESSED_READY = all(
    (PROCESSED_DIR / fname).is_file()
    for fname in (
        "id_maps.json",
        "events_train.parquet",
        "events_val.parquet",
        "events_test.parquet",
        "events_dev.parquet",
    )
)


def test_user_hash_bucket_deterministic_and_range() -> None:
    ids = pd.Series([10, 20, 123456, 987654321], dtype="int64")
    b1 = user_hash_bucket(ids, mod=1000)
    b2 = user_hash_bucket(ids.astype("int32"), mod=1000)
    assert (b1 == b2).all()
    assert (b1 >= 0).all() and (b1 < 1000).all()


def test_compute_day_index_utc() -> None:
    ts = np.array([
        int(pd.Timestamp("2022-03-01 00:00:00", tz="UTC").timestamp()),
        int(pd.Timestamp("2022-03-01 23:59:59", tz="UTC").timestamp()),
        int(pd.Timestamp("2022-03-02 00:00:00", tz="UTC").timestamp()),
        int(pd.Timestamp("2022-08-31 23:59:59", tz="UTC").timestamp()),
    ])
    days = compute_day_index(ts, start_date="2022-03-01")
    assert days.tolist() == [1, 1, 2, 184]

    t0 = pd.Timestamp("2022-03-01", tz="UTC")
    expected = (pd.to_datetime(pd.Series(ts), unit="s", utc=True).dt.floor("D") - t0).dt.days + 1
    assert np.array_equal(days, expected.to_numpy())


def test_map_ids_sorted_raises_on_unknown() -> None:
    sorted_ids = np.array([10, 25, 50], dtype=np.int64)
    mapped = map_ids_sorted(np.array([50, 10, 25], dtype=np.int64), sorted_ids, "track_id")
    assert mapped.tolist() == [2, 0, 1]

    with pytest.raises(ValueError):
        map_ids_sorted(np.array([10, 99], dtype=np.int64), sorted_ids, "track_id")


def test_synthetic_build_and_load_events(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    te_dir = raw_dir / "track_embeddings"
    interim_dir = tmp_path / "interim"
    processed_dir = tmp_path / "processed"
    te_dir.mkdir(parents=True)
    interim_dir.mkdir(parents=True)

    pd.DataFrame({"track_id": [101, 102, 103]}).to_parquet(
        te_dir / "track_embeddings_000000000000", index=False
    )

    # Find two user_ids: one in dev (< 6) and one outside dev (>= 6, < 30)
    candidate_ids = pd.Series(np.arange(1, 2000, dtype=np.int64))
    buckets = user_hash_bucket(candidate_ids, mod=1000)
    dev_uid = int(candidate_ids[buckets < 6].iloc[0])
    non_dev_uid = int(candidate_ids[(buckets >= 6) & (buckets < 30)].iloc[0])

    ts_day1 = int(pd.Timestamp("2022-03-01 10:00:00", tz="UTC").timestamp())
    ts_day141 = int(pd.Timestamp("2022-07-19 10:00:00", tz="UTC").timestamp())
    ts_day163 = int(pd.Timestamp("2022-08-10 10:00:00", tz="UTC").timestamp())

    part = pd.DataFrame({
        "user_id": [dev_uid, non_dev_uid, dev_uid, non_dev_uid],
        "track_id": [101, 102, 103, 101],
        "session_id": [1, 2, 3, 4],
        "ts": [ts_day1, ts_day141, ts_day163, ts_day1 + 60],
    })
    part.to_parquet(interim_dir / "part_000.parquet", index=False)

    summary = build_and_save_events(
        raw_dir=raw_dir,
        interim_dir=interim_dir,
        processed_dir=processed_dir,
    )
    assert summary["n_events"] == 4
    assert summary["n_users"] == 2
    assert summary["n_dev_users"] == 1

    id_maps = load_id_maps(processed_dir=processed_dir)
    assert id_maps["n_users"] == 2
    assert id_maps["n_items"] == 3

    train = load_events("train", processed_dir=processed_dir)
    val = load_events("val", processed_dir=processed_dir)
    test = load_events("test", processed_dir=processed_dir)
    dev = load_events("dev", processed_dir=processed_dir)
    all_ev = load_events("all", processed_dir=processed_dir)

    assert list(train.columns) == EVENT_COLUMNS
    assert len(train) == 2 and len(val) == 1 and len(test) == 1
    assert len(dev) == 2
    assert len(all_ev) == 4


@pytest.mark.skipif(not PROCESSED_READY, reason="processed data not built yet")
def test_processed_schemas_and_temporal_order() -> None:
    train = load_events("train")
    val = load_events("val")
    test = load_events("test")
    dev = load_events("dev")

    for df in (train, val, test, dev):
        assert list(df.columns) == EVENT_COLUMNS
        assert len(df) > 0

    assert train["day_index"].min() >= 1 and train["day_index"].max() <= 140
    assert val["day_index"].min() >= 141 and val["day_index"].max() <= 162
    assert test["day_index"].min() >= 163 and test["day_index"].max() <= 184
    assert dev["day_index"].min() >= 1 and dev["day_index"].max() <= 184

    assert int(train["ts"].max()) < int(val["ts"].min())
    assert int(val["ts"].max()) < int(test["ts"].min())


@pytest.mark.skipif(not PROCESSED_READY, reason="processed data not built yet")
def test_processed_id_maps_and_sample_ratios() -> None:
    id_maps = load_id_maps()
    n_users = id_maps["n_users"]
    n_items = id_maps["n_items"]

    assert n_items == 50_000
    assert 0.028 <= (n_users / TOTAL_DATASET_USERS) <= 0.032

    dev = load_events("dev")
    n_dev_users = dev["user_idx"].nunique()
    assert 0.005 <= (n_dev_users / TOTAL_DATASET_USERS) <= 0.007

    for split in ("train", "val", "test", "dev"):
        df = load_events(split)
        assert df["user_idx"].min() >= 0 and df["user_idx"].max() < n_users
        assert df["track_idx"].min() >= 0 and df["track_idx"].max() < n_items


@pytest.mark.skipif(not PROCESSED_READY, reason="processed data not built yet")
def test_processed_repeat_rate_and_median() -> None:
    ev = load_events("all").sort_values(["user_idx", "ts"], kind="mergesort")
    repeat_rate = float(ev.duplicated(["user_idx", "track_idx"]).mean())
    median_listens = float(ev.groupby("user_idx").size().median())

    assert 0.50 <= repeat_rate <= 0.57
    assert 70 <= median_listens <= 90


def test_process_embeddings_imputation_and_l2() -> None:
    # Unsorted track_ids: track 20 (zero, artist 2 has non-zero track 10),
    # track 30 (zero, artist 3 has NO non-zero track -> global mean fallback),
    # track 10 (non-zero), track 40 (non-zero).
    track_ids = np.array([30, 10, 40, 20], dtype=np.int64)
    art_ids = np.array([3, 2, 1, 2], dtype=np.int64)
    vectors = np.array([
        [0.0, 0.0, 0.0],
        [3.0, 4.0, 0.0],
        [0.0, 0.0, 2.0],
        [0.0, 0.0, 0.0],
    ], dtype=np.float64)
    ordered_track_ids = np.array([10, 20, 30, 40], dtype=np.int64)

    mat, stats = process_embeddings(track_ids, art_ids, vectors, ordered_track_ids)
    assert mat.shape == (4, 3)
    assert mat.dtype == np.float32
    assert stats["n_zero_rows"] == 2
    assert stats["n_imputed_by_artist"] == 1
    assert stats["n_imputed_by_global"] == 1
    assert stats["n_still_zero"] == 0
    assert np.allclose(np.linalg.norm(mat, axis=1), 1.0, atol=1e-6)
    # Track 20 (row 1) imputed by same-artist Track 10 (row 0), so both match
    assert np.allclose(mat[1], mat[0], atol=1e-6)


@pytest.mark.skipif(
    not (PROCESSED_DIR / "embeddings.npy").is_file(),
    reason="processed embeddings.npy not built yet",
)
def test_processed_embeddings_file() -> None:
    emb = np.load(PROCESSED_DIR / "embeddings.npy", mmap_mode="r")
    assert emb.shape == (50_000, 128)
    assert emb.dtype == np.float32
    assert np.isfinite(emb).all()
    norms = np.linalg.norm(emb, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)

    id_maps_path = PROCESSED_DIR / "id_maps.json"
    if id_maps_path.is_file():
        id_maps = load_id_maps()
        assert emb.shape[0] == id_maps["n_items"] == len(id_maps["idx_to_track_id"]) == 50_000
