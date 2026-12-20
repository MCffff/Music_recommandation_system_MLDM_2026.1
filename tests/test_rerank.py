"""Unit tests for Stage 4.7 reranking (src.rec.rerank)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.rec import (
    FIXED_RHOS,
    GLOBAL_REPEAT_RATE,
    compute_user_rho,
    compute_user_rhos,
    rank_familiar_from_scores,
    rerank,
    rerank_users,
)

DEV_PARQUET = REPO_ROOT / "data" / "processed" / "events_dev.parquet"


@pytest.mark.parametrize("rho,expected_fam", [(0.3, 6), (0.5, 10), (0.7, 14)])
def test_fixed_rhos_counts_uniqueness_and_order(rho: float, expected_fam: int) -> None:
    assert rho in FIXED_RHOS
    N = 20
    fam_list = list(range(100, 130))
    new_list = list(range(200, 230))

    rec = rerank(new_list, fam_list, rho=rho, N=N)

    assert len(rec) == N
    assert len(set(rec)) == N
    assert rec[:expected_fam] == fam_list[:expected_fam]
    assert rec[expected_fam:] == new_list[: N - expected_fam]


def test_edge_values_rho_and_n() -> None:
    fam_list = [1, 2, 3, 4, 5]
    new_list = [10, 11, 12, 13, 14]

    assert rerank(new_list, fam_list, rho=0.0, N=5) == new_list
    assert rerank(new_list, fam_list, rho=1.0, N=5) == fam_list
    assert rerank(new_list, fam_list, rho=0.5, N=0) == []


def test_insufficient_familiar_backfills_with_new() -> None:
    N = 20
    fam_list = [1, 2, 3]
    new_list = list(range(100, 130))

    rec = rerank(new_list, fam_list, rho=0.5, N=N)
    assert len(rec) == N
    assert len(set(rec)) == N
    assert rec[:3] == [1, 2, 3]
    assert rec[3:] == new_list[:17]

    # Completely empty fam_list (cold-start user)
    rec_empty = rerank(new_list, [], rho=0.7, N=N)
    assert len(rec_empty) == N
    assert len(set(rec_empty)) == N
    assert rec_empty == new_list[:N]


def test_insufficient_new_backfills_with_familiar() -> None:
    N = 20
    fam_list = list(range(1, 30))
    new_list = [100, 101, 102]

    rec = rerank(new_list, fam_list, rho=0.3, N=N)
    assert len(rec) == N
    assert len(set(rec)) == N
    assert set(new_list).issubset(rec)
    assert len([x for x in rec if x in fam_list]) == 17
    # First 6 familiar items keep top rank, extra backfilled familiar follow, then new items
    assert rec[:17] == fam_list[:17]
    assert rec[17:] == new_list

    # Completely empty new_list
    rec_empty = rerank([], fam_list, rho=0.3, N=N)
    assert len(rec_empty) == N
    assert len(set(rec_empty)) == N
    assert rec_empty == fam_list[:N]


def test_combined_shortage_returns_all_unique() -> None:
    fam_list = [1, 2]
    new_list = [10, 11, 12]

    rec = rerank(new_list, fam_list, rho=0.5, N=20)
    assert len(rec) == 5
    assert len(set(rec)) == 5
    assert rec == [1, 2, 10, 11, 12]


def test_duplicate_and_overlap_handling() -> None:
    fam_list = [1, 1, 2, 3, 2, 4, 5]
    new_list = [1, 2, 10, 10, 11, 12, 13, 14, 15, 16]

    rec = rerank(new_list, fam_list, rho=0.5, N=8)
    assert len(rec) == 8
    assert len(set(rec)) == 8
    assert rec == [1, 2, 3, 4, 10, 11, 12, 13]

    # Overlap reduces effective new items so extra familiar backfills to N
    fam_overlap = [1, 2, 3, 4, 5, 6]
    new_overlap = [1, 2, 3, 10, 11]
    rec_overlap = rerank(new_overlap, fam_overlap, rho=0.5, N=6)
    assert len(rec_overlap) == 6
    assert len(set(rec_overlap)) == 6
    assert rec_overlap == [1, 2, 3, 4, 10, 11]


def test_rerank_invalid_arguments() -> None:
    with pytest.raises(ValueError):
        rerank([1, 2], [3, 4], rho=0.5, N=-1)
    with pytest.raises(ValueError):
        rerank([1, 2], [3, 4], rho=-0.1, N=2)
    with pytest.raises(ValueError):
        rerank([1, 2], [3, 4], rho=1.1, N=2)
    with pytest.raises(ValueError):
        rerank([1, 2], [3, 4], rho=float("nan"), N=2)


def test_compute_user_rho_formula_and_shrinkage() -> None:
    # Hand-calculated example: 8 repeats out of 10 listens, a=20, prior=0.5355
    expected = (8 + 20 * GLOBAL_REPEAT_RATE) / (10 + 20)
    assert np.isclose(compute_user_rho(8, 10, a=20), expected)

    # Cold-start user falls back to global prior
    assert np.isclose(compute_user_rho(0, 0, a=20), GLOBAL_REPEAT_RATE)
    assert np.isclose(compute_user_rho(0, 0, a=0), GLOBAL_REPEAT_RATE)

    # Larger a pulls rho_u closer to prior (0.5355)
    r_small_a = compute_user_rho(10, 10, a=5)
    r_large_a = compute_user_rho(10, 10, a=50)
    assert r_small_a > r_large_a > GLOBAL_REPEAT_RATE

    # More listens with same personal repeat rate pulls rho_u toward personal rate
    r_few = compute_user_rho(9, 10, a=20)
    r_many = compute_user_rho(90, 100, a=20)
    assert 0.9 > r_many > r_few > GLOBAL_REPEAT_RATE

    # Invalid arguments
    with pytest.raises(ValueError):
        compute_user_rho(-1, 5, a=10)
    with pytest.raises(ValueError):
        compute_user_rho(6, 5, a=10)
    with pytest.raises(ValueError):
        compute_user_rho(1, -1, a=10)
    with pytest.raises(ValueError):
        compute_user_rho(1, 5, a=-1)
    with pytest.raises(ValueError):
        compute_user_rho(1, 5, a=10, prior=1.2)


def test_compute_user_rhos_temporal_boundary_and_definition() -> None:
    events = pd.DataFrame(
        {
            "user_idx": [0, 0, 0, 1, 1, 0, 2],
            "track_idx": [10, 10, 20, 30, 40, 10, 50],
            "day_index": [100, 110, 140, 120, 130, 141, 150],
            "ts": [1, 2, 3, 4, 5, 6, 7],
            "session_id": [1, 1, 2, 3, 4, 5, 6],
        }
    )

    rhos = compute_user_rhos(events, T=140, a=20, users=[0, 1, 2])
    # User 0 up to T=140: 3 listens (10, 10, 20) -> 1 repeat
    # User 1 up to T=140: 2 listens (30, 40) -> 0 repeats
    # User 2 has no history up to T=140 -> prior
    assert np.isclose(rhos[0], (1 + 20 * GLOBAL_REPEAT_RATE) / 23)
    assert np.isclose(rhos[1], (0 + 20 * GLOBAL_REPEAT_RATE) / 22)
    assert np.isclose(rhos[2], GLOBAL_REPEAT_RATE)

    # Matches explicit duplicated(['user_idx', 'track_idx']) definition
    hist = events[events["day_index"] <= 140].sort_values(["user_idx", "ts"])
    dup_counts = hist.duplicated(["user_idx", "track_idx"]).groupby(hist["user_idx"]).sum()
    tot_counts = hist.groupby("user_idx").size()
    for u in (0, 1):
        exp = compute_user_rho(int(dup_counts.loc[u]), int(tot_counts.loc[u]), a=20)
        assert np.isclose(rhos[u], exp)

    # Adding future events after T=140 must not change rho_u
    future = pd.DataFrame(
        {
            "user_idx": [0, 0, 1, 2],
            "track_idx": [20, 20, 30, 50],
            "day_index": [141, 160, 145, 142],
            "ts": [100, 101, 102, 103],
            "session_id": [10, 10, 11, 12],
        }
    )
    rhos_with_future = compute_user_rhos(
        pd.concat([events, future], ignore_index=True), T=140, a=20, users=[0, 1, 2]
    )
    assert rhos_with_future == rhos


def test_rank_familiar_from_scores() -> None:
    # Row 0: scores (track 2: 5.0, track 5: 5.0 tie, track 1: 8.0, track 3: 0.0 explicit zero)
    # Row 1: empty
    mat = sp.csr_matrix(
        (
            np.array([8.0, 5.0, 0.0, 5.0], dtype=np.float64),
            (np.array([0, 0, 0, 0]), np.array([1, 2, 3, 5])),
        ),
        shape=(2, 10),
    )

    assert rank_familiar_from_scores(mat, 0) == [1, 2, 5]
    assert rank_familiar_from_scores(mat, 0, limit=2) == [1, 2]
    assert rank_familiar_from_scores(mat, 0, limit=0) == []
    assert rank_familiar_from_scores(mat, 1) == []

    with pytest.raises(IndexError):
        rank_familiar_from_scores(mat, 2)
    with pytest.raises(IndexError):
        rank_familiar_from_scores(mat, -1)


def test_rerank_users_fixed_personalized_and_sparse() -> None:
    new_recs = {
        0: [100, 101, 102, 103, 104, 105],
        1: [200, 201, 202, 203, 204, 205],
    }
    fam_dict = {
        0: [1, 2, 3, 4],
        1: [10],
    }

    # Fixed scalar rho = 0.5, N = 4 -> 2 fam + 2 new (user 1 backfills 1 new)
    out_fixed = rerank_users(new_recs, fam_dict, rhos=0.5, N=4)
    assert out_fixed[0] == [1, 2, 100, 101]
    assert out_fixed[1] == [10, 200, 201, 202]

    # Per-user mapping with fallback for user 1
    out_pers = rerank_users(new_recs, fam_dict, rhos={0: 0.75}, N=4, default_rho=0.25)
    assert out_pers[0] == [1, 2, 3, 100]
    assert out_pers[1] == [10, 200, 201, 202]

    # Sparse repeat_scores matrix integration
    mat = sp.csr_matrix(
        (
            np.array([1.5, 4.2, 2.0, 9.0], dtype=np.float64),
            (np.array([0, 0, 0, 1]), np.array([1, 2, 3, 10])),
        ),
        shape=(2, 50),
    )
    out_sparse = rerank_users(new_recs, mat, rhos=0.5, N=4)
    assert out_sparse[0] == [2, 3, 100, 101]
    assert out_sparse[1] == [10, 200, 201, 202]


@pytest.mark.skipif(not DEV_PARQUET.is_file(), reason="events_dev.parquet not built yet")
def test_compute_user_rhos_on_dev_data() -> None:
    dev = pd.read_parquet(DEV_PARQUET, columns=["user_idx", "track_idx", "day_index"])
    rhos = compute_user_rhos(dev, T=140, a=20.0)
    vals = np.array(list(rhos.values()), dtype=np.float64)

    assert len(vals) > 0
    assert np.isfinite(vals).all()
    assert np.all((vals >= 0.0) & (vals <= 1.0))
    assert 0.2 <= float(vals.mean()) <= 0.8


def _make_replay_fixture() -> tuple[dict, pd.DataFrame]:
    import yaml

    cfg = yaml.safe_load((REPO_ROOT / "config.yaml").read_text(encoding="utf-8-sig"))
    cfg["model"].update(f=4, n_iter=2, batch_size=8, retrain_interval=7, retrain_iter=1)
    cfg["replay"].update(retrain=False, strict_contracts=False)

    # 4 users, 30 tracks across days 130..184 so every day 162..177 has >= 20 candidates
    rows: list[tuple[int, int, int]] = []
    for u in range(4):
        for i in range(12):
            track = (u * 5 + i) % 30
            rows.append((u, track, 130 + (i % 10)))
            if i < 6:
                rows.append((u, track, 145 + (i % 10)))
        for day in range(162, 185):
            track = (u * 3 + day) % 30
            rows.append((u, track, day))

    ev = pd.DataFrame(rows, columns=["user_idx", "track_idx", "day_index"])
    ev["ts"] = ev["day_index"] * 86400 + np.arange(len(ev))
    ev["session_id"] = np.arange(len(ev))
    return cfg, ev


def test_replay_backend_resolves_real_rerank() -> None:
    from src.pipeline.replay import function_info, get_backend

    api = get_backend(strict=True)
    qualified, fallback = function_info(api.rerank)
    assert fallback is None
    assert qualified == "src.rec.rerank.rerank"


@pytest.mark.parametrize("rho", [0.3, 0.5, 0.7])
def test_replay_16_days_fixed_rhos(rho: float) -> None:
    from src.pipeline.replay import get_backend, run_replay

    cfg, ev = _make_replay_fixture()
    cfg["rerank"] = {"mode": "fixed", "rho": rho}
    api = get_backend(local_only=True)
    result = run_replay(ev, "als", cfg, [0, 1, 2, 3], T_start=162, T_end=177, api=api)

    assert set(result.metrics["T"]) == set(range(162, 178))
    for day in range(162, 178):
        for u in range(4):
            items = result.demo[day][u]["fam"] + result.demo[day][u]["new"]
            ids = [x["track_idx"] for x in items]
            assert len(ids) == 20
            assert len(set(ids)) == 20


def test_replay_16_days_personalized_rho_and_no_leakage() -> None:
    from src.pipeline.replay import get_backend, run_replay

    cfg, ev = _make_replay_fixture()
    cfg["rerank"] = {"mode": "personalized", "rho": 0.5, "a": 100.0}
    api = get_backend(strict=True)
    result = run_replay(ev, "als", cfg, [0, 1, 2, 3], T_start=162, T_end=177, api=api)

    assert set(result.metrics["T"]) == set(range(162, 178))
    for day in range(162, 178):
        for u in range(4):
            items = result.demo[day][u]["fam"] + result.demo[day][u]["new"]
            ids = [x["track_idx"] for x in items]
            assert len(ids) == 20
            assert len(set(ids)) == 20

    # Inject future plays after T=162 and confirm day 162 recommendations are identical
    future = pd.DataFrame(
        {
            "user_idx": [0, 0, 1, 1, 2, 2],
            "track_idx": [0, 0, 1, 1, 2, 2],
            "day_index": [163, 164, 163, 164, 163, 164],
            "ts": [163 * 86400 + 9999 + i for i in range(6)],
            "session_id": [9990 + i for i in range(6)],
        }
    )
    ev_with_future = pd.concat([ev, future], ignore_index=True)
    result_future = run_replay(
        ev_with_future, "als", cfg, [0, 1, 2, 3], T_start=162, T_end=162, api=api
    )
    assert result_future.demo[162] == result.demo[162]


def test_replay_invalid_rerank_config() -> None:
    from src.pipeline.replay import get_backend, run_replay

    cfg, ev = _make_replay_fixture()
    api = get_backend(local_only=True)

    cfg["rerank"] = {"mode": "unknown", "rho": 0.5}
    with pytest.raises(ValueError, match="rerank.mode"):
        run_replay(ev, "als", cfg, [0], T_start=162, T_end=162, api=api)

    cfg["rerank"] = {"mode": "personalized", "rho": 0.5}
    with pytest.raises(ValueError, match="rerank.a"):
        run_replay(ev, "als", cfg, [0], T_start=162, T_end=162, api=api)

    cfg["rerank"] = {"mode": "personalized", "rho": 0.5, "a": -5.0}
    with pytest.raises(ValueError, match="rerank.a"):
        run_replay(ev, "als", cfg, [0], T_start=162, T_end=162, api=api)
