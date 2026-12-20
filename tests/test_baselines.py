"""Unit, zero-leakage, and replay integration tests for baseline models."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from src.models.baselines import (
    popularity_scores,
    recommend_item_knn,
    recommend_popularity,
    recommend_random,
    recommend_repeat,
    repeat_scores,
)
from src.pipeline.replay import get_backend, run_replay


def _events(rows: list[tuple[int, int, int]]) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=["user_idx", "track_idx", "day_index"])
    df["ts"] = df["day_index"] * 86400 + np.arange(len(df))
    df["session_id"] = np.arange(len(df))
    return df


def test_popularity_distinct_users_and_window():
    # T = 40, days = 30 -> window is [11, 40]. Day 10 excluded, day 41 excluded.
    rows = [(0, 1, 20)] * 50 + [(1, 2, 11), (2, 2, 40), (3, 3, 10), (4, 4, 41)]
    ev = _events(rows)

    scores = popularity_scores(ev, T=40, n_items=5, days=30, valid_items={0, 1, 2, 3})
    assert scores.tolist() == [0.0, 1.0, 2.0, 0.0, -1.0]

    empty_scores = popularity_scores(ev.iloc[0:0], T=40, n_items=3, days=30)
    assert empty_scores.tolist() == [0.0, 0.0, 0.0]


def test_recommend_popularity_masks_full_history_and_cold_start():
    # User 0 heard track 1 on day 1 (outside 30-day window) -> still masked for 'new'
    rows = [
        (0, 1, 1),
        (1, 1, 35),
        (2, 1, 36),
        (3, 2, 38),
        (4, 0, 38),
    ]
    ev = _events(rows)
    # Scores at T=40: track 1 -> 2, track 0 -> 1, track 2 -> 1 (tie-break: 0 before 2)
    recs = recommend_popularity(ev, T=40, users=[0, 99], n_items=4, topn=3, days=30, group="new")
    assert recs[0] == [0, 2, 3]
    assert recs[99] == [1, 0, 2]


def test_repeat_scores_and_recommend_repeat():
    ev = _events([(0, 1, 8), (0, 1, 10), (0, 2, 10), (0, 3, 10), (0, 99, 12)])
    tau = 2.0
    mat = repeat_scores(ev, T=10, tau=tau, n_users=2, n_items=5)
    expected_t1 = 1.0 + np.exp(-1.0)
    assert np.isclose(mat[0, 1], expected_t1)
    assert np.isclose(mat[0, 2], 1.0)
    assert mat[0, 4] == 0.0
    assert mat[1, 1] == 0.0

    # Valid items excludes track 1; tie between 2 and 3 breaks ascending
    recs = recommend_repeat(
        ev, T=10, users=[0, 1], tau=tau, n_users=2, n_items=5, topn=2, valid_items={0, 2, 3}
    )
    assert recs[0] == [2, 3]
    assert recs[1] == []


def test_recommend_random_determinism_and_candidates():
    ev = _events([(0, 0, 5), (0, 1, 6)])
    batch = recommend_random(
        ev, T=10, users=[0, 1], n_items=6, topn=3, base_seed=42, valid_items={0, 1, 2, 3, 4}, group="new"
    )
    single_0 = recommend_random(
        ev, T=10, users=[0], n_items=6, topn=3, base_seed=42, valid_items={0, 1, 2, 3, 4}, group="new"
    )
    assert batch[0] == single_0[0]
    assert len(batch[0]) == 3
    assert set(batch[0]).isdisjoint({0, 1, 5})

    fam = recommend_random(
        ev, T=10, users=[0], n_items=6, topn=5, base_seed=42, valid_items={0, 2, 3}, group="fam"
    )
    assert fam[0] == [0]


def test_recommend_item_knn():
    embeddings = np.array(
        [
            [1.0, 0.0, 0.0],  # 0: user 0 listened
            [0.9, 0.1, 0.0],  # 1: closest unseen to track 0
            [0.0, 1.0, 0.0],  # 2: orthogonal
            [0.0, 0.0, 0.0],  # 3: zero vector -> excluded
            [0.5, 0.5, 0.0],  # 4: second closest
        ],
        dtype=np.float64,
    )
    ev = _events([(0, 0, 10)])
    recs = recommend_item_knn(ev, T=10, users=[0, 1], embeddings=embeddings, tau=14.0, topn=3)
    assert recs[0] == [1, 4, 2]
    assert 3 not in recs[0]
    assert recs[1] == []


def test_baselines_zero_temporal_leakage():
    past = _events([(0, 1, 10), (0, 2, 20), (1, 3, 25), (2, 1, 30)])
    future = _events([(0, 4, 31), (1, 4, 35), (3, 4, 40)])
    combined = pd.concat([past, future], ignore_index=True)
    emb = np.eye(6, dtype=np.float64)

    np.testing.assert_array_equal(
        popularity_scores(past, T=30, n_items=6, days=30),
        popularity_scores(combined, T=30, n_items=6, days=30),
    )
    np.testing.assert_allclose(
        repeat_scores(past, T=30, tau=14.0, n_users=4, n_items=6).toarray(),
        repeat_scores(combined, T=30, tau=14.0, n_users=4, n_items=6).toarray(),
    )
    assert recommend_popularity(past, T=30, users=[0, 1], n_items=6) == recommend_popularity(
        combined, T=30, users=[0, 1], n_items=6
    )
    assert recommend_repeat(past, T=30, users=[0, 1], tau=14.0, n_users=4, n_items=6) == (
        recommend_repeat(combined, T=30, users=[0, 1], tau=14.0, n_users=4, n_items=6)
    )
    assert recommend_random(past, T=30, users=[0, 1], n_items=6) == recommend_random(
        combined, T=30, users=[0, 1], n_items=6
    )
    assert recommend_item_knn(past, T=30, users=[0, 1], embeddings=emb) == recommend_item_knn(
        combined, T=30, users=[0, 1], embeddings=emb
    )


def test_replay_resolves_role_c_contracts():
    api = get_backend(local_only=False)
    role_c_funcs = {
        "src.eval.targets.build_targets",
        "src.eval.metrics.evaluate",
        "src.models.baselines.popularity_scores",
        "src.models.baselines.repeat_scores",
    }
    assert role_c_funcs.isdisjoint(set(api.reference_functions))

    cfg_path = Path(__file__).resolve().parents[1] / "config.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8-sig"))
    cfg["model"].update(f=4, n_iter=2)
    rows = [(day % 4, day % 15, day) for day in range(135, 185)]
    ev = _events(rows)

    res = run_replay(ev, "popularity", cfg, eval_users=range(4), T_start=162, T_end=165, api=api)
    assert not res.metrics.empty
    assert set(res.metrics["T"]) == {162, 163, 164, 165}


def test_recommend_item_knn_weighting_modes():
    # u0 nghe bài 0 ba lần ở ngày 1 và bài 1 một lần ở ngày 10; bài 2 giống bài 0, bài 3 giống bài 1.
    ev = pd.DataFrame({"user_idx": [0, 0, 0, 0], "track_idx": [0, 0, 0, 1], "day_index": [1, 1, 1, 10]})
    emb = np.array([[1.0, 0.0], [0.0, 1.0], [0.9, 0.1], [0.1, 0.9]])
    top = lambda w, tau=14.0: recommend_item_knn(ev, T=10, users=[0], embeddings=emb, tau=tau,
                                                 topn=1, weighting=w)[0]
    assert top("freq") == [2]            # 3 lượt nghe bài 0 lấn 1 lượt bài 1
    assert top("recency", tau=1.0) == [3]  # bài 1 nghe gần T hơn nhiều
    assert top("binary") in ([2], [3])   # mỗi bài nặng như nhau
    try:
        top("nope")
        raise AssertionError("phải báo lỗi chế độ không hợp lệ")
    except ValueError:
        pass

