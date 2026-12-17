"""Unit tests for targets, ranking metrics, bootstrap CIs, and results.csv."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.eval.evaluate import (
    RESULTS_COLUMNS,
    append_results_csv,
    evaluate_recommendations,
    load_results_csv,
)
from src.eval.metrics import (
    bootstrap_ci,
    coverage,
    evaluate,
    hitrate_at_k,
    ndcg_at_k,
    novelty,
    paired_bootstrap_ci,
    recall_at_k,
)
from src.eval.targets import build_targets, get_eval_cohorts
from src.pipeline.replay import _metric_values


def test_hand_example_metrics():
    rec = [10, 11, 12, 13, 14]
    targets = {11, 14, 99}
    assert np.isclose(recall_at_k(rec, targets, 5), 2.0 / 3.0)
    assert np.isclose(ndcg_at_k(rec, targets, 5), 0.4776, atol=1e-4)
    assert hitrate_at_k(rec, targets, 5) == 1.0


def test_ranking_metrics_edge_cases():
    # k < len(targets): IDCG uses min(k, len(targets))
    assert np.isclose(ndcg_at_k([1, 2], {1, 2, 3, 4}, 2), 1.0)
    assert np.isclose(recall_at_k([1, 2], {1, 2, 3, 4}, 2), 0.5)

    # k > len(targets) and zero hits
    assert recall_at_k([7, 8, 9], {1, 2}, 10) == 0.0
    assert ndcg_at_k([7, 8, 9], {1, 2}, 10) == 0.0
    assert hitrate_at_k([7, 8, 9], {1, 2}, 10) == 0.0

    # Duplicate items in rec cannot inflate DCG or Recall
    assert recall_at_k([1, 1, 1, 2], {1, 2}, 3) == 0.5
    assert np.isclose(ndcg_at_k([1, 1, 1], {1, 2}, 3), 1.0 / (1.0 + 1.0 / np.log2(3)))

    with pytest.raises(ValueError, match="k must be >= 1"):
        recall_at_k([1], {1}, 0)
    with pytest.raises(ValueError, match="targets must be non-empty"):
        ndcg_at_k([1], set(), 5)
    with pytest.raises(ValueError, match="targets must be non-empty"):
        hitrate_at_k([1], set(), 5)


def test_novelty_and_coverage():
    recs = {0: [0, 1], 1: [1, 2]}
    item_pop = np.array([0.5, 0.25, 0.0, 0.1])
    nov = novelty(recs, item_pop, eps=1e-6)
    expected = np.mean([1.0, 2.0, 2.0, -np.log2(1e-6)])
    assert np.isclose(nov, expected)
    assert np.isnan(novelty({}, item_pop))
    assert np.isclose(coverage(recs, n_items=6), 3.0 / 6.0)
    with pytest.raises(ValueError, match="n_items"):
        coverage(recs, n_items=0)


def test_build_targets_boundaries_and_cohorts():
    ev = pd.DataFrame(
        [
            # User 0: history up to T=10 has track 1; future [11..17] has 1 (fam) & 2 (new); day 18 ignored
            (0, 1, 5),
            (0, 1, 10),
            (0, 1, 11),
            (0, 2, 17),
            (0, 99, 18),
            # User 1: cold-start at T=10, listens to 3 & 4 in future -> both new
            (1, 3, 12),
            (1, 4, 15),
            # User 2: only history, no future plays -> omitted
            (2, 5, 8),
        ],
        columns=["user_idx", "track_idx", "day_index"],
    )
    snapshot = ev.copy()
    t_new, t_fam = build_targets(ev, T=10, W=7)
    pd.testing.assert_frame_equal(ev, snapshot)

    assert t_new == {0: {2}, 1: {3, 4}}
    assert t_fam == {0: {1}}
    assert get_eval_cohorts(t_new, t_fam) == {
        "new": [0, 1],
        "fam": [0],
        "all": [0, 1],
    }
    assert build_targets(ev.iloc[0:0], T=10, W=7) == ({}, {})


def test_evaluate_and_replay_compatibility():
    recs = {0: [10, 11, 12, 13, 14], 1: [20, 21, 22, 23, 24]}
    targets = {0: {11, 14, 99}, 1: {20}, 2: set()}
    df = evaluate(recs, targets, K=5)

    assert list(df.index) == [0, 1]
    assert list(df.columns) == ["Recall@5", "NDCG@5", "HitRate@5"]
    assert np.isclose(df.loc[0, "Recall@5"], 2.0 / 3.0)
    assert np.isclose(df.loc[0, "NDCG@5"], 0.4776, atol=1e-4)
    assert df.loc[1, "Recall@5"] == 1.0
    assert df.loc[1, "NDCG@5"] == 1.0

    # Verify replay.py _metric_values consumes evaluate() output cleanly
    summary = _metric_values(df, 5)
    assert np.isclose(summary["Recall@5"], (2.0 / 3.0 + 1.0) / 2.0)
    assert np.isclose(summary["NDCG@5"], (df.loc[0, "NDCG@5"] + 1.0) / 2.0)


def test_bootstrap_and_paired_ci():
    vals = [0.1, 0.2, 0.3, 0.4, 0.5]
    ci1 = bootstrap_ci(vals, n_boot=500, seed=42)
    ci2 = bootstrap_ci(vals, n_boot=500, seed=42)
    assert ci1 == ci2
    assert ci1[0] <= np.mean(vals) <= ci1[1]

    a = pd.Series({10: 0.8, 20: 0.7, 30: 0.9, 40: 0.6})
    b = pd.Series({10: 0.2, 20: 0.1, 30: 0.3, 99: 0.5})
    paired = paired_bootstrap_ci(a, b, n_boot=500, seed=7)
    assert paired["n_users"] == 3
    assert np.isclose(paired["mean_diff"], 0.6)
    assert paired["ci_low"] > 0.0 and paired["ci_high"] > 0.0


def test_evaluate_recommendations_and_results_csv(tmp_path):
    recs_by_group = {
        "new": {0: [2, 5, 6], 1: [3, 8, 9]},
        "fam": {0: [1, 7, 8]},
    }
    targets_new = {0: {2}, 1: {3, 4}}
    targets_fam = {0: {1}}
    pop = np.full(10, 0.25)

    summary, tables = evaluate_recommendations(
        recs_by_group,
        targets_new,
        targets_fam,
        K_list=[2, 3],
        model="demo_model",
        config_id="cfg_01",
        seed=42,
        split="val",
        T=140,
        n_items=10,
        item_pop=pop,
        n_boot=200,
        boot_seed=0,
    )
    assert list(summary.columns) == RESULTS_COLUMNS
    assert set(summary["group"]) == {"new", "fam"}
    assert set(summary["K"]) == {2, 3}
    assert ("new", 2) in tables and ("fam", 3) in tables

    csv_path = tmp_path / "results.csv"
    append_results_csv(summary, csv_path)
    append_results_csv(summary, csv_path)
    loaded = load_results_csv(csv_path)
    assert len(loaded) == 2 * len(summary)
    assert list(loaded.columns) == RESULTS_COLUMNS
