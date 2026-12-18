"""Tests for validation experiment helpers and scripts/05_run_experiments.py."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.eval.experiments import (
    ALSConfig,
    RunKey,
    als_recommendations,
    best_config_per_mode,
    build_confidence,
    expand_ablation,
    expand_sensitivity,
    iterate_als,
    paired_compare,
    train_and_recommend,
)
from src.models.als import train_als

ROOT = Path(__file__).resolve().parents[1]
BASE = ALSConfig(mode="freq_recency", f=4, lam=0.1, alpha=5.0, tau=14.0, eps=1.0, n_iter=4)


def _synthetic_events(n_users=40, n_items=30, last_day=162, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for u in range(n_users):
        taste = rng.choice(n_items, size=6, replace=False)
        for d in rng.choice(np.arange(1, last_day + 1), size=40):
            item = int(rng.choice(taste)) if rng.random() < 0.8 else int(rng.integers(n_items))
            rows.append((u, item, int(d)))
    ev = pd.DataFrame(rows, columns=["user_idx", "track_idx", "day_index"])
    ev = ev.sort_values(["user_idx", "day_index"], kind="mergesort").reset_index(drop=True)
    ev["user_idx"] = ev["user_idx"].astype(np.int32)
    ev["track_idx"] = ev["track_idx"].astype(np.int32)
    ev["day_index"] = ev["day_index"].astype(np.int16)
    ev["ts"] = ev["day_index"].astype(np.int64) * 86400 + np.arange(len(ev))
    ev["session_id"] = np.arange(len(ev), dtype=np.int64)
    return ev


def test_config_id_and_grid_expansion():
    assert BASE.config_id == "als_freq_recency_f4_lam0.1_a5_tau14_eps1_it4"
    binary = ALSConfig.from_mapping({**BASE.to_dict(), "mode": "binary"})
    assert binary.config_id == "als_binary_f4_lam0.1_a5_it4"

    abl = expand_ablation(BASE, {"binary": {"alpha": [1, 5]}, "freq_recency": {"alpha": [1], "tau": [7, 14]}})
    assert [c.mode for c in abl] == ["binary", "binary", "freq_recency", "freq_recency"]
    assert all(c.f == BASE.f and c.lam == BASE.lam for c in abl)  # fair ablation: f, lam fixed

    sens = expand_sensitivity(BASE, {"f": [4, 8], "lam": [0.1, 1.0]})
    assert sens[0] == BASE
    assert len(sens) == 3  # f=4 and lam=0.1 duplicate the base config
    assert {c.f for c in sens} == {4, 8}


def test_iterate_als_matches_train_als():
    ev = _synthetic_events()
    C = build_confidence(ev, 140, BASE, 40, 30)
    X_ref, Y_ref, hist_ref = train_als(C, BASE.f, BASE.lam, n_iter=4, seed=7)
    steps = list(iterate_als(C, BASE.f, BASE.lam, 4, seed=7))
    assert [s[0] for s in steps] == [1, 2, 3, 4]
    np.testing.assert_allclose([s[3] for s in steps], hist_ref)
    np.testing.assert_allclose(steps[-1][1], X_ref)
    np.testing.assert_allclose(steps[-1][2], Y_ref)


def test_als_recommendations_groups_catalog_and_cold_start():
    ev = _synthetic_events()
    T = 140
    C = build_confidence(ev, T, BASE, 41, 31)  # user 40 and item 30 never appear
    X, Y, _ = train_als(C, BASE.f, BASE.lam, n_iter=3, seed=0)
    catalog = np.unique(ev.loc[ev.day_index <= T, "track_idx"])
    recs = als_recommendations(X, Y, C, users_new=[0, 1, 40], users_fam=[0, 1], catalog=catalog,
                               cold_fallback=[3, 2, 1], topn=5)
    for u in (0, 1):
        heard = set(ev.loc[(ev.user_idx == u) & (ev.day_index <= T), "track_idx"])
        assert not set(recs["new"][u]) & heard
        assert set(recs["new"][u]) <= set(catalog.tolist())
        assert 30 not in recs["new"][u]
        assert set(recs["fam"][u]) <= heard
        assert len(recs["fam"][u]) == min(5, len(heard))
        scores = Y[recs["fam"][u]] @ X[u]
        assert np.all(np.diff(scores) <= 1e-12)
    assert recs["new"][40] == [3, 2, 1]


def test_train_and_recommend_has_no_temporal_leakage():
    ev = _synthetic_events()
    T = 140
    catalog = np.unique(ev.loc[ev.day_index <= T, "track_idx"])
    kw = dict(T=T, cfg=BASE, seed=3, n_users=40, n_items=30, users_new=list(range(10)),
              users_fam=list(range(10)), catalog=catalog, cold_fallback=[0, 1, 2], topn=10)
    recs_a, hist_a = train_and_recommend(ev.loc[ev.day_index <= T], **kw)
    future = pd.DataFrame({"user_idx": [0, 1, 2] * 5, "track_idx": [29] * 15,
                           "day_index": [T + 1 + i for i in range(15)], "ts": 0, "session_id": 0})
    recs_b, hist_b = train_and_recommend(pd.concat([ev, future], ignore_index=True), **kw)
    assert recs_a == recs_b
    np.testing.assert_allclose(hist_a, hist_b)


def test_paired_compare_and_best_config():
    a = pd.DataFrame({"user_idx": [0, 1, 2, 3], "group": "new", "K": 10,
                      "Recall": [1.0, 1.0, 1.0, 1.0], "NDCG": [0.5] * 4, "HitRate": [1.0] * 4})
    b = a.assign(Recall=[0.0] * 4, NDCG=[0.5] * 4)
    out = paired_compare(a, b, RunKey("als", "x", 1), RunKey("recent_popularity", "pop", 1),
                         split="val", T=140, n_boot=50)
    rec = out[out.metric == "Recall@10"].iloc[0]
    assert rec.mean_diff == 1.0 and rec.n_users == 4 and rec.significant
    ndcg = out[out.metric == "NDCG@10"].iloc[0]
    assert ndcg.mean_diff == 0.0 and not ndcg.significant

    res = pd.DataFrame({
        "model": ["als"] * 3, "seed": 42, "split": "val", "T": 140, "group": "new",
        "metric": "NDCG@20", "value": [0.1, 0.3, 0.2],
        "config_id": ["als_binary_f4_lam0.1_a1_it4", "als_binary_f4_lam0.1_a5_it4",
                      "als_freq_f4_lam0.1_a1_eps1_it4"],
    })
    best = best_config_per_mode(res, split="val", T=140)
    assert dict(zip(best["mode"], best["config_id"])) == {
        "binary": "als_binary_f4_lam0.1_a5_it4", "freq": "als_freq_f4_lam0.1_a1_eps1_it4"}


def _load_script():
    spec = importlib.util.spec_from_file_location("run_experiments", ROOT / "scripts" / "05_run_experiments.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # dataclasses resolve annotations via sys.modules
    spec.loader.exec_module(mod)
    return mod


def test_run_experiments_end_to_end(tmp_path):
    ev = _synthetic_events(n_users=40, n_items=30, last_day=184)
    processed = tmp_path / "processed"
    processed.mkdir()
    for split, (lo, hi) in {"train": (1, 140), "val": (141, 162), "test": (163, 184)}.items():
        ev[(ev.day_index >= lo) & (ev.day_index <= hi)].to_parquet(processed / f"events_{split}.parquet")
    (processed / "id_maps.json").write_text(json.dumps({"n_users": 40, "n_items": 30}), encoding="utf-8")

    grid = {
        "base": {"f": 4, "n_iter": 3, "alpha": 5.0},
        "seeds": [42, 43],
        "ablation": {"binary": {"alpha": [1.0, 5.0]}, "freq": {"alpha": [5.0]},
                     "freq_recency": {"alpha": [5.0], "tau": [7.0]}},
        "sensitivity": {"f": [2, 4]},
        "curves": {"n_iter": 3, "eval_every": 2, "configs": [{"f": 2}]},
    }
    grid_path = tmp_path / "grid.yaml"
    grid_path.write_text(yaml.safe_dump(grid), encoding="utf-8")
    results = tmp_path / "results"
    args = ["--processed-dir", str(processed), "--results-dir", str(results),
            "--per-user-dir", str(tmp_path / "per_user"), "--grid", str(grid_path), "--n-boot", "20",
            "--suite", "baselines", "ablation", "sensitivity", "seeds", "curves", "compare"]
    mod = _load_script()
    assert mod.main(args) == 0

    res = pd.read_csv(results / "results.csv")
    assert set(res.split) == {"val"} and set(res["T"]) == {140}
    assert {"random", "recent_popularity", "pure_repeat", "als"} <= set(res.model)
    assert res.duplicated(["model", "config_id", "seed", "K", "group", "metric"]).sum() == 0
    assert set(res.loc[res.model == "als", "seed"]) == {42, 43}
    assert (res["value"] >= 0).all()
    ranking = res[res.metric.str.match(r"^(Recall|NDCG|HitRate)@")]
    assert (ranking["value"] <= 1).all()

    paired = pd.read_csv(results / "paired_val_T140.csv")
    assert {("als", "recent_popularity"), ("als", "pure_repeat"), ("als", "als")} <= set(
        zip(paired.model_a, paired.model_b))
    assert (paired.n_users > 0).all()
    assert len(pd.read_csv(results / "ablation_val_T140.csv")) > 0
    assert set(pd.read_csv(results / "seeds_val_T140.csv").n_seeds) == {2}
    curves = pd.read_csv(results / "learning_curves.csv")
    assert sorted(curves["iter"].unique()) == [1, 2, 3]
    assert np.all(np.diff(curves.groupby("iter").J.first().to_numpy()) <= 1e-9)
    assert len(pd.read_csv(results / "runs.csv")) == len(res.loc[res.model == "als", ["config_id", "seed"]].drop_duplicates())

    # Second run resumes: nothing new is appended.
    n_rows = len(res)
    assert mod.main(args[:-6] + ["ablation", "compare"]) == 0
    assert len(pd.read_csv(results / "results.csv")) == n_rows
