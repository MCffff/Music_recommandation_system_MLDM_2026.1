"""Tests for src/eval/error_analysis.py and scripts/08_error_analysis.py."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.eval.error_analysis import (
    QUARTILES,
    activity_quartiles,
    example_markdown,
    metrics_by_quartile,
    popularity_buckets,
    popularity_profile,
    quartile_ranges,
    recent_history,
    sample_users,
    user_activity,
)

ROOT = Path(__file__).resolve().parents[1]


def _events(n_users=40, n_items=30, last_day=184, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for u in range(n_users):
        taste = rng.choice(n_items, size=6, replace=False)
        for d in rng.choice(np.arange(1, last_day + 1), size=20 + 3 * u):  # activity grows with u
            item = int(rng.choice(taste)) if rng.random() < 0.8 else int(rng.integers(n_items))
            rows.append((u, item, int(d)))
    ev = pd.DataFrame(rows, columns=["user_idx", "track_idx", "day_index"])
    ev = ev.sort_values(["user_idx", "day_index"], kind="mergesort").reset_index(drop=True)
    ev["ts"] = ev["day_index"].astype(np.int64) * 86400 + np.arange(len(ev))
    ev["session_id"] = np.arange(len(ev), dtype=np.int64)
    return ev


def test_user_activity_counts_only_up_to_T():
    ev = pd.DataFrame({"user_idx": [0, 0, 1, 1, 1], "track_idx": [1, 2, 1, 2, 3],
                       "day_index": [1, 5, 2, 3, 99]})
    assert user_activity(ev, T=5, n_users=3).tolist() == [2, 2, 0]


def test_activity_quartiles_equal_sizes_with_ties():
    activity = np.array([5] * 8 + [9] * 8)  # nhiều người trùng số lượt nghe
    q = activity_quartiles(activity, range(16))
    assert q.value_counts().to_dict() == {name: 4 for name in QUARTILES}
    assert set(q[:8]) <= {"Q1", "Q2"} and set(q[8:]) <= {"Q3", "Q4"}
    r = quartile_ranges(activity, q)
    assert r["min_plays"].tolist() == [5, 5, 9, 9]


def test_metrics_by_quartile_matches_hand_values():
    quartile = pd.Series(["Q1", "Q1", "Q2", "Q3", "Q4"], index=[0, 1, 2, 3, 4], name="quartile")
    targets = {0: {1}, 1: {2}, 2: {3}, 3: {4}, 4: {5}}
    recs = {0: [1], 1: [9], 2: [3], 3: [9], 4: [5]}
    out = metrics_by_quartile(recs, targets, quartile, K=1, n_boot=20)
    hit = out[out["metric"] == "HitRate@1"].set_index("quartile")
    assert hit["value"].to_dict() == {"Q1": 0.5, "Q2": 1.0, "Q3": 0.0, "Q4": 1.0}
    assert hit["n_users"].to_dict() == {"Q1": 2, "Q2": 1, "Q3": 1, "Q4": 1}
    assert (out["ci_low"] <= out["value"]).all() and (out["value"] <= out["ci_high"]).all()


def test_popularity_buckets_and_profile():
    # bài 0..4 có 5,4,3,2,1 người nghe; bài 5 chưa ai nghe (ngoài danh mục)
    rows = [(u, i, 1) for i, n in enumerate([5, 4, 3, 2, 1]) for u in range(n)]
    rows.append((0, 5, 50))  # nghe sau T nên không vào lịch sử
    ev = pd.DataFrame(rows, columns=["user_idx", "track_idx", "day_index"])
    catalog = np.arange(5)
    b = popularity_buckets(ev, T=10, n_items=6, catalog=catalog, hit_frac=0.2, mid_frac=0.4)
    assert b.tolist() == [0, 1, 1, 2, 2, -1]

    targets = {0: {0, 3, 5}, 1: {1}}
    recs = {0: [0, 1], 1: [2, 4]}
    prof = popularity_profile(recs, targets, b, K=2).set_index("bucket")
    assert prof.loc["hit", "n_targets"] == 1 and prof.loc["hit", "recall"] == 1.0
    assert prof.loc["trung bình", "recall"] == 0.0
    assert prof.loc["ít người nghe", "n_targets"] == 1 and prof.loc["ít người nghe", "recall"] == 0.0
    assert prof.loc["ngoài danh mục", "n_targets"] == 1
    assert abs(prof["share_recs"].sum() - 1) < 1e-12 and abs(prof["share_targets"].sum() - 1) < 1e-12
    assert prof.loc["ngoài danh mục", "share_recs"] == 0.0


def test_sample_users_and_markdown():
    quartile = pd.Series(np.repeat(list(QUARTILES), 5), index=range(20), name="quartile")
    pick = sample_users(quartile, 5, seed=1)
    assert pick == sample_users(quartile, 5, seed=1) and len(set(pick)) == 5
    assert sorted(quartile.loc[pick[:4]]) == list(QUARTILES)  # mỗi tứ phân vị một người

    ev = _events(n_users=3)
    hist = recent_history(ev, 1, T=100, n=4)
    assert len(hist) <= 4 and hist["last_day"].is_monotonic_decreasing and (hist["last_day"] <= 100).all()
    bucket = np.zeros(30, dtype=np.int8)
    md = example_markdown(1, "new", "Q2", 33, hist, {"Phổ biến": [3, 4], "ALS": [4, 5]}, {4, 9}, bucket, show=2)
    assert "Người dùng 1" in md and "1/2 bài đáp án" in md
    assert "| 9 | hit |  |" in md  # bài thật chưa mô hình nào gợi ý thì không đánh dấu


def _load_script():
    spec = importlib.util.spec_from_file_location("error_analysis_script", ROOT / "scripts" / "08_error_analysis.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_script_end_to_end(tmp_path):
    ev = _events()
    processed = tmp_path / "processed"
    processed.mkdir()
    for split, (lo, hi) in {"train": (1, 140), "val": (141, 162), "test": (163, 184)}.items():
        ev[(ev.day_index >= lo) & (ev.day_index <= hi)].to_parquet(processed / f"events_{split}.parquet")
    (processed / "id_maps.json").write_text(json.dumps({"n_users": 40, "n_items": 30}), encoding="utf-8")

    mod = _load_script()
    out = tmp_path / "out"
    argv = ["--processed-dir", str(processed), "--out-dir", str(out), "--n-boot", "20", "--n-examples", "3",
            "--als", "--f", "4", "--n-iter", "2", "--alpha", "5"]
    assert mod.main(argv) == 0

    tables = out / "tables"
    act = pd.read_csv(tables / "error_activity_val_T140.csv", encoding="utf-8-sig")
    assert {"random", "recent_popularity", "pure_repeat", "als"} <= set(act["model"])
    assert set(act["quartile"]) == set(QUARTILES)
    assert (act.dropna(subset=["value"])["value"].between(0, 1)).all()
    pop = pd.read_csv(tables / "error_popularity_val_T140.csv", encoding="utf-8-sig")
    for (model, group), part in pop.groupby(["model", "group"]):
        assert abs(part["share_recs"].sum() - 1) < 1e-9, (model, group)
        assert abs(part["share_targets"].sum() - 1) < 1e-9, (model, group)
    examples = (out / "examples_val_T140.md").read_text(encoding="utf-8")
    assert examples.count("### Người dùng") == 3 and "ALS" in examples
    assert (tables / "error_activity_val_T140.md").read_text(encoding="utf-8").startswith("| Nhóm |")
