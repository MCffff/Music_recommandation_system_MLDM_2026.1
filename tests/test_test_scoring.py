"""Chấm điểm test từ tệp gợi ý của D (định dạng handoff.write_day), trên dữ liệu nhỏ."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.eval.metrics import hitrate_at_k, ndcg_at_k, recall_at_k
from src.eval.targets import build_targets
from src.eval.test_scoring import day_mean_stat, score_run, summarize, user_metrics
from src.pipeline.handoff import write_day

N, W, DAYS, SEEDS = 5, 3, [10, 11, 12], [42, 43]
N_USERS, N_ITEMS = 8, 30


def _events(seed=0):
    rng = np.random.default_rng(seed)
    rows = [(int(rng.integers(N_USERS)), int(rng.integers(N_ITEMS)), int(rng.integers(1, 16)))
            for _ in range(600)]
    ev = pd.DataFrame(rows, columns=["user_idx", "track_idx", "day_index"])
    ev["ts"] = ev.day_index * 86400 + np.arange(len(ev))
    ev["session_id"] = np.arange(len(ev))
    return ev


def _matrix(rng, n_rows):
    m = np.full((n_rows, N), -1, dtype=np.int32)
    for i in range(n_rows):
        k = int(rng.integers(0, N + 1))
        m[i, :k] = rng.choice(N_ITEMS, size=k, replace=False)
    return m


@pytest.fixture
def run(tmp_path):
    rng = np.random.default_rng(1)
    users = np.arange(N_USERS, dtype=np.int64)
    layout = {"random": ("new", "fam"), "recent_popularity": ("new",), "pure_repeat": ("fam",),
              "als": ("new", "fam"), "item_knn": ("new",), "als_rerank": ("mixed",)}
    for seed in SEEDS:
        for model, groups in layout.items():
            for T in DAYS:
                write_day(tmp_path / "recommendations", seed, model, T, users,
                          {g: _matrix(rng, N_USERS) for g in groups})
    return tmp_path, list(layout)


def test_user_metrics_match_reference():
    rng = np.random.default_rng(3)
    for _ in range(200):
        rec = rng.integers(0, 15, size=int(rng.integers(0, 12))).tolist()
        targets = set(rng.integers(0, 15, size=int(rng.integers(1, 8))).tolist())
        got = user_metrics(rec, targets, [3, 10])
        for k in (3, 10):
            assert got["Recall", k] == pytest.approx(recall_at_k(rec, targets, k))
            assert got["NDCG", k] == pytest.approx(ndcg_at_k(rec, targets, k))
            assert got["HitRate", k] == hitrate_at_k(rec, targets, k)


def test_score_run_matches_direct_evaluation(run):
    folder, models = run
    ev = _events()
    scored, cohort = score_run(folder, ev, models=models, seeds=SEEDS, days=DAYS, W=W, K_list=[3, 5],
                               n_items=N_ITEMS, build_targets=build_targets)
    assert set(scored) == {"new", "fam", "all"}
    from src.pipeline.handoff import load_recommendations

    # Tự tính lại NDCG@5 nhóm fam của ALS seed 43: trung bình theo ngày của trung bình theo người.
    per_day = []
    for T in DAYS:
        _, fam = build_targets(ev.loc[ev.day_index <= T + W], T, W=W)
        recs = load_recommendations(folder / "recommendations" / "seed43" / "als" / f"T{T}.npz")["fam"]
        vals = [ndcg_at_k(recs.get(u, []), t, 5) for u, t in fam.items() if t]
        per_day.append(np.mean(vals))
        assert cohort["fam"][str(T)]["n_users"] == len(vals)
    gv = scored["fam"]
    assert day_mean_stat(gv.per_seed["als", "NDCG@5", 5, 43]) == pytest.approx(np.mean(per_day))
    # Rerank ở nhóm all chấm trên đáp án gộp new ∪ fam.
    T = DAYS[0]
    new, fam = build_targets(ev.loc[ev.day_index <= T + W], T, W=W)
    union = {u for u, t in new.items() if t} | {u for u, t in fam.items() if t}
    assert cohort["all"][str(T)]["n_users"] == len(union)
    assert ("als_rerank", "NDCG@5", 5) in scored["all"].values
    assert ("item_knn", "NDCG@5", 5) not in scored["fam"].values


def test_summary_ci_and_paired(run):
    folder, models = run
    scored, _ = score_run(folder, _events(), models=models, seeds=SEEDS, days=DAYS, W=W, K_list=[5],
                          n_items=N_ITEMS, build_targets=build_targets)
    res, paired = summarize(scored, SEEDS, n_boot=200, boot_seed=42)
    ci = res.dropna(subset=["ci_low"])
    assert (ci["ci_low"] <= ci["value"] + 1e-12).all() and (ci["value"] <= ci["ci_high"] + 1e-12).all()
    assert {"Coverage@5"} <= set(res["metric"])
    row = paired[(paired.group == "fam") & (paired.model_a == "als") & (paired.metric == "NDCG@5")].iloc[0]
    assert row.model_b == "pure_repeat"
    assert row.mean_diff == pytest.approx(row.mean_a - row.mean_b)
    # Cùng một mô hình so với chính nó: hiệu đúng bằng 0 ở mọi mẫu bootstrap.
    _, self_pair = summarize(scored, SEEDS, n_boot=50, pairs=[("new", "als", "als")])
    assert (self_pair[["mean_diff", "ci_low", "ci_high"]].abs().to_numpy() < 1e-12).all()
    # Cùng seed bootstrap thì cùng kết quả.
    res2, _ = summarize(scored, SEEDS, n_boot=200, boot_seed=42)
    pd.testing.assert_frame_equal(res, res2)


def test_different_users_between_models_is_rejected(tmp_path):
    rng = np.random.default_rng(0)
    for model, users in (("als", np.arange(N_USERS)), ("recent_popularity", np.arange(N_USERS - 1))):
        groups = ("new", "fam") if model == "als" else ("new",)
        write_day(tmp_path / "recommendations", 42, model, DAYS[0], users.astype(np.int64),
                  {g: _matrix(rng, len(users)) for g in groups})
    with pytest.raises(ValueError, match="Tập người khác nhau"):
        score_run(tmp_path, _events(), models=["als", "recent_popularity"], seeds=[42], days=DAYS[:1],
                  W=W, K_list=[5], n_items=N_ITEMS, build_targets=build_targets)


def test_report_assets_from_test_results(run, tmp_path):
    import importlib.util

    folder, models = run
    scored, _ = score_run(folder, _events(), models=models, seeds=SEEDS, days=DAYS, W=W, K_list=[5],
                          n_items=N_ITEMS, build_targets=build_targets)
    res, paired = summarize(scored, SEEDS, n_boot=50)
    res_dir = tmp_path / "res"
    res_dir.mkdir()
    res.to_csv(res_dir / "test_results.csv", index=False)
    paired.to_csv(res_dir / "test_paired.csv", index=False)
    spec = importlib.util.spec_from_file_location("assets07", "scripts/07_make_report_assets.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    made = mod.make_test_assets(res_dir, tmp_path / "none", tmp_path / "tables", tmp_path / "figures", 5)
    assert {"test_K5", "test_seeds", "test", "test_paired"} <= set(made)
    table = (tmp_path / "tables" / "test_K5.md").read_text(encoding="utf-8")
    assert "Tất cả (gộp)" in table and "ALS + rerank" in table


def test_list_metrics_once_per_day_and_k(run):
    folder, models = run
    scored, _ = score_run(folder, _events(), models=models, seeds=SEEDS, days=DAYS, W=W, K_list=[3, 5],
                          n_items=N_ITEMS, build_targets=build_targets,
                          item_pop=lambda T: np.full(N_ITEMS, 0.1))
    rows = pd.DataFrame(scored["new"].list_metrics)
    per = rows.groupby(["model", "seed", "T", "K"]).size()
    assert (per == 1).all() and set(rows["K"]) == {3, 5}
    assert len(per) == 5 * len(SEEDS) * len(DAYS) * 2  # 5 mô hình có nhóm new
