"""Tests for scripts/07_make_report_assets.py on fake results files."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.common.config import load_config
from src.eval.evaluate import RESULTS_COLUMNS
from src.eval.experiments import PAIRED_COLUMNS, ALSConfig, expand_sensitivity

ROOT = Path(__file__).resolve().parents[1]
GRID = {"sensitivity": {"f": [16, 64], "lam": [0.01, 0.1, 1.0]}}


def _load_script():
    spec = importlib.util.spec_from_file_location("report_assets", ROOT / "scripts" / "07_make_report_assets.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _rows(model, config_id, seed, value):
    rows = []
    for group, n in (("new", 300), ("fam", 250)):
        for K in (10, 20):
            for metric in ("Recall", "NDCG", "HitRate", "Novelty", "Coverage"):
                v = value * (3 if group == "fam" else 1) * (10 if metric == "Novelty" else 1)
                rows.append([model, config_id, seed, "val", 140, K, group, f"{metric}@{K}", n,
                             v, v * 0.9, v * 1.1])
    return rows


def _write_fake_results(res_dir: Path, out_dir: Path, base: ALSConfig) -> list[str]:
    res_dir.mkdir(parents=True)
    rows = _rows("random", "random_seed42", 42, 0.001)
    rows += _rows("recent_popularity", "pop_30d", 42, 0.05)
    rows += _rows("pure_repeat", "repeat_tau14", 42, 0.12)
    sens = expand_sensitivity(base, GRID["sensitivity"])
    for i, cfg in enumerate(sens):
        rows += _rows("als", cfg.config_id, 42, 0.06 + 0.005 * i)
    rows += _rows("als", base.config_id, 43, 0.061)  # base chạy thêm seed
    rows += _rows("random", "random_seed42", 42, 0.5)[:1]  # một dòng khác split/T, phải bị lọc
    res = pd.DataFrame(rows, columns=RESULTS_COLUMNS)
    res.loc[res.index[-1], "split"] = "test"
    res.to_csv(res_dir / "results.csv", index=False)

    abl = res[(res["split"] == "val") & (res["seed"] == 42)
              & (res["model"].isin(["random", "recent_popularity", "pure_repeat"])
                 | (res["config_id"] == base.config_id))].copy()
    abl.insert(0, "label", abl["model"].where(abl["model"] != "als", f"als_{base.mode}"))
    abl.to_csv(res_dir / "ablation_val_T140.csv", index=False)

    paired = pd.DataFrame([["val", 140, 20, "new", "NDCG@20", "als", base.config_id, 42,
                            "recent_popularity", "pop_30d", 42, 300, 0.06, 0.05, 0.01, 0.004, 0.016, True]],
                          columns=PAIRED_COLUMNS)
    paired.to_csv(res_dir / "paired_val_T140.csv", index=False)
    pd.DataFrame([{"config_id": base.config_id, "group": "new", "K": 20, "metric": "NDCG@20",
                   "mean": 0.0605, "std": 0.0007, "n_seeds": 2}]).to_csv(res_dir / "seeds_val_T140.csv",
                                                                       index=False)
    curves = []
    for scale, cid in ((1.0, "als_a"), (1.5, "als_b")):
        for it in range(1, 4):
            for group in ("new", "fam"):
                for metric in ("Recall@20", "NDCG@20"):
                    curves.append({"split": "val", "T": 140, "config_id": cid, "seed": 42, "iter": it,
                                   "J": 1e6 / it / scale, "group": group, "K": 20,
                                   "metric": metric, "value": 0.01 * it * scale})
    pd.DataFrame(curves).to_csv(res_dir / "learning_curves.csv", index=False)

    out_dir.mkdir(parents=True)
    by_day = [{"T": T, "model": model, "group": group, "metric": "NDCG@20",
               "value": (0.05 if model == "popularity" else 0.07) + 0.002 * (T % 3),
               "n_users": 100, "active_users": 50, "fold_in_count": 10}
              for T in range(162, 166) for model in ("popularity", "als") for group in ("new", "fam")]
    pd.DataFrame(by_day).to_csv(out_dir / "metrics_by_day.csv", index=False)
    pd.DataFrame(by_day).to_csv(out_dir / "metrics_by_day_binary.csv", index=False)
    return [cfg.config_id for cfg in sens]


def test_fmt_ci_and_markdown():
    mod = _load_script()
    assert mod.fmt_ci(0.05641, 0.05502, 0.05771) == "0.0564 [0.0550, 0.0577]"
    assert mod.fmt_ci(11.956, np.nan, np.nan, digits=2) == "11.96"
    assert mod.fmt_ci(np.nan, 0, 0) == "–"
    md = mod.to_markdown(pd.DataFrame({"a": [1, None], "b": ["x", "y"]}))
    assert md.splitlines()[:2] == ["| a | b |", "|---|---|"]
    assert mod.run_label("als", "als_freq_recency_f64_lam0.1_a15_tau14_eps1_it15") == "ALS freq+recency"
    assert mod.run_label("als", "als_freq_f64_lam0.1_a15_eps1_it15") == "ALS freq"


def test_make_assets_end_to_end(tmp_path):
    mod = _load_script()
    cfg = load_config()
    base = ALSConfig.from_mapping(cfg["model"])
    res_dir, outputs = tmp_path / "results", tmp_path / "outputs"
    sens_ids = _write_fake_results(res_dir, outputs, base)
    grid_path = tmp_path / "grid.yaml"
    grid_path.write_text(yaml.safe_dump(GRID), encoding="utf-8")

    args = mod.parse_args(["--grid", str(grid_path), "--results-dir", str(res_dir),
                           "--outputs", str(outputs), "--out-dir", str(tmp_path / "assets"), "--T", "140"])
    made = mod.make_assets(args, cfg)
    tag = "val_T140"
    assert made == [f"baselines_{tag}", f"ablation_{tag}", f"paired_{tag}", f"seeds_{tag}",
                    f"sensitivity_{tag}", f"learning_curves_{tag}", "replay_by_day"]

    tables, figures = tmp_path / "assets" / "tables", tmp_path / "assets" / "figures"
    for name in ("baselines", "ablation", "sensitivity", "learning_curves"):
        assert (figures / f"{name}_{tag}.png").stat().st_size > 0
    assert (figures / "replay_by_day.png").is_file()

    base_tbl = pd.read_csv(tables / f"baselines_{tag}.csv", encoding="utf-8-sig")
    assert list(base_tbl["Mô hình"]) == ["Ngẫu nhiên", "Phổ biến 30 ngày", "Nghe lặp"] * 2
    assert list(base_tbl["Nhóm"]) == ["Bài mới"] * 3 + ["Bài quen"] * 3
    assert base_tbl.loc[1, "NDCG@20"] == "0.0500 [0.0450, 0.0550]"  # dòng split=test không lọt vào

    abl_tbl = pd.read_csv(tables / f"ablation_{tag}.csv", encoding="utf-8-sig")
    assert "ALS freq+recency" in set(abl_tbl["Mô hình"])

    sens = pd.read_csv(tables / f"sensitivity_{tag}.csv", encoding="utf-8-sig")
    assert set(sens["config_id"]) == set(sens_ids)
    # Mỗi tham số có cả cấu hình gốc, mỗi điểm một dòng mỗi nhóm (seed 43 của base bị bỏ).
    assert sorted(sens.loc[(sens["param"] == "lam") & (sens["group"] == "new"), "x"]) == [0.01, 0.1, 1.0]
    assert len(sens) == 2 * (2 + 3)

    paired = pd.read_csv(tables / f"paired_{tag}.csv", encoding="utf-8-sig")
    assert paired.loc[0, "Khác biệt rõ"] == "có"
    assert paired.loc[0, "B"] == "Phổ biến 30 ngày"


def test_make_assets_without_results_is_noop(tmp_path):
    mod = _load_script()
    args = mod.parse_args(["--results-dir", str(tmp_path), "--outputs", str(tmp_path),
                           "--out-dir", str(tmp_path / "assets"), "--T", "140"])
    assert mod.make_assets(args, load_config()) == []
    assert not (tmp_path / "assets").exists()
