"""Giao thức chạy một lần, không sử dụng dữ liệu dự án."""

import json
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from src.common.config import load_config
from src.pipeline import protocol
from src.pipeline.checkpoint import prepare_seed, read_seed, seed_path
from src.pipeline.final_run import summarize
from src.pipeline.make_demo_data import final_sample
from src.pipeline.replay import get_backend


@pytest.fixture
def small(tmp_path):
    cfg = load_config()
    cfg["paths"].update(
        processed=str(tmp_path),
        outputs=str(tmp_path / "out"),
        checkpoint=str(tmp_path / "models/als_final.npz"),
    )
    cfg["model"].update(f=4, n_iter=2, retrain_iter=1)
    rows = [
        (u, (u + d) % (5 + u), d, 86400 * d + u, u * 200 + d)
        for u in range(36)
        for d in [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 140, *range(141, 163)]
    ]
    ev = pd.DataFrame(rows, columns=["user_idx", "track_idx", "day_index", "ts", "session_id"])
    return cfg, ev


def test_seed_file_validation_no_overwrite(small):
    cfg, ev = small
    api = get_backend(strict=True)
    shape = (36, 40)
    with pytest.raises(RuntimeError, match="seed42"):
        prepare_seed(cfg, api, ev, shape, 1, False)
    first, source = prepare_seed(cfg, api, ev, shape, 1, True)
    assert source == "D/train_als" and first["meta"]["T"] == 162
    original = seed_path(cfg).read_bytes()
    cfg["seed"] = 43
    seed_path(cfg).write_bytes(original)
    with pytest.raises(RuntimeError, match="seed=42"):
        prepare_seed(cfg, api, ev, shape, 1, True)
    assert seed_path(cfg).read_bytes() == original
    cfg["seed"] = 42
    with pytest.raises(RuntimeError, match="id_maps"):
        read_seed(cfg, ev, (40, 40))
    del first["meta"]["f"]
    np.savez(seed_path(cfg), X=first["X"], Y=first["Y"], meta_json=json.dumps(first["meta"]))
    with pytest.raises(RuntimeError, match="Thiếu f"):
        read_seed(cfg, ev, shape)


def test_sample_uses_no_future(small):
    cfg, ev = small
    augmented = pd.concat([ev, ev.loc[ev.user_idx < 10].assign(day_index=163)])
    chosen = final_sample(ev, cfg)
    assert len(chosen) == 30 and len(set(chosen.values())) == 3
    assert chosen == final_sample(augmented, cfg)


def test_test_once_and_retry_reason(tmp_path):
    lock = {"models": ["als"]}
    first = protocol.claim(tmp_path, lock, None)
    with pytest.raises(RuntimeError, match="retry-reason"):
        protocol.claim(tmp_path, lock, None)
    with pytest.raises(RuntimeError, match="cấu hình"):
        protocol.claim(tmp_path, {}, "I/O")
    second = protocol.claim(tmp_path, lock, "Mất điện")
    assert first != second
    (second / "SUCCESS").touch()
    with pytest.raises(RuntimeError, match="hoàn tất"):
        protocol.claim(tmp_path, lock, "I/O")


def test_three_seeds_report_sample_std():
    frame = pd.DataFrame(
        [
            {
                "T": 162,
                "model": "als",
                "metric": "Recall@20",
                "group": "new",
                "value": value,
                "seed": seed,
                "n_users": 3,
                "active_users": 3,
                "fold_in_count": 0,
            }
            for seed, value in zip([42, 43, 44], [0.1, 0.2, 0.3])
        ]
    )
    agg = summarize(frame).iloc[0]
    assert agg.value == pytest.approx(0.2) and agg["std"] == pytest.approx(0.1)
    with pytest.raises(ValueError, match="Trùng"):
        summarize(pd.concat([frame, frame]))


def test_official_val_cli_without_test_or_dev(small, tmp_path):
    cli = import_module("scripts.06_run_replay")
    cfg, ev = small
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    (tmp_path / "id_maps.json").write_text(json.dumps({"n_users": 36, "n_items": 40}))
    ev[ev.day_index <= 140].to_parquet(tmp_path / "events_train.parquet")
    ev[ev.day_index > 140].to_parquet(tmp_path / "events_val.parquet")
    flags = ["--config", str(path), "--official", "--split", "val"]
    cli.main([*flags, "--compare-updates"])
    output = Path(cfg["paths"]["outputs"])
    results = pd.read_csv(next(output.rglob("update_strategies_summary_val.csv")))
    assert set(results.strategy) == {"no_update", "daily_fold_in", "fold_in_retrain"}
    assert not (output / "metrics_by_day.csv").exists()
    cli.main([*flags, "--seeds", "42", "43", "44", "--rho-a", "10"])
    daily = pd.read_csv(next((output / "validation").glob("*/metrics_by_day.csv")))
    assert daily["T"].min() == 140 and daily["T"].max() == 155
    assert daily.loc[daily.n_users > 0, "n_seeds"].eq(3).all()
    log = (output / "replay.log").read_text(encoding="utf-8")
    assert "10/10 REAL" in log and "_local_" not in log
    assert "src.rec.rerank.compute_user_rhos" in log


@pytest.mark.parametrize(
    "flags",
    [
        ["--compare-updates"],
        ["--verify"],
        ["--seeds", "44"],
        ["--limit-users", "1"],
        ["--train-missing"],
        ["--model", "als"],
        ["--rho", "0.7"],
        ["--no-retrain"],
    ],
)
def test_forbidden_test_overrides_precede_io(small, tmp_path, flags, monkeypatch):
    cli = import_module("scripts.06_run_replay")
    cfg, _ = small
    monkeypatch.setattr(cli, "load_config", lambda *a: cfg)
    monkeypatch.setattr(cli, "_read_splits", lambda *a: pytest.fail("Không được đọc sự kiện"))
    with pytest.raises(ValueError):
        cli.main(["--official", "--split", "test", *flags])
