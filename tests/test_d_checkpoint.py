"""Checkpoint của B, xác nhận dữ liệu đầu vào và đường huấn luyện lại của D."""

from __future__ import annotations

import json
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from src.common.config import load_config
from src.common.io import load_model
from src.models import als
from src.models.confidence import compute_confidence
from src.pipeline import replay

cli = import_module("scripts.06_run_replay")


@pytest.fixture
def case(tmp_path):
    cfg = load_config()
    path = tmp_path / "als_final.npz"
    cfg["paths"].update(
        processed=str(tmp_path), checkpoint=str(path), outputs=str(tmp_path / "out")
    )
    cfg["model"].update(f=4, n_iter=2)
    cfg["replay"].update(replay_end=163, retrain=False, strict_contracts=False)
    cfg["demo"].update(min_events=2, min_active_days=2, per_group=10)
    rows = [(u, (u + t) % 36, t) for u in range(30) for t in (140, 162, 163, 164)]
    # Những ID mới ở ngày 163 không bắt buộc phải có trong X,Y ở ngày 162.
    ev = pd.DataFrame([*rows, (40, 50, 163)], columns=["user_idx", "track_idx", "day_index"])
    ev["ts"] = ev.day_index * 86400
    ev["session_id"] = np.arange(len(ev))
    return cfg, path, ev


def save(case, **overrides):
    cfg, path, ev = case
    opts = cfg["model"]
    params = {k: opts[k] for k in ("f", "lam", "alpha", "tau", "eps", "n_iter")}
    meta = {"T": 162, "split": "all", "mode": opts["mode"], "seed": cfg["seed"]}
    meta.update(overrides)
    if meta["split"] == "train":
        ev = ev.loc[ev.day_index <= 140]
    C = compute_confidence(ev, 162, opts["mode"], opts["alpha"], opts["tau"], opts["eps"], 30, 36)
    X, Y, _ = als.train_als(C, opts["f"], opts["lam"], opts["n_iter"], cfg["seed"])
    als.save_als_model(path, X, Y, params=params, **meta)


@pytest.mark.parametrize(
    "change",
    [
        {"split": "train"},
        {"split": "dev"},
        {"sample": "dev"},
        {"mode": "binary"},
        {"seed": 7},
        {"lam": 2.0},
        {"alpha": 1.0},
        {"tau": 3.0},
        {"eps": 2.0},
        {"n_iter": 1},
        {"f": 8},
        {"T": 162.5},
        {"cutoff_day": 163},
    ],
)
def test_incompatible_metadata_is_rejected_even_with_day_override(case, change):
    cfg, _, ev = case
    if "tau" in change:
        change = {"tau": float(cfg["model"]["tau"]) + 1.0}
    save(case, **change)
    assert cli.load_checkpoint(cfg, declared_day=162, events=ev) is None


def test_conflicting_npz_and_json_fields(case):
    cfg, path, ev = case
    save(case)
    with np.load(path, allow_pickle=False) as raw:
        payload = dict(raw)
    np.savez(path, **payload, seed=99)
    assert cli.load_checkpoint(cfg, events=ev) is None
    np.savez(path, **payload, split="train")
    assert cli.load_checkpoint(cfg, events=ev) is None


def test_missing_cutoff_and_partial_legacy_metadata(case):
    cfg, path, ev = case
    save(case)
    loaded = load_model(path)
    X, Y, meta = loaded["X"], loaded["Y"], loaded["meta"]
    del meta["T"]
    np.savez(path, X=X, Y=Y, meta_json=json.dumps(meta))
    assert cli.load_checkpoint(cfg, events=ev) is None
    assert cli.load_checkpoint(cfg, declared_day=162, events=ev) is not None
    np.savez(path, X=X, Y=Y, T=162)
    assert cli.load_checkpoint(cfg) is not None
    assert cli.load_checkpoint(cfg, events=ev) is None
    cfg["replay"]["strict_contracts"] = True
    assert cli.load_checkpoint(cfg) is None


def test_damaged_or_incomplete_file_returns_none(case):
    cfg, path, ev = case
    save(case)
    loaded = load_model(path)
    X, Y = loaded["X"], loaded["Y"]
    meta = json.dumps(loaded["meta"])
    for payload in (
        {"X": X, "Y": Y, "meta_json": "{"},
        {"X": X, "meta_json": meta},
        {"X": X[:-1], "Y": Y, "meta_json": meta},
        {"X": X, "Y": Y[:-1], "meta_json": meta},
        {"X": X[:, :2], "Y": Y[:, :2], "meta_json": meta},
        {"X": X, "Y": np.full_like(Y, np.nan), "meta_json": meta},
        {"X": np.full_like(X, np.inf), "Y": Y, "meta_json": meta},
    ):
        np.savez(path, **payload)
        assert cli.load_checkpoint(cfg, events=ev) is None
    path.write_bytes(path.read_bytes()[:100])
    assert cli.load_checkpoint(cfg, events=ev) is None


def test_direct_replay_checks_nested_metadata(case):
    cfg, path, ev = case
    save(case, split="train")
    with pytest.raises(ValueError, match="split"):
        replay.run_replay(ev, load_model(path), cfg, [0], T_end=162)
    save(case)
    loaded = load_model(path)
    del loaded["meta"]["T"]
    with pytest.raises(ValueError, match="mốc huấn luyện"):
        replay.run_replay(ev, loaded, cfg, [0], T_end=162)
    bare = {key: loaded[key] for key in ("X", "Y")}
    assert len(replay.run_replay(ev, bare, cfg, [0], T_end=162).metrics) == 8


@pytest.fixture
def inputs(case):
    cfg, path, ev = case
    config = path.with_suffix(".yaml")
    config.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    for split, mask in (
        ("train", ev.day_index <= 140),
        ("val", ev.day_index.between(141, 162)),
        ("test", ev.day_index > 162),
    ):
        ev[mask].to_parquet(path.parent / f"events_{split}.parquet", index=False)
    return ["--config", str(config), "--split", "main", "--model", "als"]


def test_replay_uses_valid_checkpoint_and_retrains_only_when_needed(case, inputs, monkeypatch):
    cfg, path, _ = case
    out = Path(cfg["paths"]["outputs"])
    real_train = als.train_als
    calls = []

    def record(C, *args, **kwargs):
        calls.append(C.nnz)
        return real_train(C, *args, **kwargs)

    def run():
        with monkeypatch.context() as patch:
            patch.setattr(als, "train_als", record)
            cli.main(inputs)
        manifest = json.loads((out / "demo_manifest.json").read_text(encoding="utf-8"))
        return (
            manifest,
            (out / "demo_recs.json").read_bytes(),
            (out / "metrics_by_day.csv").read_bytes(),
        )

    save(case)
    original = path.read_bytes()
    manifest, _, _ = run()
    assert calls == [] and path.read_bytes() == original
    assert manifest["checkpoint_meta"]["split"] == "all"
    assert manifest["als_initialization"] == {"freq_recency": "checkpoint"}

    save(case, split="train")
    original = path.read_bytes()
    manifest, recs, metrics = run()
    assert calls == [60] and path.read_bytes() == original
    assert manifest["als_initialization"] == {"freq_recency": "train"}
    assert "checkpoint_meta" not in manifest
    path.unlink()
    assert run()[1:] == (recs, metrics)
    assert calls == [60, 60] and not path.exists()


def test_failed_replay_keeps_last_live_demo(case, inputs, monkeypatch):
    from src.pipeline.live_day import live_day

    cfg, _, _ = case
    out = Path(cfg["paths"]["outputs"])
    flags = [*inputs, "--live-cache"]
    cli.main(flags)
    marker = out / "demo_manifest.json"
    manifest = json.loads(marker.read_text(encoding="utf-8"))
    mode = cfg["model"]["mode"]
    before, _ = live_day(cfg, manifest, 0, 163, "als", mode)

    def fail_after_anchor(*args, **kwargs):
        raise ValueError("simulated scoring error")

    with monkeypatch.context() as patch:
        patch.setattr(als, "score_users", fail_after_anchor)
        with pytest.raises(ValueError, match="simulated scoring error"):
            cli.main(flags)
    assert json.loads(marker.read_text(encoding="utf-8")) == manifest
    after, _ = live_day(cfg, manifest, 0, 163, "als", mode)
    assert before == after
