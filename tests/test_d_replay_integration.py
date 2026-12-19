"""Bài kiểm thử phần D dùng Parquet tạm với các hàm A/B/C đã tích hợp."""

from __future__ import annotations

import json
from collections import Counter
from importlib import import_module

import numpy as np
import pandas as pd
import pytest
import yaml

from src.common.config import load_config
from src.pipeline import replay
from src.pipeline.live_day import live_day
from src.pipeline.make_demo_data import select_demo_users
from src.pipeline.replay_audit import inspect_parquet

cli = import_module("scripts.06_run_replay")


@pytest.fixture
def project(tmp_path, monkeypatch):
    """Chỉ ghi vào tmp_path. Ngày muộn có cả bài mới và user mới."""
    cfg = load_config()
    directory = tmp_path / "processed"
    out = tmp_path / "out"
    directory.mkdir()
    cfg["paths"].update(
        processed=str(directory),
        outputs=str(out),
        results=str(tmp_path / "results"),
        checkpoint=str(tmp_path / "als_final.npz"),
    )
    cfg["model"].update(f=4, n_iter=2, retrain_iter=1, batch_size=11, retrain_interval=7)
    cfg["replay"].update(retrain=False, strict_contracts=False)
    cfg["demo"].update(per_group=10, min_events=10, min_active_days=3)
    cfg["seed"] = 42
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    rows = []
    for u in range(54):
        for d in [1, 140, 141, *range(162, 185)]:
            if (u == 53 and d < 168) or (u % 4 == 1 and d in (163, 170, 177)):
                continue
            item = (u + d) % (36 if u < 18 else 10 if u < 36 else 3)
            rows.append((u * 2, item, d, d * 86400, u * 200 + d))
    rows.extend([(0, 44, 163, 163 * 86400, 163), (0, 55, 170, 170 * 86400, 170)])
    events = pd.DataFrame(rows, columns=["user_idx", "track_idx", "day_index", "ts", "session_id"])
    events = events.astype({"day_index": "uint8", "user_idx": "int32", "track_idx": "int32"})
    splits = {
        "train": events.day_index <= 140,
        "val": events.day_index.between(141, 162),
        "test": events.day_index >= 163,
        "dev": events.user_idx < 80,
    }
    for split, mask in splits.items():
        events.loc[mask].to_parquet(directory / f"events_{split}.parquet", index=False)
    monkeypatch.chdir(tmp_path)
    # Mô phỏng trường hợp hàm xếp lại chưa được cung cấp, kể cả sau khi A bổ sung.
    original = replay.resolve
    monkeypatch.setattr(replay, "resolve", lambda m, n: None if n == "rerank" else original(m, n))
    return cfg, events, directory, out, ["--config", str(config_path)]


def test_inspect_and_disjoint_samples(project):
    cfg, events, directory, _, args = project
    cli.main([*args, "--inspect"])
    report = inspect_parquet(directory, cfg)
    assert report["dev"][1:] == (1, 184)
    assert report["train"][1:] == (1, 140)
    assert report["val"][1:] == (141, 162)
    assert report["test"][1:] == (163, 184)
    assert len(cli.read_events(cfg, True)) == len(events)
    assert len(cli.read_events(cfg, True, "dev")) == (events.user_idx < 80).sum()
    events.iloc[:1].to_parquet(directory / "events_test.parquet", index=False)
    with pytest.raises(ValueError, match="ngoài"):
        inspect_parquet(directory, cfg)


@pytest.mark.parametrize("size", [20, 30, 50])
def test_balanced_demo_is_reproducible(project, size):
    cfg, events, _, _, _ = project
    groups = select_demo_users(events, cfg, size)
    assert groups == select_demo_users(events, cfg, size)
    counts = Counter(groups.values())
    assert len(groups) == size and len(counts) == 3
    assert max(counts.values()) - min(counts.values()) <= 1
    assert set(groups) <= set(events.loc[events.day_index.between(162, 184), "user_idx"])


def test_dev_baseline_verify_and_export(project, monkeypatch):
    _, _, directory, out, args = project
    from src.models import baselines

    seen_days = []
    real = baselines.popularity_scores

    def traced(events, T, n_items, days):
        assert events.day_index.max() <= T
        assert events.user_idx.max() < 80
        seen_days.append(T)
        return real(events, T, n_items, days=days)

    monkeypatch.setattr(baselines, "popularity_scores", traced)
    original = (directory / "events_dev.parquet").read_bytes()
    flags = [*args, "--split", "dev", "--model", "popularity"]
    cli.main([*flags, "--verify", "--check-day", "169"])
    assert set(seen_days) == set(range(162, 178))
    assert (directory / "events_dev.parquet").read_bytes() == original
    log = (out / "replay.log").read_text(encoding="utf-8")
    assert "9/10 REAL" in log and log.count(" (REAL)") == 9
    assert log.count(" (FALLBACK: ") == 1 and "_local_rerank" in log
    assert "lượt nghe" in log
    timing = (out / "runtime_log.txt").read_text(encoding="utf-8")
    assert "PASS leakage T=169" in timing and "PASS reproducibility seed=42" in timing
    assert "estimate_main_s" in timing and timing.count("day_s=") == 16
    metrics = pd.read_csv(out / "metrics_by_day.csv")
    assert len(metrics) == 128
    assert set(metrics.model) == {"popularity"}
    assert set(metrics.group) == {"fam", "new"}
    assert set(metrics.metric) == {"Recall@10", "Recall@20", "NDCG@10", "NDCG@20"}
    assert metrics.n_users.max() > 30
    assert (out / "runs/dev_popularity/metrics_by_day.csv").read_bytes() == (
        out / "metrics_by_day.csv"
    ).read_bytes()
    first = {
        file: (out / file).read_bytes()
        for file in ("demo_history.parquet", "demo_recs.json", "metrics_by_day.csv")
    }
    cli.main(flags)
    for file, data in first.items():
        assert (out / file).read_bytes() == data


def test_real_als_fold_retrain_and_live(project, monkeypatch):
    from src.models import als

    cfg, _, _, out, args = project
    original = als.fold_in
    grams = []

    def traced(Y, idx, c, lam, YtY=None):
        assert YtY is not None
        np.testing.assert_allclose(YtY, Y.T @ Y, atol=1e-10)
        grams.append(YtY[0, 0])
        return original(Y, idx, c, lam, YtY=YtY)

    monkeypatch.setattr(als, "fold_in", traced)
    cli.main(
        [
            *args,
            "--split",
            "main",
            "--model",
            "als",
            "--retrain",
            "--live-cache",
            "--demo-users",
            "30",
        ]
    )
    assert grams and len(set(grams)) > 2
    metrics = pd.read_csv(out / "metrics_by_day.csv")
    assert len(metrics) == 256
    assert set(metrics.model) == {"als", "popularity"}
    daily = metrics[metrics.model == "als"].drop_duplicates("T").set_index("T")
    assert daily.loc[162, "fold_in_count"] == 0
    assert (daily.loc[163:, "fold_in_count"] == daily.loc[163:, "active_users"]).all()
    timing = (out / "runtime_log.txt").read_text(encoding="utf-8")
    assert timing.count("retrained=True") == 2
    assert not (out.parent / "als_final.npz").exists()
    saved = json.loads((out / "demo_recs.json").read_text(encoding="utf-8"))
    manifest = json.loads((out / "demo_manifest.json").read_text(encoding="utf-8"))
    assert len(saved) == 30 and manifest["split"] == "main"
    assert all(set(map(int, slots)) == set(range(162, 178)) for slots in saved.values())
    hist = pd.read_parquet(out / "demo_history.parquet")
    assert hist.uses_reference.all()
    assert set(hist.user_idx) == set(map(int, saved))
    mode = cfg["model"]["mode"]
    u = next(key for key in saved if int(key) % 8 == 2 and int(key) < 106)
    scorer = als.score_users
    sizes = []

    def record_batch(X_batch, Y, **kwargs):
        sizes.append(len(X_batch))
        return scorer(X_batch, Y, **kwargs)

    monkeypatch.setattr(als, "score_users", record_batch)
    for day in (162, 163, 169, 170, 176, 177):
        sizes.clear()
        fresh, times = live_day(cfg, manifest, int(u), day, "als", mode)
        # Giữ đúng lô, kể cả khi lô cuối có 9 hoặc 10 người.
        assert len(sizes) == 1 and sizes[0] in (9, 10, 11)
        assert times["Tổng"] >= 0
        for group in ("new", "fam"):
            expected = saved[u][str(day)]["als"][mode][group]
            assert [r["track_idx"] for r in fresh[group]] == [r["track_idx"] for r in expected]
    with pytest.raises(FileNotFoundError, match="live-cache"):
        live_day(cfg, {**manifest, "live_cache": False}, int(u), 177, "als", mode)


def test_checkpoint_cutoff_and_dev_isolation(project, monkeypatch):
    cfg, _, _, _, args = project
    path = cfg["paths"]["checkpoint"]
    factors = {"X": np.ones((110, 4)), "Y": np.ones((36, 4))}
    assert cli.load_checkpoint(cfg) is None
    for meta in ({"T": 163}, {"T": 162, "trained_until": 170}, {"T": 162, "split": "dev"}, {}):
        np.savez(path, **factors, meta_json=json.dumps(meta))
        assert cli.load_checkpoint(cfg) is None
    np.savez(path, **factors, meta_json=json.dumps({"trained_until": 162}))
    assert cli.load_checkpoint(cfg)["Y"].shape == (36, 4)
    monkeypatch.setattr(cli, "load_checkpoint", lambda *a: pytest.fail("Dev đọc checkpoint main"))
    cli.main([*args, "--model", "als", "--split", "dev", "--verify"])


def test_backend_exception_keeps_traceback(project, monkeypatch):
    from src.eval import targets

    _, _, _, out, args = project

    def fail_targets(*a, **kw):
        raise ValueError("target sentinel")

    monkeypatch.setattr(targets, "build_targets", fail_targets)
    with pytest.raises(ValueError, match="target sentinel"):
        cli.main([*args, "--split", "dev", "--model", "popularity"])
    log = (out / "replay.log").read_text(encoding="utf-8")
    assert "Traceback" in log and "fail_targets" in log and "ValueError: target sentinel" in log
    assert not (out / "metrics_by_day.csv").exists()
