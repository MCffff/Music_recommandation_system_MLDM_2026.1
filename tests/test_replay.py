"""Kiểm thử pipeline của D bằng dữ liệu nhỏ, không cần dataset hay checkpoint thật."""

import json
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from src.pipeline.make_demo_data import make_demo_data, save_demo_data
from src.pipeline.replay import get_backend, run_replay

ROOT = Path(__file__).resolve().parents[1]
cli = import_module("scripts.06_run_replay")


@pytest.fixture
def cfg():
    settings = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8-sig"))
    settings["model"].update(f=4, n_iter=2, batch_size=8)
    return settings


def events(rows):
    frame = pd.DataFrame(rows, columns=["user_idx", "track_idx", "day_index"])
    frame["ts"] = frame.day_index * 86400 + np.arange(len(frame))
    frame["session_id"] = np.arange(len(frame))
    return frame


def write_splits(directory, user):
    directory.mkdir(parents=True)
    for split, day in (("train", 140), ("val", 162), ("test", 163)):
        events([(user, 0, day)]).to_parquet(directory / f"events_{split}.parquet", index=False)


@pytest.mark.parametrize("module", ["src.data.io", "src.common.io"])
@pytest.mark.parametrize("absolute", [False, True])
def test_processed_directory_override(cfg, monkeypatch, tmp_path, module, absolute):
    """Hai bộ đều hợp lệ. Đọc nhầm bộ mặc định phải làm test thất bại."""
    default, custom = tmp_path / "data/processed", tmp_path / "sample"
    write_splits(default, 1)
    write_splits(custom, 9)
    monkeypatch.setattr(cli, "ROOT", tmp_path)
    cfg["paths"]["processed"] = str(custom) if absolute else "sample"
    calls = []

    def load_events(split, processed_dir=None):
        calls.append(split)
        path = default if processed_dir is None else Path(processed_dir)
        return pd.read_parquet(path / f"events_{split}.parquet")

    monkeypatch.setattr(cli, "resolve", lambda mod, name: load_events if mod == module else None)
    assert cli.read_events(cfg, strict=True).user_idx.tolist() == [9, 9, 9]
    assert calls == ["train", "val", "test"]
    (custom / "events_test.parquet").unlink()
    with pytest.raises(FileNotFoundError):
        cli.read_events(cfg, strict=True)


def test_split_only_loader(cfg, monkeypatch, tmp_path):
    """Hợp đồng load_events(split) vẫn dùng được với cấu hình mặc định."""
    monkeypatch.setattr(cli, "ROOT", tmp_path)
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")

    def load_events(split):
        day = {"train": 1, "val": 141, "test": 163}[split]
        return events([(1, 0, day)])

    monkeypatch.setattr(cli, "resolve", lambda mod, name: load_events)
    assert cli.read_events(cfg, strict=True).user_idx.tolist() == [1, 1, 1]

    cfg["paths"]["processed"] = "different"
    write_splits(tmp_path / "different", 7)
    assert cli.read_events(cfg, strict=False).user_idx.tolist() == [7, 7, 7]
    with pytest.raises(ImportError, match="processed_dir"):
        cli.read_events(cfg, strict=True)


def test_loader_internal_type_error_is_not_hidden(cfg, monkeypatch):
    def load_events(split, processed_dir=None):
        raise TypeError("malformed split")

    monkeypatch.setattr(cli, "resolve", lambda mod, name: load_events)
    with pytest.raises(TypeError, match="malformed split"):
        cli.read_events(cfg, strict=False)


@pytest.mark.parametrize("retrain", [False, True])
def test_daily_updates_and_warm_start(cfg, retrain, monkeypatch):
    # Mỗi user chỉ nghe một bài trùng với mã user để nhận diện từng lần fold-in.
    rows = [(u, u, 162) for u in range(3)]
    rows += [(0, 0, 163), (0, 0, 163), (2, 2, 163)]
    rows += [(day % 3, day % 3, day) for day in range(165, 178)]
    ev = events(rows)
    cfg["replay"]["retrain"] = retrain
    api = get_backend(local_only=True)
    confidence, fold = api.compute_confidence, api.fold_in
    trainings, updates = [], []
    day = None
    latest_y = None

    def track_day(history, T, *args):
        nonlocal day
        day = T
        return confidence(history, T, *args)

    def train(C, f, lam, n_iter, seed, X0=None, Y0=None):
        nonlocal latest_y
        assert seed == cfg["seed"]
        if day == 162:
            assert Y0 is None and n_iter == cfg["model"]["n_iter"]
        else:
            assert n_iter == 5
            np.testing.assert_array_equal(Y0, latest_y)
        trainings.append(day)
        # Thay đổi ma trận Gram có chủ đích để phát hiện dùng lại YtY cũ.
        latest_y = np.eye(C.shape[1], f) * len(trainings)
        return np.zeros((C.shape[0], f)), latest_y.copy(), []

    def check_fold(Y, idx, c, lam, YtY=None):
        assert len(idx) == 1
        updates.append((day, int(idx[0])))
        np.testing.assert_array_equal(Y, latest_y)
        np.testing.assert_allclose(YtY, Y.T @ Y)
        return fold(Y, idx, c, lam, YtY=YtY)

    monkeypatch.setattr(api, "compute_confidence", track_day)
    monkeypatch.setattr(api, "train_als", train)
    monkeypatch.setattr(api, "fold_in", check_fold)
    result = run_replay(ev, "als", cfg, range(3), api=api)
    assert trainings == ([162, 169, 176] if retrain else [162])
    expected = {(t, u) for u, _, t in rows if t > 162}
    assert sorted(updates) == sorted(expected)
    for t, frame in result.metrics.groupby("T"):
        active = ev.loc[ev.day_index == t, "user_idx"].nunique()
        assert frame.active_users.eq(active).all()
        assert frame.fold_in_count.eq(0 if t == 162 else active).all()


def test_cold_start_uses_recent_popularity_until_first_play(cfg):
    # Bài 4 chỉ phổ biến trước cửa sổ 30 ngày. User 1 chưa nghe gì đến T=162.
    ev = events([(0, 4, 132)] * 10 + [(0, 8, 133), (0, 9, 162), (0, 9, 162), (1, 8, 163)])
    api = get_backend(local_only=True)
    baseline = run_replay(ev, "popularity", cfg, [0, 1], T_end=163, api=api)
    als = run_replay(ev, "als", cfg, [0, 1], T_end=163, api=api)
    assert baseline.metrics.fold_in_count.eq(0).all()
    assert als.demo[162][1] == baseline.demo[162][1]
    assert als.demo[162][1]["fam"] == []
    assert als.demo[162][1]["new"][:2] == [
        {"track_idx": 9, "score": 2.0},
        {"track_idx": 8, "score": 1.0},
    ]
    assert [x["track_idx"] for x in als.demo[163][1]["fam"]] == [8]
    assert all(x["track_idx"] != 8 for x in als.demo[163][1]["new"])


def test_same_seed_reproduces_recommendations_and_metrics(cfg):
    cfg["replay"]["retrain"] = True
    ev = events([(day % 6, day % 27, day) for day in range(100, 185)])
    api = get_backend(local_only=True)
    first = run_replay(ev, "als", cfg, range(6), api=api)
    second = run_replay(ev, "als", cfg, range(6), api=api)
    assert first.demo == second.demo
    pd.testing.assert_frame_equal(first.metrics, second.metrics, check_exact=True)


def test_demo_export_all_days_modes_and_users(cfg, tmp_path):
    # 36 người đủ điều kiện, mỗi nhóm có 12 người. Chỉ lấy 10 người mỗi nhóm.
    rows = [(u, u, 120) for u in range(36)]
    for u in range(36):
        period = (23, 8, 2)[u // 12]
        rows.extend((u, (u + d % period) % 36, 162 + d) for d in range(23))
    ev = events(rows)
    samples, history, metrics = make_demo_data(ev, cfg, get_backend(local_only=True))
    save_demo_data(samples, history, metrics, tmp_path, cfg["model"]["mode"])

    stored = pd.read_parquet(tmp_path / "demo_history.parquet")
    assert stored.groupby("repeat_group").user_idx.nunique().to_dict() == {
        "Thấp": 10,
        "Trung bình": 10,
        "Cao": 10,
    }
    assert (stored.groupby("user_idx").size() == 24).all()
    recs = json.loads((tmp_path / "demo_recs.json").read_text(encoding="utf-8"))
    assert set(recs) == set(stored.user_idx.astype(str))
    assert len(recs) == 30
    for uid, by_day in recs.items():
        assert set(by_day) == {str(t) for t in range(162, 178)}
        plays = ev.loc[ev.user_idx == int(uid)]
        for day, models in by_day.items():
            heard = set(plays.loc[plays.day_index <= int(day), "track_idx"])
            assert set(models) == {"popularity", "als"}
            for by_mode in models.values():
                assert set(by_mode) == {"binary", "freq", "freq_recency"}
                for groups in by_mode.values():
                    assert set(groups) == {"fam", "new"}
                    tracks = []
                    for group, items in groups.items():
                        for item in items:
                            assert set(item) == {"track_idx", "score"}
                            assert isinstance(item["track_idx"], int)
                            assert isinstance(item["score"], float) and np.isfinite(item["score"])
                            assert (item["track_idx"] in heard) == (group == "fam")
                            tracks.append(item["track_idx"])
                    assert len(tracks) == len(set(tracks)) == 20

    for mode in cfg["model"]["modes"]:
        suffix = "" if mode == cfg["model"]["mode"] else f"_{mode}"
        table = pd.read_csv(tmp_path / f"metrics_by_day{suffix}.csv")
        assert list(table.columns) == [
            "T",
            "model",
            "group",
            "metric",
            "value",
            "n_users",
            "active_users",
            "fold_in_count",
        ]
        assert len(table) == 256
        assert not table.duplicated(["T", "model", "group", "metric"]).any()
        assert set(table["T"]) == set(range(162, 178))
        assert set(table.model) == {"popularity", "als"}
        assert set(table.group) == {"fam", "new"}
        assert set(table.metric) == {"Recall@10", "NDCG@10", "Recall@20", "NDCG@20"}
        assert table.active_users.eq(36).all()
        assert table.n_users.max() == 36
        assert table.loc[table.n_users > 0, "value"].between(0, 1).all()
        assert table.loc[table.n_users == 0, "value"].isna().all()
        pd.testing.assert_frame_equal(table, metrics[mode], check_exact=False)


def test_official_all_models_16_days_and_handoff(cfg, tmp_path):
    from src.eval.evaluate import evaluate_recommendations
    from src.eval.experiments import als_recommendations
    from src.models.baselines import (
        recommend_popularity,
        recommend_random,
        recommend_repeat,
    )
    from src.pipeline.handoff import load_recommendations
    from src.pipeline.ranking import DEFAULT_MODELS
    from src.pipeline.replay import run_models
    from src.rec.rerank import rerank

    cfg["replay"]["strict_contracts"] = True
    ev = events(
        [(j % 3, j, 140) for j in range(45)] + [(d % 3, d % 45, d) for d in range(162, 185)]
    )
    api = get_backend(strict=True)
    users = [0, 1, 2, 3]
    models = (*DEFAULT_MODELS, "item_knn")
    kw = {"api": api, "embeddings": np.random.default_rng(31).normal(size=(45, 8))}
    first = run_models(ev, models, cfg, users, directory=tmp_path, **kw)
    second = run_models(ev, models, cfg, users, **kw)
    for name in models:
        assert first[name].rank_digests == second[name].rank_digests
        pd.testing.assert_frame_equal(first[name].metrics, second[name].metrics, check_exact=True)
        assert {t for t, v in first[name].timings.items() if v["retrained"]} == (
            {169, 176} if name in ("als", "als_rerank") else set()
        )
    assert len(list(tmp_path.rglob("*.npz"))) == 16 * len(models)

    def read(name, day=162):
        return load_recommendations(tmp_path / "seed42" / name / f"T{day}.npz")

    for day in range(162, 178):
        mixed = read("als_rerank", day)
        for u, items in mixed.items():
            assert len(set(items)) == len(items) == 20
            assert items == rerank(
                read("als", day)["new"][u], read("pure_repeat", day)["fam"][u], 0.5, N=20
            )
    hist = ev.loc[ev.day_index <= 162]
    catalog = np.arange(45)
    assert read("pure_repeat")["fam"] == recommend_repeat(hist, 162, users, 14, 4, 45)
    assert read("recent_popularity")["new"] == recommend_popularity(
        hist, 162, users, 45, valid_items=catalog
    )
    for group in ("new", "fam"):
        assert read("random")[group] == recommend_random(
            hist, 162, users, 45, valid_items=catalog, group=group
        )
    opts = cfg["model"]
    C = api.compute_confidence(
        hist, 162, opts["mode"], opts["alpha"], opts["tau"], opts["eps"], 4, 45
    )
    X, Y, _ = api.train_als(C, opts["f"], opts["lam"], n_iter=opts["n_iter"], seed=42)
    assert read("als") == als_recommendations(
        X, Y, C, users, users, catalog, read("recent_popularity")["new"][3]
    )
    new, fam = api.build_targets(ev, 162, W=7)
    for model in models:
        summary, _ = evaluate_recommendations(
            read(model),
            new,
            fam,
            model=model,
            config_id="unit",
            seed=42,
            split="test",
            T=162,
            n_boot=5,
        )
        metrics = first[model].metrics
        for row in summary.itertuples():
            if row.metric.startswith(("Recall", "NDCG")):
                value = metrics.loc[
                    (metrics["T"] == 162)
                    & (metrics.group == row.group)
                    & (metrics.metric == row.metric),
                    "value",
                ].item()
                assert value == pytest.approx(row.value)


@pytest.mark.parametrize(
    "model,step",
    [
        ("random", "recommend_random"),
        ("pure_repeat", "rank_familiar_from_scores"),
        ("als_rerank", "compute_user_rhos"),
        ("item_knn", "recommend_item_knn"),
        ("recent_popularity", "recommend_popularity"),
    ],
)
def test_missing_additional_real_step_stops_before_data(cfg, model, step):
    cfg["replay"]["strict_contracts"] = True
    cfg["rerank"]["a"] = 10.0
    api = get_backend(strict=True)
    setattr(api, step, None)
    with pytest.raises(RuntimeError, match=step):
        run_replay(pd.DataFrame(), model, cfg, [0], api=api)


@pytest.mark.parametrize(
    "strategy,folds,retrains",
    [("no_update", 0, 0), ("daily_fold_in", 15, 0), ("fold_in_retrain", 15, 2)],
)
def test_update_strategy_and_gram_after_retrain(cfg, strategy, folds, retrains):
    api = get_backend(strict=True)
    old = api.fold_in

    def checked(Y, *args, YtY=None, **kwargs):
        np.testing.assert_allclose(YtY, Y.T @ Y, atol=1e-12)
        return old(Y, *args, YtY=YtY, **kwargs)

    api.fold_in = checked
    ev = events([(i % 4, i, 130) for i in range(33)] + [(0, t % 30, t) for t in range(140, 163)])
    r = run_replay(ev, "als_rerank", cfg, range(4), 140, 155, api=api, strategy=strategy)
    assert sum(t["fold_in"] for t in r.timings.values()) == folds
    assert sum(t["retrained"] for t in r.timings.values()) == retrains
