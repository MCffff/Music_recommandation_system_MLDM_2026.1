"""Giới hạn thời gian của đầu vào, gợi ý và nhãn trong Daily Replay."""

from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from src.pipeline.replay import get_backend, run_replay


@pytest.fixture
def cfg():
    path = Path(__file__).resolve().parents[1] / "config.yaml"
    settings = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    settings["model"].update(f=4, n_iter=2)
    settings["replay"]["retrain"] = True
    return settings


def events(rows):
    frame = pd.DataFrame(rows, columns=["user_idx", "track_idx", "day_index"])
    frame["ts"] = frame.day_index * 86400 + np.arange(len(frame))
    frame["session_id"] = np.arange(len(frame))
    return frame


@pytest.mark.parametrize("model", ["popularity", "als"])
def test_future_plays_change_targets_but_not_recommendations(cfg, model):
    # Cả hai lần đều đi qua mốc retrain 169. Bài 999 chưa có trong danh mục.
    past = [(i % 3, i, 150) for i in range(30)]
    past += [(0, 0, day) for day in range(162, 171)]
    future = [(0, 999, day) for day in range(171, 178)] + [(1, 1, 171)] * 50
    api = get_backend(local_only=True)
    first = run_replay(events(past), model, cfg, range(3), T_end=170, api=api)
    second = run_replay(events(past + future), model, cfg, range(3), T_end=170, api=api)
    assert first.demo == second.demo
    # Kiểm tra đối chứng: thay đổi phải thực sự tác động đến nhãn.
    assert first.metrics.loc[first.metrics["T"] == 170, "n_users"].sum() == 0
    assert second.metrics.loc[second.metrics["T"] == 170, "n_users"].sum() > 0


def test_prediction_inputs_and_deferred_evaluation(cfg, monkeypatch):
    ev = events([(day % 3, day % 13, day) for day in range(140, 185)])
    api = get_backend(local_only=True)
    days = list(range(162, 178))
    observed = {"compute_confidence": [], "popularity_scores": [], "repeat_scores": []}

    def guard(name, original):
        def checked(history, T, *args, **kwargs):
            pd.testing.assert_frame_equal(
                history.reset_index(drop=True), ev.loc[ev.day_index <= T].reset_index(drop=True)
            )
            observed[name].append(T)
            return original(history, T, *args, **kwargs)

        return checked

    for name in observed:
        monkeypatch.setattr(api, name, guard(name, getattr(api, name)))

    build = api.build_targets
    evaluated = []

    def checked_targets(window, T, W):
        assert all(seen == days for seen in observed.values())
        assert W == 7
        assert window.day_index.max() == T + W
        evaluated.append(T)
        return build(window, T, W=W)

    monkeypatch.setattr(api, "build_targets", checked_targets)
    run_replay(ev, "als", cfg, range(3), api=api)
    assert evaluated == days


def test_target_window_open_left_closed_right(cfg):
    # Với user 0, bài 11 là bài quen, 12 là bài mới, 13 ở ngoài cửa sổ.
    ev = events([(0, 11, 162), (1, 12, 162), (0, 11, 163), (0, 12, 169), (0, 13, 170)])
    result = run_replay(ev, "popularity", cfg, [0], T_end=162, api=get_backend(local_only=True))
    values = result.metrics.set_index(["group", "metric"]).value
    assert values["fam", "Recall@20"] == 1
    assert values["new", "Recall@20"] == 1
    assert values["new", "NDCG@20"] == pytest.approx(1 / np.log2(3))
    assert result.demo[162][0]["fam"] == [{"track_idx": 11, "score": 1.0}]
    assert result.demo[162][0]["new"] == [{"track_idx": 12, "score": 1.0}]


@pytest.mark.parametrize("day", [None, 140, 162, 184])
def test_checkpoint_must_match_initial_day(cfg, tmp_path, day):
    cli = import_module("scripts.06_run_replay")
    path = tmp_path / "als_final.npz"
    cfg["paths"]["checkpoint"] = str(path)
    metadata = {} if day is None else {"T": day}
    np.savez(path, X=np.ones((3, 4)), Y=np.ones((12, 4)), **metadata)
    assert (cli.load_checkpoint(cfg) is not None) == (day == 162)
    # Một cờ CLI không được phép ghi đè mốc đã lưu trong tệp.
    assert (cli.load_checkpoint(cfg, declared_day=162) is not None) == (day in (None, 162))


def test_reject_truncated_test_window(cfg):
    with pytest.raises(ValueError, match="test_end"):
        run_replay(
            events([(0, 0, 162)]), "als", cfg, [0], T_end=178, api=get_backend(local_only=True)
        )
