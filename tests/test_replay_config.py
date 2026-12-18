"""D1 và D2. Mỗi lần chạy CLI dùng thư mục tạm, không đụng dữ liệu thật."""

from functools import partial
from importlib import import_module
from pathlib import Path

import pandas as pd
import pytest
import yaml

from src.common import config
from src.pipeline import replay

cli = import_module("scripts.06_run_replay")


@pytest.fixture
def rank_for_test():
    """Dùng hàm lồng nhau để kiểm tra log lấy __qualname__ đầy đủ."""
    def rank(new_list, fam_list, rho, N):
        return (fam_list + new_list)[:N]

    return rank


def test_default_config_outside_repo(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config.yaml").write_text("seed: -1\n", encoding="utf-8")
    cfg = config.load_config()
    assert config.REPO_ROOT == root
    assert cfg == yaml.safe_load((root / "config.yaml").read_text(encoding="utf-8-sig"))
    assert config.resolve_path("data/../outputs") == root / "outputs"
    assert config.resolve_path(tmp_path / "custom") == tmp_path / "custom"
    cfg["model"]["f"] = -1
    assert config.load_config()["model"]["f"] > 0


def test_custom_config_and_missing_file(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    root.mkdir()
    monkeypatch.setattr(config, "REPO_ROOT", root)
    monkeypatch.chdir(tmp_path)
    path = root / "custom.yaml"
    path.write_text("seed: 73\n", encoding="utf-8-sig")
    for arg in ("custom.yaml", Path("custom.yaml"), path, str(path)):
        assert config.load_config(arg) == {"seed": 73}
    with pytest.raises(FileNotFoundError) as error:
        config.load_config("missing.yaml")
    assert str(root / "missing.yaml") in str(error.value)
    path.write_text("- invalid\n", encoding="utf-8")
    with pytest.raises(ValueError, match="custom.yaml"):
        config.load_config(path)


@pytest.fixture
def project(tmp_path, monkeypatch):
    cfg = config.load_config()
    cfg["paths"].update(processed="data/processed", outputs="outputs", results="results")
    cfg["model"].update(f=3, n_iter=1, modes=[cfg["model"]["mode"]])
    cfg["replay"].update(replay_start=162, replay_end=163, strict_contracts=False)
    cfg["demo"].update(per_group=1, min_events=2, min_active_days=2)
    root = tmp_path / "repo"
    root.mkdir()
    (root / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    monkeypatch.setattr(config, "REPO_ROOT", root)
    monkeypatch.setattr(cli, "ROOT", root)
    monkeypatch.chdir(tmp_path)
    return root


@pytest.mark.parametrize("flag", ["--strict", "--official", "yaml"])
def test_official_rejects_all_missing_steps_before_io(project, monkeypatch, flag):
    if flag == "yaml":
        cfg = config.load_config()
        cfg["replay"]["strict_contracts"] = True
        (project / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")

    monkeypatch.setattr(cli, "resolve", lambda module, name: None)
    monkeypatch.setattr(replay, "resolve", lambda module, name: None)

    def unexpected_call(*args, **kwargs):
        pytest.fail("Không được đọc dữ liệu, chạy mô hình hay xuất báo cáo")

    monkeypatch.setattr(pd, "read_parquet", unexpected_call)
    for name in ("load_checkpoint", "make_demo_data", "save_demo_data"):
        monkeypatch.setattr(cli, name, unexpected_call)
    with pytest.raises(RuntimeError) as error:
        cli.main([] if flag == "yaml" else [flag])

    outputs = project / "outputs"
    log = outputs / "replay.log"
    assert list(outputs.iterdir()) == [log]
    assert not (project / "results").exists()
    text = log.read_text(encoding="utf-8")
    assert str(error.value) in text
    assert "load_events" in str(error.value)
    assert (
        "load_events -> scripts.06_run_replay._local_load_events (FALLBACK: _local_load_events)"
        in text
    )
    assert text.count(" (FALLBACK: ") == 10
    for name, (module, local) in replay.CONTRACTS.items():
        assert f"{module}.{name}" in str(error.value)
        qualified = f"{local.__module__}.{local.__qualname__}"
        assert f"{name} -> {qualified} (FALLBACK: {local.__name__})" in text


@pytest.mark.parametrize(
    "flag, absent, missing",
    [
        ("--strict", {"src.data.io", "src.common.io"}, ["load_events"]),
        ("--official", {"src.models.als"}, ["train_als", "fold_in", "score_users"]),
    ],
)
def test_only_missing_module_blocks_replay_and_preserves_reports(
    project, monkeypatch, rank_for_test, flag, absent, missing
):
    def import_without_module(name):
        if name in absent:
            raise ModuleNotFoundError(f"No module named '{name}'", name=name)
        return import_module(name)

    monkeypatch.setattr(replay, "import_module", import_without_module)
    monkeypatch.setattr(import_module("src.rec.rerank"), "rerank", rank_for_test, raising=False)
    outputs = project / "outputs"
    outputs.mkdir()
    report = outputs / "metrics_by_day.csv"
    report.write_bytes(b"previous run\n")

    with pytest.raises(RuntimeError) as error:
        cli.main([flag])

    log = (outputs / "replay.log").read_text(encoding="utf-8")
    assert log.count(" (REAL)") == 10 - len(missing)
    assert log.count(" (FALLBACK: ") == len(missing)
    for step in missing:
        assert step in str(error.value)
        assert any(
            f" {step} -> " in line and "(FALLBACK: _local_" in line
            for line in log.splitlines()
        )
    assert report.read_bytes() == b"previous run\n"
    assert {p.name for p in outputs.iterdir()} == {"replay.log", report.name}
    assert not (project / "results").exists()


def test_official_detects_reexported_local_function(project, monkeypatch):
    monkeypatch.setattr("src.models.als.train_als", partial(replay._local_train))
    with pytest.raises(RuntimeError, match=r"src\.models\.als\.train_als"):
        cli.main(["--official"])
    log = (project / "outputs/replay.log").read_text(encoding="utf-8")
    assert "train_als -> src.pipeline.replay._local_train (FALLBACK: _local_train)" in log


def test_strict_rejects_injected_local_backend():
    cfg = config.load_config()
    cfg["replay"]["strict_contracts"] = True
    api = replay.get_backend(local_only=True)
    with pytest.raises(RuntimeError, match="compute_confidence"):
        replay.run_replay(pd.DataFrame(), "als", cfg, [0], api=api)


def test_replay_logs_selected_functions_and_reuses_loader(
    project, monkeypatch, capsys, rank_for_test
):
    directory = project / "data/processed"
    directory.mkdir(parents=True)
    for split, day in (("train", 140), ("val", 162), ("test", 163)):
        pd.DataFrame({
            "user_idx": [0, 1, 2],
            "track_idx": [0, 1, 2],
            "day_index": day,
            "ts": day * 86400,
            "session_id": [1, 2, 3],
        }).to_parquet(directory / f"events_{split}.parquet", index=False)

    # Cố định hai trường hợp, kể cả sau khi nhóm bổ sung rerank thật.
    ranking = import_module("src.rec.rerank")
    monkeypatch.setattr(ranking, "rerank", None, raising=False)
    cli.main([])
    outputs = project / "outputs"
    log = outputs / "replay.log"
    first = log.read_text(encoding="utf-8")
    fallback = "rerank -> src.pipeline.replay._local_rerank (FALLBACK: _local_rerank)"
    assert fallback in first
    assert fallback in capsys.readouterr().err
    assert pd.read_parquet(outputs / "demo_history.parquet").uses_reference.all()

    monkeypatch.setattr(ranking, "rerank", rank_for_test)
    cli.main(["--official", "--config", "config.yaml"])
    second = log.read_text(encoding="utf-8")[len(first):]
    terminal = capsys.readouterr().err
    expected = {
        "load_events": "src.common.io.load_events",
        "compute_confidence": "src.models.confidence.compute_confidence",
        "train_als": "src.models.als.train_als",
        "fold_in": "src.models.als.fold_in",
        "score_users": "src.models.als.score_users",
        "popularity_scores": "src.models.baselines.popularity_scores",
        "repeat_scores": "src.models.baselines.repeat_scores",
        "rerank": f"{rank_for_test.__module__}.{rank_for_test.__qualname__}",
        "build_targets": "src.eval.targets.build_targets",
        "evaluate": "src.eval.metrics.evaluate",
    }
    assert second.count(" (REAL)") == 10
    assert "FALLBACK" not in second
    for name, qualified in expected.items():
        entry = f"{name} -> {qualified} (REAL)"
        assert second.count(entry) == terminal.count(entry) == 1
    assert not pd.read_parquet(outputs / "demo_history.parquet").uses_reference.any()
    assert (outputs / "metrics_by_day.csv").is_file()
