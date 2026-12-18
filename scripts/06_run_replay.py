"""Chạy Daily Replay. Dùng --strict hoặc --official để cấm hàm dự phòng."""

from __future__ import annotations

import argparse
import inspect
import json
import logging
import sys
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.config import REPO_ROOT as ROOT
from src.common.config import load_config, resolve_path
from src.pipeline.make_demo_data import make_demo_data, save_demo_data
from src.pipeline.replay import function_info, get_backend, resolve

LOG = logging.getLogger("src.pipeline")


@contextmanager
def _replay_logging(outputs):
    """Ghi cả log của các mô-đun pipeline, đóng tệp cả khi kiểm tra thất bại."""
    outputs.mkdir(parents=True, exist_ok=True)
    handlers = (
        logging.StreamHandler(),
        logging.FileHandler(outputs / "replay.log", encoding="utf-8"),
    )
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    old_level, old_propagate = LOG.level, LOG.propagate
    try:
        LOG.setLevel(logging.INFO)
        LOG.propagate = False
        for handler in handlers:
            handler.setFormatter(formatter)
            LOG.addHandler(handler)
        yield
    finally:
        for handler in handlers:
            LOG.removeHandler(handler)
            handler.close()
        LOG.setLevel(old_level)
        LOG.propagate = old_propagate


def _local_load_events(split, *, processed_dir):
    return pd.read_parquet(processed_dir / f"events_{split}.parquet")


def _processed_dir(cfg):
    return resolve_path(ROOT / cfg["paths"]["processed"])


def _event_loader(processed, strict):
    """Giữ hợp đồng một đối số nếu đường dẫn khớp cấu hình mặc định của A."""
    for module in ("src.data.io", "src.common.io"):
        loader = resolve(module, "load_events")
        if not callable(loader) or function_info(loader)[1]:
            continue
        # Chỉ kiểm tra chữ ký. Lỗi bên trong loader phải được báo nguyên vẹn.
        signature = inspect.signature(loader)
        try:
            signature.bind("train", processed_dir=processed)
        except TypeError:
            try:
                signature.bind("train")
            except TypeError:
                continue
            default_path = ROOT / "config.yaml"
            settings = load_config(default_path) if default_path.is_file() else {}
            default = settings.get("paths", {}).get("processed", "data/processed")
            if processed != resolve_path(ROOT / default):
                continue
            return loader
        return partial(loader, processed_dir=processed)

    if strict:
        raise ImportError(f"Thiếu load_events của A hỗ trợ processed_dir={processed}")
    return partial(_local_load_events, processed_dir=processed)


def read_events(cfg, strict):
    """Giữ giao diện đọc độc lập và lỗi ImportError khi thiếu loader của A."""
    return _read_splits(cfg, _event_loader(_processed_dir(cfg), strict))


def _read_splits(cfg, load_events):
    frames = []
    bounds = cfg["time"]
    for split, lo, hi in (
        ("train", 1, bounds["train_end"]),
        ("val", bounds["train_end"] + 1, bounds["val_end"]),
        ("test", bounds["val_end"] + 1, bounds["test_end"]),
    ):
        frame = load_events(split)
        required = {"user_idx", "track_idx", "day_index", "ts", "session_id"}
        missing = required.difference(frame.columns)
        if missing:
            raise ValueError(f"Thiếu cột ở {split}: {sorted(missing)}")
        for col in ("user_idx", "track_idx", "day_index"):
            if (
                not pd.api.types.is_integer_dtype(frame[col])
                or frame[col].isna().any()
                or (frame[col] < 0).any()
            ):
                raise ValueError(f"{split}.{col} phải là số nguyên không âm, không thiếu")
        if not frame.day_index.between(lo, hi).all():
            raise ValueError(f"{split} chứa ngày ngoài khoảng {lo}..{hi}")
        frames.append(frame)
        LOG.info("%s: %d lượt nghe", split, len(frame))
    # dev là tập con, không nối vào train/val/test để tránh đếm hai lần.
    return pd.concat(frames, ignore_index=True)


def load_checkpoint(cfg, declared_day=None):
    """Chỉ dùng X,Y khi biết đúng mốc train. Không đoán từ tên als_final."""
    path = resolve_path(cfg["paths"]["checkpoint"])
    start = cfg["replay"]["replay_start"]
    if not path.is_file():
        LOG.warning("Không có %s. Huấn luyện ALS từ lịch sử đến T=%d.", path, start)
        return None
    with np.load(path, allow_pickle=False) as raw:
        meta = json.loads(str(raw["meta_json"].item())) if "meta_json" in raw else {}
        keys = ("trained_until", "trained_through", "cutoff_day", "T", "train_end")
        cutoff = next((int(meta[key]) for key in keys if key in meta), None)
        if cutoff is None:
            cutoff = next((int(raw[k].item()) for k in keys if k in raw), declared_day)
        if cutoff != start:
            LOG.warning(
                "Checkpoint có mốc %s, cần %d. Huấn luyện lại từ lịch sử an toàn.", cutoff, start
            )
            return None
        mode = meta.get("mode", meta.get("weight_mode", cfg["model"]["mode"]))
        if mode != cfg["model"]["mode"]:
            LOG.warning("Checkpoint mode=%s khác mode chính. Huấn luyện lại.", mode)
            return None
        X, Y = raw["X"], raw["Y"]
        if X.ndim != 2 or Y.ndim != 2 or X.shape[1] != Y.shape[1]:
            raise ValueError("Checkpoint X,Y sai kích thước")
        if X.shape[1] != cfg["model"]["f"]:
            LOG.warning("Sử dụng f=%d từ checkpoint cho mode %s.", X.shape[1], mode)
        LOG.info("Dùng %s T=%d mode=%s X=%s Y=%s", path, start, mode, X.shape, Y.shape)
        return {"X": X, "Y": Y}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Daily replay và dữ liệu trình diễn offline")
    parser.add_argument("--config", type=Path, help="Tệp YAML, tính từ thư mục gốc dự án")
    parser.add_argument(
        "--retrain",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Bật hoặc tắt warm-start định kỳ",
    )
    parser.add_argument(
        "--strict",
        "--official",
        action="store_true",
        help="Dừng nếu thiếu hàm A/B/C, không dùng bản tham chiếu của D",
    )
    parser.add_argument(
        "--checkpoint-day",
        type=int,
        help="Mốc huấn luyện đã được B xác nhận, chỉ dùng khi NPZ thiếu mốc",
    )
    args = parser.parse_args(argv)
    started = perf_counter()
    cfg = load_config(args.config)
    outputs = resolve_path(cfg["paths"]["outputs"])
    if args.retrain is not None:
        cfg["replay"]["retrain"] = args.retrain
    strict = args.strict or cfg["replay"].get("strict_contracts", False)
    cfg["replay"]["strict_contracts"] = strict
    with _replay_logging(outputs):
        LOG.info(
            "Bắt đầu replay seed=%s retrain=%s strict=%s",
            cfg["seed"], cfg["replay"]["retrain"], strict,
        )
        # Chọn loader trước, kiểm tra cả 10 hàm cùng lúc, rồi dùng đúng hàm đã ghi log.
        loader = _event_loader(_processed_dir(cfg), strict=False)
        api = get_backend(strict=strict, load_events=loader)
        ev = _read_splits(cfg, api.load_events)
        checkpoint = load_checkpoint(cfg, args.checkpoint_day)
        samples, history, metrics = make_demo_data(ev, cfg, api, checkpoint=checkpoint)
        resolve_path(cfg["paths"]["results"]).mkdir(exist_ok=True, parents=True)
        save_demo_data(samples, history, metrics, outputs, cfg["model"]["mode"])
        LOG.info("Hoàn tất sau %.2fs", perf_counter() - started)


if __name__ == "__main__":
    main()
