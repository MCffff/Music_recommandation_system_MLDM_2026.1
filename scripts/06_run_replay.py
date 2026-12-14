"""Từ thư mục gốc: python scripts/06_run_replay.py [--retrain] [--strict]."""

from __future__ import annotations

import argparse
import inspect
import json
import logging
import sys
from functools import partial
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.make_demo_data import make_demo_data, save_demo_data
from src.pipeline.replay import get_backend, resolve

LOG = logging.getLogger("daily_replay")


def _event_loader(processed, strict):
    """Giữ hợp đồng một đối số nếu đường dẫn khớp cấu hình mặc định của A."""
    for module in ("src.data.io", "src.common.io"):
        loader = resolve(module, "load_events")
        if loader is None:
            continue
        # Chỉ kiểm tra chữ ký. Lỗi bên trong loader phải được báo nguyên vẹn.
        try:
            inspect.signature(loader).bind("train", processed_dir=processed)
        except TypeError:
            default_path = ROOT / "config.yaml"
            default = "data/processed"
            if default_path.is_file():
                settings = yaml.safe_load(default_path.read_text(encoding="utf-8-sig")) or {}
                default = settings.get("paths", {}).get("processed", default)
            if processed != (ROOT / default).resolve():
                continue
        else:
            loader = partial(loader, processed_dir=processed)
        LOG.info("Dùng %s.load_events, thư mục %s", module, processed)
        return loader

    if strict:
        raise ImportError(f"Thiếu load_events của A hỗ trợ processed_dir={processed}")
    LOG.warning("Không có load_events phù hợp. Đọc Parquet trực tiếp từ %s", processed)

    def read_split(split):
        return pd.read_parquet(processed / f"events_{split}.parquet")

    return read_split


def read_events(cfg, strict):
    processed = (ROOT / cfg["paths"]["processed"]).resolve()
    load_events = _event_loader(processed, strict)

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
    path = ROOT / cfg["paths"]["checkpoint"]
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


def main():
    parser = argparse.ArgumentParser(description="Daily replay và dữ liệu trình diễn offline")
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    parser.add_argument(
        "--retrain",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Bật hoặc tắt warm-start định kỳ",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Dừng nếu thiếu hàm A/B/C, không dùng bản tham chiếu của D",
    )
    parser.add_argument(
        "--checkpoint-day",
        type=int,
        help="Mốc huấn luyện đã được B xác nhận, chỉ dùng khi NPZ thiếu mốc",
    )
    args = parser.parse_args()
    started = perf_counter()
    with args.config.open(encoding="utf-8-sig") as stream:
        cfg = yaml.safe_load(stream)
    outputs = ROOT / cfg["paths"]["outputs"]
    outputs.mkdir(exist_ok=True, parents=True)
    (ROOT / cfg["paths"]["results"]).mkdir(exist_ok=True, parents=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(outputs / "replay.log", encoding="utf-8"),
        ],
    )
    if args.retrain is not None:
        cfg["replay"]["retrain"] = args.retrain
    strict = args.strict or cfg["replay"]["strict_contracts"]
    LOG.info(
        "Bắt đầu replay seed=%s retrain=%s strict=%s", cfg["seed"], cfg["replay"]["retrain"], strict
    )
    api = get_backend(strict=strict)
    ev = read_events(cfg, strict)
    checkpoint = load_checkpoint(cfg, args.checkpoint_day)
    samples, history, metrics = make_demo_data(ev, cfg, api, checkpoint=checkpoint)
    save_demo_data(samples, history, metrics, outputs, cfg["model"]["mode"])
    LOG.info("Hoàn tất sau %.2fs", perf_counter() - started)


if __name__ == "__main__":
    main()
