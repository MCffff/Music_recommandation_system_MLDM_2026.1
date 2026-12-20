"""Chạy Daily Replay. Dùng --strict hoặc --official để cấm hàm dự phòng."""

from __future__ import annotations

import argparse
import inspect
import logging
import sys
import zlib
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import uuid4
from zipfile import BadZipFile

import numpy as np
import pandas as pd

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.config import REPO_ROOT as ROOT
from src.common.config import load_config, resolve_path
from src.pipeline.checkpoint import check_history_coverage, validate_checkpoint
from src.pipeline.make_demo_data import make_demo_data, save_demo_data
from src.pipeline.replay import function_info, get_backend, resolve
from src.pipeline.replay_audit import (
    EVENT_COLUMNS,
    MAIN_SPLITS,
    RuntimeLog,
    inspect_parquet,
    split_bounds,
    verify_dev,
)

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
    except Exception:
        LOG.exception("Replay dừng do lỗi")
        raise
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
    """Ưu tiên loader nhận processed_dir. Chỉ dùng mặc định khi đúng thư mục đã chọn."""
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


def read_events(cfg, strict, split="main"):
    """Giữ giao diện đọc độc lập và lỗi ImportError khi thiếu loader của A."""
    return _read_splits(cfg, _event_loader(_processed_dir(cfg), strict), split)


def _read_splits(cfg, load_events, sample="main"):
    frames = []
    bounds = split_bounds(cfg)
    if sample not in ("main", "dev"):
        raise ValueError("Chọn mẫu dev hoặc main")
    for split in ("dev",) if sample == "dev" else MAIN_SPLITS:
        lo, hi = bounds[split]
        frame = load_events(split)
        required = set(EVENT_COLUMNS)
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
        LOG.info(
            "%s: %d lượt nghe | day_index=%s..%s",
            split,
            len(frame),
            frame.day_index.min(),
            frame.day_index.max(),
        )
    # dev là tập con, không nối vào train/val/test để tránh đếm hai lần.
    if not any(len(frame) for frame in frames):
        raise ValueError(f"Mẫu {sample} trống")
    return frames[0] if sample == "dev" else pd.concat(frames, ignore_index=True)


def load_checkpoint(cfg, declared_day=None, *, events=None):
    """Dùng checkpoint đầy đủ cho replay. Vẫn hỗ trợ đọc riêng định dạng cũ."""
    path = resolve_path(cfg["paths"]["checkpoint"])
    start = cfg["replay"]["replay_start"]
    if not path.is_file():
        LOG.warning("Không có %s. Huấn luyện ALS từ lịch sử đến T=%d.", path, start)
        return None
    try:
        with np.load(path, allow_pickle=False) as raw:
            checkpoint = validate_checkpoint(
                raw,
                cfg,
                start,
                cfg["model"]["mode"],
                declared_day=declared_day,
                require_full=events is not None or cfg["replay"].get("strict_contracts", False),
            )
    except (
        OSError,
        EOFError,
        BadZipFile,
        zlib.error,
        KeyError,
        TypeError,
        ValueError,
        OverflowError,
    ) as exc:
        LOG.warning("Bỏ qua checkpoint %s (%s). Huấn luyện lại đến T=%d.", path, exc, start)
        return None
    if events is not None:
        try:
            check_history_coverage(checkpoint, events, start)
        except ValueError as exc:
            LOG.warning("Bỏ qua checkpoint %s (%s). Huấn luyện lại đến T=%d.", path, exc, start)
            return None
    LOG.info(
        "Đã đọc %s metadata=%s X=%s Y=%s",
        path,
        checkpoint["meta"],
        checkpoint["X"].shape,
        checkpoint["Y"].shape,
    )
    return checkpoint


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        if callable(getattr(stream, "reconfigure", None)):
            stream.reconfigure(encoding="utf-8", errors="replace")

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
    parser.add_argument("--inspect", action="store_true", help="Kiểm tra bốn tệp Parquet rồi dừng")
    parser.add_argument("--split", choices=("dev", "main"), default="main")
    parser.add_argument(
        "--model",
        choices=("popularity", "als"),
        default="als",
        help="als luôn kèm popularity để đối chiếu",
    )
    parser.add_argument("--all-modes", action="store_true", help="Chạy mọi mode ALS trong YAML")
    parser.add_argument(
        "--demo-users", type=int, metavar="20..50", help="Mặc định 3 × demo.per_group"
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Kiểm tra tái lập và chống rò rỉ ngay trên dev, seed=42",
    )
    parser.add_argument("--check-day", type=int, help="T để chèn sự kiện ở T+1, mặc định ngày đầu")
    parser.add_argument(
        "--live-cache",
        action="store_true",
        help="Lưu các mốc ALS riêng cho nút tính một ngày của Streamlit",
    )
    parser.add_argument(
        "--rerank-mode",
        choices=("fixed", "personalized"),
        default=None,
        help="Chế độ tỷ lệ bài quen khi rerank (ghi đè rerank.mode trong YAML)",
    )
    parser.add_argument(
        "--rho",
        type=float,
        default=None,
        help="Tỷ lệ bài quen cố định trong [0, 1] (ghi đè rerank.rho trong YAML)",
    )
    parser.add_argument(
        "--rerank-a",
        type=float,
        default=None,
        help="Hệ số co a >= 0 cho chế độ rerank personalized (ghi đè rerank.a trong YAML)",
    )
    args = parser.parse_args(argv)
    started = perf_counter()
    cfg = load_config(args.config)
    outputs = resolve_path(cfg["paths"]["outputs"])
    if args.retrain is not None:
        cfg["replay"]["retrain"] = args.retrain
    if args.rerank_mode is not None:
        cfg["rerank"]["mode"] = args.rerank_mode
    if args.rho is not None:
        cfg["rerank"]["rho"] = args.rho
    if args.rerank_a is not None:
        cfg["rerank"]["a"] = args.rerank_a
    strict = args.strict or cfg["replay"].get("strict_contracts", False)
    cfg["replay"]["strict_contracts"] = strict
    with _replay_logging(outputs):
        LOG.info(
            "Bắt đầu replay seed=%s retrain=%s strict=%s",
            cfg["seed"],
            cfg["replay"]["retrain"],
            strict,
        )
        # Chọn loader trước, kiểm tra cả 10 hàm cùng lúc, rồi dùng đúng hàm đã ghi log.
        loader = _event_loader(_processed_dir(cfg), strict=False)
        api = get_backend(strict=strict, load_events=loader)
        directory = _processed_dir(cfg)
        if args.inspect:
            inspect_parquet(directory, cfg)
            return
        unexpected = [s for s in api.reference_functions if s != "src.rec.rerank.rerank"]
        if unexpected:
            raise RuntimeError("Chỉ cho phép dự phòng rerank, đang thiếu " + ", ".join(unexpected))
        replay = cfg["replay"]
        check_day = args.check_day if args.check_day is not None else replay["replay_start"]
        if args.verify and (args.split != "dev" or cfg["seed"] != 42):
            raise ValueError("--verify yêu cầu --split dev và seed=42 trong YAML")
        if not replay["replay_start"] <= check_day <= replay["replay_end"]:
            raise ValueError("--check-day ngoài khoảng replay")
        if args.demo_users is not None and not 20 <= args.demo_users <= 50:
            raise ValueError("--demo-users phải nằm trong 20..50")
        ev = _read_splits(cfg, api.load_events, args.split)
        include_als = args.model == "als"
        primary = cfg["model"]["mode"]
        modes = cfg["model"]["modes"] if args.all_modes and include_als else [primary]
        run_id = uuid4().hex
        LOG.info("run=%s split=%s model=%s modes=%s", run_id, args.split, args.model, modes)
        runtime = RuntimeLog(outputs, directory, cfg, args.split, len(ev), api, run_id)

        def record(model, mode, result):
            runtime.record(model, mode, result)
            if args.verify:
                verify_dev(ev, cfg, api, model, mode, result, check_day, runtime)

        checkpoint = None
        if include_als and args.split == "main":
            checkpoint = load_checkpoint(cfg, args.checkpoint_day, events=ev)
        if include_als and checkpoint is None:
            LOG.info(
                "Train ALS tạm trên %s đến hết T=%d, không ghi đè als_final.npz",
                args.split,
                replay["replay_start"],
            )
        live = args.live_cache and include_als
        label = f"{args.split}_{args.model}"
        if include_als and replay["retrain"]:
            label += "_retrain"
        manifest = {
            "run_id": run_id,
            "label": label,
            "split": args.split,
            "modes": list(modes),
            "models": ["popularity", "als"] if include_als else ["popularity"],
            "primary": primary,
            "start": replay["replay_start"],
            "end": replay["replay_end"],
            "W": cfg["eval"]["W"],
            "K_list": cfg["eval"]["K_list"],
            "seed": cfg["seed"],
            "references": list(api.reference_functions),
            "live_cache": live,
            "retrain": replay["retrain"],
            "parameters": {
                "model": cfg["model"],
                "rho": cfg["rerank"]["rho"],
                "N": cfg["eval"]["N"],
                "popularity_days": replay["popularity_days"],
                "score_memory_mb": replay["score_memory_mb"],
            },
        }
        if cfg["rerank"].get("mode") == "personalized":
            manifest["parameters"]["rerank_mode"] = "personalized"
            manifest["parameters"]["rerank_a"] = cfg["rerank"].get("a")

        if include_als:
            manifest["als_initialization"] = {
                mode: "checkpoint" if mode == primary and checkpoint is not None else "train"
                for mode in modes
            }
            if checkpoint is not None:
                manifest["checkpoint_meta"] = checkpoint["meta"]

        # Nếu chấm điểm hoặc kiểm tra thất bại, demo đã xuất vẫn dùng được.
        with TemporaryDirectory(dir=outputs) as tmp:

            def save_anchor(day, mode, X, Y):
                path = Path(tmp) / f"{mode}_{day}.npz"
                np.savez(path, X=X, Y=Y, run_id=run_id, day=day, mode=mode)

            samples, history, metrics = make_demo_data(
                ev,
                cfg,
                api,
                checkpoint=checkpoint,
                include_als=include_als,
                modes=modes,
                count=args.demo_users,
                split=args.split,
                on_result=record,
                on_fit=save_anchor if live else None,
            )
            save_demo_data(
                samples,
                history,
                metrics,
                outputs,
                primary,
                manifest=manifest,
                live_dir=Path(tmp) if live else None,
            )
        elapsed = perf_counter() - started
        runtime.finish(elapsed)
        LOG.info(
            "Hoàn tất sau %.2fs | replay %.2fs | kiểm tra %.2fs",
            elapsed,
            runtime.replay_s,
            runtime.check_s,
        )


if __name__ == "__main__":
    main()
