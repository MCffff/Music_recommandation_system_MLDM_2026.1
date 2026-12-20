"""Kiểm tra checkpoint ALS của script 04 trước khi dùng cho Daily Replay."""

from __future__ import annotations

import json
from collections.abc import Mapping
from math import isclose

import numpy as np

_ALIASES = {
    "T": ("T", "trained_until", "trained_through", "cutoff_day", "train_end"),
    "split": ("split", "sample"),
    "mode": ("mode", "weight_mode"),
}
_PARAMETERS = ("f", "lam", "alpha", "tau", "eps", "n_iter")


def _fields(data):
    """Đọc cả NPZ, dict từ io.load_model và dict do người gọi truyền trực tiếp."""
    sources = [data]
    if "meta_json" in data:
        sources.append(json.loads(np.asarray(data["meta_json"]).item()))
    if "meta" in data:
        sources.append(data["meta"])
    for source in sources:
        if not isinstance(source, Mapping):
            raise TypeError("Metadata checkpoint phải là một đối tượng JSON")
        for name in (*_ALIASES, *_PARAMETERS, "seed"):
            for key in _ALIASES.get(name, (name,)):
                if key in source:
                    value = np.asarray(source[key]).item()
                    if isinstance(value, bytes):
                        value = value.decode("utf-8")
                    yield name, value


def validate_checkpoint(data, cfg, start, mode, *, declared_day=None, require_full=False):
    """Đối chiếu mọi giá trị đã khai báo, kể cả khi NPZ và JSON cùng ghi một khóa.

    Tệp cũ chỉ có mốc ngày vẫn đọc được để kiểm tra độc lập. Khi CLI chạy replay,
    cần đủ thông tin huấn luyện. Chỉ suy ra f từ kích thước thực của X và Y.
    """
    expected = {key: cfg["model"][key] for key in _PARAMETERS}
    expected.update(seed=cfg["seed"], mode=mode, T=start)
    # Script 04 lọc <= T sau khi nạp split. Với train, dữ liệu dừng ở train_end
    # kể cả khi người chạy truyền --T bằng ngày cuối của val.
    allowed_splits = {"all", "main"}
    if start <= cfg["time"]["val_end"]:
        allowed_splits.add("train+val")
    if start <= cfg["time"]["train_end"]:
        allowed_splits.add("train")

    meta = {}
    for name, value in _fields(data):
        if name == "split":
            if not isinstance(value, str) or value not in allowed_splits:
                raise ValueError(f"split={value!r} không phù hợp với mẫu chính tại T={start}")
        elif name == "mode":
            if value != mode:
                raise ValueError(f"mode={value!r}, cần {mode}")
        else:
            target = expected[name]
            if isinstance(value, bool) or not isinstance(value, (int, float, str)):
                raise ValueError(f"{name} không hợp lệ")
            # Không ép int trước khi so sánh vì 162.5 không phải ngày 162.
            number = float(value)
            if name in ("T", "seed", "n_iter", "f"):
                matches = number == target
            else:
                matches = isclose(number, target, rel_tol=1e-7)
            if not matches:
                raise ValueError(f"{name}={value!r}, cần {target}")
            value = target
        meta[name] = value

    if "T" not in meta:
        if declared_day != start:
            raise ValueError(f"Thiếu mốc huấn luyện được xác nhận tại T={start}")
        meta["T"] = start
    if require_full:
        missing = (set(expected) | {"split"}) - {"f"} - meta.keys()
        if missing:
            raise ValueError("Thiếu metadata " + ", ".join(sorted(missing)))

    factors = {}
    for name in ("X", "Y"):
        matrix = np.asarray(data[name])
        if matrix.ndim != 2 or not len(matrix) or matrix.shape[1] != expected["f"]:
            raise ValueError(f"{name} có shape={matrix.shape}, cần ma trận có f={expected['f']}")
        if matrix.dtype.kind not in "iuf" or not np.isfinite(matrix).all():
            raise ValueError(f"{name} phải chứa số thực hữu hạn")
        factors[name] = matrix
    meta["f"] = expected["f"]
    return {**factors, "meta": meta}


def check_history_coverage(checkpoint, events, start):
    """Không cho phép đệm 0 để che hàng thiếu của user hoặc bài đã có tại T đầu."""
    observed = events["day_index"].to_numpy() <= start
    for column, name in (("user_idx", "X"), ("track_idx", "Y")):
        largest = np.max(events[column].to_numpy(), where=observed, initial=0)
        if largest >= len(checkpoint[name]):
            raise ValueError(f"{name} thiếu hàng cho {column}={largest} tại T={start}")


def seed_path(cfg):
    """Không tự dùng lại als_final.npz thiếu seed."""
    from src.common.config import resolve_path

    return resolve_path(cfg["paths"]["checkpoint"]).with_name(f"als_final_seed{cfg['seed']}.npz")


def read_seed(cfg, history, shape):
    """Chỉ nhận đủ siêu tham số và kích thước id_maps của mẫu chính."""
    import zlib
    from zipfile import BadZipFile

    path = seed_path(cfg)
    try:
        with np.load(path, allow_pickle=False) as raw:
            fields = list(_fields(raw))
            if "f" not in dict(fields):
                raise ValueError("Thiếu f")
            if len({v for k, v in fields if k == "split"}) > 1:
                raise ValueError("Các khai báo split mâu thuẫn")
            data = validate_checkpoint(
                raw, cfg, cfg["time"]["val_end"], cfg["model"]["mode"], require_full=True
            )
            provenance = "B/external"
            if "meta_json" in raw:
                provenance = json.loads(raw["meta_json"].item()).get("source", provenance)
        check_history_coverage(data, history, cfg["time"]["val_end"])
        if (len(data["X"]), len(data["Y"])) != tuple(shape):
            raise ValueError("Kích thước X/Y khác id_maps.json")
    except (
        OSError,
        EOFError,
        BadZipFile,
        zlib.error,
        KeyError,
        ValueError,
        TypeError,
        OverflowError,
    ) as exc:
        raise RuntimeError(
            f"Checkpoint {path.name} thiếu hoặc không hợp lệ ({exc}). "
            "Giữ tệp lỗi riêng. Dùng --prepare-checkpoints --train-missing nếu thiếu."
        ) from exc
    return data, provenance


def prepare_seed(cfg, api, history, shape, workers, train_missing):
    """Tạo đúng một seed, không ghi đè checkpoint đã giao, kể cả khi lỗi."""
    from threadpoolctl import threadpool_limits

    path = seed_path(cfg)
    day = cfg["time"]["val_end"]
    if history.empty or history.day_index.max() > day:
        raise ValueError("Checkpoint chỉ nhận lịch sử train + val")
    if path.exists() or not train_missing:
        return read_seed(cfg, history, shape)
    opts = cfg["model"]
    with threadpool_limits(limits=1, user_api="blas"):
        C = api.compute_confidence(
            history, day, opts["mode"], opts["alpha"], opts["tau"], opts["eps"], *shape
        )
        X, Y, _ = api.train_als(
            C, opts["f"], opts["lam"], n_iter=opts["n_iter"], seed=cfg["seed"], n_workers=workers
        )
        gram = Y.T @ Y
        if not np.isfinite(gram).all():
            raise ValueError("YtY không hữu hạn")
    meta = {k: opts[k] for k in (*_PARAMETERS, "mode")}
    meta.update(T=day, cutoff_day=day, split="train+val", seed=cfg["seed"], source="D/train_als")
    validate_checkpoint({"X": X, "Y": Y, "meta": meta}, cfg, day, opts["mode"], require_full=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        np.savez(f, X=X, Y=Y, meta_json=json.dumps(meta))
    return read_seed(cfg, history, shape)
