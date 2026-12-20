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
