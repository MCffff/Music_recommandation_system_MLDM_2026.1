"""Đầu ra cho C. NPZ chỉ chứa số, không cần bật pickle khi đọc."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path

import numpy as np


def digest(users, groups):
    h = sha256(np.asarray(users, dtype="<i8").tobytes())
    for group in sorted(groups):
        rows = np.asarray(groups[group], dtype="<i4")
        h.update(group.encode("ascii"))
        h.update(np.asarray(rows.shape, dtype="<i8").tobytes())
        h.update(rows.tobytes())
    return h.hexdigest()


def write_day(folder, seed, model, day, users, groups):
    path = Path(folder) / f"seed{seed}" / model / f"T{day}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    key = digest(users, groups)
    with path.open("xb") as f:
        np.savez_compressed(f, user_idx=users, seed=seed, model=model, T=day, digest=key, **groups)
    return path, key


def read_day(path, *, expected=None):
    """Đọc một ngày và kiểm tra thứ hạng trước khi chuyển cho evaluate_recommendations."""
    with np.load(path, allow_pickle=False) as data:
        users = data["user_idx"]
        meta = {k: data[k].item() for k in ("seed", "model", "T", "digest")}
        groups = {k: data[k] for k in ("new", "fam", "mixed") if k in data}
    if expected is not None and (meta["seed"], meta["model"], meta["T"]) != expected:
        raise ValueError(f"Sai seed/model/T ở {path}")
    if (
        not groups
        or ("mixed" in groups and len(groups) != 1)
        or users.ndim != 1
        or not len(users)
        or users[0] < 0
        or np.any(np.diff(users) <= 0)
        or meta["digest"] != digest(users, groups)
    ):
        raise ValueError(f"Sai user, nhóm hoặc SHA-256 ở {path}")
    for matrix in groups.values():
        if (
            matrix.ndim != 2
            or len(matrix) != len(users)
            or matrix.dtype.kind != "i"
            or np.any(matrix < -1)
            or np.any(np.diff(matrix < 0, axis=1) & (matrix[:, 1:] >= 0))
        ):
            raise ValueError(f"Sai kích thước hoặc ô trống ở {path}")
        ordered = np.sort(matrix, axis=1)
        if np.any((ordered[:, 1:] == ordered[:, :-1]) & (ordered[:, 1:] >= 0)):
            raise ValueError(f"Trùng bài ở {path}")
    return users, groups, meta


def as_dict(users, matrix, cohort=None):
    return {
        int(u): row[row >= 0].tolist()
        for u, row in zip(users, matrix)
        if cohort is None or int(u) in cohort
    }


def load_recommendations(path):
    """Trả dict[int, list[int]] cho danh sách ghép hoặc dict[group, dict] cho C."""
    users, groups, _ = read_day(path)
    if "mixed" in groups:
        return as_dict(users, groups["mixed"])
    return {g: as_dict(users, rows) for g, rows in groups.items()}
