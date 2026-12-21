"""Chấm điểm replay test từ gợi ý đã khóa của D (mục 4.11, Giai đoạn 3).

Không huấn luyện, không chọn gì: chỉ đọc ``recommendations/seed<s>/<model>/T<day>.npz``,
dựng đáp án T+1..T+W cho từng mốc và tính chỉ số theo người dùng.

Thống kê của một mô hình ở một nhóm là trung bình theo ngày của trung bình theo người
(giống ``metrics_by_day.csv`` của D). Khoảng tin cậy: bootstrap theo người dùng (lấy mẫu lại
người dùng, giữ nguyên mọi ngày của người đó), cùng các trọng số cho mọi mô hình nên hiệu
theo cặp dùng chung mẫu. Giá trị của ALS và các mô hình có seed là trung bình ba seed theo
từng (người, ngày); độ lệch chuẩn giữa các seed báo cáo riêng.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from src.eval.metrics import coverage, hitrate_at_k, ndcg_at_k, novelty, recall_at_k
from src.pipeline.handoff import read_day

# Nhóm chấm của từng mô hình theo khóa replay. "all" = đáp án gộp new ∪ fam.
# ALS ở "all" dùng danh sách bài mới (ứng với ρ = 0), Nghe lặp dùng danh sách bài quen (ρ = 1).
MODEL_GROUPS: dict[str, tuple[str, ...]] = {
    "random": ("new", "fam"),
    "recent_popularity": ("new",),
    "pure_repeat": ("fam", "all"),
    "als": ("new", "fam", "all"),
    "als_rerank": ("new", "fam", "all"),
    "item_knn": ("new",),
}
ALL_SOURCE = {"als": "new", "pure_repeat": "fam"}
PER_USER = {"Recall": recall_at_k, "NDCG": ndcg_at_k, "HitRate": hitrate_at_k}

# Cặp so sánh đã ghi trong giao thức test (decision_log 2026-12-20).
PAIRS: tuple[tuple[str, str, str], ...] = (
    ("new", "als", "recent_popularity"),
    ("new", "als", "item_knn"),
    ("new", "als", "random"),
    ("new", "recent_popularity", "random"),
    ("new", "item_knn", "recent_popularity"),
    ("new", "item_knn", "random"),
    ("fam", "als", "pure_repeat"),
    ("fam", "pure_repeat", "random"),
    ("all", "als_rerank", "als"),
    ("all", "als_rerank", "pure_repeat"),
)


@dataclass
class GroupValues:
    """Chỉ số theo (người, ngày) của một nhóm; NaN khi người đó không có đáp án ngày đó."""

    users: np.ndarray
    days: list[int]
    values: dict[tuple[str, str, int], np.ndarray] = field(default_factory=dict)  # (model, metric, K)
    per_seed: dict[tuple[str, str, int, int], np.ndarray] = field(default_factory=dict)
    list_metrics: list[dict] = field(default_factory=list)


def _targets_for(group: str, new: Mapping, fam: Mapping) -> dict[int, set[int]]:
    if group == "new":
        return {int(u): set(t) for u, t in new.items() if t}
    if group == "fam":
        return {int(u): set(t) for u, t in fam.items() if t}
    out: dict[int, set[int]] = {}
    for src in (new, fam):
        for u, t in src.items():
            if t:
                out.setdefault(int(u), set()).update(t)
    return out


def _lists(users: np.ndarray, groups: Mapping[str, np.ndarray], model: str, group: str):
    key = "mixed" if "mixed" in groups else (ALL_SOURCE.get(model, group) if group == "all" else group)
    matrix = groups.get(key)
    if matrix is None:
        raise ValueError(f"{model} thiếu danh sách {key}")
    return {int(u): row[row >= 0].tolist() for u, row in zip(users, matrix)}


def user_metrics(rec: Sequence[int], targets: set[int], K_list: Sequence[int]) -> dict[tuple[str, int], float]:
    """Recall, NDCG (nhị phân), HitRate ở mọi K từ một lần dò vị trí trúng; khớp src.eval.metrics."""
    kmax = max(int(k) for k in K_list)
    seen: set[int] = set()
    hits: list[int] = []
    for rank, item in enumerate(rec[:kmax]):
        if item in targets and item not in seen:
            seen.add(item)
            hits.append(rank)
    out = {}
    n_t = len(targets)
    for k in K_list:
        k = int(k)
        h = [r for r in hits if r < k]
        idcg = _IDCG[min(k, n_t)]
        out["Recall", k] = len(h) / n_t
        out["NDCG", k] = sum(1.0 / np.log2(r + 2) for r in h) / idcg
        out["HitRate", k] = 1.0 if h else 0.0
    return out


_IDCG = np.concatenate([[1.0], np.cumsum(1.0 / np.log2(np.arange(2, 1002)))])


def cohort_digest(users: Iterable[int]) -> str:
    return hashlib.sha256(np.asarray(sorted(int(u) for u in users), dtype="<i8").tobytes()).hexdigest()


def score_run(
    run_dir: Path,
    events: pd.DataFrame,
    *,
    models: Sequence[str],
    seeds: Sequence[int],
    days: Sequence[int],
    W: int,
    K_list: Sequence[int],
    n_items: int,
    build_targets: Callable,
    item_pop: Callable[[int], np.ndarray] | None = None,
) -> tuple[dict[str, GroupValues], dict]:
    """Đọc mọi tệp gợi ý và trả chỉ số theo (người, ngày) cho từng nhóm, kèm thông tin cohort."""
    days = [int(d) for d in days]
    rec_root = Path(run_dir) / "recommendations"
    groups_needed = sorted({g for m in models for g in MODEL_GROUPS[m]})
    per_day_targets: dict[int, dict[str, dict[int, set[int]]]] = {}
    cohort_info: dict = {g: {} for g in groups_needed}
    for T in days:
        new, fam = build_targets(events.loc[events["day_index"] <= T + W], T, W=W)
        per_day_targets[T] = {g: _targets_for(g, new, fam) for g in groups_needed}

    # Cohort theo ngày = người có đáp án và có mặt trong tệp gợi ý. Mọi mô hình, mọi seed phải trùng.
    cohort: dict[tuple[str, int], list[int]] = {}
    out: dict[str, GroupValues] = {}
    for g in groups_needed:
        union: set[int] = set()
        for T in days:
            ref_users = None
            for seed in seeds:
                for model in models:
                    if g not in MODEL_GROUPS[model]:
                        continue
                    users, _, _ = read_day(rec_root / f"seed{seed}" / model / f"T{T}.npz",
                                           expected=(seed, model, T))
                    u = set(users.tolist())
                    if ref_users is None:
                        ref_users = u
                    elif u != ref_users:
                        raise ValueError(f"Tập người khác nhau giữa mô hình ở T={T} ({model}, seed {seed})")
            ids = sorted(u for u in per_day_targets[T][g] if u in (ref_users or set()))
            cohort[g, T] = ids
            union.update(ids)
            cohort_info[g][str(T)] = {"n_users": len(ids), "sha256": cohort_digest(ids)}
        out[g] = GroupValues(users=np.asarray(sorted(union), dtype=np.int64), days=days)

    for g, gv in out.items():
        pos = {int(u): i for i, u in enumerate(gv.users)}
        for model in models:
            if g not in MODEL_GROUPS[model]:
                continue
            for seed in seeds:
                arrays = {(m, k): np.full((len(gv.users), len(days)), np.nan)
                          for m in PER_USER for k in K_list}
                for j, T in enumerate(days):
                    users, groups, _ = read_day(rec_root / f"seed{seed}" / model / f"T{T}.npz",
                                                expected=(seed, model, T))
                    recs = _lists(users, groups, model, g)
                    targets = per_day_targets[T][g]
                    ids = cohort[g, T]
                    for u in ids:
                        vals = user_metrics(recs.get(u, []), targets[u], K_list)
                        i = pos[u]
                        for (m, k), v in vals.items():
                            arrays[m, k][i, j] = v
                    # Độ phủ, độ mới lạ: chỉ số của cả danh sách trong ngày, một lần mỗi K.
                    for k in K_list:
                        top = {u: recs.get(u, [])[: int(k)] for u in ids}
                        row = {"model": model, "group": g, "seed": seed, "T": T, "K": int(k),
                               f"Coverage@{k}": coverage(top, n_items)}
                        if item_pop is not None:
                            row[f"Novelty@{k}"] = novelty(top, item_pop(T))
                        gv.list_metrics.append(row)
                for (m, k), arr in arrays.items():
                    gv.per_seed[model, f"{m}@{k}", int(k), seed] = arr
            for m in PER_USER:
                for k in K_list:
                    stack = np.stack([gv.per_seed[model, f"{m}@{k}", int(k), s] for s in seeds])
                    gv.values[model, f"{m}@{k}", int(k)] = stack.mean(axis=0)
    return out, cohort_info


def day_mean_stat(values: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray | float:
    """Trung bình theo ngày của trung bình theo người. ``weights``: (B, n_users) số lần lấy lại."""
    mask = ~np.isnan(values)
    v0 = np.where(mask, values, 0.0)
    if weights is None:
        per_day = v0.sum(axis=0) / np.maximum(mask.sum(axis=0), 1)
        valid = mask.sum(axis=0) > 0
        return float(per_day[valid].mean())
    num = weights @ v0
    den = weights @ mask.astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        per_day = num / den
    return np.nanmean(per_day, axis=1)


def bootstrap_weights(n_users: int, n_boot: int, seed: int, chunk: int = 100) -> Iterable[np.ndarray]:
    """Sinh trọng số bootstrap theo lô; cùng seed thì cùng chuỗi cho mọi mô hình."""
    rng = np.random.default_rng(seed)
    done = 0
    while done < n_boot:
        b = min(chunk, n_boot - done)
        idx = rng.integers(0, n_users, size=(b, n_users))
        w = np.zeros((b, n_users), dtype=np.float64)
        rows = np.repeat(np.arange(b), n_users)
        np.add.at(w, (rows, idx.ravel()), 1.0)
        done += b
        yield w


def summarize(
    scored: Mapping[str, GroupValues],
    seeds: Sequence[int],
    *,
    n_boot: int = 1000,
    boot_seed: int = 42,
    pairs: Sequence[tuple[str, str, str]] = PAIRS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Bảng kết quả (khoảng tin cậy, độ lệch giữa seed) và bảng so sánh cặp."""
    rows, paired = [], []
    for g, gv in scored.items():
        keys = sorted(gv.values)
        draws: dict[tuple, list[np.ndarray]] = {key: [] for key in keys}
        for w in bootstrap_weights(len(gv.users), n_boot, boot_seed):
            for key in keys:
                draws[key].append(day_mean_stat(gv.values[key], w))
        boot = {key: np.concatenate(v) for key, v in draws.items()}
        list_df = pd.DataFrame(gv.list_metrics)
        for key in keys:
            model, metric, k = key
            per_seed = [day_mean_stat(gv.per_seed[model, metric, k, s]) for s in seeds]
            mask = ~np.isnan(gv.values[key])
            rows.append({
                "model": model, "group": g, "K": k, "metric": metric,
                "value": day_mean_stat(gv.values[key]),
                "ci_low": float(np.percentile(boot[key], 2.5)),
                "ci_high": float(np.percentile(boot[key], 97.5)),
                "seed_std": float(np.std(per_seed, ddof=1)) if len(per_seed) > 1 else 0.0,
                "n_seeds": len(seeds), "n_users": int(mask.any(axis=1).sum()),
                "n_user_days": int(mask.sum()), "n_days": len(gv.days),
            })
        if not list_df.empty:
            for (model, k), part in list_df.groupby(["model", "K"]):
                for col in [c for c in part.columns if c.endswith(f"@{k}")]:
                    per_seed = part.groupby("seed")[col].mean()
                    rows.append({
                        "model": model, "group": g, "K": int(k), "metric": col,
                        "value": float(per_seed.mean()), "ci_low": np.nan, "ci_high": np.nan,
                        "seed_std": float(per_seed.std(ddof=1)) if len(per_seed) > 1 else 0.0,
                        "n_seeds": len(per_seed), "n_users": np.nan, "n_user_days": np.nan,
                        "n_days": len(gv.days),
                    })
        for group, a, b in pairs:
            if group != g:
                continue
            for key in keys:
                model, metric, k = key
                if model != a or (b, metric, k) not in gv.values:
                    continue
                diff = boot[key] - boot[b, metric, k]
                lo, hi = np.percentile(diff, [2.5, 97.5])
                va, vb = day_mean_stat(gv.values[key]), day_mean_stat(gv.values[b, metric, k])
                paired.append({
                    "group": g, "K": k, "metric": metric, "model_a": a, "model_b": b,
                    "n_users": int((~np.isnan(gv.values[key])).any(axis=1).sum()),
                    "mean_a": va, "mean_b": vb, "mean_diff": va - vb,
                    "ci_low": float(lo), "ci_high": float(hi),
                    "significant": bool(lo > 0 or hi < 0),
                })
    res = pd.DataFrame(rows).sort_values(["group", "K", "metric", "model"], ignore_index=True)
    pair_df = pd.DataFrame(paired)
    return res, pair_df
