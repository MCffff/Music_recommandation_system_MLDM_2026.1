"""Ranking metrics, catalog-level metrics, and bootstrap confidence intervals."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet

import numpy as np
import pandas as pd


def _validate_inputs(targets: AbstractSet[int], k: int) -> None:
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    if len(targets) == 0:
        raise ValueError("targets must be non-empty")


def recall_at_k(rec: Sequence[int], targets: AbstractSet[int], k: int) -> float:
    """Compute Recall@K normalized by |targets|, never by K."""
    _validate_inputs(targets, k)
    hits = len(set(rec[:k]) & set(targets))
    return float(hits / len(targets))


def ndcg_at_k(rec: Sequence[int], targets: AbstractSet[int], k: int) -> float:
    """Compute binary NDCG@K with duplicate recommendations deduplicated."""
    _validate_inputs(targets, k)
    target_set = set(targets)
    seen: set[int] = set()
    dcg = 0.0
    for rank, item in enumerate(rec[:k]):
        if item in target_set and item not in seen:
            seen.add(item)
            dcg += 1.0 / float(np.log2(rank + 2))
    ideal_hits = min(k, len(target_set))
    idcg = float(np.sum(1.0 / np.log2(np.arange(2, ideal_hits + 2))))
    return float(dcg / idcg)


def hitrate_at_k(rec: Sequence[int], targets: AbstractSet[int], k: int) -> float:
    """Return 1.0 if at least one target appears in top-K, else 0.0."""
    _validate_inputs(targets, k)
    target_set = set(targets)
    return 1.0 if any(item in target_set for item in rec[:k]) else 0.0


def _iter_rec_lists(
    recs: Mapping[int, Sequence[int]] | Sequence[Sequence[int]],
) -> list[Sequence[int]]:
    if isinstance(recs, Mapping):
        return list(recs.values())
    return list(recs)


def novelty(
    recs: Mapping[int, Sequence[int]] | Sequence[Sequence[int]],
    item_pop: np.ndarray | Mapping[int, float],
    eps: float = 1e-12,
) -> float:
    """Compute mean self-information -log2(pop_i) across recommended items."""
    if eps <= 0:
        raise ValueError(f"eps must be positive, got {eps}")
    rec_lists = _iter_rec_lists(recs)
    values: list[float] = []
    if isinstance(item_pop, Mapping):
        for rec in rec_lists:
            for item in rec:
                pop = float(item_pop.get(int(item), 0.0))
                values.append(-float(np.log2(max(pop, eps))))
    else:
        pop_arr = np.asarray(item_pop, dtype=np.float64)
        for rec in rec_lists:
            for item in rec:
                idx = int(item)
                pop = float(pop_arr[idx]) if 0 <= idx < len(pop_arr) else 0.0
                values.append(-float(np.log2(max(pop, eps))))
    if not values:
        return float(np.nan)
    return float(np.mean(values))


def coverage(
    recs: Mapping[int, Sequence[int]] | Sequence[Sequence[int]],
    n_items: int,
) -> float:
    """Compute catalog coverage as unique recommended items divided by n_items."""
    if n_items <= 0:
        raise ValueError(f"n_items must be > 0, got {n_items}")
    unique_items: set[int] = set()
    for rec in _iter_rec_lists(recs):
        for item in rec:
            unique_items.add(int(item))
    return float(len(unique_items) / n_items)


def bootstrap_ci(
    values: Sequence[float] | np.ndarray,
    n_boot: int = 1000,
    seed: int = 0,
    ci: float = 0.95,
) -> tuple[float, float]:
    """Compute percentile bootstrap confidence interval for the sample mean."""
    if n_boot < 1:
        raise ValueError(f"n_boot must be >= 1, got {n_boot}")
    if not 0.0 < ci < 1.0:
        raise ValueError(f"ci must be in (0, 1), got {ci}")
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or len(arr) == 0:
        raise ValueError("values must be a non-empty 1D sequence")
    if not np.isfinite(arr).all():
        raise ValueError("values must contain only finite numbers")

    rng = np.random.default_rng(seed)
    n = len(arr)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = arr[idx].mean(axis=1)
    alpha = (1.0 - ci) * 50.0
    low, high = np.percentile(means, [alpha, 100.0 - alpha])
    return float(low), float(high)


def _align_paired_values(
    values_a: Sequence[float] | np.ndarray | pd.Series | Mapping[int, float],
    values_b: Sequence[float] | np.ndarray | pd.Series | Mapping[int, float],
) -> tuple[np.ndarray, np.ndarray]:
    if isinstance(values_a, pd.Series) or isinstance(values_b, pd.Series):
        sa = values_a if isinstance(values_a, pd.Series) else pd.Series(values_a)
        sb = values_b if isinstance(values_b, pd.Series) else pd.Series(values_b)
        common = sorted(sa.index.intersection(sb.index))
        if not common:
            raise ValueError("No common keys between values_a and values_b")
        return sa.loc[common].to_numpy(dtype=np.float64), sb.loc[common].to_numpy(dtype=np.float64)

    if isinstance(values_a, Mapping) or isinstance(values_b, Mapping):
        if not (isinstance(values_a, Mapping) and isinstance(values_b, Mapping)):
            raise TypeError("Both values_a and values_b must be Mappings when aligning by key")
        common = sorted(set(values_a.keys()) & set(values_b.keys()))
        if not common:
            raise ValueError("No common keys between values_a and values_b")
        arr_a = np.asarray([values_a[k] for k in common], dtype=np.float64)
        arr_b = np.asarray([values_b[k] for k in common], dtype=np.float64)
        return arr_a, arr_b

    arr_a = np.asarray(values_a, dtype=np.float64)
    arr_b = np.asarray(values_b, dtype=np.float64)
    if arr_a.shape != arr_b.shape or arr_a.ndim != 1 or len(arr_a) == 0:
        raise ValueError("values_a and values_b must be non-empty 1D sequences of equal length")
    return arr_a, arr_b


def paired_bootstrap_ci(
    values_a: Sequence[float] | np.ndarray | pd.Series | Mapping[int, float],
    values_b: Sequence[float] | np.ndarray | pd.Series | Mapping[int, float],
    n_boot: int = 1000,
    seed: int = 0,
    ci: float = 0.95,
) -> dict[str, float]:
    """Compute paired mean difference (A - B) and its bootstrap CI over common users."""
    arr_a, arr_b = _align_paired_values(values_a, values_b)
    diff = arr_a - arr_b
    ci_low, ci_high = bootstrap_ci(diff, n_boot=n_boot, seed=seed, ci=ci)
    return {
        "mean_diff": float(diff.mean()),
        "ci_low": ci_low,
        "ci_high": ci_high,
        "n_users": int(len(diff)),
    }


def evaluate(
    recs: Mapping[int, Sequence[int]],
    targets: Mapping[int, AbstractSet[int]],
    K: int,
) -> pd.DataFrame:
    """Evaluate per-user Recall@K, NDCG@K, and HitRate@K on users with targets."""
    if K < 1:
        raise ValueError(f"K must be >= 1, got {K}")

    rows: list[tuple[int, float, float, float]] = []
    for u in sorted(targets.keys()):
        truth = targets[u]
        if not truth:
            continue
        user_rec = recs.get(u, ())
        rows.append(
            (
                int(u),
                recall_at_k(user_rec, truth, K),
                ndcg_at_k(user_rec, truth, K),
                hitrate_at_k(user_rec, truth, K),
            )
        )

    columns = [f"Recall@{K}", f"NDCG@{K}", f"HitRate@{K}"]
    if not rows:
        df = pd.DataFrame(columns=columns, dtype=np.float64)
        df.index.name = "user_idx"
        return df

    df = pd.DataFrame(rows, columns=["user_idx", *columns]).set_index("user_idx")
    return df.astype(np.float64)
