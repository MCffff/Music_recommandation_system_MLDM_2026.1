"""Stage 4.7 reranking: combine familiar (s_ui) and new (ALS) rankings by ratio rho.

Familiar tracks are ranked by repeat score ``s_ui`` (from C's ``repeat_scores``)
and new tracks are ranked by ALS score. Because the two signals live on different
scales, scores are never mixed directly; instead, the top-N list is assembled by
taking ``round(N * rho)`` familiar items and filling the remaining slots with new
items, backfilling from whichever list still has unused candidates if one side
runs short.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sp

FIXED_RHOS: tuple[float, ...] = (0.3, 0.5, 0.7)
GLOBAL_REPEAT_RATE: float = 0.5355


def _to_item(x: Any) -> Any:
    """Convert NumPy integer scalars to native Python ``int`` for JSON safety."""
    if isinstance(x, np.integer):
        return int(x)
    return x


def _dedupe_preserve_order(items: Iterable[Any]) -> list[Any]:
    """Return unique items while preserving their first-seen ranking order."""
    seen: set[Any] = set()
    result: list[Any] = []
    for raw in items:
        item = _to_item(raw)
        if item not in seen:
            seen.add(item)
            result.append(item)
    return result


def _validate_rho(rho: float) -> float:
    """Validate that ratio ``rho`` is finite and within ``[0, 1]``."""
    rho_f = float(rho)
    if not math.isfinite(rho_f) or not (0.0 <= rho_f <= 1.0):
        raise ValueError(f"rho must be finite and in [0, 1], got {rho!r}")
    return rho_f


def _validate_shrinkage_params(a: float, prior: float) -> tuple[float, float]:
    """Validate shrinkage strength ``a`` and prior repeat rate."""
    a_f = float(a)
    if not math.isfinite(a_f) or a_f < 0.0:
        raise ValueError(f"a must be finite and >= 0, got {a!r}")
    prior_f = float(prior)
    if not math.isfinite(prior_f) or not (0.0 <= prior_f <= 1.0):
        raise ValueError(f"prior must be finite and in [0, 1], got {prior!r}")
    return a_f, prior_f


def rerank(
    new_list: Sequence[Any] | Iterable[Any],
    fam_list: Sequence[Any] | Iterable[Any],
    rho: float,
    N: int = 20,
) -> list[Any]:
    """Combine pre-ranked new and familiar track lists into a top-``N`` list.

    Parameters
    ----------
    new_list:
        Candidate new tracks ranked descending by ALS score.
    fam_list:
        Candidate familiar tracks ranked descending by repeat score ``s_ui``.
    rho:
        Target fraction of familiar tracks in ``[0, 1]``. The familiar quota is
        ``round(N * rho)``.
    N:
        Desired length of the returned recommendation list (must be >= 0).

    Returns
    -------
    list[Any]
        Up to ``N`` unique tracks with no duplicates. When ``fam_list`` has fewer
        than ``round(N * rho)`` items, remaining slots are backfilled from
        ``new_list`` (and vice versa if ``new_list`` runs short).
    """
    if N < 0:
        raise ValueError(f"N must be >= 0, got {N!r}")
    rho_f = _validate_rho(rho)
    if N == 0:
        return []

    unique_fam = _dedupe_preserve_order(fam_list)
    unique_new = _dedupe_preserve_order(new_list)

    target_fam = min(N, max(0, int(round(N * rho_f))))
    k_fam = min(len(unique_fam), target_fam)
    selected_fam = unique_fam[:k_fam]
    selected_fam_set = set(selected_fam)

    avail_new = [item for item in unique_new if item not in selected_fam_set]
    need_new = N - len(selected_fam)
    selected_new = avail_new[:need_new]

    if len(selected_fam) + len(selected_new) < N:
        selected_new_set = set(selected_new)
        missing = N - len(selected_fam) - len(selected_new)
        extra_fam = [
            item
            for item in unique_fam[k_fam:]
            if item not in selected_new_set
        ][:missing]
        selected_fam = selected_fam + extra_fam

    return selected_fam + selected_new


def compute_user_rho(
    n_repeats: int,
    n_listens: int,
    a: float,
    prior: float = GLOBAL_REPEAT_RATE,
) -> float:
    """Compute personalized familiar ratio ``rho_u`` with shrinkage to ``prior``.

    Uses:
        rho_u = (n_repeats + a * prior) / (n_listens + a)

    ``a`` is the shrinkage strength hyperparameter (still to be finalized with
    the team and recorded in ``docs/decision_log.md``).
    """
    if n_listens < 0:
        raise ValueError(f"n_listens must be >= 0, got {n_listens!r}")
    if n_repeats < 0:
        raise ValueError(f"n_repeats must be >= 0, got {n_repeats!r}")
    if n_repeats > n_listens:
        raise ValueError(
            f"n_repeats ({n_repeats}) cannot exceed n_listens ({n_listens})"
        )
    a_f, prior_f = _validate_shrinkage_params(a, prior)

    denom = n_listens + a_f
    if denom == 0.0:
        return prior_f
    return float((n_repeats + a_f * prior_f) / denom)


def compute_user_rhos(
    events: pd.DataFrame,
    T: int,
    a: float,
    prior: float = GLOBAL_REPEAT_RATE,
    users: Iterable[int] | None = None,
) -> dict[int, float]:
    """Compute per-user ``rho_u`` using strictly events with ``day_index <= T``.

    For each user, ``n_repeats = n_listens - n_unique_tracks``, which equals the
    number of duplicate ``(user_idx, track_idx)`` plays regardless of ordering.
    """
    a_f, prior_f = _validate_shrinkage_params(a, prior)

    hist = events.loc[events["day_index"] <= T, ["user_idx", "track_idx"]]
    rhos: dict[int, float] = {}

    if len(hist) > 0:
        grouped = hist.groupby("user_idx")["track_idx"]
        n_listens = grouped.size()
        n_unique = grouped.nunique()
        n_repeats = n_listens - n_unique

        for u, rep, total in zip(
            n_listens.index.to_numpy(),
            n_repeats.to_numpy(),
            n_listens.to_numpy(),
        ):
            rhos[int(u)] = compute_user_rho(int(rep), int(total), a=a_f, prior=prior_f)

    if users is not None:
        default_rho = compute_user_rho(0, 0, a=a_f, prior=prior_f)
        return {int(u): rhos.get(int(u), default_rho) for u in users}

    return rhos


def rank_familiar_from_scores(
    repeat_matrix: sp.spmatrix,
    user_idx: int,
    limit: int | None = None,
) -> list[int]:
    """Rank a user's familiar tracks descending by ``s_ui`` from a sparse matrix.

    Compatible with C's ``repeat_scores(ev, T, tau, n_users, n_items)`` CSR output.
    Only entries with strictly positive score are returned; ties are broken
    deterministically by ascending ``track_idx``.
    """
    if limit is not None and limit < 0:
        raise ValueError(f"limit must be >= 0 or None, got {limit!r}")

    mat = repeat_matrix if sp.isspmatrix_csr(repeat_matrix) else repeat_matrix.tocsr()
    n_users = mat.shape[0]
    if not (0 <= user_idx < n_users):
        raise IndexError(
            f"user_idx {user_idx} out of bounds for matrix with {n_users} users"
        )

    if limit == 0:
        return []

    start, end = int(mat.indptr[user_idx]), int(mat.indptr[user_idx + 1])
    if start == end:
        return []

    indices = mat.indices[start:end]
    scores = mat.data[start:end]
    positive = scores > 0
    if not np.any(positive):
        return []

    indices = indices[positive]
    scores = scores[positive]

    order = np.lexsort((indices, -scores))
    ranked = [int(indices[pos]) for pos in order]
    if limit is not None:
        return ranked[:limit]
    return ranked


def rerank_users(
    new_recs: Mapping[int, Sequence[Any]],
    fam_recs: Mapping[int, Sequence[Any]] | sp.spmatrix,
    rhos: float | Mapping[int, float],
    N: int = 20,
    default_rho: float = GLOBAL_REPEAT_RATE,
) -> dict[int, list[Any]]:
    """Batch rerank recommendations for multiple users.

    Parameters
    ----------
    new_recs:
        Mapping ``user_idx -> new_list`` ranked by ALS score.
    fam_recs:
        Either a mapping ``user_idx -> fam_list`` or a sparse ``repeat_scores``
        matrix of shape ``(n_users, n_items)``.
    rhos:
        Fixed scalar ``rho`` (e.g. ``0.3``, ``0.5``, ``0.7``) or per-user mapping
        ``user_idx -> rho_u``.
    N:
        Number of recommendations per user.
    default_rho:
        Fallback ratio when ``rhos`` is a mapping and ``user_idx`` is absent.
    """
    is_sparse = sp.issparse(fam_recs)
    fam_csr = (
        (fam_recs if sp.isspmatrix_csr(fam_recs) else fam_recs.tocsr())
        if is_sparse
        else None
    )
    fixed_rho = None if isinstance(rhos, Mapping) else _validate_rho(rhos)

    output: dict[int, list[Any]] = {}
    for u, new_list in new_recs.items():
        u_int = int(u)
        if fam_csr is not None:
            fam_list: Sequence[Any] = rank_familiar_from_scores(fam_csr, u_int)
        else:
            fam_list = fam_recs.get(u_int, fam_recs.get(u, ()))  # type: ignore[union-attr]

        if fixed_rho is not None:
            rho_u = fixed_rho
        else:
            rho_u = rhos.get(u_int, rhos.get(u, default_rho))  # type: ignore[union-attr]

        output[u_int] = rerank(new_list=new_list, fam_list=fam_list, rho=rho_u, N=N)

    return output
