"""Baseline recommenders: Random, Recent Popularity, Pure Repeat, and Item-kNN."""

from __future__ import annotations

from collections.abc import Sequence
from collections.abc import Set as AbstractSet

import numpy as np
import pandas as pd
import scipy.sparse as sp


def _valid_mask(n_items: int, valid_items: np.ndarray | AbstractSet[int] | None) -> np.ndarray:
    if valid_items is None:
        return np.ones(n_items, dtype=bool)
    mask = np.zeros(n_items, dtype=bool)
    if isinstance(valid_items, np.ndarray) and valid_items.dtype == bool:
        if valid_items.shape != (n_items,):
            raise ValueError(f"valid_items boolean mask must have shape ({n_items},)")
        return valid_items.copy()
    idx = np.fromiter((int(i) for i in valid_items), dtype=np.int64)
    if len(idx):
        valid_idx = idx[(idx >= 0) & (idx < n_items)]
        mask[valid_idx] = True
    return mask


def _history_by_user(events: pd.DataFrame, T: int) -> dict[int, set[int]]:
    if events.empty:
        return {}
    hist = events.loc[events["day_index"] <= T, ["user_idx", "track_idx"]].drop_duplicates()
    if hist.empty:
        return {}
    return {
        int(u): {int(t) for t in grp.tolist()}
        for u, grp in hist.groupby("user_idx", sort=False)["track_idx"]
    }


def _top_k_indices(scores: np.ndarray, k: int) -> list[int]:
    if k <= 0 or len(scores) == 0:
        return []
    finite = np.flatnonzero(np.isfinite(scores))
    if len(finite) == 0:
        return []
    if len(finite) <= k:
        order = np.lexsort((finite, -scores[finite]))
        return [int(finite[pos]) for pos in order]
    sub_scores = scores[finite]
    part = np.argpartition(-sub_scores, k - 1)[:k]
    cand = finite[part]
    order = np.lexsort((cand, -scores[cand]))
    return [int(cand[pos]) for pos in order]


def popularity_scores(
    events: pd.DataFrame,
    T: int,
    n_items: int,
    days: int = 30,
    valid_items: np.ndarray | AbstractSet[int] | None = None,
) -> np.ndarray:
    """Count distinct users per track within the trailing sliding window."""
    if n_items < 0:
        raise ValueError(f"n_items must be >= 0, got {n_items}")
    if days < 1:
        raise ValueError(f"days must be >= 1, got {days}")

    scores = np.zeros(n_items, dtype=np.float64)
    if not events.empty and n_items > 0:
        mask = (events["day_index"] <= T) & (events["day_index"] > T - days)
        window = events.loc[mask, ["user_idx", "track_idx"]].drop_duplicates()
        if not window.empty:
            counts = window.groupby("track_idx")["user_idx"].nunique()
            idx = counts.index.to_numpy(dtype=np.int64)
            in_bounds = (idx >= 0) & (idx < n_items)
            scores[idx[in_bounds]] = counts.to_numpy(dtype=np.float64)[in_bounds]

    if valid_items is not None and n_items > 0:
        scores[~_valid_mask(n_items, valid_items)] = -1.0
    return scores


def recommend_popularity(
    events: pd.DataFrame,
    T: int,
    users: Sequence[int],
    n_items: int,
    topn: int = 20,
    days: int = 30,
    valid_items: np.ndarray | AbstractSet[int] | None = None,
    group: str = "new",
) -> dict[int, list[int]]:
    """Recommend top-N tracks by recent distinct-user popularity with full-history masking."""
    if topn < 1:
        raise ValueError(f"topn must be >= 1, got {topn}")
    if group not in ("new", "fam"):
        raise ValueError(f"group must be 'new' or 'fam', got {group}")

    pop = popularity_scores(events, T, n_items, days=days, valid_items=valid_items)
    valid = _valid_mask(n_items, valid_items)
    valid_ids = np.flatnonzero(valid)
    if len(valid_ids) == 0:
        return {int(u): [] for u in users}

    global_order = valid_ids[np.lexsort((valid_ids, -pop[valid_ids]))].tolist()
    seen_map = _history_by_user(events, T)

    recs: dict[int, list[int]] = {}
    for u in users:
        uid = int(u)
        heard = seen_map.get(uid, set())
        if group == "new":
            if not heard:
                recs[uid] = global_order[:topn]
            else:
                picked: list[int] = []
                for item in global_order:
                    if item not in heard:
                        picked.append(item)
                        if len(picked) == topn:
                            break
                recs[uid] = picked
        else:
            if not heard:
                recs[uid] = []
            else:
                picked = []
                for item in global_order:
                    if item in heard:
                        picked.append(item)
                        if len(picked) == topn:
                            break
                recs[uid] = picked
    return recs


def _play_counts(events: pd.DataFrame, T: int, n_users: int, n_items: int) -> sp.csr_matrix:
    """Play count of each (user, track) up to T as a CSR matrix."""
    hist = events.loc[events["day_index"] <= T]
    mat = sp.csr_matrix(
        (
            np.ones(len(hist), dtype=np.float64),
            (hist["user_idx"].to_numpy(dtype=np.int64), hist["track_idx"].to_numpy(dtype=np.int64)),
        ),
        shape=(n_users, n_items),
        dtype=np.float64,
    )
    mat.sum_duplicates()
    mat.sort_indices()
    return mat


def repeat_scores(
    events: pd.DataFrame,
    T: int,
    tau: float,
    n_users: int,
    n_items: int,
) -> sp.csr_matrix:
    """Compute exponential time-decay repeat scores s_ui(T) as a CSR matrix."""
    if tau <= 0:
        raise ValueError(f"tau must be positive, got {tau}")
    if n_users < 0 or n_items < 0:
        raise ValueError(f"n_users and n_items must be non-negative, got {n_users}, {n_items}")

    if events.empty or n_users == 0 or n_items == 0:
        return sp.csr_matrix((n_users, n_items), dtype=np.float64)

    hist = events.loc[events["day_index"] <= T]
    if hist.empty:
        return sp.csr_matrix((n_users, n_items), dtype=np.float64)

    deltas = T - hist["day_index"].to_numpy(dtype=np.float64)
    weights = np.exp(-deltas / float(tau))
    mat = sp.csr_matrix(
        (
            weights,
            (
                hist["user_idx"].to_numpy(dtype=np.int64),
                hist["track_idx"].to_numpy(dtype=np.int64),
            ),
        ),
        shape=(n_users, n_items),
        dtype=np.float64,
    )
    mat.sum_duplicates()
    mat.sort_indices()
    return mat


def recommend_repeat(
    events: pd.DataFrame,
    T: int,
    users: Sequence[int],
    tau: float,
    n_users: int,
    n_items: int,
    topn: int = 20,
    valid_items: np.ndarray | AbstractSet[int] | None = None,
) -> dict[int, list[int]]:
    """Recommend familiar tracks ranked by exponential time-decay repeat score."""
    if topn < 1:
        raise ValueError(f"topn must be >= 1, got {topn}")

    mat = repeat_scores(events, T, tau, n_users, n_items)
    valid = _valid_mask(n_items, valid_items)
    recs: dict[int, list[int]] = {}
    for u in users:
        uid = int(u)
        if uid < 0 or uid >= n_users:
            recs[uid] = []
            continue
        start, end = mat.indptr[uid], mat.indptr[uid + 1]
        if start == end:
            recs[uid] = []
            continue
        idx = mat.indices[start:end]
        vals = mat.data[start:end]
        keep = valid[idx]
        idx = idx[keep]
        vals = vals[keep]
        if len(idx) == 0:
            recs[uid] = []
            continue
        order = np.lexsort((idx, -vals))[:topn]
        recs[uid] = [int(idx[pos]) for pos in order]
    return recs


def recommend_random(
    events: pd.DataFrame,
    T: int,
    users: Sequence[int],
    n_items: int,
    topn: int = 20,
    base_seed: int = 42,
    valid_items: np.ndarray | AbstractSet[int] | None = None,
    group: str = "new",
) -> dict[int, list[int]]:
    """Recommend uniformly without replacement using SeedSequence([base_seed, T, u])."""
    if topn < 1:
        raise ValueError(f"topn must be >= 1, got {topn}")
    if group not in ("new", "fam"):
        raise ValueError(f"group must be 'new' or 'fam', got {group}")
    if n_items < 0:
        raise ValueError(f"n_items must be >= 0, got {n_items}")

    valid = _valid_mask(n_items, valid_items)
    valid_ids = np.flatnonzero(valid)
    seen_map = _history_by_user(events, T)

    recs: dict[int, list[int]] = {}
    for u in users:
        uid = int(u)
        heard = seen_map.get(uid, set())
        if group == "new":
            if heard:
                # Vectorised mask: a per-item Python loop is too slow on the main sample.
                heard_idx = np.fromiter(heard, dtype=np.int64, count=len(heard))
                keep = ~np.isin(valid_ids, heard_idx, assume_unique=True)
                candidates = valid_ids[keep]
            else:
                candidates = valid_ids
        else:
            candidates = np.array(sorted(i for i in heard if 0 <= i < n_items and valid[i]), dtype=np.int64)

        if len(candidates) == 0:
            recs[uid] = []
            continue

        rng = np.random.default_rng(np.random.SeedSequence([int(base_seed), int(T), uid]))
        scores = rng.random(len(candidates))
        k = min(topn, len(candidates))
        if k == len(candidates):
            order = np.lexsort((candidates, -scores))
        else:
            part = np.argpartition(-scores, k - 1)[:k]
            order = part[np.lexsort((candidates[part], -scores[part]))]
        recs[uid] = [int(candidates[pos]) for pos in order]
    return recs


def recommend_item_knn(
    events: pd.DataFrame,
    T: int,
    users: Sequence[int],
    embeddings: np.ndarray,
    tau: float = 14.0,
    topn: int = 20,
    valid_items: np.ndarray | AbstractSet[int] | None = None,
    batch_size: int = 1024,
    weighting: str = "recency",
) -> dict[int, list[int]]:
    """Recommend unseen tracks by cosine similarity to user embedding profiles.

    The profile is a weighted sum of the (L2-normalised) embeddings of tracks heard up to T.
    ``weighting``: ``"recency"`` (s_uj = sum of exp(-(T - day)/tau), as in freq_recency),
    ``"freq"`` (play count) or ``"binary"`` (1 per heard track).
    """
    if weighting not in ("recency", "freq", "binary"):
        raise ValueError(f"weighting must be recency, freq or binary, got {weighting!r}")
    if topn < 1:
        raise ValueError(f"topn must be >= 1, got {topn}")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")

    emb = np.asarray(embeddings, dtype=np.float64)
    if emb.ndim != 2:
        raise ValueError(f"embeddings must be 2D, got shape {emb.shape}")
    n_items = emb.shape[0]

    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    nonzero_mask = (norms[:, 0] > 0.0)
    normed = np.zeros_like(emb)
    normed[nonzero_mask] = emb[nonzero_mask] / norms[nonzero_mask]

    valid = _valid_mask(n_items, valid_items) & nonzero_mask
    uid_list = [int(u) for u in users]
    if not uid_list or not np.any(valid):
        return {uid: [] for uid in uid_list}

    max_uid = max(uid_list) + 1
    if not events.empty:
        max_uid = max(max_uid, int(events["user_idx"].max()) + 1)

    weights_csr = repeat_scores(events, T, tau, max_uid, n_items)
    if weighting == "freq":
        weights_csr = _play_counts(events, T, max_uid, n_items)
    elif weighting == "binary":
        weights_csr = weights_csr.copy()
        weights_csr.data[:] = 1.0
    seen_map = _history_by_user(events, T)

    recs: dict[int, list[int]] = {}
    for start in range(0, len(uid_list), batch_size):
        batch_users = uid_list[start : start + batch_size]
        sub_csr = weights_csr[batch_users]
        profiles = sub_csr @ normed
        scores_batch = profiles @ normed.T

        for row_idx, uid in enumerate(batch_users):
            if np.all(profiles[row_idx] == 0.0):
                recs[uid] = []
                continue
            row_scores = scores_batch[row_idx].copy()
            row_scores[~valid] = -np.inf
            heard = seen_map.get(uid, set())
            if heard:
                heard_idx = np.fromiter((i for i in heard if 0 <= i < n_items), dtype=np.int64)
                if len(heard_idx):
                    row_scores[heard_idx] = -np.inf
            recs[uid] = _top_k_indices(row_scores, topn)
    return recs
