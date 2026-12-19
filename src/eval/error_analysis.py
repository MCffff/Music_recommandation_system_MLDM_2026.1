"""Error analysis: metrics by user activity, by item popularity, and sample users.

Every function takes recommendations as ``{user: [track, ...]}`` and uses only
events with ``day_index <= T`` for history, so it cannot leak the future.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet

import numpy as np
import pandas as pd

from src.eval.metrics import bootstrap_ci, evaluate

QUARTILES: tuple[str, ...] = ("Q1", "Q2", "Q3", "Q4")
BUCKET_NAMES: dict[int, str] = {0: "hit", 1: "trung bình", 2: "ít người nghe", -1: "ngoài danh mục"}


# --------------------------------------------------------------------------- user activity


def user_activity(events: pd.DataFrame, T: int, n_users: int) -> np.ndarray:
    """Number of plays of each user up to and including day T."""
    hist = events.loc[events["day_index"] <= T, "user_idx"].to_numpy(dtype=np.int64)
    return np.bincount(hist, minlength=n_users)


def activity_quartiles(activity: np.ndarray, users: Sequence[int]) -> pd.Series:
    """Q1 (least active) .. Q4 (most active) over ``users``, equal sizes up to one user.

    Ranks break ties by user id, so the split is deterministic and every quartile is filled
    even when many users share the same play count.
    """
    users = np.asarray(sorted(set(int(u) for u in users)), dtype=np.int64)
    ranks = pd.Series(activity[users], index=users).rank(method="first")
    return pd.qcut(ranks, 4, labels=list(QUARTILES)).astype(str).rename("quartile")


def quartile_ranges(activity: np.ndarray, quartile: pd.Series) -> pd.DataFrame:
    """Smallest and largest play count of each quartile."""
    plays = pd.Series(activity[quartile.index.to_numpy()], index=quartile.index)
    out = plays.groupby(quartile).agg(min_plays="min", median_plays="median", max_plays="max")
    return out.reindex(list(QUARTILES)).reset_index()


def metrics_by_quartile(
    recs: Mapping[int, Sequence[int]],
    targets: Mapping[int, AbstractSet[int]],
    quartile: pd.Series,
    K: int,
    n_boot: int = 1000,
    seed: int = 0,
) -> pd.DataFrame:
    """Mean Recall@K, NDCG@K and HitRate@K per activity quartile, with bootstrap CIs."""
    per_user = evaluate(recs, targets, K)
    per_user = per_user.join(quartile, how="inner")
    rows = []
    for q in QUARTILES:
        part = per_user[per_user["quartile"] == q]
        for metric in (f"Recall@{K}", f"NDCG@{K}", f"HitRate@{K}"):
            if part.empty:
                rows.append({"quartile": q, "metric": metric, "n_users": 0,
                             "value": np.nan, "ci_low": np.nan, "ci_high": np.nan})
                continue
            vals = part[metric].to_numpy(dtype=np.float64)
            lo, hi = bootstrap_ci(vals, n_boot=n_boot, seed=seed)
            rows.append({"quartile": q, "metric": metric, "n_users": len(part),
                         "value": float(vals.mean()), "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- item popularity


def popularity_buckets(
    events: pd.DataFrame,
    T: int,
    n_items: int,
    catalog: np.ndarray,
    hit_frac: float = 0.1,
    mid_frac: float = 0.4,
) -> np.ndarray:
    """Bucket per track: 0 = hit, 1 = medium, 2 = long tail, -1 = outside the catalog.

    Tracks of the catalog (heard up to T) are ranked by the number of distinct listeners up
    to T; the top ``hit_frac`` are hits, the next ``mid_frac`` medium, the rest long tail.
    """
    if not 0 < hit_frac < 1 or not 0 < mid_frac < 1 or hit_frac + mid_frac >= 1:
        raise ValueError("hit_frac and mid_frac must be in (0, 1) and sum to less than 1")
    hist = events.loc[events["day_index"] <= T, ["user_idx", "track_idx"]].drop_duplicates()
    listeners = np.bincount(hist["track_idx"].to_numpy(dtype=np.int64), minlength=n_items)
    catalog = np.asarray(catalog, dtype=np.int64)
    order = catalog[np.lexsort((catalog, -listeners[catalog]))]  # most listened first
    n_hit = int(round(hit_frac * len(order)))
    n_mid = int(round(mid_frac * len(order)))
    bucket = np.full(n_items, -1, dtype=np.int8)
    bucket[order[:n_hit]] = 0
    bucket[order[n_hit:n_hit + n_mid]] = 1
    bucket[order[n_hit + n_mid:]] = 2
    return bucket


def popularity_profile(
    recs: Mapping[int, Sequence[int]],
    targets: Mapping[int, AbstractSet[int]],
    bucket: np.ndarray,
    K: int,
) -> pd.DataFrame:
    """Where the recommendations fall and where the listening actually falls.

    * ``share_recs``: share of recommended slots (top-K) in each bucket.
    * ``share_targets``: share of (user, track) targets in each bucket.
    * ``recall``: of the targets in a bucket, the fraction found in the user's top-K.
    """
    users = [u for u, truth in targets.items() if len(truth)]
    rec_counts = {b: 0 for b in BUCKET_NAMES}
    tgt_counts = {b: 0 for b in BUCKET_NAMES}
    hit_counts = {b: 0 for b in BUCKET_NAMES}
    for u in users:
        top = list(recs.get(u, ()))[:K]
        for item in top:
            rec_counts[int(bucket[int(item)])] += 1
        top_set = set(int(i) for i in top)
        for item in targets[u]:
            b = int(bucket[int(item)])
            tgt_counts[b] += 1
            hit_counts[b] += int(int(item) in top_set)
    n_rec, n_tgt = sum(rec_counts.values()), sum(tgt_counts.values())
    rows = []
    for b, name in BUCKET_NAMES.items():
        rows.append({
            "bucket": name,
            "share_recs": rec_counts[b] / n_rec if n_rec else np.nan,
            "share_targets": tgt_counts[b] / n_tgt if n_tgt else np.nan,
            "n_targets": tgt_counts[b],
            "recall": hit_counts[b] / tgt_counts[b] if tgt_counts[b] else np.nan,
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- sample users


def sample_users(quartile: pd.Series, n: int, seed: int = 0) -> list[int]:
    """Pick ``n`` users, one per activity quartile first, then random ones, deterministic."""
    rng = np.random.default_rng(seed)
    pools = {q: quartile.index[quartile == q].to_numpy() for q in QUARTILES}
    chosen: list[int] = []
    for q in QUARTILES:
        if len(chosen) < n and len(pools[q]):
            chosen.append(int(rng.choice(pools[q])))
    rest = [int(u) for u in quartile.index if int(u) not in chosen]
    rng.shuffle(rest)
    return (chosen + rest)[:n]


def recent_history(events: pd.DataFrame, user: int, T: int, n: int = 10) -> pd.DataFrame:
    """The ``n`` most recently heard distinct tracks of the user up to T, with play counts."""
    h = events.loc[(events["user_idx"] == user) & (events["day_index"] <= T), ["track_idx", "day_index"]]
    if h.empty:
        return pd.DataFrame(columns=["track_idx", "plays", "last_day"])
    g = h.groupby("track_idx")["day_index"].agg(plays="size", last_day="max").reset_index()
    return g.sort_values(["last_day", "plays", "track_idx"], ascending=[False, False, True]).head(n)


def example_markdown(
    user: int,
    group: str,
    quartile: str,
    plays: int,
    history: pd.DataFrame,
    recs_by_model: Mapping[str, Sequence[int]],
    truth: AbstractSet[int],
    bucket: np.ndarray,
    show: int = 10,
) -> str:
    """One sample user: recent history, each model's top list with hits marked, real targets."""
    name = lambda i: BUCKET_NAMES[int(bucket[int(i)])]  # noqa: E731
    lines = [f"### Người dùng {user} (nhóm {group}, {quartile}, {plays} lượt nghe đến T)", ""]
    lines += ["Lịch sử gần đây (bài, số lần nghe, ngày nghe gần nhất):", ""]
    lines += ["| Bài | Lần nghe | Ngày | Độ phổ biến |", "|---|---|---|---|"]
    for r in history.itertuples(index=False):
        lines.append(f"| {r.track_idx} | {r.plays} | {r.last_day} | {name(r.track_idx)} |")
    if history.empty:
        lines.append("| (chưa có lịch sử) | | | |")
    lines.append("")
    for model, rec in recs_by_model.items():
        top = [int(i) for i in rec][:show]
        hits = sum(1 for i in rec if int(i) in truth)
        lines.append(f"**{model}**: {hits}/{len(truth)} bài đáp án nằm trong top {len(rec)}. Top {len(top)}:")
        lines.append("")
        lines.append("| # | Bài | Độ phổ biến | Trúng |")
        lines.append("|---|---|---|---|")
        for pos, item in enumerate(top, 1):
            lines.append(f"| {pos} | {item} | {name(item)} | {'x' if item in truth else ''} |")
        lines.append("")
    got = {int(i) for rec in recs_by_model.values() for i in rec}
    lines.append("Bài người dùng thực sự nghe trong 7 ngày sau (đánh dấu nếu có mô hình nào gợi ý):")
    lines.append("")
    lines.append("| Bài | Độ phổ biến | Có mô hình gợi ý |")
    lines.append("|---|---|---|")
    for item in sorted(truth):
        lines.append(f"| {item} | {name(item)} | {'x' if item in got else ''} |")
    lines.append("")
    return "\n".join(lines)
