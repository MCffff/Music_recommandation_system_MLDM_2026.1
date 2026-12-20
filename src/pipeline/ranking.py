"""Xếp hạng từ lịch sử đến T. Các cột là thứ hạng gốc, -1 chỉ là ô trống."""

from __future__ import annotations

import inspect
import logging
from time import perf_counter

import numpy as np

LOG = logging.getLogger(__name__)
DEFAULT_MODELS = ("random", "recent_popularity", "pure_repeat", "als", "als_rerank")
MODELS = (*DEFAULT_MODELS, "item_knn", "popularity")
ALS = {"als", "als_rerank"}
EXTRA = {
    "rank_familiar_from_scores": "src.rec.rerank",
    "compute_user_rhos": "src.rec.rerank",
    "recommend_random": "src.models.baselines",
    "recommend_popularity": "src.models.baselines",
    "recommend_item_knn": "src.models.baselines",
}


def resolve_rerank_settings(cfg):
    """Đọc cấu hình rerank: 'fixed' (rho cố định) hoặc 'personalized' (rho_u)."""
    rerank_cfg = cfg["rerank"]
    # Các cấu hình D cũ có thể chỉ ghi a, còn mode tường minh của A luôn được ưu tiên.
    default = "personalized" if rerank_cfg.get("a") is not None else "fixed"
    mode = str(rerank_cfg.get("mode", default))
    if mode not in ("fixed", "personalized"):
        raise ValueError(f"rerank.mode không hợp lệ: {mode!r} (chỉ hỗ trợ 'fixed'/'personalized')")
    if mode == "fixed":
        rho = float(rerank_cfg["rho"])
        if not np.isfinite(rho) or not 0.0 <= rho <= 1.0:
            raise ValueError("Cần rho trong [0,1]")
        return mode, rho, None, 0.5355
    raw_a = rerank_cfg.get("a")
    if raw_a is None:
        raise ValueError("Chế độ rerank personalized cần hệ số co rerank.a (>= 0)")
    a = float(raw_a)
    if not np.isfinite(a) or a < 0.0:
        raise ValueError(f"rerank.a phải hữu hạn và >= 0, nhận {raw_a!r}")
    prior = float(rerank_cfg.get("prior", 0.5355))
    if not np.isfinite(prior) or not 0.0 <= prior <= 1.0:
        raise ValueError(f"rerank.prior phải hữu hạn và trong [0,1], nhận {prior!r}")
    return mode, None, a, prior


def check_steps(api, models, cfg, *, log=True):
    """Các bước này chỉ bắt buộc khi thực sự dùng. Không có bản thay thế."""
    from src.pipeline.replay import function_info

    needs = set()
    if "random" in models:
        needs.add("recommend_random")
    if set(models) & {"recent_popularity", "popularity"}:
        needs.add("recommend_popularity")
    if set(models) & {"als_rerank", "pure_repeat"}:
        needs.add("rank_familiar_from_scores")
    if "als_rerank" in models and resolve_rerank_settings(cfg)[0] == "personalized":
        needs.add("compute_user_rhos")
    if "item_knn" in models:
        needs.add("recommend_item_knn")
    for name in sorted(needs):
        fn = getattr(api, name, None)
        if not callable(fn) or function_info(fn)[1]:
            raise RuntimeError(f"Thiếu hàm thật {EXTRA[name]}.{name}")
        if log:
            LOG.info("Bước bổ sung %s -> %s [REAL]", name, function_info(fn)[0])


def _pack(mapping, users, n):
    rows = np.full((len(users), n), -1, dtype=np.int32)
    for i, u in enumerate(users):
        ids = mapping[int(u)]
        rows[i, : len(ids)] = ids
    return rows


def _batch_size(cfg, size):
    budget = cfg["replay"]["score_memory_mb"] * 1024**2
    return min(cfg["model"]["batch_size"], max(1, int(budget // max(1, 24 * size))))


def _als(users, catalog, X, Y, C, api, cfg, popular, focus_user=None, *, familiar=True):
    """Giữ tập ứng viên như src.eval.experiments.als_recommendations, chấm theo lô."""
    n = cfg["eval"]["N"]
    new = np.full((len(users), n), -1, dtype=np.int32)
    fam = np.full_like(new, -1) if familiar else None
    warm = np.diff(C.indptr)[users] > 0
    new[~warm, : len(popular)] = popular
    positions = np.flatnonzero(warm)
    factors = np.asarray(Y[catalog], dtype=np.float32, order="C")
    seen = C[:, catalog].tocsr()
    batch = _batch_size(cfg, len(catalog))
    for start in range(0, len(positions), batch):
        pos = positions[start : start + batch]
        ids = users[pos]
        if focus_user is not None and focus_user not in ids:
            continue
        top, scores = api.score_users(X[ids], factors, seen=seen[ids], topn=min(n, len(catalog)))
        ranked = np.where(np.isfinite(scores), catalog[top], -1)
        new[pos, : ranked.shape[1]] = ranked
        if familiar:
            for row, u in zip(pos, ids):
                lo, hi = C.indptr[u : u + 2]
                known = C.indices[lo:hi]
                values = Y[known] @ X[u]
                best = np.lexsort((known, -values))[:n]
                fam[row, : len(best)] = known[best]
    return new, fam


def predict(
    history,
    T,
    users,
    models,
    cfg,
    api,
    shape,
    *,
    X=None,
    Y=None,
    C=None,
    embeddings=None,
    focus_user=None,
):
    """Trả danh sách theo nhóm của C cùng thời gian thực của từng bước dùng chung."""
    if len(history) and history.day_index.max() > T:
        raise ValueError("Có sự kiện tương lai trong pha dự đoán")
    n_users, n_items = shape
    n, opts = cfg["eval"]["N"], cfg["replay"]
    catalog = np.sort(history.track_idx.unique().astype(np.int64))
    if not len(catalog):
        raise ValueError(f"Danh mục rỗng tại T={T}")
    models = set(models)
    out, times = {}, {}
    start = perf_counter()
    pop = api.popularity_scores(history, T, n_items, days=opts["popularity_days"])
    popular = catalog[np.lexsort((catalog, -pop[catalog]))[:n]].tolist()
    times["catalog"] = perf_counter() - start
    if "random" in models:
        start = perf_counter()
        out["random"] = {}
        for group in ("new", "fam"):
            recs = api.recommend_random(
                history,
                T,
                users,
                n_items,
                topn=n,
                base_seed=cfg["seed"],
                valid_items=catalog,
                group=group,
            )
            out["random"][group] = _pack(recs, users, n)
            del recs
        times["random"] = perf_counter() - start
    for model in sorted(models & {"recent_popularity", "popularity"}):
        start = perf_counter()
        recs = api.recommend_popularity(
            history,
            T,
            users,
            n_items,
            topn=n,
            days=opts["popularity_days"],
            valid_items=catalog,
            group="new",
        )
        out[model] = {"new": _pack(recs, users, n)}
        del recs
        times[model] = perf_counter() - start
    if "item_knn" in models:
        start = perf_counter()
        if embeddings is None or embeddings.ndim != 2 or catalog[-1] >= len(embeddings):
            raise ValueError("Thiếu embeddings.npy hoặc sai ánh xạ track_idx")
        extra = {}
        if "weighting" in inspect.signature(api.recommend_item_knn).parameters:
            extra["weighting"] = "recency"
        recs = api.recommend_item_knn(
            history,
            T,
            users,
            embeddings,
            tau=opts.get("knn_tau", 7.0),
            topn=n,
            valid_items=catalog,
            batch_size=_batch_size(cfg, len(embeddings)),
            **extra,
        )
        known = set(map(int, history.user_idx.unique()))
        for uid, items in recs.items():
            if not items and uid not in known:
                recs[uid] = popular
        out["item_knn"] = {"new": _pack(recs, users, n)}
        del recs
        times["item_knn"] = perf_counter() - start
    if models & {"pure_repeat", "als_rerank"}:
        start = perf_counter()
        repeat = api.repeat_scores(
            history, T, opts.get("repeat_tau", 14.0), n_users, n_items
        ).tocsr()
        fam = np.full((len(users), n), -1, dtype=np.int32)
        for i, u in enumerate(users):
            if focus_user is not None and u != focus_user:
                continue
            order = api.rank_familiar_from_scores(repeat, int(u), limit=n)
            fam[i, : len(order)] = order
        del repeat
        if "pure_repeat" in models:
            out["pure_repeat"] = {"fam": fam}
        times["pure_repeat"] = perf_counter() - start
    if models & ALS:
        start = perf_counter()
        new, seen = _als(
            users, catalog, X, Y, C, api, cfg, popular, focus_user, familiar="als" in models
        )
        if "als" in models:
            out["als"] = {"new": new, "fam": seen}
        times["als"] = perf_counter() - start
    if "als_rerank" in models:
        start = perf_counter()
        _, fixed_rho, a, prior = resolve_rerank_settings(cfg)
        rhos = (
            None if a is None else api.compute_user_rhos(history, T, a=a, prior=prior, users=users)
        )
        mixed = np.full_like(new, -1)
        for i, u in enumerate(users):
            if focus_user is not None and u != focus_user:
                continue
            left, right = new[i], fam[i]
            fresh, familiar = left[left >= 0].tolist(), right[right >= 0].tolist()
            rho = fixed_rho if rhos is None else rhos[int(u)]
            order = api.rerank(fresh, familiar, rho, N=n)
            if (
                len(order) != min(n, len(catalog))
                or len(set(order)) != len(order)
                or not set(order).issubset(fresh + familiar)
            ):
                raise ValueError(f"Rerank thiếu, trùng hoặc sai ứng viên, T={T}, user={u}")
            mixed[i, : len(order)] = order
        out["als_rerank"] = {"mixed": mixed}
        times["als_rerank"] = perf_counter() - start
    return out, times


def demo_rows(groups, i, heard):
    """Giữ hạng trong danh sách gốc. Không gán điểm giả cho Random hay kNN."""
    details = {"fam": [], "new": []}
    for key, matrix in groups.items():
        for rank, item in enumerate(matrix[i], 1):
            if item < 0:
                continue
            group = ("fam" if int(item) in heard else "new") if key == "mixed" else key
            details[group].append({"track_idx": int(item), "rank": rank})
    return details
