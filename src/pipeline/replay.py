"""Replay theo ngày. Chỉ pha chấm điểm được đọc sự kiện sau ngày gợi ý.

Các hàm _local_* là bản tham chiếu chạy độc lập khi nhánh của A/B/C chưa
có đủ hàm. Không thay thế hàm đã có, không bỏ qua lỗi trong code của nhóm.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import partial
from importlib import import_module
from inspect import unwrap
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.linalg import solve
from threadpoolctl import threadpool_limits

from src.pipeline.checkpoint import check_history_coverage, validate_checkpoint
from src.pipeline.handoff import as_dict, read_day, write_day
from src.pipeline.ranking import ALS, EXTRA, MODELS, check_steps, demo_rows, predict
from src.pipeline.ranking import resolve_rerank_settings as _resolve_rerank_settings

LOG = logging.getLogger(__name__)
METRIC_COLUMNS = [
    "T",
    "model",
    "group",
    "metric",
    "value",
    "n_users",
    "active_users",
    "fold_in_count",
]


def _interactions(events, weights, n_users, n_items):
    matrix = sparse.csr_matrix(
        (weights, (events.user_idx.to_numpy(), events.track_idx.to_numpy())),
        shape=(n_users, n_items),
        dtype=np.float64,
    )
    matrix.sum_duplicates()
    matrix.sort_indices()
    return matrix


def _local_repeat(events, T, tau, n_users, n_items):
    weights = np.exp((events.day_index.to_numpy(dtype=float) - T) / tau)
    return _interactions(events, weights, n_users, n_items)


def _local_confidence(events, T, mode, alpha, tau, eps, n_users, n_items):
    """Bản tham chiếu dùng c = 1 + alpha * log(1 + r/eps) cho hai mode đếm."""
    if mode == "freq_recency":
        C = _local_repeat(events, T, tau, n_users, n_items)
    else:
        C = _interactions(events, np.ones(len(events)), n_users, n_items)
    if mode == "binary":
        C.data.fill(1.0 + alpha)
    elif mode in ("freq", "freq_recency"):
        C.data = 1.0 + alpha * np.log1p(C.data / eps)
    else:
        raise ValueError(f"Mode không hợp lệ: {mode}")
    return C


def _local_fold(Y, idx, c, lam, YtY=None):
    gram = Y.T @ Y if YtY is None else YtY
    sub = Y[idx]
    A = gram + (sub.T * (c - 1.0)) @ sub
    A.flat[:: len(A) + 1] += lam
    return solve(A, sub.T @ c, assume_a="pos", check_finite=False)


def _local_train(C, f, lam, n_iter, seed, X0=None, Y0=None):
    """Implicit ALS thưa, không tạo ma trận đặc người dùng × bài hát."""
    rng = np.random.default_rng(seed)
    Y = rng.normal(0, 0.01, (C.shape[1], f)) if Y0 is None else Y0.copy()
    X = np.zeros((C.shape[0], f)) if X0 is None else X0.copy()
    R = C.T.tocsr()
    hist = []

    def update(matrix, fixed, out):
        gram = fixed.T @ fixed
        out.fill(0)
        for row in np.flatnonzero(np.diff(matrix.indptr)):
            a, b = matrix.indptr[row : row + 2]
            out[row] = _local_fold(fixed, matrix.indices[a:b], matrix.data[a:b], lam, gram)

    for _ in range(n_iter):
        update(C, Y, X)
        update(R, X, Y)
        loss = np.sum((X.T @ X) * (Y.T @ Y)) + lam * (np.sum(X * X) + np.sum(Y * Y))
        for u in np.flatnonzero(np.diff(C.indptr)):
            a, b = C.indptr[u : u + 2]
            pred = Y[C.indices[a:b]] @ X[u]
            loss += C.data[a:b] @ ((1 - pred) ** 2) - pred @ pred
        hist.append(float(loss))
    return X, Y, hist


def _top(scores, k):
    """Top-k giảm dần, ưu tiên chỉ số nhỏ khi hòa điểm."""
    if k <= 0:
        return np.empty(0, dtype=int)
    if k >= len(scores):
        return np.argsort(-scores, kind="stable")
    threshold = np.partition(scores, len(scores) - k)[-k]
    above = np.flatnonzero(scores > threshold)
    ties = np.flatnonzero(scores == threshold)[: k - len(above)]
    return np.concatenate((above[np.argsort(-scores[above], kind="stable")], ties))


def _local_score(X_batch, Y, seen=None, topn=20):
    scores = X_batch @ Y.T
    if seen is not None:
        scores[seen.nonzero()] = -np.inf
    top = np.stack([_top(row, topn) for row in scores])
    return top, np.take_along_axis(scores, top, axis=1)


def _local_popularity(events, T, n_items, days=30):
    ids = events.loc[events.day_index > T - days, "track_idx"]
    return np.bincount(ids.to_numpy(dtype=int), minlength=n_items).astype(float)


def _local_rerank(new_list, fam_list, rho, N=20):
    """rho là tỷ lệ bài quen. Bù chéo khi một nguồn thiếu ứng viên."""
    n_fam = min(len(fam_list), max(round(rho * N), N - len(new_list)))
    n_new = min(len(new_list), N - n_fam)
    size = n_new + n_fam
    ranked = []
    used = 0
    for pos in range(size):
        if (pos + 1) * n_fam / size >= used + 0.5:
            ranked.append(fam_list[used])
            used += 1
        else:
            ranked.append(new_list[pos - used])
    return ranked


def _local_targets(events, T, W=7):
    future = events[events.day_index.between(T + 1, T + W)]
    pairs = future[["user_idx", "track_idx"]].drop_duplicates()
    past = events.loc[events.day_index <= T, ["user_idx", "track_idx"]].drop_duplicates()
    tagged = pairs.merge(past, how="left", indicator=True)
    return tuple(
        part.groupby("user_idx").track_idx.agg(set).to_dict()
        for part in (tagged[tagged._merge == "left_only"], tagged[tagged._merge == "both"])
    )


def _local_evaluate(recs, targets, K):
    discounts = 1 / np.log2(np.arange(2, K + 2))
    recalls, ndcgs = [], []
    for u, truth in targets.items():
        if truth:
            hits = [i for i, item in enumerate(recs[u][:K]) if item in truth]
            recalls.append(len(hits) / len(truth))
            ndcgs.append(discounts[hits].sum() / discounts[: len(truth)].sum())
    return {"Recall": np.mean(recalls), "NDCG": np.mean(ndcgs)}


CONTRACTS = {
    "compute_confidence": ("src.models.confidence", _local_confidence),
    "train_als": ("src.models.als", _local_train),
    "fold_in": ("src.models.als", _local_fold),
    "score_users": ("src.models.als", _local_score),
    "popularity_scores": ("src.models.baselines", _local_popularity),
    "repeat_scores": ("src.models.baselines", _local_repeat),
    "rerank": ("src.rec.rerank", _local_rerank),
    "build_targets": ("src.eval.targets", _local_targets),
    "evaluate": ("src.eval.metrics", _local_evaluate),
}


def resolve(module, name):
    try:
        mod = import_module(module)
    except ModuleNotFoundError as exc:
        if exc.name == module or module.startswith(exc.name + "."):
            return None
        raise
    return getattr(mod, name, None)


def function_info(fn):
    """Trả tên đầy đủ và tên dự phòng, kể cả khi hàm được bọc bởi partial."""
    fn = unwrap(fn)
    while isinstance(fn, partial):
        fn = unwrap(fn.func)
    module = getattr(fn, "__module__", type(fn).__module__)
    qualname = getattr(fn, "__qualname__", type(fn).__qualname__)
    name = getattr(fn, "__name__", qualname.rsplit(".", 1)[-1])
    return f"{module}.{qualname}", name if name.startswith("_local_") else None


def _check_backend(api, *, strict, log_steps):
    """Kiểm tra toàn bộ hàm đã chọn trước khi đọc dữ liệu hoặc chạy replay."""
    steps = ("load_events", *CONTRACTS) if hasattr(api, "load_events") else CONTRACTS
    missing = []
    for name in steps:
        fn = getattr(api, name, None)
        if not callable(fn):
            # Chỉ có thể xảy ra khi truyền trực tiếp một api chưa đầy đủ.
            missing.append(name)
            continue
        qualified, fallback = function_info(fn)
        if log_steps:
            status = f"FALLBACK: {fallback}" if fallback else "REAL"
            LOG.info("%s -> %s (%s)", name, qualified, status)
        if fallback:
            missing.append(f"{CONTRACTS[name][0]}.{name}" if name in CONTRACTS else name)

    if log_steps:
        LOG.info("Backend: %d/%d REAL", len(steps) - len(missing), len(steps))
    if strict and missing:
        message = "Replay chính thức thiếu hàm thật: " + ", ".join(missing)
        LOG.error(message)
        raise RuntimeError(message)
    return tuple(missing)


def get_backend(strict=False, local_only=False, *, load_events=None):
    """Chọn một lần các hàm dùng cho replay. CLI kiểm tra thêm loader của A."""
    functions = {}
    if load_events is not None:
        functions["load_events"] = load_events
    for name, (module, local) in CONTRACTS.items():
        fn = None if local_only else resolve(module, name)
        functions[name] = fn if callable(fn) else local
    if not local_only:
        functions.update({name: resolve(mod, name) for name, mod in EXTRA.items()})
    api = SimpleNamespace(**functions)
    api.reference_functions = _check_backend(api, strict=strict, log_steps=True)
    if api.reference_functions and not local_only:
        LOG.warning("Dùng bản tham chiếu của D cho: %s", ", ".join(api.reference_functions))
    return api


def _metric_values(result, k):
    """Đọc số tổng hợp, cột điểm từng user hoặc dict user -> dict điểm."""
    if isinstance(result, Mapping):
        if (
            result
            and all(isinstance(v, Mapping) for v in result.values())
            and not any(str(key).lower().startswith("recall") for key in result)
        ):
            result = pd.DataFrame.from_dict(result, orient="index")
        if isinstance(result, Mapping):
            result = pd.DataFrame({key: pd.Series(value) for key, value in result.items()})
    if not isinstance(result, pd.DataFrame):
        raise TypeError("evaluate phải trả về dict hoặc DataFrame")
    if {"metric", "value"} <= set(result.columns):
        result = result.groupby("metric").value.mean().to_frame().T
    columns = {str(col).lower().replace("_", "@"): col for col in result}
    values = {}
    for label in ("Recall", "NDCG"):
        key = label.lower()
        col = next((columns[x] for x in (f"{key}@{k}", f"{key}@k", key) if x in columns), None)
        if col is None:
            raise ValueError(f"Thiếu {label}@{k} trong {list(result)}")
        value = float(pd.to_numeric(result[col]).mean())
        if not np.isfinite(value) or not -1e-9 <= value <= 1 + 1e-9:
            raise ValueError(f"{label}@{k} không hợp lệ: {value}")
        values[f"{label}@{k}"] = value
    return values


@dataclass
class ReplayResult:
    metrics: pd.DataFrame
    # Chỉ giữ điểm chi tiết của người dùng demo trong RAM.
    demo: dict
    timings: dict = field(default_factory=dict)
    rank_digests: dict = field(default_factory=dict)
    elapsed_s: float = 0.0


def _pad(matrix, rows):
    if len(matrix) >= rows:
        return matrix
    return np.pad(matrix, ((0, rows - len(matrix)), (0, 0)))


def _compute_personalized_rhos(history, T, a, prior, target_users):
    """Tính rho_u chỉ từ lịch sử day_index <= T (ưu tiên hàm thật của A)."""
    fn = resolve("src.rec.rerank", "compute_user_rhos")
    if callable(fn):
        return fn(history, T, a=a, prior=prior, users=target_users)
    hist = history.loc[history["day_index"] <= T, ["user_idx", "track_idx"]]
    rhos = {}
    if len(hist) > 0:
        grouped = hist.groupby("user_idx")["track_idx"]
        n_listens = grouped.size()
        n_repeats = n_listens - grouped.nunique()
        for u, rep, total in zip(
            n_listens.index.to_numpy(),
            n_repeats.to_numpy(),
            n_listens.to_numpy(),
        ):
            denom = float(total) + a
            rhos[int(u)] = prior if denom == 0.0 else float((float(rep) + a * prior) / denom)
    return {int(u): rhos.get(int(u), prior) for u in target_users}


def _recommend(
    users,
    demo_users,
    history,
    T,
    n_users,
    n_items,
    cfg,
    api,
    X=None,
    Y=None,
    C=None,
    *,
    focus_user=None,
):
    """Trả thứ hạng top-N và hai cột có điểm cho giao diện."""
    N = cfg["eval"]["N"]
    opts = cfg["model"]
    ranked = np.full((len(users), N), -1, dtype=np.int64)
    samples = {}
    popularity = np.asarray(
        api.popularity_scores(history, T, n_items, days=cfg["replay"]["popularity_days"]),
        dtype=float,
    )
    if popularity.shape != (n_items,) or not np.isfinite(popularity).all():
        raise ValueError("popularity_scores phải trả một điểm hữu hạn cho mỗi bài")
    # Không đề xuất mã bài chưa từng xuất hiện tính đến T, kể cả khi
    # id_maps hoặc checkpoint có hàng dự trữ cho các mã này.
    catalog = np.unique(history.track_idx.to_numpy(dtype=np.int64))
    popular = catalog[_top(popularity[catalog], N)].tolist()
    if X is None:
        ranked[:, : len(popular)] = popular
        seen_demo = history[history.user_idx.isin(demo_users)].groupby("user_idx").track_idx
        seen_sets = seen_demo.agg(set).to_dict()
        for u in demo_users:
            samples[u] = _details(popular, seen_sets.get(u, set()), popularity)
        return ranked, samples

    repeat = api.repeat_scores(
        history, T, cfg["replay"].get("repeat_tau", 14.0), n_users, n_items
    ).tocsr()
    repeat.sort_indices()
    if repeat.shape != C.shape:
        raise ValueError("repeat_scores và compute_confidence khác kích thước")
    compact = len(catalog) < n_items
    factors = Y[catalog] if compact else Y
    # B dùng float32. Tránh ép lại toàn bộ Y cho từng lô người dùng.
    if function_info(api.score_users)[0] == "src.models.als.score_users":
        factors = np.ascontiguousarray(factors, dtype=np.float32)
    seen = C[:, catalog].tocsr() if compact else C
    warm = np.flatnonzero(np.diff(C.indptr)[users] > 0)
    cold = np.flatnonzero(np.diff(C.indptr)[users] == 0)
    ranked[cold, : len(popular)] = popular
    for u in demo_users:
        if C.indptr[u] == C.indptr[u + 1]:
            samples[u] = _details(popular, set(), popularity)

    rerank_mode, fixed_rho, rerank_a, rerank_prior = _resolve_rerank_settings(cfg)
    user_rhos = None
    if rerank_mode == "personalized" and len(warm) > 0:
        target_users = [int(focus_user)] if focus_user is not None else users[warm].tolist()
        user_rhos = _compute_personalized_rhos(history, T, rerank_a, rerank_prior, target_users)

    # Hạn chế bộ nhớ cho ma trận điểm theo lô.
    budget = cfg["replay"]["score_memory_mb"] * 1024**2
    batch_size = min(opts["batch_size"], max(1, budget // max(1, 24 * len(catalog))))
    for i in range(0, len(warm), batch_size):
        positions = warm[i : i + batch_size]
        batch = users[positions]
        # Tính trực tiếp giữ đúng kích thước lô và vị trí của người đang xem.
        # Phép nhân float32 một hàng có thể làm đổi thứ tự các bài gần bằng điểm.
        if focus_user is not None and focus_user not in batch:
            continue
        top, values = api.score_users(
            X[batch], factors, seen=seen[batch], topn=min(N, len(catalog))
        )
        for pos, ids, scores in zip(positions, top, values):
            u = int(users[pos])
            if focus_user is not None and u != focus_user:
                continue
            a, b = C.indptr[u : u + 2]
            heard = set(C.indices[a:b].tolist())
            new = {}
            for j, score in zip(ids, scores):
                if 0 <= j < len(catalog) and np.isfinite(score):
                    item = int(catalog[j])
                    if item not in heard:
                        new[item] = float(score)
            a, b = repeat.indptr[u : u + 2]
            idx, weight = repeat.indices[a:b], repeat.data[a:b]
            fam = {
                int(idx[j]): float(weight[j])
                for j in _top(weight, N)
                if idx[j] in heard and np.isfinite(weight[j])
            }
            rho_u = fixed_rho if rerank_mode == "fixed" else user_rhos.get(u, rerank_prior)
            order = api.rerank(list(new), list(fam), rho_u, N=N)
            order = [int(item) for item in order]
            all_scores = {**new, **fam}
            if (
                len(order) != min(N, len(all_scores))
                or len(set(order)) != len(order)
                or not set(order).issubset(all_scores)
            ):
                raise ValueError(f"rerank trả thiếu, trùng hoặc sai ứng viên ở T={T}, user={u}")
            ranked[pos, : len(order)] = order
            if u in demo_users:
                samples[u] = _details(order, heard, all_scores)
    return ranked, samples


def _details(order, heard, scores):
    result = {"fam": [], "new": []}
    for item in order:
        group = "fam" if item in heard else "new"
        result[group].append({"track_idx": int(item), "score": float(scores[item])})
    return result


def _evaluate_saved(ev, days, paths, models, cfg, stats, api, results, seed):
    """Xây nhãn một lần cho từng mốc sau khi đã lưu toàn bộ gợi ý."""
    rows = {m: [] for m in models}
    W = cfg["eval"]["W"]
    for T in days:
        started = perf_counter()
        new, fam = api.build_targets(ev.loc[ev.day_index <= T + W], T, W=W)
        shared = perf_counter() - started
        for model in models:
            started = perf_counter()
            users, groups, meta = read_day(paths[T, model], expected=(seed, model, T))
            if meta["digest"] != results[model].rank_digests[T]:
                raise ValueError("Gợi ý không khớp lần chạy")
            cohort = set(users.tolist())
            for group, targets in (("new", new), ("fam", fam)):
                matrix = groups.get(group, groups.get("mixed"))
                if matrix is None:
                    continue
                valid = {int(u): truth for u, truth in targets.items() if u in cohort and truth}
                recs = as_dict(users, matrix, valid)
                for k in cfg["eval"]["K_list"]:
                    values = (
                        _metric_values(api.evaluate(recs, valid, k), k)
                        if valid
                        else {f"Recall@{k}": np.nan, f"NDCG@{k}": np.nan}
                    )
                    for metric, value in values.items():
                        rows[model].append(
                            (T, model, group, metric, value, len(valid), *stats[T, model])
                        )
                del recs
            timing = results[model].timings[T]
            timing["targets_s"] = shared
            timing["evaluate_s"] = perf_counter() - started + shared
    for m, result in results.items():
        result.metrics = pd.DataFrame(rows[m], columns=METRIC_COLUMNS)
        result.elapsed_s = sum(t["predict_s"] + t["evaluate_s"] for t in result.timings.values())


def _settings(cfg, start, end, mode, strategy):
    opts = cfg["model"]
    cap = "val_end" if cfg["replay"].get("split") == "val" else "test_end"
    if start < 1 or start > end or end + cfg["eval"]["W"] > cfg["time"][cap]:
        raise ValueError(f"Mốc replay không hợp lệ hoặc cửa sổ đánh giá vượt {cap}")
    if max(cfg["eval"]["K_list"]) > cfg["eval"]["N"] or min(cfg["eval"]["K_list"]) < 1:
        raise ValueError("Cần 1 <= K <= N")
    if mode not in ("binary", "freq", "freq_recency"):
        raise ValueError(f"Chế độ không được hỗ trợ: {mode}")
    if strategy not in ("no_update", "daily_fold_in", "fold_in_retrain"):
        raise ValueError(f"Chiến lược không hợp lệ: {strategy}")
    _resolve_rerank_settings(cfg)
    if opts["retrain_interval"] < 1:
        raise ValueError("Cần retrain_interval dương")
    if (
        min(opts[x] for x in ("f", "lam", "tau", "eps", "batch_size", "n_iter", "retrain_iter"))
        <= 0
    ):
        raise ValueError("Tham số ALS và batch_size phải dương")


@threadpool_limits.wrap(limits=1, user_api="blas")
def run_models(
    ev,
    models,
    cfg,
    eval_users,
    T_start=None,
    T_end=None,
    *,
    demo_users=None,
    mode=None,
    checkpoint=None,
    api=None,
    on_fit=None,
    strategy=None,
    embeddings=None,
    directory=None,
    shape=None,
    workers=1,
):
    """Dùng chung X, Y, confidence, danh mục và nhãn giữa các mô hình trong một seed."""
    opts, replay = cfg["model"], cfg["replay"]
    strict = replay["strict_contracts"]
    models = tuple(models)
    if not models or len(set(models)) != len(models) or set(models) - set(MODELS):
        raise ValueError(f"Danh sách mô hình không hợp lệ: {models}")
    api = get_backend(strict=strict) if api is None else api
    missing = _check_backend(api, strict=strict, log_steps=False)
    # Tương thích API thử nghiệm cũ khi thiếu backend. Không áp dụng cho strict.
    legacy = (
        bool(missing) and not strict and len(models) == 1 and set(models) <= {"als", "popularity"}
    )
    if not legacy:
        check_steps(api, models, cfg, log=False)
    mode = mode or opts["mode"]
    start = replay["replay_start"] if T_start is None else T_start
    end = replay["replay_end"] if T_end is None else T_end
    strategy = strategy or ("fold_in_retrain" if replay["retrain"] else "daily_fold_in")
    _settings(cfg, start, end, mode, strategy)
    users = np.unique(np.asarray(list(eval_users), dtype=np.int64))
    demos = set(map(int, users if demo_users is None else demo_users))
    if not len(users) or users[0] < 0 or not demos.issubset(set(users)):
        raise ValueError("Cần eval_users hợp lệ và chứa mọi demo_users")
    demo_pos = {u: int(np.searchsorted(users, u)) for u in sorted(demos)}
    days = range(start, end + 1)
    X = Y = YtY = None
    use_als = bool(set(models) & ALS)
    if use_als and checkpoint is not None:
        bare = not strict and set(checkpoint) == {"X", "Y"}
        checked = validate_checkpoint(
            checkpoint,
            cfg,
            start,
            mode,
            declared_day=start if bare else None,
            require_full=not bare,
        )
        check_history_coverage(checked, ev, start)
        X, Y = (np.array(checked[key], dtype=float, copy=True) for key in ("X", "Y"))
        YtY = Y.T @ Y

    results = {m: ReplayResult(pd.DataFrame(), {}) for m in models}
    stats, paths = {}, {}
    extra = {"n_workers": workers} if workers != 1 else {}
    with TemporaryDirectory(prefix="mldm-replay-") as tmp:
        folder = Path(tmp) if directory is None else Path(directory)
        for T in days:
            started = perf_counter()
            history = ev.loc[ev.day_index <= T]
            if history.empty:
                raise ValueError(f"Không có lịch sử đến T={T}")
            active = history.loc[history.day_index == T, "user_idx"].unique()
            n_users = max(
                int(users[-1]) + 1, int(history.user_idx.max()) + 1, len(X) if X is not None else 0
            )
            n_items = max(int(history.track_idx.max()) + 1, len(Y) if Y is not None else 0)
            if shape is not None:
                if n_users > shape[0] or n_items > shape[1]:
                    raise ValueError(f"ID vượt id_maps.json tại T={T}")
                n_users, n_items = shape
            history_s = perf_counter() - started
            folds, retrained, C = 0, False, None
            confidence_s = fit_s = fold_s = 0.0
            if use_als:
                t0 = perf_counter()
                C = api.compute_confidence(
                    history, T, mode, opts["alpha"], opts["tau"], opts["eps"], n_users, n_items
                ).tocsr()
                C.sum_duplicates()
                C.eliminate_zeros()
                C.sort_indices()
                if C.shape != (n_users, n_items):
                    raise ValueError(f"Sai kích thước confidence tại T={T}")
                confidence_s = perf_counter() - t0
                if X is None:
                    t0 = perf_counter()
                    X, Y, _ = api.train_als(
                        C, opts["f"], opts["lam"], n_iter=opts["n_iter"], seed=cfg["seed"], **extra
                    )
                    YtY = Y.T @ Y
                    fit_s = perf_counter() - t0
                else:
                    X = _pad(X, n_users)
                    if len(Y) < n_items:
                        Y = _pad(Y, n_items)
                        YtY = Y.T @ Y
                if T > start and strategy != "no_update":
                    t0 = perf_counter()
                    for u in active:
                        a, b = C.indptr[u : u + 2]
                        X[u] = api.fold_in(Y, C.indices[a:b], C.data[a:b], opts["lam"], YtY=YtY)
                        folds += 1
                    fold_s = perf_counter() - t0
                    if (
                        strategy == "fold_in_retrain"
                        and (T - start) % opts["retrain_interval"] == 0
                    ):
                        t0 = perf_counter()
                        X, Y, _ = api.train_als(
                            C,
                            Y.shape[1],
                            opts["lam"],
                            n_iter=opts["retrain_iter"],
                            seed=cfg["seed"],
                            Y0=Y,
                            **extra,
                        )
                        YtY = Y.T @ Y
                        retrained = True
                        fit_s = perf_counter() - t0
                if on_fit is not None and (T == start or retrained):
                    on_fit(T, mode, X, Y)
            if legacy:
                (model,) = models
                t0 = perf_counter()
                ranked, samples = _recommend(
                    users, demos, history, T, n_users, n_items, cfg, api, X, Y, C
                )
                day_ranks, times = {model: {"mixed": ranked}}, {model: perf_counter() - t0}
                results[model].demo[T] = samples
            else:
                day_ranks, times = predict(
                    history,
                    T,
                    users,
                    models,
                    cfg,
                    api,
                    (n_users, n_items),
                    X=X,
                    Y=Y,
                    C=C,
                    embeddings=embeddings,
                )
                heard = {}
                if demos and "als_rerank" in models:
                    for u in demos:
                        lo, hi = C.indptr[u : u + 2]
                        heard[u] = set(C.indices[lo:hi])
                for model, groups in day_ranks.items():
                    results[model].demo[T] = {
                        u: demo_rows(groups, i, heard.get(u, set())) for u, i in demo_pos.items()
                    }
            for model in models:
                t0 = perf_counter()
                path, key = write_day(folder, cfg["seed"], model, T, users, day_ranks[model])
                io_s = perf_counter() - t0
                paths[T, model] = path
                result = results[model]
                result.rank_digests[T] = key
                uses = model in ALS
                stats[T, model] = len(active), folds if uses else 0
                rank_s = times.get("catalog", 0) + times[model]
                if model == "als_rerank":
                    rank_s += times["als"] + times["pure_repeat"]
                result.timings[T] = {
                    "predict_s": history_s
                    + rank_s
                    + io_s
                    + ((confidence_s + fit_s + fold_s) if uses else 0),
                    "history_s": history_s,
                    "confidence_s": confidence_s if uses else 0.0,
                    "fit_s": fit_s if uses else 0.0,
                    "fold_s": fold_s if uses else 0.0,
                    "rank_s": rank_s,
                    "export_s": io_s,
                    "retrained": retrained and uses,
                    "fold_in": folds if uses else 0,
                }
            LOG.info(
                "seed=%d T=%d active=%d fold_in=%d retrain=%s rank_s=%s total_predict_s=%.4f",
                cfg["seed"],
                T,
                len(active),
                folds,
                retrained,
                times,
                perf_counter() - started,
            )
            del history, C, day_ranks
        del X, Y, YtY
        _evaluate_saved(ev, days, paths, models, cfg, stats, api, results, cfg["seed"])
    return results


def run_replay(
    ev,
    model,
    cfg,
    eval_users,
    T_start=None,
    T_end=None,
    *,
    demo_users=None,
    mode=None,
    checkpoint=None,
    api=None,
    on_fit=None,
    **kwargs,
):
    """Phiên bản một mô hình. Có thể truyền checkpoint theo giao diện cũ."""
    if isinstance(model, Mapping):
        checkpoint, model = model, "als"
    # API một mô hình của A dùng tên "als" cho danh sách trộn khi chọn rerank.mode.
    # API run_models của D luôn tách hai kết quả als và als_rerank.
    key = model
    if model == "als" and "mode" in cfg["rerank"]:
        if api is None:
            api = get_backend(strict=cfg["replay"]["strict_contracts"])
        if not api.reference_functions:
            key = "als_rerank"
    result = run_models(
        ev,
        [key],
        cfg,
        eval_users,
        T_start,
        T_end,
        demo_users=demo_users,
        mode=mode,
        checkpoint=checkpoint,
        api=api,
        on_fit=on_fit,
        **kwargs,
    )[key]
    if key != model:
        result.metrics["model"] = model
    return result
