"""Replay theo ngày. Chỉ pha chấm điểm được đọc sự kiện sau ngày gợi ý.

Các hàm _local_* là bản tham chiếu chạy độc lập khi nhánh của A/B/C chưa
có đủ hàm. Không thay thế hàm đã có, không bỏ qua lỗi trong code của nhóm.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import partial
from hashlib import sha256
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


def _evaluate_days(ev, days, users, folder, model, cfg, stats, api, timings=None):
    """Đánh giá top-K của danh sách cuối cùng, giữ thứ hạng sau rerank."""
    rows = []
    W = cfg["eval"]["W"]
    cohort = set(map(int, users))
    for T in days:
        started = perf_counter()
        ranked = np.load(folder / f"{T}.npy", allow_pickle=False)
        recs = {int(u): row[row >= 0].tolist() for u, row in zip(users, ranked)}
        window = ev.loc[ev.day_index <= T + W]
        new, fam = api.build_targets(window, T, W=W)
        for group, targets in (("new", new), ("fam", fam)):
            valid = {int(u): truth for u, truth in targets.items() if u in cohort and len(truth)}
            for k in cfg["eval"]["K_list"]:
                if valid:
                    values = _metric_values(api.evaluate(recs, valid, k), k)
                else:
                    values = {f"Recall@{k}": np.nan, f"NDCG@{k}": np.nan}
                for metric, value in values.items():
                    rows.append((T, model, group, metric, value, len(valid), *stats[T]))
        elapsed = perf_counter() - started
        if timings is not None:
            timings[T]["evaluate_s"] = elapsed
        LOG.info("Chấm %s T=%d %.3fs", model, T, elapsed)
    return pd.DataFrame(rows, columns=METRIC_COLUMNS)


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


def _resolve_rerank_settings(cfg):
    """Đọc cấu hình rerank: 'fixed' (rho cố định) hoặc 'personalized' (rho_u)."""
    rerank_cfg = cfg["rerank"]
    mode = str(rerank_cfg.get("mode", "fixed"))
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

    repeat = api.repeat_scores(history, T, opts["tau"], n_users, n_items).tocsr()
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


@threadpool_limits.wrap(limits=1, user_api="blas")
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
):
    """Chạy 'popularity' hoặc 'als'. Trả ReplayResult(metrics, demo).

    model cũng có thể là dict X, Y của B đã xác nhận huấn luyện đến T_start.
    Với dict X,Y cũ không có metadata, bên gọi xác nhận mốc huấn luyện.
    Replay chính thức luôn yêu cầu đầy đủ thông tin từ script 04.
    Không dùng nhóm demo để lọc tập người được tính metric.
    """
    replay_started = perf_counter()
    if isinstance(model, Mapping):
        checkpoint, model = model, "als"
    if model not in ("popularity", "als"):
        raise ValueError("model phải là popularity hoặc als")
    opts, replay = cfg["model"], cfg["replay"]
    if api is None:
        api = get_backend(strict=replay["strict_contracts"])
    elif replay["strict_contracts"]:
        # Không cho phép bỏ qua kiểm tra bằng cách truyền api có sẵn.
        _check_backend(api, strict=True, log_steps=False)
    mode = mode or opts["mode"]
    start = replay["replay_start"] if T_start is None else T_start
    end = replay["replay_end"] if T_end is None else T_end
    if start > end or end + cfg["eval"]["W"] > cfg["time"]["test_end"]:
        raise ValueError("Mốc replay không hợp lệ hoặc cửa sổ đánh giá vượt test_end")
    if max(cfg["eval"]["K_list"]) > cfg["eval"]["N"] or min(cfg["eval"]["K_list"]) < 1:
        raise ValueError("Cần 1 <= K <= N")
    if mode not in ("binary", "freq", "freq_recency"):
        raise ValueError(f"Chế độ không được hỗ trợ: {mode}")
    _resolve_rerank_settings(cfg)
    if opts["retrain_interval"] < 1:
        raise ValueError("Cần retrain_interval dương")
    if (
        min(opts[x] for x in ("f", "lam", "tau", "eps", "batch_size", "n_iter", "retrain_iter"))
        <= 0
    ):
        raise ValueError("Tham số ALS và batch_size phải dương")
    users = np.unique(np.asarray(list(eval_users), dtype=np.int64))
    demos = set(map(int, users if demo_users is None else demo_users))
    if not len(users) or users[0] < 0 or not demos.issubset(set(users)):
        raise ValueError("Cần eval_users hợp lệ và chứa mọi demo_users")
    days = range(start, end + 1)
    X = Y = YtY = None
    if model == "als" and checkpoint is not None:
        # Chỉ dict X,Y thuần của API cũ được xem là đã xác nhận bởi người gọi.
        # Một tệp qua io.load_model có metadata riêng phải qua đủ các kiểm tra.
        legacy = not replay["strict_contracts"] and set(checkpoint) == {"X", "Y"}
        checked = validate_checkpoint(
            checkpoint,
            cfg,
            start,
            mode,
            declared_day=start if legacy else None,
            require_full=not legacy,
        )
        check_history_coverage(checked, ev, start)
        X, Y = (np.array(checked[key], dtype=float, copy=True) for key in ("X", "Y"))
        YtY = Y.T @ Y

    stats, demo, timings, digests = {}, {}, {}, {}

    user_digest = sha256(users.tobytes())
    # Mỗi ngày lưu một mảng số nguyên, xóa tự động sau khi chấm xong.
    with TemporaryDirectory(prefix="mldm-replay-") as tmp:
        folder = Path(tmp)
        for T in days:
            started = perf_counter()
            history = ev.loc[ev.day_index <= T]
            active = history.loc[history.day_index == T, "user_idx"].unique()
            n_users = max(int(users[-1]) + 1, len(X) if X is not None else 0)
            n_items = len(Y) if Y is not None else 0
            if not history.empty:
                n_users = max(n_users, int(history.user_idx.max()) + 1)
                n_items = max(n_items, int(history.track_idx.max()) + 1)
            folds, retrained, C = 0, False, None
            fit_s = 0.0
            fold_s = 0.0
            if model == "als" and n_items:
                C = api.compute_confidence(
                    history, T, mode, opts["alpha"], opts["tau"], opts["eps"], n_users, n_items
                ).tocsr()
                C.sum_duplicates()
                C.eliminate_zeros()
                C.sort_indices()
                if C.shape != (n_users, n_items):
                    raise ValueError(f"Sai kích thước confidence tại T={T}")
                if X is None:
                    fit_start = perf_counter()
                    X, Y, _ = api.train_als(
                        C, opts["f"], opts["lam"], n_iter=opts["n_iter"], seed=cfg["seed"]
                    )
                    YtY = Y.T @ Y
                    fit_s = perf_counter() - fit_start
                else:
                    X = _pad(X, n_users)
                    # Bài vừa xuất hiện có vector 0 cho tới lần huấn luyện lại.
                    if len(Y) < n_items:
                        Y = _pad(Y, n_items)
                        YtY = Y.T @ Y
                if T > start:
                    fold_start = perf_counter()
                    for u in active:
                        a, b = C.indptr[u : u + 2]
                        X[u] = api.fold_in(Y, C.indices[a:b], C.data[a:b], opts["lam"], YtY=YtY)
                        folds += 1
                    fold_s = perf_counter() - fold_start
                    if replay["retrain"] and (T - start) % opts["retrain_interval"] == 0:
                        fit_start = perf_counter()
                        X, Y, _ = api.train_als(
                            C,
                            Y.shape[1],
                            opts["lam"],
                            n_iter=opts["retrain_iter"],
                            seed=cfg["seed"],
                            Y0=Y,
                        )
                        YtY = Y.T @ Y
                        retrained = True
                        fit_s = perf_counter() - fit_start
                if on_fit is not None and (T == start or retrained):
                    on_fit(T, mode, X, Y)
            rank_start = perf_counter()
            ranked, demo[T] = _recommend(
                users, demos, history, T, n_users, n_items, cfg, api, X, Y, C
            )
            rank_s = perf_counter() - rank_start
            digest = user_digest.copy()
            digest.update(ranked)
            digests[T] = digest.hexdigest()
            np.save(folder / f"{T}.npy", ranked, allow_pickle=False)
            stats[T] = len(active), folds
            timings[T] = {
                "predict_s": perf_counter() - started,
                "fit_s": fit_s,
                "fold_s": fold_s,
                "rank_s": rank_s,
                "retrained": retrained,
                "fold_in": folds,
            }
            LOG.info(
                "%s/%s T=%d active=%d fold_in=%d retrain=%s %.3fs",
                model,
                mode,
                T,
                len(active),
                folds,
                retrained,
                perf_counter() - started,
            )
            del history, C, ranked

        del X, Y, YtY
        metrics = _evaluate_days(ev, days, users, folder, model, cfg, stats, api, timings)
    return ReplayResult(metrics, demo, timings, digests, perf_counter() - replay_started)
