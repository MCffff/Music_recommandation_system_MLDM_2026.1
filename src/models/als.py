"""Implicit ALS training, objective, fold-in, scoring, and model saving."""

from __future__ import annotations

from collections.abc import Mapping
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import shared_memory
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import scipy.sparse as sp
from scipy.linalg import LinAlgError, cho_factor, cho_solve
from threadpoolctl import threadpool_limits

from src.common.io import save_model


def prepare_confidence_matrices(
    C: sp.spmatrix,
) -> tuple[sp.csr_matrix, sp.csc_matrix]:
    """Build CSR and CSC sparse confidence matrices for alternating updates."""
    C_csr = C.tocsr()
    if not C_csr.has_canonical_format:
        C_csr.sum_duplicates()
        C_csr.sort_indices()
    C_csc = C_csr.tocsc()
    return C_csr, C_csc


def fold_in(
    Y: np.ndarray,
    idx: np.ndarray,
    c: np.ndarray,
    lam: float,
    YtY: np.ndarray | None = None,
) -> np.ndarray:
    """Solve the closed-form weighted Ridge subproblem for a single vector.

    Solves:
        (Y^T Y + Y_idx^T diag(c - 1) Y_idx + lam * I) x = Y_idx^T c
    """
    if lam <= 0:
        raise ValueError(f"lam must be positive, got {lam}")

    f = Y.shape[1]
    if len(idx) == 0:
        return np.zeros(f, dtype=np.float64)

    if YtY is None:
        YtY = Y.T @ Y

    Yi = np.asarray(Y[idx], dtype=np.float64)
    c_arr = np.asarray(c, dtype=np.float64)

    A = np.asarray(YtY, dtype=np.float64) + (Yi.T * (c_arr - 1.0)) @ Yi
    A.flat[:: f + 1] += lam
    b = Yi.T @ c_arr

    try:
        factor = cho_factor(A, lower=True, check_finite=False)
        return cho_solve(factor, b, check_finite=False)
    except (LinAlgError, np.linalg.LinAlgError):
        return np.linalg.solve(A, b)


def _solve_row_chunk_worker(
    args: tuple[
        str,
        tuple[int, int],
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        float,
        np.ndarray,
    ],
) -> tuple[np.ndarray, np.ndarray]:
    """Worker solving a batch of active rows with single-threaded BLAS."""
    shm_name, y_shape, row_ids, sub_indptr, sub_indices, sub_data, lam, YtY = args
    shm = shared_memory.SharedMemory(name=shm_name)
    try:
        Y = np.ndarray(y_shape, dtype=np.float64, buffer=shm.buf)
        f = y_shape[1]
        out = np.empty((len(row_ids), f), dtype=np.float64)
        with threadpool_limits(limits=1, user_api="blas"):
            for k in range(len(row_ids)):
                s, e = int(sub_indptr[k]), int(sub_indptr[k + 1])
                out[k] = fold_in(Y, sub_indices[s:e], sub_data[s:e], lam, YtY=YtY)
        return row_ids, out
    finally:
        shm.close()


def _build_chunk_tasks(
    R_csr: sp.csr_matrix,
    active_rows: np.ndarray,
    shm_name: str,
    y_shape: tuple[int, int],
    lam: float,
    YtY: np.ndarray,
    n_chunks: int,
) -> list[tuple[Any, ...]]:
    """Partition active rows and slice their CSR payloads for worker processes."""
    splits = np.array_split(active_rows, min(n_chunks, len(active_rows)))
    indptr = R_csr.indptr
    indices = R_csr.indices
    data = R_csr.data
    tasks = []
    for chunk in splits:
        if len(chunk) == 0:
            continue
        lengths = indptr[chunk + 1] - indptr[chunk]
        sub_indptr = np.empty(len(chunk) + 1, dtype=np.int64)
        sub_indptr[0] = 0
        np.cumsum(lengths, out=sub_indptr[1:])
        total_nnz = int(sub_indptr[-1])
        sub_indices = np.empty(total_nnz, dtype=indices.dtype)
        sub_data = np.empty(total_nnz, dtype=np.float64)
        for pos, u in enumerate(chunk):
            s_src, e_src = int(indptr[u]), int(indptr[u + 1])
            s_dst, e_dst = int(sub_indptr[pos]), int(sub_indptr[pos + 1])
            sub_indices[s_dst:e_dst] = indices[s_src:e_src]
            sub_data[s_dst:e_dst] = data[s_src:e_src]
        tasks.append((shm_name, y_shape, chunk, sub_indptr, sub_indices, sub_data, lam, YtY))
    return tasks


def update_side(
    R: sp.spmatrix,
    Y: np.ndarray,
    lam: float,
    n_workers: int = 1,
    executor: ProcessPoolExecutor | None = None,
) -> np.ndarray:
    """Update all latent vectors on one side given the fixed opposite matrix."""
    if n_workers < 1:
        raise ValueError(f"n_workers must be >= 1, got {n_workers}")

    R_csr = R.tocsr()
    if R_csr.shape[1] != Y.shape[0]:
        raise ValueError(
            f"Shape mismatch: R has {R_csr.shape[1]} cols, Y has {Y.shape[0]} rows"
        )

    Y_arr = np.ascontiguousarray(Y, dtype=np.float64)
    YtY = Y_arr.T @ Y_arr
    X = np.zeros((R_csr.shape[0], Y_arr.shape[1]), dtype=np.float64)
    active_rows = np.flatnonzero(np.diff(R_csr.indptr) > 0)
    if len(active_rows) == 0:
        return X

    if n_workers == 1 and executor is None:
        indptr = R_csr.indptr
        indices = R_csr.indices
        data = R_csr.data
        for u in active_rows:
            s, e = int(indptr[u]), int(indptr[u + 1])
            X[u] = fold_in(Y_arr, indices[s:e], data[s:e], lam, YtY=YtY)
        return X

    workers = max(1, int(n_workers))
    # Share Y read-only across spawned workers to avoid pickling Y per chunk.
    shm = shared_memory.SharedMemory(create=True, size=Y_arr.nbytes)
    try:
        shared_Y = np.ndarray(Y_arr.shape, dtype=np.float64, buffer=shm.buf)
        shared_Y[:] = Y_arr
        n_chunks = min(len(active_rows), max(workers * 2, workers))
        tasks = _build_chunk_tasks(
            R_csr, active_rows, shm.name, Y_arr.shape, lam, YtY, n_chunks=n_chunks
        )
        if executor is not None:
            for row_ids, block in executor.map(_solve_row_chunk_worker, tasks):
                X[row_ids] = block
        else:
            with ProcessPoolExecutor(max_workers=workers) as own_executor:
                for row_ids, block in own_executor.map(_solve_row_chunk_worker, tasks):
                    X[row_ids] = block
    finally:
        shm.close()
        shm.unlink()
    return X


def update_users(
    C_csr: sp.spmatrix,
    Y: np.ndarray,
    lam: float,
    n_workers: int = 1,
    executor: ProcessPoolExecutor | None = None,
) -> np.ndarray:
    """Update user factor matrix X using row-compressed confidence matrix C_csr."""
    return update_side(C_csr, Y, lam, n_workers=n_workers, executor=executor)


def update_items(
    C_csc: sp.spmatrix,
    X: np.ndarray,
    lam: float,
    n_workers: int = 1,
    executor: ProcessPoolExecutor | None = None,
) -> np.ndarray:
    """Update item factor matrix Y symmetrically using column-compressed C_csc."""
    C_csc_mat = C_csc.tocsc()
    return update_side(C_csc_mat.T, X, lam, n_workers=n_workers, executor=executor)


def objective(
    R: sp.spmatrix,
    X: np.ndarray,
    Y: np.ndarray,
    lam: float,
    batch_size: int = 500_000,
) -> float:
    """Compute weighted ALS objective J(X, Y) without forming the dense N x M matrix.

    Uses the decomposition:
        J = sum_u x_u^T (Y^T Y) x_u
          + sum_{(u, i) in obs} [c_{ui} (1 - x_u^T y_i)^2 - (x_u^T y_i)^2]
          + lam * (||X||_F^2 + ||Y||_F^2)
    Observed pairs are evaluated in batches of at most ``batch_size`` entries.
    """
    if lam <= 0:
        raise ValueError(f"lam must be positive, got {lam}")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")

    R_csr = R.tocsr()
    if not R_csr.has_canonical_format:
        R_csr.sum_duplicates()

    X_arr = np.asarray(X, dtype=np.float64)
    Y_arr = np.asarray(Y, dtype=np.float64)
    if R_csr.shape != (X_arr.shape[0], Y_arr.shape[0]):
        raise ValueError(
            f"Shape mismatch: R={R_csr.shape}, X={X_arr.shape}, Y={Y_arr.shape}"
        )
    if X_arr.shape[1] != Y_arr.shape[1]:
        raise ValueError(
            f"Latent dimension mismatch: X has {X_arr.shape[1]}, Y has {Y_arr.shape[1]}"
        )

    all_pairs = float(np.sum((X_arr.T @ X_arr) * (Y_arr.T @ Y_arr)))
    reg = float(lam * (np.sum(X_arr * X_arr) + np.sum(Y_arr * Y_arr)))

    obs_term = 0.0
    indptr = R_csr.indptr
    indices = R_csr.indices
    data = R_csr.data
    n_users = R_csr.shape[0]

    u_start = 0
    while u_start < n_users:
        s = indptr[u_start]
        u_end = u_start + 1
        while u_end < n_users and (indptr[u_end + 1] - s) <= batch_size:
            u_end += 1
        e = indptr[u_end]

        if e > s:
            if e - s <= batch_size:
                rows = np.repeat(np.arange(u_start, u_end), np.diff(indptr[u_start : u_end + 1]))
                cols = indices[s:e]
                c_vals = data[s:e]
                pred = np.einsum("nf,nf->n", X_arr[rows], Y_arr[cols])
                obs_term += float(np.sum(c_vals * (1.0 - pred) ** 2 - pred ** 2))
            else:
                # Single row exceeds batch_size: chunk its observed items directly.
                xu = X_arr[u_start]
                for offset in range(s, e, batch_size):
                    stop = min(offset + batch_size, e)
                    pred = Y_arr[indices[offset:stop]] @ xu
                    c_vals = data[offset:stop]
                    obs_term += float(np.sum(c_vals * (1.0 - pred) ** 2 - pred ** 2))
        u_start = u_end

    return all_pairs + obs_term + reg


def train_als(
    C: sp.spmatrix,
    f: int,
    lam: float,
    n_iter: int = 15,
    seed: int = 0,
    X0: np.ndarray | None = None,
    Y0: np.ndarray | None = None,
    tol: float | None = None,
    n_workers: int = 1,
    timings_out: list[float] | None = None,
) -> tuple[np.ndarray, np.ndarray, list[float]]:
    """Train Implicit ALS with alternating closed-form Ridge updates.

    Args:
        C: Sparse confidence matrix of shape (n_users, n_items).
        f: Latent factor dimension.
        lam: Positive L2 regularization coefficient.
        n_iter: Number of alternating iterations.
        seed: Random seed for normal initialization when ``Y0`` is None.
        X0: Optional initial user factor matrix (n_users, f).
        Y0: Optional initial item factor matrix (n_items, f) for warm-start.
        tol: Optional relative objective-change threshold for early stopping.
        n_workers: Worker processes (>1 uses multiprocessing with 1 BLAS thread/worker).
        timings_out: Optional list populated with wall-clock seconds per iteration.

    Returns:
        Tuple ``(X, Y, hist)`` where ``hist`` records ``J(X, Y)`` after each loop.
    """
    if f <= 0:
        raise ValueError(f"f must be positive, got {f}")
    if lam <= 0:
        raise ValueError(f"lam must be positive, got {lam}")
    if n_iter < 0:
        raise ValueError(f"n_iter must be non-negative, got {n_iter}")
    if n_workers < 1:
        raise ValueError(f"n_workers must be >= 1, got {n_workers}")

    C_csr, C_csc = prepare_confidence_matrices(C)
    n_users, n_items = C_csr.shape

    rng = np.random.default_rng(seed)
    if Y0 is not None:
        Y = np.array(Y0, dtype=np.float64, copy=True)
        if Y.shape != (n_items, f):
            raise ValueError(f"Y0 must have shape {(n_items, f)}, got {Y.shape}")
    else:
        Y = 0.01 * rng.standard_normal((n_items, f))

    if X0 is not None:
        X = np.array(X0, dtype=np.float64, copy=True)
        if X.shape != (n_users, f):
            raise ValueError(f"X0 must have shape {(n_users, f)}, got {X.shape}")
    else:
        X = np.zeros((n_users, f), dtype=np.float64)

    hist: list[float] = []
    if timings_out is not None:
        timings_out.clear()

    def _run_loop(executor: ProcessPoolExecutor | None) -> tuple[np.ndarray, np.ndarray]:
        nonlocal X, Y
        for _ in range(n_iter):
            t0 = perf_counter()
            X = update_users(C_csr, Y, lam, n_workers=n_workers, executor=executor)
            Y = update_items(C_csc, X, lam, n_workers=n_workers, executor=executor)
            loss = objective(C_csr, X, Y, lam)
            if timings_out is not None:
                timings_out.append(perf_counter() - t0)
            hist.append(loss)
            if (
                tol is not None
                and len(hist) >= 2
                and hist[-2] > 0.0
                and abs(hist[-2] - loss) / hist[-2] < tol
            ):
                break
        return X, Y

    if n_workers > 1 and n_iter > 0:
        with ProcessPoolExecutor(max_workers=n_workers) as executor:
            X, Y = _run_loop(executor)
    else:
        X, Y = _run_loop(None)

    return X, Y, hist


def score_users(
    X_batch: np.ndarray,
    Y: np.ndarray,
    seen: sp.spmatrix | np.ndarray | None = None,
    topn: int = 20,
    batch_size: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Score candidate items in float32 mini-batches, mask seen items, and return top-N.

    Args:
        X_batch: User latent matrix of shape (n_batch, f).
        Y: Item latent matrix of shape (n_items, f).
        seen: Optional sparse matrix or boolean mask of shape (n_batch, n_items)
            marking already-heard items to exclude with ``-inf``.
        topn: Number of top-scoring items to return per user.
        batch_size: Optional internal row-chunk size to bound float32 score RAM.

    Returns:
        Tuple ``(top_idx, top_scores)`` of shapes ``(n_batch, k)`` sorted descending,
        where ``k = min(topn, n_items)``.
    """
    if topn < 0:
        raise ValueError(f"topn must be non-negative, got {topn}")

    X32 = np.asarray(X_batch, dtype=np.float32)
    Y32 = np.asarray(Y, dtype=np.float32)
    if X32.ndim != 2 or Y32.ndim != 2 or X32.shape[1] != Y32.shape[1]:
        raise ValueError(f"Incompatible shapes: X_batch={X32.shape}, Y={Y32.shape}")

    n_batch, n_items = X32.shape[0], Y32.shape[0]
    k = min(int(topn), n_items)
    if n_batch == 0 or k == 0:
        return np.empty((n_batch, 0), dtype=np.int64), np.empty((n_batch, 0), dtype=np.float32)

    seen_csr: sp.csr_matrix | None = None
    seen_dense: np.ndarray | None = None
    if seen is not None:
        if seen.shape != (n_batch, n_items):
            raise ValueError(f"seen shape {seen.shape} != {(n_batch, n_items)}")
        if sp.issparse(seen):
            seen_csr = seen.tocsr()
        else:
            seen_dense = np.asarray(seen, dtype=bool)

    if batch_size is None:
        # Cap each float32 score block at ~128 MB.
        max_rows = max(1, (128 * 1024 * 1024) // max(1, 4 * n_items))
        step = min(n_batch, max_rows, 2048)
    else:
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        step = min(n_batch, int(batch_size))

    top_idx = np.empty((n_batch, k), dtype=np.int64)
    top_scores = np.empty((n_batch, k), dtype=np.float32)
    YT = Y32.T

    for start in range(0, n_batch, step):
        end = min(start + step, n_batch)
        scores = X32[start:end] @ YT
        if seen_csr is not None:
            r, c = seen_csr[start:end].nonzero()
            scores[r, c] = -np.inf
        elif seen_dense is not None:
            scores[seen_dense[start:end]] = -np.inf

        if k < n_items:
            part = np.argpartition(-scores, k - 1, axis=1)[:, :k]
            part_scores = np.take_along_axis(scores, part, axis=1)
            order = np.argsort(-part_scores, axis=1, kind="stable")
            top_idx[start:end] = np.take_along_axis(part, order, axis=1)
            top_scores[start:end] = np.take_along_axis(part_scores, order, axis=1)
        else:
            order = np.argsort(-scores, axis=1, kind="stable")
            top_idx[start:end] = order
            top_scores[start:end] = np.take_along_axis(scores, order, axis=1)

    return top_idx, top_scores


def save_als_model(
    path: str | Path,
    X: np.ndarray,
    Y: np.ndarray,
    params: Mapping[str, Any],
    seed: int,
    **extra_meta: Any,
) -> None:
    """Save ALS factors ``X``, ``Y``, hyperparameters, and ``seed`` via ``io.save_model``."""
    meta: dict[str, Any] = {**params, "seed": int(seed), **extra_meta}
    save_model(path, X, Y, meta=meta)
