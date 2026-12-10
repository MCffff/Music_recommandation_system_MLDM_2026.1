"""Implicit ALS core updates and sparse confidence matrix helpers."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.linalg import LinAlgError, cho_factor, cho_solve


def prepare_confidence_matrices(
    C: sp.spmatrix,
) -> tuple[sp.csr_matrix, sp.csc_matrix]:
    C_csr = C.tocsr()
    C_csr.sum_duplicates()
    C_csc = C_csr.tocsc()
    return C_csr, C_csc


def fold_in(
    Y: np.ndarray,
    idx: np.ndarray,
    c: np.ndarray,
    lam: float,
    YtY: np.ndarray | None = None,
) -> np.ndarray:
    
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
    A[np.diag_indices(f)] += lam
    b = Yi.T @ c_arr

    try:
        factor = cho_factor(A, lower=True, check_finite=False)
        return cho_solve(factor, b, check_finite=False)
    except (LinAlgError, np.linalg.LinAlgError):
        return np.linalg.solve(A, b)


def update_side(
    R: sp.spmatrix,
    Y: np.ndarray,
    lam: float,
) -> np.ndarray:
    
    R_csr = R.tocsr()
    if R_csr.shape[1] != Y.shape[0]:
        raise ValueError(
            f"Shape mismatch: R has {R_csr.shape[1]} cols, Y has {Y.shape[0]} rows"
        )

    YtY = Y.T @ Y
    X = np.zeros((R_csr.shape[0], Y.shape[1]), dtype=np.float64)
    for u in range(R_csr.shape[0]):
        s, e = R_csr.indptr[u], R_csr.indptr[u + 1]
        X[u] = fold_in(Y, R_csr.indices[s:e], R_csr.data[s:e], lam, YtY=YtY)
    return X


def update_users(
    C_csr: sp.spmatrix,
    Y: np.ndarray,
    lam: float,
) -> np.ndarray:
    return update_side(C_csr, Y, lam)


def update_items(
    C_csc: sp.spmatrix,
    X: np.ndarray,
    lam: float,
) -> np.ndarray:
    C_csc_mat = C_csc.tocsc()
    return update_side(C_csc_mat.T, X, lam)
