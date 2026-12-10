"""Unit tests for Implicit ALS (Day 1: sparse setup, fold_in, two-sided updates)."""

import numpy as np
import scipy.sparse as sp

from src.models.als import (
    fold_in,
    prepare_confidence_matrices,
    update_items,
    update_side,
    update_users,
)


def test_hand_example():
    Y = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    x = fold_in(Y, np.array([0, 2]), np.array([6.0, 2.0]), lam=1.0)
    assert np.allclose(x, [0.875, 0.0625])


def test_fold_in_empty_history():
    Y = np.array([[1.0, 2.0, 3.0], [0.5, -1.0, 2.0]])
    x = fold_in(Y, np.array([], dtype=int), np.array([], dtype=float), lam=1.0)
    assert x.shape == (3,)
    assert np.allclose(x, np.zeros(3))


def test_prepare_confidence_matrices():
    rows = np.array([0, 0, 2, 3])
    cols = np.array([1, 3, 0, 2])
    vals = np.array([2.5, 4.0, 1.8, 3.2])
    C_coo = sp.coo_matrix((vals, (rows, cols)), shape=(4, 5))

    C_csr, C_csc = prepare_confidence_matrices(C_coo)

    assert isinstance(C_csr, sp.csr_matrix)
    assert isinstance(C_csc, sp.csc_matrix)
    assert C_csr.shape == (4, 5)
    assert C_csc.shape == (4, 5)
    assert np.allclose(C_csr.toarray(), C_coo.toarray())
    assert np.allclose(C_csc.toarray(), C_coo.toarray())


def test_update_users_and_items_match_dense_ridge():
    rng = np.random.default_rng(42)
    n_users, n_items, f = 6, 5, 3
    lam = 0.5

    rows = np.array([0, 0, 1, 2, 2, 2, 3, 4])
    cols = np.array([0, 2, 1, 0, 1, 3, 2, 3])
    vals = np.array([3.0, 5.5, 2.0, 1.5, 4.0, 6.0, 2.2, 3.8])
    C = sp.coo_matrix((vals, (rows, cols)), shape=(n_users, n_items))
    C_csr, C_csc = prepare_confidence_matrices(C)

    Y_init = rng.normal(0.0, 0.2, size=(n_items, f))

    C_obs_dense = C_csr.toarray()
    P_dense = (C_obs_dense > 0).astype(np.float64)
    C_full = np.where(C_obs_dense > 0, C_obs_dense, 1.0)

    X_sparse = update_users(C_csr, Y_init, lam)
    X_dense = np.zeros_like(X_sparse)
    for u in range(n_users):
        Cu = np.diag(C_full[u])
        A = Y_init.T @ Cu @ Y_init + lam * np.eye(f)
        b = Y_init.T @ (C_full[u] * P_dense[u])
        X_dense[u] = np.linalg.solve(A, b)

    assert np.allclose(X_sparse, X_dense, atol=1e-10)
    assert np.allclose(X_sparse[5], np.zeros(f))

    Y_sparse = update_items(C_csc, X_sparse, lam)
    Y_dense = np.zeros_like(Y_sparse)
    for i in range(n_items):
        Ci = np.diag(C_full[:, i])
        A = X_sparse.T @ Ci @ X_sparse + lam * np.eye(f)
        b = X_sparse.T @ (C_full[:, i] * P_dense[:, i])
        Y_dense[i] = np.linalg.solve(A, b)

    assert np.allclose(Y_sparse, Y_dense, atol=1e-10)
    assert np.allclose(Y_sparse[4], np.zeros(f))
    assert np.allclose(update_side(C_csr, Y_init, lam), X_sparse)
