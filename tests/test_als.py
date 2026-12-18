"""Unit tests for Implicit ALS core algorithm, objective, scoring, and saving."""

import numpy as np
import pytest
import scipy.sparse as sp

from src.common.io import load_model
from src.models.als import (
    fold_in,
    objective,
    prepare_confidence_matrices,
    save_als_model,
    score_users,
    train_als,
    update_items,
    update_side,
    update_users,
)


@pytest.fixture
def random_confidence_matrix() -> sp.csr_matrix:
    """Shared small random sparse confidence matrix (50 x 80) for ALS tests."""
    rng = np.random.default_rng(123)
    n_users, n_items = 50, 80
    mask = rng.random((n_users, n_items)) < 0.12
    # Keep at least one empty user and item to cover edge cases.
    mask[-1, :] = False
    mask[:, -1] = False
    weights = np.where(mask, 1.0 + rng.uniform(1.0, 20.0, size=(n_users, n_items)), 0.0)
    return sp.csr_matrix(weights)


def test_hand_example():
    """Verify fold_in against the hand-calculated example from spec 3.6(a)."""
    Y = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    x = fold_in(Y, np.array([0, 2]), np.array([6.0, 2.0]), lam=1.0)
    assert np.allclose(x, [0.875, 0.0625])


def test_fold_in_empty_history():
    """Verify user/item with zero observed events gets a zero vector."""
    Y = np.array([[1.0, 2.0, 3.0], [0.5, -1.0, 2.0]])
    x = fold_in(Y, np.array([], dtype=int), np.array([], dtype=float), lam=1.0)
    assert x.shape == (3,)
    assert np.allclose(x, np.zeros(3))


def test_prepare_confidence_matrices():
    """Verify CSR and CSC confidence matrices preserve entries and shapes."""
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
    """Verify sparse user and item updates match naive dense weighted Ridge."""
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


def test_objective_matches_dense_formula(random_confidence_matrix: sp.csr_matrix):
    """Verify sparse objective J(X, Y) matches dense N x M formula (c=1, p=0 unobserved)."""
    rng = np.random.default_rng(7)
    n_users, n_items = random_confidence_matrix.shape
    f = 6
    lam = 0.25
    X = rng.normal(0.0, 0.3, size=(n_users, f))
    Y = rng.normal(0.0, 0.3, size=(n_items, f))

    C_obs = random_confidence_matrix.toarray()
    P_full = (C_obs > 0).astype(np.float64)
    C_full = np.where(C_obs > 0, C_obs, 1.0)
    pred_full = X @ Y.T
    expected_J = float(
        np.sum(C_full * (P_full - pred_full) ** 2)
        + lam * (np.sum(X**2) + np.sum(Y**2))
    )

    assert objective(random_confidence_matrix, X, Y, lam) == pytest.approx(expected_J, rel=1e-12)
    # Small batch_size triggers multi-batch and per-row chunking paths.
    assert objective(random_confidence_matrix, X, Y, lam, batch_size=5) == pytest.approx(
        expected_J, rel=1e-12
    )


def test_train_als_monotonic_decreasing_objective(random_confidence_matrix: sp.csr_matrix):
    """Verify J(X, Y) does not increase over 15 iterations on the 50 x 80 matrix."""
    X, Y, hist = train_als(random_confidence_matrix, f=8, lam=0.5, n_iter=15, seed=0)

    assert X.shape == (50, 8)
    assert Y.shape == (80, 8)
    assert len(hist) == 15
    assert np.all(np.diff(hist) <= 1e-9)
    assert hist[-1] < hist[0]


def test_train_als_two_seeds_close_final_objective(random_confidence_matrix: sp.csr_matrix):
    """Verify two different random seeds converge to close final objective values."""
    _, _, hist_a = train_als(random_confidence_matrix, f=8, lam=0.5, n_iter=15, seed=1)
    _, _, hist_b = train_als(random_confidence_matrix, f=8, lam=0.5, n_iter=15, seed=2)

    rel_diff = abs(hist_a[-1] - hist_b[-1]) / min(hist_a[-1], hist_b[-1])
    assert rel_diff < 0.02


def test_train_als_warm_start_y0(random_confidence_matrix: sp.csr_matrix):
    """Verify warm-starting train_als with Y0 preserves Y0 and continues decreasing J."""
    _, Y_mid, hist_1 = train_als(random_confidence_matrix, f=8, lam=0.5, n_iter=3, seed=0)
    Y_mid_snapshot = Y_mid.copy()
    X_2, Y_2, hist_2 = train_als(
        random_confidence_matrix, f=8, lam=0.5, n_iter=5, seed=99, Y0=Y_mid
    )

    assert np.array_equal(Y_mid, Y_mid_snapshot)
    assert X_2.shape == (50, 8)
    assert Y_2.shape == (80, 8)
    assert len(hist_2) == 5
    assert hist_2[0] <= hist_1[-1] + 1e-9
    assert np.all(np.diff(hist_2) <= 1e-9)


def test_fold_in_matches_user_update_step(random_confidence_matrix: sp.csr_matrix):
    """Verify fold_in matches update_users row-by-row for the same user and Y."""
    rng = np.random.default_rng(9)
    Y = rng.normal(0.0, 0.2, size=(random_confidence_matrix.shape[1], 8))
    lam = 0.5
    X_all = update_users(random_confidence_matrix, Y, lam)

    for u in (0, 5, 17, 49):
        s, e = random_confidence_matrix.indptr[u], random_confidence_matrix.indptr[u + 1]
        x_u = fold_in(
            Y,
            random_confidence_matrix.indices[s:e],
            random_confidence_matrix.data[s:e],
            lam,
        )
        assert np.allclose(x_u, X_all[u], atol=1e-12)


def test_score_users_hand_example_and_batching():
    """Verify top-N excludes seen items, sorts descending, and matches hand calculation."""
    X_batch = np.array(
        [
            [2.0, 1.0],
            [0.0, 3.0],
            [1.0, -1.0],
        ],
        dtype=np.float64,
    )
    Y = np.array(
        [
            [1.0, 0.0],   # u0: 2.0, u1: 0.0, u2: 1.0
            [0.0, 1.0],   # u0: 1.0, u1: 3.0, u2: -1.0
            [1.0, 2.0],   # u0: 4.0, u1: 6.0, u2: -1.0
            [3.0, -1.0],  # u0: 5.0, u1: -3.0, u2: 4.0
            [1.5, 1.0],   # u0: 4.0, u1: 3.0, u2: 0.5
        ],
        dtype=np.float64,
    )
    # User 0 already heard item 3 (highest score 5.0) and 0 (2.0).
    # User 1 already heard item 2 (highest score 6.0).
    # User 2 heard nothing.
    seen = sp.csr_matrix(
        ([1.0, 1.0, 1.0], ([0, 0, 1], [3, 0, 2])),
        shape=(3, 5),
    )

    top_idx, top_scores = score_users(X_batch, Y, seen=seen, topn=3)
    assert top_idx.shape == (3, 3)
    assert top_scores.dtype == np.float32

    # User 0 unseen items: {1: 1.0, 2: 4.0, 4: 4.0} -> top-3 are {2, 4, 1}
    assert set(top_idx[0][:2]) == {2, 4}
    assert top_idx[0][2] == 1
    assert np.allclose(top_scores[0], [4.0, 4.0, 1.0])
    assert 3 not in top_idx[0] and 0 not in top_idx[0]

    # User 1 unseen items: {1: 3.0, 4: 3.0, 0: 0.0, 3: -3.0} -> top-3 are {1, 4, 0}
    assert set(top_idx[1][:2]) == {1, 4}
    assert top_idx[1][2] == 0
    assert np.allclose(top_scores[1], [3.0, 3.0, 0.0])
    assert 2 not in top_idx[1]

    # User 2 unseen items: {3: 4.0, 0: 1.0, 4: 0.5, ...} -> top-3 are [3, 0, 4]
    assert top_idx[2].tolist() == [3, 0, 4]
    assert np.allclose(top_scores[2], [4.0, 1.0, 0.5])

    # Descending order check for every user.
    assert np.all(np.diff(top_scores, axis=1) <= 0.0)

    # Small internal batch_size=1 must agree with single-batch scoring.
    top_idx_b1, top_scores_b1 = score_users(X_batch, Y, seen=seen, topn=3, batch_size=1)
    assert np.array_equal(top_idx_b1, top_idx)
    assert np.allclose(top_scores_b1, top_scores)

    # Edge case: topn > n_items and empty batch.
    top_all, scores_all = score_users(X_batch, Y, seen=seen, topn=10)
    assert top_all.shape == (3, 5)
    assert np.all(scores_all[:, :-1] >= scores_all[:, 1:])
    empty_idx, empty_scores = score_users(X_batch[:0], Y, topn=3)
    assert empty_idx.shape == (0, 0)
    assert empty_scores.shape == (0, 0)


def test_save_als_model_roundtrip(tmp_path):
    """Verify save_als_model persists X, Y, params, and seed via io.save_model."""
    X = np.array([[0.1, 0.2], [0.3, 0.4]])
    Y = np.array([[0.5, 0.6], [0.7, 0.8], [0.9, 1.0]])
    params = {"f": 2, "lam": 0.1, "alpha": 15.0, "tau": 14.0, "eps": 1.0, "n_iter": 15}
    out_file = tmp_path / "als_model.npz"

    save_als_model(out_file, X, Y, params=params, seed=42, mode="freq_recency", T=140)
    loaded = load_model(out_file)

    assert np.allclose(loaded["X"], X)
    assert np.allclose(loaded["Y"], Y)
    assert loaded["meta"]["seed"] == 42
    assert loaded["meta"]["T"] == 140
    assert loaded["meta"]["mode"] == "freq_recency"
    for k, v in params.items():
        assert loaded["meta"][k] == v


def test_replay_resolves_role_b_contracts():
    """Verify replay.get_backend resolves B's compute_confidence, train_als, fold_in, score_users."""
    from src.models.confidence import compute_confidence
    from src.pipeline.replay import get_backend

    api = get_backend(strict=False)
    for name in ("compute_confidence", "train_als", "fold_in", "score_users"):
        assert f"src.models.als.{name}" not in api.reference_functions
        assert f"src.models.confidence.{name}" not in api.reference_functions
    assert api.compute_confidence is compute_confidence
    assert api.train_als is train_als
    assert api.fold_in is fold_in
    assert api.score_users is score_users


def test_train_als_multiprocessing_matches_single_thread(random_confidence_matrix: sp.csr_matrix):
    """Verify multi-worker train_als produces identical factors and objective to single-thread."""
    timings: list[float] = []
    X1, Y1, hist1 = train_als(random_confidence_matrix, f=6, lam=0.5, n_iter=4, seed=7, n_workers=1)
    X2, Y2, hist2 = train_als(
        random_confidence_matrix,
        f=6,
        lam=0.5,
        n_iter=4,
        seed=7,
        n_workers=2,
        timings_out=timings,
    )

    assert len(timings) == 4
    assert np.allclose(X1, X2, atol=1e-12)
    assert np.allclose(Y1, Y2, atol=1e-12)
    assert np.allclose(hist1, hist2, rtol=1e-12)
