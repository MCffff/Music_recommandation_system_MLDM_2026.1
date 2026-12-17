"""Unit tests for confidence matrix construction and temporal leakage prevention."""

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from src.models.confidence import compute_confidence


def _make_events(rows: list[tuple[int, int, int]]) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=["user_idx", "track_idx", "day_index"])
    df["ts"] = df["day_index"] * 86400 + np.arange(len(df))
    df["session_id"] = np.arange(len(df))
    return df


@pytest.mark.parametrize("mode", ["binary", "freq", "freq_recency"])
def test_compute_confidence_all_modes_small_data(mode: str):
    """Verify exact c_ui values on small toy data for binary, freq, and freq_recency."""
    # User 0 played track 1 twice (day 8, day 10) and track 2 once (day 5).
    # User 1 played track 0 three times (day 10, day 10, day 9).
    ev = _make_events(
        [
            (0, 1, 8),
            (0, 1, 10),
            (0, 2, 5),
            (1, 0, 10),
            (1, 0, 10),
            (1, 0, 9),
        ]
    )
    T = 10
    alpha, tau, eps = 15.0, 7.0, 1.0
    C = compute_confidence(ev, T, mode, alpha, tau, eps, n_users=3, n_items=4)

    assert isinstance(C, sp.csr_matrix)
    assert C.shape == (3, 4)

    expected = np.zeros((3, 4), dtype=np.float64)
    if mode == "binary":
        expected[0, 1] = 1.0 + alpha
        expected[0, 2] = 1.0 + alpha
        expected[1, 0] = 1.0 + alpha
    elif mode == "freq":
        expected[0, 1] = 1.0 + alpha * np.log1p(2.0 / eps)
        expected[0, 2] = 1.0 + alpha * np.log1p(1.0 / eps)
        expected[1, 0] = 1.0 + alpha * np.log1p(3.0 / eps)
    else:
        s01 = np.exp(-2.0 / tau) + np.exp(0.0)
        s02 = np.exp(-5.0 / tau)
        s10 = 2.0 * np.exp(0.0) + np.exp(-1.0 / tau)
        expected[0, 1] = 1.0 + alpha * np.log1p(s01 / eps)
        expected[0, 2] = 1.0 + alpha * np.log1p(s02 / eps)
        expected[1, 0] = 1.0 + alpha * np.log1p(s10 / eps)

    assert np.allclose(C.toarray(), expected)
    # Unobserved entries and user 2 (no plays) remain zero in sparse storage.
    assert C[2, :].nnz == 0


@pytest.mark.parametrize("mode", ["binary", "freq", "freq_recency"])
def test_compute_confidence_no_temporal_leakage(mode: str):
    """Adding plays with day_index > T must not change the confidence matrix."""
    past = [
        (0, 1, 5),
        (0, 1, 10),
        (1, 2, 9),
        (2, 0, 10),
    ]
    future = [
        (0, 1, 11),
        (0, 1, 15),
        (0, 3, 12),
        (2, 3, 20),
    ]
    T = 10
    C_past = compute_confidence(
        _make_events(past), T, mode, alpha=15.0, tau=14.0, eps=1.0, n_users=3, n_items=4
    )
    C_with_future = compute_confidence(
        _make_events(past + future),
        T,
        mode,
        alpha=15.0,
        tau=14.0,
        eps=1.0,
        n_users=3,
        n_items=4,
    )

    assert np.array_equal(C_past.indptr, C_with_future.indptr)
    assert np.array_equal(C_past.indices, C_with_future.indices)
    assert np.allclose(C_past.data, C_with_future.data)


def test_compute_confidence_empty_and_validation():
    """Verify empty/post-cutoff behavior and invalid argument guards."""
    ev_future = _make_events([(0, 1, 15), (1, 2, 20)])
    C_empty = compute_confidence(ev_future, T=10, mode="freq", alpha=10.0, tau=7.0, eps=1.0, n_users=2, n_items=3)
    assert isinstance(C_empty, sp.csr_matrix)
    assert C_empty.shape == (2, 3)
    assert C_empty.nnz == 0

    with pytest.raises(ValueError, match="mode"):
        compute_confidence(ev_future, T=10, mode="invalid", alpha=10.0, tau=7.0, eps=1.0, n_users=2, n_items=3)
    with pytest.raises(ValueError, match="tau"):
        compute_confidence(ev_future, T=10, mode="freq_recency", alpha=10.0, tau=0.0, eps=1.0, n_users=2, n_items=3)
    with pytest.raises(ValueError, match="eps"):
        compute_confidence(ev_future, T=10, mode="freq", alpha=10.0, tau=7.0, eps=0.0, n_users=2, n_items=3)
