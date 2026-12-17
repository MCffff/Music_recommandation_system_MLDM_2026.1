"""Confidence weight matrix construction from implicit listening history."""

from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp

VALID_MODES = ("binary", "freq", "freq_recency")


def compute_confidence(
    events: pd.DataFrame,
    T: int,
    mode: str,
    alpha: float,
    tau: float,
    eps: float,
    n_users: int,
    n_items: int,
) -> sp.csr_matrix:
    """Build sparse CSR confidence matrix C (n_users x n_items) up to day T.

    Only interactions with ``day_index <= T`` are used to prevent temporal leakage.
    Supported modes:
      - ``binary``: c_ui = 1 + alpha for any observed (u, i) pair.
      - ``freq``: s_ui = play count up to T; c_ui = 1 + alpha * log1p(s_ui / eps).
      - ``freq_recency``: s_ui = sum exp(-(T - day_index) / tau);
        c_ui = 1 + alpha * log1p(s_ui / eps).
    """
    if mode not in VALID_MODES:
        raise ValueError(f"Invalid mode {mode!r}; expected one of {VALID_MODES}")
    if alpha < 0:
        raise ValueError(f"alpha must be non-negative, got {alpha}")
    if n_users < 0 or n_items < 0:
        raise ValueError(f"n_users and n_items must be non-negative, got {(n_users, n_items)}")
    if mode in ("freq", "freq_recency") and eps <= 0:
        raise ValueError(f"eps must be positive for mode={mode!r}, got {eps}")
    if mode == "freq_recency" and tau <= 0:
        raise ValueError(f"tau must be positive for mode='freq_recency', got {tau}")

    if events.empty or n_users == 0 or n_items == 0:
        return sp.csr_matrix((n_users, n_items), dtype=np.float64)

    hist = events.loc[events["day_index"] <= T]
    if hist.empty:
        return sp.csr_matrix((n_users, n_items), dtype=np.float64)

    users = hist["user_idx"].to_numpy(dtype=np.int64)
    items = hist["track_idx"].to_numpy(dtype=np.int64)

    if mode == "freq_recency":
        days = hist["day_index"].to_numpy(dtype=np.float64)
        weights = np.exp((days - float(T)) / float(tau))
    else:
        weights = np.ones(len(hist), dtype=np.float64)

    C = sp.csr_matrix(
        (weights, (users, items)),
        shape=(n_users, n_items),
        dtype=np.float64,
    )
    C.sum_duplicates()
    C.sort_indices()

    if mode == "binary":
        C.data.fill(1.0 + float(alpha))
    else:
        C.data = 1.0 + float(alpha) * np.log1p(C.data / float(eps))

    return C
