"""Rò rỉ tương lai theo từng mô hình đưa vào test, với cấu hình đã khóa.

Mỗi mô hình được gọi hai lần tại cùng mốc T: một lần chỉ có lịch sử, một lần có thêm nhiều
lượt nghe sau T (bài mới, người mới, nghe lặp dày). Gợi ý phải giống hệt nhau, còn đáp án
thì phải đổi (kiểm tra đối chứng: dữ liệu tương lai thực sự có tác dụng).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.eval.experiments import ALSConfig, build_confidence, train_and_recommend
from src.eval.targets import build_targets
from src.models.baselines import (
    recommend_item_knn,
    recommend_popularity,
    recommend_random,
    recommend_repeat,
)
from src.rec.rerank import compute_user_rhos, rerank_users

T = 20
N = 5
N_USERS, N_ITEMS = 12, 40
FINAL = ALSConfig.from_mapping(
    {"mode": "freq_recency", "f": 4, "lam": 1.0, "alpha": 40.0, "tau": 7.0, "eps": 1.0, "n_iter": 3}
)


def _events(rows):
    frame = pd.DataFrame(rows, columns=["user_idx", "track_idx", "day_index"])
    frame["ts"] = frame.day_index * 86400 + np.arange(len(frame))
    frame["session_id"] = np.arange(len(frame))
    return frame


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    past = [(int(rng.integers(N_USERS - 2)), int(rng.integers(30)), int(rng.integers(1, T + 1)))
            for _ in range(300)]
    # Sau T: bài 30..39 chưa từng có, user 10, 11 mới xuất hiện, bài 0 bị nghe dồn dập.
    future = [(u, 30 + u % 10, day) for u in range(N_USERS) for day in range(T + 1, T + 8)]
    future += [(u, 0, T + 1) for u in range(N_USERS)] * 20
    future += [(u, int(rng.integers(30)), T + 3) for u in range(N_USERS)]
    hist = _events(past)
    full = _events(past + future)
    users = list(range(N_USERS))
    catalog = np.unique(hist["track_idx"].to_numpy(dtype=np.int64))
    emb = rng.normal(size=(N_ITEMS, 8))
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    return hist, full, users, catalog, emb


def _both(data, fn):
    hist, full, users, catalog, emb = data
    return fn(hist, users, catalog, emb), fn(full, users, catalog, emb)


def test_future_changes_targets(data):
    hist, full, *_ = data
    new_h, fam_h = build_targets(hist, T, W=7)
    new_f, fam_f = build_targets(full, T, W=7)
    assert sum(map(len, new_h.values())) + sum(map(len, fam_h.values())) == 0
    assert sum(map(len, new_f.values())) > 0 and sum(map(len, fam_f.values())) > 0


@pytest.mark.parametrize(
    "name",
    ["random", "popularity", "repeat", "item_knn_binary", "item_knn_freq", "item_knn_recency"],
)
def test_baselines_ignore_future(data, name):
    def run(ev, users, catalog, emb):
        if name == "random":
            return recommend_random(ev, T, users, N_ITEMS, topn=N, valid_items=catalog)
        if name == "popularity":
            return recommend_popularity(ev, T, users, N_ITEMS, topn=N, days=30)
        if name == "repeat":
            return recommend_repeat(ev, T, users, tau=14.0, n_users=N_USERS, n_items=N_ITEMS, topn=N)
        weighting = name.rsplit("_", 1)[1]
        return recommend_item_knn(ev, T, users, emb, tau=7.0, topn=N, valid_items=catalog,
                                  weighting=weighting)

    first, second = _both(data, run)
    assert first == second
    assert any(first.values())


def test_confidence_of_locked_config_ignores_future(data):
    hist, full, *_ = data
    a = build_confidence(hist, T, FINAL, N_USERS, N_ITEMS)
    b = build_confidence(full, T, FINAL, N_USERS, N_ITEMS)
    assert (a != b).nnz == 0
    assert a[:, 30:].nnz == 0  # bài chỉ có sau T không vào ma trận


def test_als_locked_config_ignores_future(data):
    def run(ev, users, catalog, emb):
        popular = [int(i) for i in catalog[:N]]
        recs, _ = train_and_recommend(ev, T, FINAL, 42, N_USERS, N_ITEMS, users, users,
                                      catalog, popular, N)
        return recs

    first, second = _both(data, run)
    assert first == second
    assert all(i < 30 for lists in first["new"].values() for i in lists)


@pytest.mark.parametrize("rho", [0.0, 0.5, 1.0, "user_a10", "user_a100"])
def test_rerank_ignores_future(data, rho):
    def run(ev, users, catalog, emb):
        popular = [int(i) for i in catalog[:N]]
        recs, _ = train_and_recommend(ev, T, FINAL, 42, N_USERS, N_ITEMS, users, users,
                                      catalog, popular, N)
        fam = recommend_repeat(ev, T, users, tau=14.0, n_users=N_USERS, n_items=N_ITEMS, topn=N)
        r = rho if not isinstance(rho, str) else compute_user_rhos(
            ev, T, a=float(rho.split("_a")[1]), users=users)
        return rerank_users(recs["new"], fam, r, N=N), r

    (first, r1), (second, r2) = _both(data, run)
    assert first == second
    assert r1 == r2
