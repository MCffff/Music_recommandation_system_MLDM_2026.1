"""Validation experiment helpers: ALS configs, ALS recommendations, per-user storage, paired tests.

Used by ``scripts/05_run_experiments.py`` (ablation, sensitivity, seeds, learning curves).
Every function only reads events with ``day_index <= T`` when building recommendations.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sp

from src.eval.metrics import paired_bootstrap_ci
from src.models.als import score_users, train_als
from src.models.confidence import compute_confidence

ALS_PARAM_KEYS: tuple[str, ...] = ("mode", "f", "lam", "alpha", "tau", "eps", "n_iter")
PER_USER_METRICS: tuple[str, ...] = ("Recall", "NDCG", "HitRate")

PAIRED_COLUMNS: list[str] = [
    "split",
    "T",
    "K",
    "group",
    "metric",
    "model_a",
    "config_a",
    "seed_a",
    "model_b",
    "config_b",
    "seed_b",
    "n_users",
    "mean_a",
    "mean_b",
    "mean_diff",
    "ci_low",
    "ci_high",
    "significant",
]


def _fmt(x: float) -> str:
    return f"{float(x):g}"


@dataclass(frozen=True)
class ALSConfig:
    """One ALS hyper-parameter setting. ``config_id`` is stable and human readable."""

    mode: str
    f: int
    lam: float
    alpha: float
    tau: float
    eps: float
    n_iter: int

    @property
    def config_id(self) -> str:
        parts = [f"als_{self.mode}", f"f{self.f}", f"lam{_fmt(self.lam)}", f"a{_fmt(self.alpha)}"]
        if self.mode == "freq_recency":
            parts.append(f"tau{_fmt(self.tau)}")
        if self.mode != "binary":
            parts.append(f"eps{_fmt(self.eps)}")
        parts.append(f"it{self.n_iter}")
        return "_".join(parts)

    @classmethod
    def from_mapping(cls, params: Mapping[str, Any]) -> ALSConfig:
        missing = [k for k in ALS_PARAM_KEYS if k not in params]
        if missing:
            raise ValueError(f"ALS config missing keys: {missing}")
        return cls(
            mode=str(params["mode"]),
            f=int(params["f"]),
            lam=float(params["lam"]),
            alpha=float(params["alpha"]),
            tau=float(params["tau"]),
            eps=float(params["eps"]),
            n_iter=int(params["n_iter"]),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _dedupe(configs: Iterable[ALSConfig]) -> list[ALSConfig]:
    seen: set[ALSConfig] = set()
    out: list[ALSConfig] = []
    for cfg in configs:
        if cfg not in seen:
            seen.add(cfg)
            out.append(cfg)
    return out


def expand_ablation(base: ALSConfig, grid: Mapping[str, Mapping[str, Sequence[Any]]]) -> list[ALSConfig]:
    """For each weighting mode, tune its own parameters (product grid), others fixed at base."""
    configs: list[ALSConfig] = []
    for mode, params in grid.items():
        keys = list(params.keys())
        unknown = set(keys) - set(ALS_PARAM_KEYS)
        if unknown:
            raise ValueError(f"Unknown ablation params for mode {mode}: {sorted(unknown)}")
        values = [list(params[k]) for k in keys]
        for combo in itertools.product(*values) if keys else [()]:
            overrides = {k: v for k, v in zip(keys, combo)}
            configs.append(ALSConfig.from_mapping({**base.to_dict(), "mode": mode, **overrides}))
    return _dedupe(configs)


def expand_prelim(base: ALSConfig, grid: Mapping[str, Any]) -> list[ALSConfig]:
    """Preliminary sweep of f and lam in one neutral weighting mode (all other params at base).

    ``grid`` is ``{"mode": "freq", "f": [...], "lam": [...]}``; f and lam are then frozen
    for the ablation so that no weighting mode gets a tuning advantage.
    """
    if not grid:
        return []
    unknown = set(grid) - {"mode", "f", "lam", "alpha", "tau"}
    if unknown:
        raise ValueError(f"Unknown prelim keys: {sorted(unknown)}")
    mode = str(grid.get("mode", "freq"))
    fs = grid.get("f", [base.f])
    lams = grid.get("lam", [base.lam])
    # alpha, tau: giá trị cố định cho quét sơ bộ, để base đổi sau này không làm đổi lưới đã chạy.
    fixed = {k: grid[k] for k in ("alpha", "tau") if k in grid}
    return _dedupe(
        ALSConfig.from_mapping({**base.to_dict(), **fixed, "mode": mode, "f": f, "lam": lam})
        for f in fs
        for lam in lams
    )


def simplicity_key(cfg: ALSConfig) -> tuple[float, float, float, float]:
    """Order for "simpler": smaller f, then larger lam, smaller alpha, larger tau (closer to freq)."""
    return (cfg.f, -cfg.lam, cfg.alpha, -cfg.tau)


def select_simplest_near_best(
    configs: Sequence[ALSConfig],
    scores: Mapping[str, float],
    load_per_user: Callable[[ALSConfig], pd.DataFrame | None],
    *,
    group: str = "new",
    K: int = 20,
    n_boot: int = 1000,
    boot_seed: int = 0,
) -> tuple[ALSConfig, list[ALSConfig]]:
    """Pick the best config by ``scores``; among those statistically tied with it, the simplest.

    "Tied" means the paired bootstrap CI of the per-user NDCG@K difference (best - other)
    contains 0. Configs without a score or without per-user metrics are ignored.
    Returns ``(chosen, tied)`` where ``tied`` includes the best config itself.
    """
    ranked = sorted((c for c in configs if c.config_id in scores),
                    key=lambda c: (-scores[c.config_id], simplicity_key(c)))
    if not ranked:
        raise ValueError("No scored config to choose from")
    best = ranked[0]
    best_df = load_per_user(best)
    tied = [best]
    if best_df is not None:
        a = best_df[(best_df["group"] == group) & (best_df["K"] == K)].set_index("user_idx")["NDCG"]
        for other in ranked[1:]:
            df = load_per_user(other)
            if df is None:
                continue
            b = df[(df["group"] == group) & (df["K"] == K)].set_index("user_idx")["NDCG"]
            res = paired_bootstrap_ci(a, b, n_boot=n_boot, seed=boot_seed)
            if res["ci_low"] <= 0 <= res["ci_high"]:
                tied.append(other)
    return min(tied, key=simplicity_key), tied


def expand_sensitivity(base: ALSConfig, grid: Mapping[str, Sequence[Any]]) -> list[ALSConfig]:
    """One-at-a-time sweep: change a single parameter around the base config."""
    configs: list[ALSConfig] = [base]
    for key, values in grid.items():
        if key not in ALS_PARAM_KEYS:
            raise ValueError(f"Unknown sensitivity param: {key}")
        for v in values:
            configs.append(ALSConfig.from_mapping({**base.to_dict(), key: v}))
    return _dedupe(configs)


def item_popularity_share(events: pd.DataFrame, T: int, n_items: int) -> np.ndarray:
    """Share of active users (up to T) who heard each track; input of novelty."""
    hist = events.loc[events["day_index"] <= T, ["user_idx", "track_idx"]].drop_duplicates()
    pop = np.zeros(n_items, dtype=np.float64)
    if hist.empty:
        return pop
    n_active = max(1, int(hist["user_idx"].nunique()))
    counts = hist.groupby("track_idx")["user_idx"].nunique()
    idx = counts.index.to_numpy(dtype=np.int64)
    ok = (idx >= 0) & (idx < n_items)
    pop[idx[ok]] = counts.to_numpy(dtype=np.float64)[ok] / float(n_active)
    return pop


def build_confidence(
    events: pd.DataFrame, T: int, cfg: ALSConfig, n_users: int, n_items: int
) -> sp.csr_matrix:
    return compute_confidence(
        events, T, cfg.mode, cfg.alpha, cfg.tau, cfg.eps, n_users, n_items
    )


def als_recommendations(
    X: np.ndarray,
    Y: np.ndarray,
    C: sp.csr_matrix,
    users_new: Sequence[int],
    users_fam: Sequence[int],
    catalog: np.ndarray,
    cold_fallback: Sequence[int],
    topn: int = 20,
) -> dict[str, dict[int, list[int]]]:
    """Top-N ALS lists for the new group (unheard tracks) and the familiar group (heard tracks).

    - New group: score only tracks seen in the data up to T (``catalog``), mask the user's
      history; users without any history fall back to ``cold_fallback`` (recent popularity).
    - Familiar group: rank the user's own heard tracks by ALS score ``x_u . y_i``.
    """
    C = C.tocsr()
    catalog = np.asarray(catalog, dtype=np.int64)
    recs_new: dict[int, list[int]] = {}
    recs_fam: dict[int, list[int]] = {}
    row_nnz = np.diff(C.indptr)

    users_new_arr = np.asarray([int(u) for u in users_new], dtype=np.int64)
    if len(users_new_arr):
        warm_mask = row_nnz[users_new_arr] > 0
        for u in users_new_arr[~warm_mask]:
            recs_new[int(u)] = [int(i) for i in cold_fallback[:topn]]
        warm = users_new_arr[warm_mask]
        if len(warm) and len(catalog):
            seen = C[warm][:, catalog].tocsr()
            seen.data = np.ones_like(seen.data)
            seen.eliminate_zeros()
            top, scores = score_users(X[warm], Y[catalog], seen=seen, topn=min(topn, len(catalog)))
            for row, u in enumerate(warm):
                ok = np.isfinite(scores[row])
                recs_new[int(u)] = [int(i) for i in catalog[top[row][ok]]]

    for u in users_fam:
        uid = int(u)
        start, end = C.indptr[uid], C.indptr[uid + 1]
        heard = C.indices[start:end]
        if len(heard) == 0:
            recs_fam[uid] = []
            continue
        s = Y[heard] @ X[uid]
        order = np.lexsort((heard, -s))[:topn]
        recs_fam[uid] = [int(heard[j]) for j in order]

    return {"new": recs_new, "fam": recs_fam}


def train_and_recommend(
    events: pd.DataFrame,
    T: int,
    cfg: ALSConfig,
    seed: int,
    n_users: int,
    n_items: int,
    users_new: Sequence[int],
    users_fam: Sequence[int],
    catalog: np.ndarray,
    cold_fallback: Sequence[int],
    topn: int = 20,
    n_workers: int = 1,
) -> tuple[dict[str, dict[int, list[int]]], list[float]]:
    """Train ALS on history up to T and return recommendations and the objective history."""
    C = build_confidence(events, T, cfg, n_users, n_items)
    X, Y, hist = train_als(C, cfg.f, cfg.lam, n_iter=cfg.n_iter, seed=seed, n_workers=n_workers)
    recs = als_recommendations(X, Y, C, users_new, users_fam, catalog, cold_fallback, topn)
    return recs, [float(h) for h in hist]


def iterate_als(
    C: sp.csr_matrix, f: int, lam: float, n_iter: int, seed: int, n_workers: int = 1
) -> Iterable[tuple[int, np.ndarray, np.ndarray, float]]:
    """Yield ``(iteration, X, Y, J)`` after each ALS sweep (same sequence as ``train_als``).

    Each step warm-starts from the previous ``Y``; ``train_als`` recomputes ``X`` from ``Y``
    first, so this reproduces the exact trajectory of a single ``n_iter`` run.
    """
    Y: np.ndarray | None = None
    for it in range(1, n_iter + 1):
        X, Y, h = train_als(C, f, lam, n_iter=1, seed=seed, Y0=Y, n_workers=n_workers)
        yield it, X, Y, float(h[-1])


# --------------------------------------------------------------------------- per-user storage


def per_user_long(per_user_tables: Mapping[tuple[str, int], pd.DataFrame]) -> pd.DataFrame:
    """Flatten ``{(group, K): df[Recall@K, NDCG@K, HitRate@K]}`` into one long frame."""
    frames = []
    for (group, k), df in per_user_tables.items():
        if df.empty:
            continue
        out = pd.DataFrame(
            {
                "user_idx": df.index.to_numpy(dtype=np.int64),
                "group": group,
                "K": int(k),
            }
        )
        for m in PER_USER_METRICS:
            out[m] = df[f"{m}@{k}"].to_numpy(dtype=np.float64)
        frames.append(out)
    if not frames:
        return pd.DataFrame(columns=["user_idx", "group", "K", *PER_USER_METRICS])
    return pd.concat(frames, ignore_index=True)


def per_user_path(root: Path, split: str, T: int, model: str, config_id: str, seed: int) -> Path:
    return Path(root) / f"{split}_T{T}" / f"{model}__{config_id}__s{seed}.parquet"


def save_per_user(df: pd.DataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return path


def load_per_user(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path)


# --------------------------------------------------------------------------- paired comparisons


@dataclass(frozen=True)
class RunKey:
    model: str
    config_id: str
    seed: int


def paired_compare(
    a: pd.DataFrame,
    b: pd.DataFrame,
    key_a: RunKey,
    key_b: RunKey,
    *,
    split: str,
    T: int,
    n_boot: int = 1000,
    boot_seed: int = 0,
) -> pd.DataFrame:
    """Paired bootstrap of (A - B) per group, K and metric on the users both runs share."""
    rows: list[dict[str, Any]] = []
    common = sorted(set(map(tuple, a[["group", "K"]].drop_duplicates().to_numpy()))
                    & set(map(tuple, b[["group", "K"]].drop_duplicates().to_numpy())))
    for group, k in common:
        sa = a[(a["group"] == group) & (a["K"] == k)].set_index("user_idx")
        sb = b[(b["group"] == group) & (b["K"] == k)].set_index("user_idx")
        for m in PER_USER_METRICS:
            res = paired_bootstrap_ci(sa[m], sb[m], n_boot=n_boot, seed=boot_seed)
            users = sa.index.intersection(sb.index)
            rows.append(
                {
                    "split": split,
                    "T": int(T),
                    "K": int(k),
                    "group": group,
                    "metric": f"{m}@{int(k)}",
                    "model_a": key_a.model,
                    "config_a": key_a.config_id,
                    "seed_a": int(key_a.seed),
                    "model_b": key_b.model,
                    "config_b": key_b.config_id,
                    "seed_b": int(key_b.seed),
                    "n_users": res["n_users"],
                    "mean_a": float(sa.loc[users, m].mean()),
                    "mean_b": float(sb.loc[users, m].mean()),
                    "mean_diff": res["mean_diff"],
                    "ci_low": res["ci_low"],
                    "ci_high": res["ci_high"],
                    "significant": bool(res["ci_low"] > 0 or res["ci_high"] < 0),
                }
            )
    return pd.DataFrame(rows, columns=PAIRED_COLUMNS)


def best_config_per_mode(
    results: pd.DataFrame,
    *,
    split: str,
    T: int,
    metric: str = "NDCG@20",
    group: str = "new",
    seed: int | None = None,
) -> pd.DataFrame:
    """Pick, for each ALS weighting mode, the config with the highest validation metric."""
    r = results[
        (results["split"] == split)
        & (results["T"] == T)
        & (results["metric"] == metric)
        & (results["group"] == group)
        & (results["model"] == "als")
    ]
    if seed is not None:
        r = r[r["seed"] == seed]
    if r.empty:
        return r.assign(mode=pd.Series(dtype=str))
    r = r.assign(mode=r["config_id"].str.extract(r"^als_(binary|freq_recency|freq)_")[0])
    r = r.sort_values(["mode", "value", "config_id"], ascending=[True, False, True])
    return r.groupby("mode", as_index=False).head(1).reset_index(drop=True)
