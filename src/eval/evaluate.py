"""Evaluation orchestration and results.csv persistence helpers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.eval.metrics import (
    bootstrap_ci,
    coverage,
    evaluate,
    novelty,
)

RESULTS_COLUMNS: list[str] = [
    "model",
    "config_id",
    "seed",
    "split",
    "T",
    "K",
    "group",
    "metric",
    "n_users",
    "value",
    "ci_low",
    "ci_high",
]


def _resolve_group_recs(
    recs_by_group: Mapping[Any, Any],
) -> dict[str, Mapping[int, Sequence[int]]]:
    if recs_by_group and set(recs_by_group.keys()).issubset({"new", "fam"}):
        return {str(k): v for k, v in recs_by_group.items()}
    return {"new": recs_by_group, "fam": recs_by_group}


def evaluate_recommendations(
    recs_by_group: Mapping[Any, Any],
    targets_new: Mapping[int, AbstractSet[int]],
    targets_fam: Mapping[int, AbstractSet[int]],
    K_list: Sequence[int] = (10, 20),
    *,
    model: str,
    config_id: str,
    seed: int,
    split: str,
    T: int,
    n_items: int | None = None,
    item_pop: np.ndarray | Mapping[int, float] | None = None,
    n_boot: int = 1000,
    boot_seed: int = 0,
) -> tuple[pd.DataFrame, dict[tuple[str, int], pd.DataFrame]]:
    """Evaluate recommendations across groups and cutoffs with bootstrap 95% CIs."""
    group_recs = _resolve_group_recs(recs_by_group)
    target_map = {"new": targets_new, "fam": targets_fam}

    rows: list[dict[str, Any]] = []
    per_user_tables: dict[tuple[str, int], pd.DataFrame] = {}

    for group_name in ("new", "fam"):
        if group_name not in group_recs:
            continue
        targets = target_map[group_name]
        valid_targets = {int(u): truth for u, truth in targets.items() if truth}
        if not valid_targets:
            continue

        recs = group_recs[group_name]
        for k in K_list:
            per_user = evaluate(recs, valid_targets, int(k))
            per_user_tables[(group_name, int(k))] = per_user
            n_users = int(len(per_user))

            for metric_col in per_user.columns:
                vals = per_user[metric_col].to_numpy(dtype=np.float64)
                mean_val = float(vals.mean())
                ci_low, ci_high = bootstrap_ci(vals, n_boot=n_boot, seed=boot_seed)
                rows.append(
                    {
                        "model": str(model),
                        "config_id": str(config_id),
                        "seed": int(seed),
                        "split": str(split),
                        "T": int(T),
                        "K": int(k),
                        "group": group_name,
                        "metric": metric_col,
                        "n_users": n_users,
                        "value": mean_val,
                        "ci_low": ci_low,
                        "ci_high": ci_high,
                    }
                )

            topk_recs = {int(u): list(recs.get(u, ()))[: int(k)] for u in per_user.index}
            if item_pop is not None:
                nov = novelty(topk_recs, item_pop)
                rows.append(
                    {
                        "model": str(model),
                        "config_id": str(config_id),
                        "seed": int(seed),
                        "split": str(split),
                        "T": int(T),
                        "K": int(k),
                        "group": group_name,
                        "metric": f"Novelty@{int(k)}",
                        "n_users": n_users,
                        "value": nov,
                        "ci_low": np.nan,
                        "ci_high": np.nan,
                    }
                )
            if n_items is not None:
                cov = coverage(topk_recs, int(n_items))
                rows.append(
                    {
                        "model": str(model),
                        "config_id": str(config_id),
                        "seed": int(seed),
                        "split": str(split),
                        "T": int(T),
                        "K": int(k),
                        "group": group_name,
                        "metric": f"Coverage@{int(k)}",
                        "n_users": n_users,
                        "value": cov,
                        "ci_low": np.nan,
                        "ci_high": np.nan,
                    }
                )

    summary_df = pd.DataFrame(rows, columns=RESULTS_COLUMNS)
    return summary_df, per_user_tables


def append_results_csv(df: pd.DataFrame, path: str | Path) -> Path:
    """Validate columns and append evaluation rows to a UTF-8 CSV file."""
    missing = [col for col in RESULTS_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"DataFrame missing RESULTS_COLUMNS: {missing}")

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ordered = df[RESULTS_COLUMNS]

    write_header = not out_path.is_file() or out_path.stat().st_size == 0
    ordered.to_csv(
        out_path,
        mode="a",
        header=write_header,
        index=False,
        encoding="utf-8",
    )
    return out_path


def load_results_csv(path: str | Path) -> pd.DataFrame:
    """Load and validate an evaluation results CSV file."""
    in_path = Path(path)
    df = pd.read_csv(in_path, encoding="utf-8")
    missing = [col for col in RESULTS_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"CSV at {in_path} missing RESULTS_COLUMNS: {missing}")
    return df[RESULTS_COLUMNS]
