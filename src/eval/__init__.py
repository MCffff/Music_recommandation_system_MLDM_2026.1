"""Evaluation subpackage for target building, metrics, and results persistence."""

from src.eval.evaluate import (
    RESULTS_COLUMNS,
    append_results_csv,
    evaluate_recommendations,
    load_results_csv,
)
from src.eval.metrics import (
    bootstrap_ci,
    coverage,
    evaluate,
    hitrate_at_k,
    ndcg_at_k,
    novelty,
    paired_bootstrap_ci,
    recall_at_k,
)
from src.eval.targets import build_targets, get_eval_cohorts

__all__ = [
    "RESULTS_COLUMNS",
    "append_results_csv",
    "bootstrap_ci",
    "build_targets",
    "coverage",
    "evaluate",
    "evaluate_recommendations",
    "get_eval_cohorts",
    "hitrate_at_k",
    "load_results_csv",
    "ndcg_at_k",
    "novelty",
    "paired_bootstrap_ci",
    "recall_at_k",
]
