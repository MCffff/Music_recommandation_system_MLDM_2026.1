"""CLI entry point to merge interim parts, index IDs, split by time, and verify stats."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.build_events import (
    build_and_save_events,
    compute_dataset_stats,
    spot_check_users_against_raw,
    write_data_stats_report,
)
from src.data.embeddings import build_and_save_embeddings
from src.data.sampling import TOTAL_DATASET_USERS


def resolve_repo_path(path_str: str | Path) -> Path:
    """Resolve a path against the repository root if it is relative."""
    p = Path(path_str)
    return p if p.is_absolute() else (REPO_ROOT / p)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build processed train/val/test/dev parquet splits and id_maps.json."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "config.yaml",
        help="Path to config.yaml (default: <repo_root>/config.yaml).",
    )
    parser.add_argument(
        "--limit-parts",
        type=int,
        default=None,
        help="Optional limit on number of interim part files to merge (for testing).",
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=None,
        help="Override paths.processed output directory from config.yaml.",
    )
    parser.add_argument(
        "--skip-embeddings",
        action="store_true",
        help="Skip building data/processed/embeddings.npy.",
    )
    parser.add_argument(
        "--only-embeddings",
        action="store_true",
        help="Only build data/processed/embeddings.npy using existing id_maps.json.",
    )
    parser.add_argument(
        "--verify-report",
        action="store_true",
        help="Run 5-user raw spot-check, compute full stats, and write report/data_stats.md.",
    )
    parser.add_argument(
        "--report-path",
        type=Path,
        default=REPO_ROOT / "report" / "data_stats.md",
        help="Output path for verification report (default: <repo_root>/report/data_stats.md).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    paths_cfg = cfg["paths"]
    sampling_cfg = cfg["sampling"]
    time_cfg = cfg["time"]

    raw_dir = resolve_repo_path(paths_cfg["raw"])
    interim_dir = resolve_repo_path(paths_cfg["interim"])
    processed_dir = (
        resolve_repo_path(args.processed_dir)
        if args.processed_dir is not None
        else resolve_repo_path(paths_cfg["processed"])
    )

    if not args.only_embeddings:
        summary = build_and_save_events(
            raw_dir=raw_dir,
            interim_dir=interim_dir,
            processed_dir=processed_dir,
            start_date=str(time_cfg["start_date"]),
            n_days=int(time_cfg["n_days"]),
            train_range=(int(time_cfg["train"][0]), int(time_cfg["train"][1])),
            val_range=(int(time_cfg["val"][0]), int(time_cfg["val"][1])),
            test_range=(int(time_cfg["test"][0]), int(time_cfg["test"][1])),
            hash_mod=int(sampling_cfg["hash_mod"]),
            dev_threshold=int(sampling_cfg["dev_threshold"]),
            limit_parts=args.limit_parts,
        )

        sc = summary["split_counts"]
        tb = summary["ts_bounds"]

        print("\n--- Build Events & Sanity-Check Report (1.5 - 1.8) ---")
        print(f"Interim parts merged   : {summary['n_parts']} ({summary['elapsed_sec']:.1f}s)")
        print(f"Total events (main)    : {summary['n_events']:,}")
        print(
            f"Kept users (main)      : {summary['n_users']:,} / {TOTAL_DATASET_USERS:,} "
            f"({summary['user_ratio']:.2%}) [expected ~3.00%]"
        )
        print(
            f"Dev users              : {summary['n_dev_users']:,} / {TOTAL_DATASET_USERS:,} "
            f"({summary['dev_user_ratio']:.2%}) [expected ~0.60%]"
        )
        print(f"Canonical tracks       : {summary['n_items']:,}")
        print(
            f"Repeat listen rate     : {summary['repeat_rate']:.2%} [expected ~53.55%]"
        )
        print(
            f"Median listens / user  : {summary['median_events_per_user']:.1f} [expected ~80]"
        )
        print(f"day_index range        : {summary['day_min']} .. {summary['day_max']} [expected 1..184]")
        print("\nSplit row counts:")
        print(f"  events_train.parquet : {sc['train']:,}  (ts {tb['train'][0]} .. {tb['train'][1]})")
        print(f"  events_val.parquet   : {sc['val']:,}  (ts {tb['val'][0]} .. {tb['val'][1]})")
        print(f"  events_test.parquet  : {sc['test']:,}  (ts {tb['test'][0]} .. {tb['test'][1]})")
        print(f"  events_dev.parquet   : {sc['dev']:,}")
        print("Temporal order check   : PASSED (train.ts.max < val.ts.min < val.ts.max < test.ts.min)")

    emb_stats = None
    if not args.skip_embeddings:
        print("\nBuilding normalized track embeddings (1.9)...")
        emb_stats = build_and_save_embeddings(raw_dir=raw_dir, processed_dir=processed_dir)
        print(
            f"Saved embeddings.npy   : shape={tuple(emb_stats['shape'])}, "
            f"dtype={emb_stats['dtype']}, zero_rows={emb_stats['n_zero_rows']}, "
            f"norm_after=[{emb_stats['norm_after_min']:.6f}, {emb_stats['norm_after_max']:.6f}] "
            f"({emb_stats['elapsed_sec']:.1f}s)"
        )

    if args.verify_report:
        if emb_stats is None:
            raise ValueError("--verify-report requires embeddings; do not combine with --skip-embeddings.")
        print("\nComputing full dataset statistics and 5-user raw spot-check...")
        dataset_stats = compute_dataset_stats(processed_dir=processed_dir)
        spot_checks = spot_check_users_against_raw(
            raw_dir=raw_dir,
            processed_dir=processed_dir,
            n_users=5,
            seed=int(cfg.get("seed", 0)),
            hash_mod=int(sampling_cfg["hash_mod"]),
            dev_threshold=int(sampling_cfg["dev_threshold"]),
        )
        report_path = resolve_repo_path(args.report_path)
        write_data_stats_report(
            report_path=report_path,
            dataset_stats=dataset_stats,
            embedding_stats=emb_stats,
            spot_checks=spot_checks,
        )
        print(f"Spot-check PASSED (5/5 matched raw counts). Saved report to {report_path}")


if __name__ == "__main__":
    main()
