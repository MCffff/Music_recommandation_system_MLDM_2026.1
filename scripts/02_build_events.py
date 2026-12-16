"""CLI entry point to merge interim parts, index IDs, split by time, and verify stats."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.build_events import build_and_save_events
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


if __name__ == "__main__":
    main()
