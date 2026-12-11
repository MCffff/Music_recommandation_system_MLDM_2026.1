"""CLI entry point to hash-sample raw session files into data/interim."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.sampling import sample_raw_files


def resolve_repo_path(path_str: str | Path) -> Path:
    """Resolve a path against the repository root if it is relative."""
    p = Path(path_str)
    return p if p.is_absolute() else (REPO_ROOT / p)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sample raw user_sessions parquet files by user_id hash bucket."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "config.yaml",
        help="Path to config.yaml (default: <repo_root>/config.yaml).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional limit on number of raw files to process (for quick checks).",
    )
    parser.add_argument(
        "--threshold",
        type=int,
        default=None,
        help="Override sampling.main_threshold from config.yaml.",
    )
    parser.add_argument(
        "--interim-dir",
        type=Path,
        default=None,
        help="Override paths.interim output directory from config.yaml.",
    )
    parser.add_argument(
        "--log-every",
        type=int,
        default=25,
        help="Print progress every N files (default: 25).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    paths_cfg = cfg["paths"]
    sampling_cfg = cfg["sampling"]

    raw_dir = resolve_repo_path(paths_cfg["raw"])
    interim_dir = (
        resolve_repo_path(args.interim_dir)
        if args.interim_dir is not None
        else resolve_repo_path(paths_cfg["interim"])
    )
    mod = int(sampling_cfg["hash_mod"])
    threshold = (
        int(args.threshold)
        if args.threshold is not None
        else int(sampling_cfg["main_threshold"])
    )
    dev_threshold = int(sampling_cfg["dev_threshold"])

    print(
        f"Sampling raw files from {raw_dir} -> {interim_dir} "
        f"(mod={mod}, main<{threshold}, dev<{dev_threshold}, limit={args.limit})"
    )
    summary = sample_raw_files(
        raw_dir=raw_dir,
        interim_dir=interim_dir,
        threshold=threshold,
        dev_threshold=dev_threshold,
        mod=mod,
        limit=args.limit,
        log_every=args.log_every,
    )

    print("\n--- Sampling Summary ---")
    print(f"Files processed : {summary['n_files']} ({summary['elapsed_sec']:.1f}s)")
    print(
        f"Kept rows (main): {summary['kept_rows']:,} / {summary['total_rows']:,} "
        f"({summary['kept_row_ratio']:.2%})"
    )
    print(
        f"Dev rows        : {summary['dev_rows']:,} / {summary['total_rows']:,} "
        f"({summary['dev_row_ratio']:.2%})"
    )
    print(
        f"Kept users(main): {summary['n_kept_users']:,} / {summary['user_denom']:,} "
        f"({summary['kept_user_ratio']:.2%}) [expected ~3.0%]"
    )
    print(
        f"Dev users       : {summary['n_dev_users']:,} / {summary['user_denom']:,} "
        f"({summary['dev_user_ratio']:.2%}) [expected ~0.6%]"
    )
    if args.limit is not None:
        print(
            f"\nNote: --limit {args.limit} was used; only a subset of raw files "
            "was processed (user ratios above are relative to users seen in this subset)."
        )


if __name__ == "__main__":
    main()
