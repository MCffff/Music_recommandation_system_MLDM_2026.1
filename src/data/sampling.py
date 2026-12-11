"""Hash-based user sampling over raw listening session parquet files."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import pandas as pd

REQUIRED_COLUMNS = ["user_id", "track_id", "session_id", "ts"]
TOTAL_DATASET_USERS = 3_444_027


def user_hash_bucket(user_ids: pd.Series, mod: int = 1000) -> pd.Series:
    """Map user IDs deterministically to hash buckets in ``[0, mod)``."""
    s = pd.Series(user_ids, copy=False).astype("int64")
    return pd.util.hash_pandas_object(s, index=False) % mod


def list_session_files(raw_dir: str | Path) -> list[Path]:
    """Return sorted raw session files inside ``<raw_dir>/user_sessions``."""
    sessions_dir = Path(raw_dir) / "user_sessions"
    if not sessions_dir.is_dir():
        raise FileNotFoundError(f"Sessions directory not found: {sessions_dir}")

    files = sorted(
        p for p in sessions_dir.iterdir()
        if p.is_file() and not p.name.startswith(".")
    )
    if not files:
        raise FileNotFoundError(f"No session files found in: {sessions_dir}")
    return files


def sample_raw_files(
    raw_dir: str | Path,
    interim_dir: str | Path,
    threshold: int = 30,
    dev_threshold: int = 6,
    mod: int = 1000,
    limit: int | None = None,
    log_every: int = 25,
) -> dict[str, Any]:
    """Filter raw session files by user hash bucket and write interim parts."""
    files = list_session_files(raw_dir)
    if limit is not None:
        files = files[:limit]

    out_dir = Path(interim_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    total_rows = 0
    kept_rows = 0
    dev_rows = 0
    kept_users: set[int] = set()
    dev_users: set[int] = set()
    seen_users: set[int] | None = set() if limit is not None else None

    n_files = len(files)
    t_start = time.perf_counter()

    for i, path in enumerate(files):
        df = pd.read_parquet(path, columns=REQUIRED_COLUMNS)
        buckets = user_hash_bucket(df["user_id"], mod=mod).to_numpy()

        mask_main = buckets < threshold
        mask_dev = buckets < dev_threshold

        total_rows += len(df)
        kept_df = df.loc[mask_main]
        kept_rows += len(kept_df)
        dev_rows += int(mask_dev.sum())

        kept_users.update(kept_df["user_id"].unique().tolist())
        dev_users.update(df.loc[mask_dev, "user_id"].unique().tolist())
        if seen_users is not None:
            seen_users.update(df["user_id"].unique().tolist())

        out_path = out_dir / f"part_{i:03d}.parquet"
        kept_df.to_parquet(out_path, index=False)

        if i == 0 or (log_every > 0 and (i + 1) % log_every == 0) or (i + 1) == n_files:
            elapsed = time.perf_counter() - t_start
            print(
                f"[{i + 1}/{n_files}] elapsed={elapsed:.1f}s | "
                f"cumulative kept_rows={kept_rows:,} / {total_rows:,}"
            )

    elapsed_sec = time.perf_counter() - t_start
    user_denom = len(seen_users) if seen_users is not None else TOTAL_DATASET_USERS

    return {
        "n_files": n_files,
        "total_rows": total_rows,
        "kept_rows": kept_rows,
        "dev_rows": dev_rows,
        "kept_row_ratio": (kept_rows / total_rows) if total_rows else 0.0,
        "dev_row_ratio": (dev_rows / total_rows) if total_rows else 0.0,
        "n_kept_users": len(kept_users),
        "n_dev_users": len(dev_users),
        "user_denom": user_denom,
        "kept_user_ratio": (len(kept_users) / user_denom) if user_denom else 0.0,
        "dev_user_ratio": (len(dev_users) / user_denom) if user_denom else 0.0,
        "elapsed_sec": elapsed_sec,
    }
