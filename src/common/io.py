"""Shared I/O helpers for loading processed event splits, ID maps, and ALS models."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
VALID_SPLITS = ("train", "val", "test", "dev", "all")
EVENT_COLUMNS = ["user_idx", "track_idx", "day_index", "ts", "session_id"]


def _resolve_processed_dir(processed_dir: str | Path | None = None) -> Path:
    """Resolve the processed data directory from argument or ``config.yaml``."""
    if processed_dir is not None:
        p = Path(processed_dir)
        return p if p.is_absolute() else (REPO_ROOT / p)

    cfg_path = REPO_ROOT / "config.yaml"
    if cfg_path.is_file():
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        rel = cfg.get("paths", {}).get("processed")
        if rel:
            p = Path(rel)
            return p if p.is_absolute() else (REPO_ROOT / p)

    return REPO_ROOT / "data" / "processed"


def load_events(
    split: str,
    processed_dir: str | Path | None = None,
) -> pd.DataFrame:
    """Load processed events for ``split`` (``train``, ``val``, ``test``, ``dev``, or ``all``)."""
    if split not in VALID_SPLITS:
        raise ValueError(f"Invalid split {split!r}; expected one of {VALID_SPLITS}.")

    base_dir = _resolve_processed_dir(processed_dir)
    if split == "all":
        frames = [load_events(s, processed_dir=base_dir) for s in ("train", "val", "test")]
        return pd.concat(frames, ignore_index=True)

    path = base_dir / f"events_{split}.parquet"
    if not path.is_file():
        raise FileNotFoundError(f"Processed split file not found: {path}")

    df = pd.read_parquet(path, columns=EVENT_COLUMNS)
    return df[EVENT_COLUMNS]


def load_id_maps(processed_dir: str | Path | None = None) -> dict[str, Any]:
    """Load ``id_maps.json`` from the processed data directory."""
    path = _resolve_processed_dir(processed_dir) / "id_maps.json"
    if not path.is_file():
        raise FileNotFoundError(f"id_maps.json not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_model(
    path: str | Path,
    X: np.ndarray,
    Y: np.ndarray,
    meta: dict[str, Any] | None = None,
) -> None:
    """Save factor matrices ``X``, ``Y`` and optional JSON metadata to ``.npz``."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {"X": X, "Y": Y}
    if meta is not None:
        payload["meta_json"] = np.array(json.dumps(meta))
    np.savez(out_path, **payload)


def load_model(path: str | Path) -> dict[str, Any]:
    """Load factor matrices ``X``, ``Y`` and optional metadata from ``.npz``."""
    model_path = Path(path)
    if not model_path.is_file():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    with np.load(model_path, allow_pickle=False) as data:
        result: dict[str, Any] = {"X": data["X"], "Y": data["Y"]}
        if "meta_json" in data:
            result["meta"] = json.loads(str(data["meta_json"].item()))
    return result
