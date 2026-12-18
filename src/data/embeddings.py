"""Load, clean, impute zero rows, L2-normalize, and save canonical track embeddings."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from src.common.io import load_id_maps
from src.data.build_events import map_ids_sorted


def _extract_vectors_from_table(table: pa.Table) -> np.ndarray:
    """Extract an ``(N, D)`` float64 matrix from Arrow table columns."""
    if "vector" in table.column_names:
        col = table["vector"].combine_chunks()
        col_type = col.type
        if pa.types.is_struct(col_type) and col_type.get_field_index("list") != -1:
            list_arr = col.field("list")
            elem_type = list_arr.type.value_type
            if pa.types.is_struct(elem_type) and elem_type.get_field_index("item") != -1:
                flat_vals = list_arr.values.field("item").to_numpy(zero_copy_only=False)
            else:
                flat_vals = list_arr.values.to_numpy(zero_copy_only=False)
            offsets = list_arr.offsets.to_numpy()
            lengths = np.diff(offsets)
            if len(lengths) == 0:
                return np.empty((0, 0), dtype=np.float64)
            if not (lengths == lengths[0]).all():
                raise ValueError("Inconsistent embedding vector lengths across rows.")
            return flat_vals.astype(np.float64, copy=False).reshape(len(lengths), int(lengths[0]))

        if pa.types.is_list(col_type) or pa.types.is_large_list(col_type):
            offsets = col.offsets.to_numpy()
            lengths = np.diff(offsets)
            if len(lengths) == 0:
                return np.empty((0, 0), dtype=np.float64)
            if not (lengths == lengths[0]).all():
                raise ValueError("Inconsistent embedding vector lengths across rows.")
            flat_vals = col.values.to_numpy(zero_copy_only=False)
            return flat_vals.astype(np.float64, copy=False).reshape(len(lengths), int(lengths[0]))

        if pa.types.is_fixed_size_list(col_type):
            dim = col_type.list_size
            flat_vals = col.values.to_numpy(zero_copy_only=False)
            return flat_vals.astype(np.float64, copy=False).reshape(table.num_rows, dim)

        raise TypeError(f"Unsupported 'vector' column Arrow type: {col_type}")

    feature_cols = [c for c in table.column_names if c not in ("track_id", "art_id")]
    if not feature_cols:
        raise ValueError("No 'vector' or numeric feature columns found in track_embeddings.")
    return np.column_stack(
        [table[c].combine_chunks().to_numpy(zero_copy_only=False) for c in feature_cols]
    ).astype(np.float64, copy=False)


def load_raw_embeddings(raw_dir: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load raw ``(track_ids, art_ids, vectors)`` from ``<raw_dir>/track_embeddings``."""
    te_dir = Path(raw_dir) / "track_embeddings"
    if not te_dir.is_dir():
        raise FileNotFoundError(f"track_embeddings directory not found: {te_dir}")

    files = sorted(
        p for p in te_dir.iterdir()
        if p.is_file() and not p.name.startswith(".")
    )
    if not files:
        raise FileNotFoundError(f"No track_embeddings files found in: {te_dir}")

    t_ids_list: list[np.ndarray] = []
    a_ids_list: list[np.ndarray] = []
    vecs_list: list[np.ndarray] = []

    for path in files:
        table = pq.read_table(path)
        t_ids_list.append(table["track_id"].combine_chunks().to_numpy(zero_copy_only=False).astype(np.int64))
        a_ids_list.append(table["art_id"].combine_chunks().to_numpy(zero_copy_only=False).astype(np.int64))
        vecs_list.append(_extract_vectors_from_table(table))

    return (
        np.concatenate(t_ids_list),
        np.concatenate(a_ids_list),
        np.vstack(vecs_list),
    )


def process_embeddings(
    track_ids: np.ndarray,
    art_ids: np.ndarray,
    vectors: np.ndarray,
    ordered_track_ids: np.ndarray,
    zero_eps: float = 0.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Align rows to ``ordered_track_ids``, impute zero vectors, and L2-normalize."""
    raw_tids = np.asarray(track_ids, dtype=np.int64)
    raw_aids = np.asarray(art_ids, dtype=np.int64)
    raw_vecs = np.asarray(vectors, dtype=np.float64)
    target_tids = np.asarray(ordered_track_ids, dtype=np.int64)

    if raw_vecs.ndim != 2 or raw_vecs.shape[0] != len(raw_tids):
        raise ValueError("vectors shape does not match track_ids length.")
    if np.isnan(raw_vecs).any() or np.isinf(raw_vecs).any():
        raise ValueError("Raw track embeddings contain NaN or Inf values.")

    # Align rows strictly to ordered_track_ids (supports unsorted raw_tids).
    sort_perm = np.argsort(raw_tids)
    sorted_raw_tids = raw_tids[sort_perm]
    if np.unique(sorted_raw_tids).size != sorted_raw_tids.size:
        raise ValueError("Duplicate track_id entries found in track_embeddings.")
    pos_in_sorted = map_ids_sorted(target_tids, sorted_raw_tids, "track_id")
    aligned_idx = sort_perm[pos_in_sorted]

    mat = raw_vecs[aligned_idx].copy()
    aligned_arts = raw_aids[aligned_idx]

    norms = np.linalg.norm(mat, axis=1)
    zero_mask = norms <= zero_eps
    nonzero_mask = ~zero_mask

    if not nonzero_mask.any():
        raise ValueError("All embedding vectors are zero; cannot compute fallback means.")

    norm_before_min = float(norms[nonzero_mask].min())
    norm_before_median = float(np.median(norms[nonzero_mask]))
    norm_before_max = float(norms[nonzero_mask].max())

    n_zero_rows = int(zero_mask.sum())
    n_imputed_by_artist = 0
    n_imputed_by_global = 0

    if n_zero_rows > 0:
        global_mean = mat[nonzero_mask].mean(axis=0)
        artist_means: dict[int, np.ndarray] = {}
        zero_indices = np.flatnonzero(zero_mask)
        for idx in zero_indices:
            aid = int(aligned_arts[idx])
            if aid not in artist_means:
                art_nonzero = nonzero_mask & (aligned_arts == aid)
                if art_nonzero.any():
                    artist_means[aid] = mat[art_nonzero].mean(axis=0)
                else:
                    artist_means[aid] = None  # type: ignore[assignment]
            mean_vec = artist_means.get(aid)
            if mean_vec is not None:
                mat[idx] = mean_vec
                n_imputed_by_artist += 1
            else:
                mat[idx] = global_mean
                n_imputed_by_global += 1

        norms = np.linalg.norm(mat, axis=1)

    valid_norm_mask = norms > 0
    mat[valid_norm_mask] = mat[valid_norm_mask] / norms[valid_norm_mask, None]

    mat_f32 = mat.astype(np.float32)
    norms_after = np.linalg.norm(mat_f32, axis=1)
    n_still_zero = int((norms_after <= zero_eps).sum())

    stats = {
        "shape": list(mat_f32.shape),
        "dtype": str(mat_f32.dtype),
        "n_tracks": int(mat_f32.shape[0]),
        "dim": int(mat_f32.shape[1]),
        "n_zero_rows": n_zero_rows,
        "n_imputed_by_artist": n_imputed_by_artist,
        "n_imputed_by_global": n_imputed_by_global,
        "n_still_zero": n_still_zero,
        "norm_before_min": norm_before_min,
        "norm_before_median": norm_before_median,
        "norm_before_max": norm_before_max,
        "norm_after_min": float(norms_after.min()),
        "norm_after_max": float(norms_after.max()),
    }
    return mat_f32, stats


def build_and_save_embeddings(
    raw_dir: str | Path,
    processed_dir: str | Path,
    zero_eps: float = 0.0,
) -> dict[str, Any]:
    """Build L2-normalized ``embeddings.npy`` aligned to ``id_maps.json``."""
    t_start = time.perf_counter()
    id_maps = load_id_maps(processed_dir)
    ordered_track_ids = np.asarray(id_maps["idx_to_track_id"], dtype=np.int64)

    track_ids, art_ids, vectors = load_raw_embeddings(raw_dir)
    mat_f32, stats = process_embeddings(
        track_ids=track_ids,
        art_ids=art_ids,
        vectors=vectors,
        ordered_track_ids=ordered_track_ids,
        zero_eps=zero_eps,
    )

    out_dir = Path(processed_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "embeddings.npy"
    np.save(out_path, mat_f32)

    stats["elapsed_sec"] = time.perf_counter() - t_start
    stats["output_path"] = str(out_path)
    return stats
