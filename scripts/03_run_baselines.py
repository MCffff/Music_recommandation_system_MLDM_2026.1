"""Run validation/dev baselines (Random, Popularity, Repeat, optional Item-kNN)."""

from __future__ import annotations

import argparse
import inspect
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.eval.evaluate import append_results_csv, evaluate_recommendations
from src.eval.targets import build_targets, get_eval_cohorts
from src.models.baselines import (
    recommend_item_knn,
    recommend_popularity,
    recommend_random,
    recommend_repeat,
)

LOG = logging.getLogger("run_baselines")


def _load_config(path: Path) -> dict:
    with path.open(encoding="utf-8-sig") as stream:
        return yaml.safe_load(stream)


def _load_events_data(processed_dir: Path, use_dev: bool, include_test: bool) -> pd.DataFrame:
    loader = None
    try:
        from src.common.io import load_events  # type: ignore[attr-defined]

        loader = load_events
    except (ImportError, AttributeError):
        loader = None

    def read_split(split: str) -> pd.DataFrame:
        if loader is not None:
            try:
                inspect.signature(loader).bind(split, processed_dir=processed_dir)
                return loader(split, processed_dir=processed_dir)
            except TypeError:
                pass
        return pd.read_parquet(processed_dir / f"events_{split}.parquet")

    if use_dev:
        return read_split("dev")

    splits = ["train", "val"]
    if include_test and (processed_dir / "events_test.parquet").is_file():
        splits.append("test")
    frames = [read_split(s) for s in splits]
    return pd.concat(frames, ignore_index=True)


def _infer_dimensions(processed_dir: Path, events: pd.DataFrame) -> tuple[int, int]:
    id_maps_path = processed_dir / "id_maps.json"
    if id_maps_path.is_file():
        data = json.loads(id_maps_path.read_text(encoding="utf-8"))
        for u_key, i_key in (
            ("user_id_to_idx", "track_id_to_idx"),
            ("user_to_idx", "track_to_idx"),
            ("users", "tracks"),
        ):
            if u_key in data and i_key in data:
                return len(data[u_key]), len(data[i_key])
        if "n_users" in data and "n_items" in data:
            return int(data["n_users"]), int(data["n_items"])

    n_users = int(events["user_idx"].max()) + 1 if not events.empty else 0
    n_items = int(events["track_idx"].max()) + 1 if not events.empty else 0
    return n_users, n_items


def _compute_item_popularity(events: pd.DataFrame, T: int, n_items: int) -> np.ndarray:
    hist = events.loc[events["day_index"] <= T, ["user_idx", "track_idx"]].drop_duplicates()
    pop = np.zeros(n_items, dtype=np.float64)
    if hist.empty:
        return pop
    n_active_users = max(1, int(hist["user_idx"].nunique()))
    counts = hist.groupby("track_idx")["user_idx"].nunique()
    idx = counts.index.to_numpy(dtype=np.int64)
    valid = (idx >= 0) & (idx < n_items)
    pop[idx[valid]] = counts.to_numpy(dtype=np.float64)[valid] / float(n_active_users)
    return pop


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run baseline models and export results.csv")
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    parser.add_argument("--processed-dir", type=Path, default=None)
    parser.add_argument("--T", type=int, default=None)
    parser.add_argument("--split", type=str, default="val")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--dev", action="store_true", help="Evaluate on events_dev.parquet")
    parser.add_argument(
        "--include-knn",
        action="store_true",
        help="Also evaluate Item-kNN when embeddings.npy exists",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args(argv)
    cfg = _load_config(args.config)

    processed_dir = (
        args.processed_dir
        if args.processed_dir is not None
        else ROOT / cfg["paths"]["processed"]
    )
    T = int(args.T if args.T is not None else cfg["time"]["train_end"])
    W = int(cfg["eval"]["W"])
    N = int(cfg["eval"]["N"])
    K_list = [int(k) for k in cfg["eval"]["K_list"]]
    seed = int(cfg["seed"])
    n_boot = int(cfg["eval"]["n_boot"])
    pop_days = int(cfg["replay"]["popularity_days"])
    tau = float(cfg["model"]["tau"])
    out_path = (
        args.output
        if args.output is not None
        else ROOT / cfg["paths"]["results"] / "results.csv"
    )

    events = _load_events_data(
        processed_dir,
        use_dev=args.dev,
        include_test=(args.split == "test"),
    )
    # Dev-sample rows must never mix with main-sample rows in results.csv.
    split_label = f"dev_{args.split}" if args.dev else args.split
    n_users, n_items = _infer_dimensions(processed_dir, events)
    targets_new, targets_fam = build_targets(events, T, W=W)
    cohorts = get_eval_cohorts(targets_new, targets_fam)
    LOG.info(
        "Split=%s T=%d | users(new=%d, fam=%d, total=%d)",
        split_label,
        T,
        len(cohorts["new"]),
        len(cohorts["fam"]),
        len(cohorts["all"]),
    )

    item_pop = _compute_item_popularity(events, T, n_items)
    all_summaries: list[pd.DataFrame] = []

    # 1. Random baseline (both new and fam)
    rand_recs = {
        "new": recommend_random(
            events, T, cohorts["new"], n_items, topn=N, base_seed=seed, group="new"
        ),
        "fam": recommend_random(
            events, T, cohorts["fam"], n_items, topn=N, base_seed=seed, group="fam"
        ),
    }
    rand_df, _ = evaluate_recommendations(
        rand_recs,
        targets_new,
        targets_fam,
        K_list,
        model="random",
        config_id=f"random_seed{seed}",
        seed=seed,
        split=split_label,
        T=T,
        n_items=n_items,
        item_pop=item_pop,
        n_boot=n_boot,
        boot_seed=seed,
    )
    all_summaries.append(rand_df)

    # 2. Recent Popularity baseline (new group)
    pop_recs = {
        "new": recommend_popularity(
            events, T, cohorts["new"], n_items, topn=N, days=pop_days, group="new"
        )
    }
    pop_df, _ = evaluate_recommendations(
        pop_recs,
        targets_new,
        targets_fam,
        K_list,
        model="recent_popularity",
        config_id=f"pop_{pop_days}d",
        seed=seed,
        split=split_label,
        T=T,
        n_items=n_items,
        item_pop=item_pop,
        n_boot=n_boot,
        boot_seed=seed,
    )
    all_summaries.append(pop_df)

    # 3. Pure Repeat-Listening baseline (fam group)
    rep_recs = {
        "fam": recommend_repeat(
            events, T, cohorts["fam"], tau=tau, n_users=n_users, n_items=n_items, topn=N
        )
    }
    rep_df, _ = evaluate_recommendations(
        rep_recs,
        targets_new,
        targets_fam,
        K_list,
        model="pure_repeat",
        config_id=f"repeat_tau{int(tau) if tau.is_integer() else tau}",
        seed=seed,
        split=split_label,
        T=T,
        n_items=n_items,
        item_pop=item_pop,
        n_boot=n_boot,
        boot_seed=seed,
    )
    all_summaries.append(rep_df)

    # 4. Optional Item-kNN baseline (new group)
    emb_path = processed_dir / "embeddings.npy"
    if args.include_knn and emb_path.is_file():
        embeddings = np.load(emb_path, allow_pickle=False)
        knn_recs = {
            "new": recommend_item_knn(
                events, T, cohorts["new"], embeddings=embeddings, tau=tau, topn=N
            )
        }
        knn_df, _ = evaluate_recommendations(
            knn_recs,
            targets_new,
            targets_fam,
            K_list,
            model="item_knn",
            config_id=f"knn_tau{int(tau) if tau.is_integer() else tau}",
            seed=seed,
            split=split_label,
            T=T,
            n_items=n_items,
            item_pop=item_pop,
            n_boot=n_boot,
            boot_seed=seed,
        )
        all_summaries.append(knn_df)
    elif args.include_knn:
        LOG.warning("Skipping Item-kNN: embeddings not found at %s", emb_path)

    combined = pd.concat(all_summaries, ignore_index=True)
    append_results_csv(combined, out_path)
    LOG.info("Appended %d rows to %s", len(combined), out_path)
    print(combined.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
