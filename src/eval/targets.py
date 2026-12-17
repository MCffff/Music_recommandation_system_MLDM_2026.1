"""Target construction and evaluation cohort helpers without temporal leakage."""

from __future__ import annotations

from collections.abc import Mapping

import pandas as pd

REQUIRED_COLUMNS: set[str] = {"user_idx", "track_idx", "day_index"}


def _validate_events(events: pd.DataFrame) -> None:
    missing = REQUIRED_COLUMNS.difference(events.columns)
    if missing:
        raise ValueError(f"events missing required columns: {sorted(missing)}")


def build_targets(
    events: pd.DataFrame,
    T: int,
    W: int = 7,
) -> tuple[dict[int, set[int]], dict[int, set[int]]]:
    """Build future ground-truth sets partitioned into new and familiar tracks.

    History is strictly ``day_index <= T`` and the evaluation target window is
    ``T < day_index <= T + W``. Users with no targets in a group are omitted.
    """
    if W < 1:
        raise ValueError(f"W must be >= 1, got {W}")
    _validate_events(events)
    if events.empty:
        return {}, {}

    past_mask = events["day_index"] <= T
    future_mask = (events["day_index"] > T) & (events["day_index"] <= T + W)

    future_pairs = (
        events.loc[future_mask, ["user_idx", "track_idx"]]
        .drop_duplicates()
        .reset_index(drop=True)
    )
    if future_pairs.empty:
        return {}, {}

    past_pairs = (
        events.loc[past_mask, ["user_idx", "track_idx"]]
        .drop_duplicates()
        .reset_index(drop=True)
    )

    if past_pairs.empty:
        targets_new: dict[int, set[int]] = {}
        for u, grp in future_pairs.groupby("user_idx", sort=True)["track_idx"]:
            tracks = {int(t) for t in grp.tolist()}
            if tracks:
                targets_new[int(u)] = tracks
        return targets_new, {}

    tagged = future_pairs.merge(
        past_pairs,
        on=["user_idx", "track_idx"],
        how="left",
        indicator=True,
    )

    targets_new = {}
    new_rows = tagged.loc[tagged["_merge"] == "left_only"]
    if not new_rows.empty:
        for u, grp in new_rows.groupby("user_idx", sort=True)["track_idx"]:
            tracks = {int(t) for t in grp.tolist()}
            if tracks:
                targets_new[int(u)] = tracks

    targets_fam: dict[int, set[int]] = {}
    fam_rows = tagged.loc[tagged["_merge"] == "both"]
    if not fam_rows.empty:
        for u, grp in fam_rows.groupby("user_idx", sort=True)["track_idx"]:
            tracks = {int(t) for t in grp.tolist()}
            if tracks:
                targets_fam[int(u)] = tracks

    return targets_new, targets_fam


def get_eval_cohorts(
    targets_new: Mapping[int, set[int]],
    targets_fam: Mapping[int, set[int]],
) -> dict[str, list[int]]:
    """Return sorted user cohorts having at least one target in each group."""
    new_users = sorted(int(u) for u, items in targets_new.items() if items)
    fam_users = sorted(int(u) for u, items in targets_fam.items() if items)
    all_users = sorted(set(new_users) | set(fam_users))
    return {"new": new_users, "fam": fam_users, "all": all_users}
