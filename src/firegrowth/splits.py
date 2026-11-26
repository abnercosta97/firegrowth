"""Divisões temporais com exclusão de episódios que atravessam fronteiras."""

from __future__ import annotations

import pandas as pd


def temporal_split(
    frame: pd.DataFrame,
    date_column: str = "reference_date",
    group_column: str = "event_id",
    target_end_column: str | None = "target_end_expected",
    train_end: str = "2025-09-30",
    validation_end: str = "2025-12-31",
    purge_scope: str = "group",
) -> dict[str, pd.DataFrame]:
    """Split complete groups into chronological train/validation/test sets.

    Groups crossing a reference-date boundary are returned in ``excluded``
    rather than being split. Target purging is tracked separately through
    ``target_crosses_partition``; therefore missing observed targets cannot be
    mistaken for a temporal crossing.
    """
    if purge_scope not in {"group", "reference"}:
        raise ValueError("purge_scope must be 'group' or 'reference'")
    required = {date_column, group_column}
    missing = required - set(frame.columns)
    if missing:
        raise KeyError(f"missing columns: {sorted(missing)}")
    if target_end_column is not None and target_end_column not in frame.columns:
        raise KeyError(f"missing columns: [{target_end_column!r}]")
    dates = pd.to_datetime(frame[date_column], utc=True)
    train_limit = pd.Timestamp(train_end, tz="UTC")
    validation_limit = pd.Timestamp(validation_end, tz="UTC")
    work = frame.copy()
    work["_reference"] = dates
    if target_end_column:
        work["_target_end"] = pd.to_datetime(work[target_end_column], utc=True).fillna(
            work["_reference"]
        )
    else:
        work["_target_end"] = work["_reference"]
    work["_reference_partition"] = _reference_partition(
        work["_reference"], train_limit, validation_limit
    )
    work["_target_partition"] = _reference_partition(
        work["_target_end"], train_limit, validation_limit
    )
    work["_target_crosses_partition"] = work["_target_partition"] != work["_reference_partition"]
    bounds = work.groupby(group_column, dropna=False).agg(
        reference_partition_count=("_reference_partition", "nunique"),
    )
    bounds["group_crosses_partition"] = bounds["reference_partition_count"] > 1
    if purge_scope == "group":
        target_crosses = work.groupby(group_column, dropna=False)[
            "_target_crosses_partition"
        ].transform("any")
    else:
        target_crosses = work["_target_crosses_partition"]
    work["_effective_target_crosses_partition"] = target_crosses
    work["_partition"] = work["_reference_partition"]
    work["group_crosses_partition"] = work[group_column].map(bounds["group_crosses_partition"])
    work["target_crosses_partition"] = work["_effective_target_crosses_partition"]
    work.loc[work["group_crosses_partition"], "_partition"] = "excluded"
    work.loc[work["target_crosses_partition"], "_partition"] = "excluded"
    work["partition_exclusion_reason"] = ""
    work.loc[work["group_crosses_partition"], "partition_exclusion_reason"] = (
        "event_crosses_partition"
    )
    work.loc[
        ~work["group_crosses_partition"] & work["target_crosses_partition"],
        "partition_exclusion_reason",
    ] = "target_crosses_partition"
    result = {
        name: work.loc[work["_partition"] == name]
        .drop(
            columns=[
                "_reference",
                "_target_end",
                "_reference_partition",
                "_target_partition",
                "_target_crosses_partition",
                "_effective_target_crosses_partition",
                "_partition",
            ]
        )
        .copy()
        for name in ("train", "validation", "test", "excluded")
    }
    return result


def _reference_partition(
    dates: pd.Series, train_limit: pd.Timestamp, validation_limit: pd.Timestamp
) -> pd.Series:
    """Classify dates without turning missing targets into a partition."""
    result = pd.Series("unknown", index=dates.index, dtype="string")
    result.loc[dates <= train_limit] = "train"
    result.loc[(dates > train_limit) & (dates <= validation_limit)] = "validation"
    result.loc[dates > validation_limit] = "test"
    return result


def canonical_membership(
    frame: pd.DataFrame,
    *,
    train_end: str = "2025-09-30",
    validation_end: str = "2025-12-31",
    purge_scope: str = "group",
) -> pd.DataFrame:
    """Build the single membership table shared by every consumer."""
    parts = temporal_split(
        frame,
        train_end=train_end,
        validation_end=validation_end,
        purge_scope=purge_scope,
    )
    result = pd.concat([part.assign(partition=name) for name, part in parts.items()])
    result = result.sort_index()
    result["target_evaluable"] = result["eligible"]
    result["evaluable"] = (
        result["target_evaluable"]
        & result["eligible_history_at_reference"]
        & result["partition"].ne("excluded")
    )
    mask = result["partition_exclusion_reason"].ne("")
    result.loc[mask, "primary_exclusion_reason"] = result.loc[mask, "partition_exclusion_reason"]
    result["eligibility_reason"] = result["primary_exclusion_reason"]
    validate_membership_keys(result)
    return result


def assign_evaluation(
    frame: pd.DataFrame,
    *,
    train_end: str = "2025-09-30",
    validation_end: str = "2025-12-31",
    purge_scope: str = "group",
) -> pd.DataFrame:
    """Backward-compatible name for the canonical membership builder."""
    return canonical_membership(
        frame,
        train_end=train_end,
        validation_end=validation_end,
        purge_scope=purge_scope,
    )


def validate_membership_keys(frame: pd.DataFrame) -> None:
    """Reject duplicate membership rows before they reach a report or model."""
    required = {"event_id", "reference_date", "horizon_days"}
    missing = required - set(frame.columns)
    if missing:
        raise KeyError(f"missing membership columns: {sorted(missing)}")
    if frame.duplicated(sorted(required)).any():
        raise ValueError("membership must be unique by event_id, reference_date and horizon_days")


def validate_prediction_keys(frame: pd.DataFrame) -> None:
    """Reject duplicate model predictions for one canonical reference row."""
    required = {"event_id", "reference_date", "horizon_days", "model"}
    missing = required - set(frame.columns)
    if missing:
        raise KeyError(f"missing prediction columns: {sorted(missing)}")
    if frame.duplicated(sorted(required)).any():
        raise ValueError("predictions must be unique by membership key and model")
