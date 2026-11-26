"""Leakage-conscious regression models for the event-growth benchmark."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from joblib import dump
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

MODEL_FEATURES = (
    "log1p_cumulative_area_ha",
    "last_growth_ha_day",
    "moving_average_growth_ha_day",
    "gap_days",
    "prior_observation_count",
    "consecutive_history",
)


def temporal_group_splits(
    frame: pd.DataFrame, folds: list[dict[str, str]]
) -> tuple[list[tuple[np.ndarray, np.ndarray]], list[dict[str, Any]]]:
    """Build forward-in-time validation folds with event groups held out.

    For each window, training rows must be no later than ``train_end`` and any
    event present in that fold's validation window is removed from training.
    """
    if "reference_date" not in frame or "event_id" not in frame:
        raise KeyError("temporal grouped CV requires reference_date and event_id")
    dates = pd.to_datetime(frame["reference_date"], utc=True)
    groups = frame["event_id"].astype(str)
    splits: list[tuple[np.ndarray, np.ndarray]] = []
    summaries: list[dict[str, Any]] = []
    for index, fold in enumerate(folds, start=1):
        train_end = pd.Timestamp(fold["train_end"], tz="UTC")
        validation_start = pd.Timestamp(fold["validation_start"], tz="UTC")
        validation_end = pd.Timestamp(fold["validation_end"], tz="UTC")
        if not train_end < validation_start <= validation_end:
            raise ValueError(f"invalid temporal CV fold {index}: dates are not forward ordered")
        validation_mask = dates.between(validation_start, validation_end, inclusive="both")
        validation_groups = set(groups.loc[validation_mask])
        training_mask = dates.le(train_end) & ~groups.isin(validation_groups)
        train_indices = np.flatnonzero(training_mask.to_numpy())
        validation_indices = np.flatnonzero(validation_mask.to_numpy())
        if not len(train_indices) or not len(validation_indices):
            raise ValueError(f"temporal CV fold {index} has an empty train or validation set")
        train_groups = set(groups.iloc[train_indices])
        actual_validation_groups = set(groups.iloc[validation_indices])
        if train_groups & actual_validation_groups:
            raise ValueError(f"event group leakage in temporal CV fold {index}")
        splits.append((train_indices, validation_indices))
        summaries.append(
            {
                "fold": index,
                "train_end": train_end.date().isoformat(),
                "validation_start": validation_start.date().isoformat(),
                "validation_end": validation_end.date().isoformat(),
                "training_rows": int(len(train_indices)),
                "training_events": int(len(train_groups)),
                "validation_rows": int(len(validation_indices)),
                "validation_events": int(len(actual_validation_groups)),
                "group_overlap": 0,
            }
        )
    if not splits:
        raise ValueError("temporal_cv_folds must contain at least one fold")
    return splits, summaries


def _feature_matrix(frame: pd.DataFrame) -> pd.DataFrame:
    """Build predictors available at the reference time; never read target columns."""
    features = pd.DataFrame(index=frame.index)
    features["log1p_cumulative_area_ha"] = np.log1p(frame["cumulative_area_ha"].astype(float))
    features["last_growth_ha_day"] = frame["last_growth_ha_day"].astype(float)
    features["moving_average_growth_ha_day"] = frame[
        "moving_average_growth_ha_day"
    ].astype(float)
    features["gap_days"] = frame["gap_days"].astype(float)
    features["prior_observation_count"] = frame["prior_observation_count"].astype(float)
    features["consecutive_history"] = frame["consecutive_history"].astype(float)
    values = features.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("model features must be finite for all common-cohort rows")
    return features.loc[:, MODEL_FEATURES]


def _nonnegative_mae(estimator: Any, features: pd.DataFrame, target: np.ndarray) -> float:
    """Score the prespecified nonnegative prediction rule used at evaluation."""
    prediction = np.maximum(estimator.predict(features), 0.0)
    return -float(mean_absolute_error(target, prediction))


def fit_predict_models(
    train: pd.DataFrame,
    evaluation_frames: dict[str, pd.DataFrame],
    config: dict[str, Any],
    artifact_dir: str | None = None,
) -> tuple[
    dict[str, dict[str, np.ndarray]],
    dict[str, dict[str, Any]],
    dict[str, Any],
]:
    """Tune on temporal/grouped train-only CV, refit, predict and optionally persist.

    Every evaluation frame must already represent the same common cohort used by
    the configured baselines. Validation labels are never passed to ``fit``.
    """
    if not evaluation_frames:
        return {}, {}, {}
    if train.empty:
        if all(frame.empty for frame in evaluation_frames.values()):
            return {}, {"status": "skipped", "reason": "empty_training_cohort"}, {}
        raise ValueError("training cohort is empty while evaluation rows are present")
    cv, cv_fold_summaries = temporal_group_splits(
        train, list(config.get("temporal_cv_folds", []))
    )
    group_count = train["event_id"].nunique()

    train_x = _feature_matrix(train)
    train_y = train["target_growth_ha_day"].to_numpy(dtype=float)
    seed = int(config.get("seed", 42))

    ridge_grid = [float(value) for value in config.get("ridge_alphas", [0.1, 1.0, 10.0, 100.0])]
    tree_depths = [None if value is None else int(value) for value in config.get(
        "tree_max_depths", [3, 5, 8]
    )]
    tree_leaves = [int(value) for value in config.get("tree_min_samples_leaf", [25, 50, 100])]
    if not ridge_grid or any(value <= 0 for value in ridge_grid):
        raise ValueError("ridge_alphas must be nonempty and positive")
    if not tree_depths or not tree_leaves or any(value < 1 for value in tree_leaves):
        raise ValueError("tree search grids must be nonempty with positive leaf sizes")

    searches = {
        "ridge": (
            make_pipeline(StandardScaler(), Ridge()),
            {"ridge__alpha": ridge_grid},
        ),
        "decision_tree": (
            DecisionTreeRegressor(random_state=seed),
            {
                "max_depth": tree_depths,
                "min_samples_leaf": tree_leaves,
            },
        ),
    }
    predictions: dict[str, dict[str, np.ndarray]] = {}
    summaries: dict[str, dict[str, Any]] = {}
    estimators: dict[str, Any] = {}
    artifact_root = None
    if artifact_dir is not None:
        from pathlib import Path

        artifact_root = Path(artifact_dir)
        artifact_root.mkdir(parents=True, exist_ok=True)
    for name, (estimator, parameter_grid) in searches.items():
        search = GridSearchCV(
            estimator,
            parameter_grid,
            scoring=_nonnegative_mae,
            cv=cv,
            refit=True,
            n_jobs=1,
            error_score="raise",
            return_train_score=False,
        )
        search.fit(train_x, train_y)
        estimators[name] = search.best_estimator_
        if artifact_root is not None:
            dump(search.best_estimator_, artifact_root / f"{name}.joblib", compress=3)
        predictions[name] = {
            split: np.maximum(search.best_estimator_.predict(_feature_matrix(frame)), 0.0)
            for split, frame in evaluation_frames.items()
        }
        summaries[name] = {
            "best_params": search.best_params_,
            "best_temporal_cv_mae_ha_day": -float(search.best_score_),
            "cv_splits": len(cv),
            "cv_strategy": "forward_temporal_blocks_with_event_group_purge",
            "cv_fold_summaries": cv_fold_summaries,
            "training_events": int(group_count),
            "training_rows": int(len(train)),
            "scoring": "MAE after clipping negative predictions to zero",
            "feature_columns": list(MODEL_FEATURES),
            "prediction_rule": "max(prediction, 0)",
        }
    return predictions, summaries, estimators
