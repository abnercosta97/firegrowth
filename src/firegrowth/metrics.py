"""Métricas puras para regressão de crescimento."""

from __future__ import annotations

import numpy as np
import pandas as pd


def event_evaluation(
    predictions: pd.DataFrame, seed: int = 42, replicates: int = 1000
) -> pd.DataFrame:
    """Equal-event metrics and paired MAE differences via event bootstrap."""
    if replicates < 1:
        raise ValueError("replicates must be positive")
    rows = []
    rng = np.random.default_rng(seed)
    for (horizon, partition), frame in predictions.groupby(["horizon_days", "partition"]):
        frame = frame.copy()
        frame["error"] = frame.predicted_growth_ha_day - frame.observed_growth_ha_day
        frame["absolute_error"] = frame.error.abs()
        frame["squared_error"] = frame.error**2
        events = frame.groupby(["event_id", "model"])[
            ["error", "absolute_error", "squared_error"]
        ].mean()
        paired = events.absolute_error.unstack("model").dropna()
        for model in paired.columns:
            values = events.xs(model, level="model")
            differences = (paired[model] - paired["zero"]).to_numpy()
            samples = [
                rng.choice(differences, len(differences), replace=True).mean()
                for _ in range(replicates)
            ]
            lower, upper = np.quantile(samples, [0.025, 0.975])
            rows.append(
                {
                    "horizon_days": horizon,
                    "partition": partition,
                    "model": model,
                    "events": len(values),
                    "event_weighted_mae": values.absolute_error.mean(),
                    "event_weighted_rmse": np.sqrt(values.squared_error.mean()),
                    "event_weighted_bias": values.error.mean(),
                    "paired_mae_minus_zero": differences.mean(),
                    "paired_mae_ci_low": lower,
                    "paired_mae_ci_high": upper,
                    "bootstrap_seed": seed,
                    "bootstrap_replicates": replicates,
                }
            )
    return pd.DataFrame(rows)


def regression_metrics(observed: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    """Compute MAE, RMSE and signed mean bias on finite paired values."""
    obs = np.asarray(observed, dtype=float)
    pred = np.asarray(predicted, dtype=float)
    if obs.shape != pred.shape:
        raise ValueError("observed and predicted must have the same shape")
    mask = np.isfinite(obs) & np.isfinite(pred)
    if not np.any(mask):
        return {"mae": float("nan"), "rmse": float("nan"), "bias": float("nan"), "n": 0.0}
    error = pred[mask] - obs[mask]
    return {
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "bias": float(np.mean(error)),
        "n": float(mask.sum()),
    }
