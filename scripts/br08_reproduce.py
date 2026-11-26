"""Independent reproduction and communication package for frozen BR-07 outputs.

This script reads the published prediction Parquet and lock manifests only. It
does not call or import the BR-07 evaluator and never refits a model.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

KEYS = ["event_id", "reference_date", "horizon_days"]
MODEL_ORDER = ["zero", "last_value", "moving_average", "ridge", "decision_tree"]
METRIC_COLUMNS = [
    "references",
    "events",
    "mae_row",
    "rmse_row",
    "bias_row",
    "mae_event_weighted",
    "rmse_event_weighted",
    "bias_event_weighted",
]


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def verify_manifest(root: Path, filename: str) -> dict[str, Any]:
    manifest = json.loads((root / filename).read_text(encoding="utf-8"))
    for relative, expected in manifest["output_hashes"].items():
        path = root / relative
        if not path.is_file() or digest(path) != expected:
            raise ValueError(f"manifest output hash mismatch: {path}")
    return manifest


def summarize(frame: pd.DataFrame) -> dict[str, float | int]:
    error = frame["predicted_growth_ha_day"].to_numpy(float) - frame[
        "observed_growth_ha_day"
    ].to_numpy(float)
    temp = pd.DataFrame(
        {
            "event_id": frame["event_id"].to_numpy(),
            "absolute_error": np.abs(error),
            "squared_error": np.square(error),
            "error": error,
        }
    )
    event = temp.groupby("event_id", sort=True)
    return {
        "references": int(len(frame)),
        "events": int(frame["event_id"].nunique()),
        "mae_row": float(np.abs(error).mean()),
        "rmse_row": float(np.sqrt(np.square(error).mean())),
        "bias_row": float(error.mean()),
        "mae_event_weighted": float(event["absolute_error"].mean().mean()),
        "rmse_event_weighted": float(np.sqrt(event["squared_error"].mean()).mean()),
        "bias_event_weighted": float(event["error"].mean().mean()),
    }


def reproduce_metrics(predictions: pd.DataFrame) -> pd.DataFrame:
    groups = [
        "horizon_days",
        "evaluation_population",
        "territory_stratum",
        "training_scope",
        "model",
    ]
    rows = []
    for key, frame in predictions.groupby(groups, sort=True):
        rows.append(dict(zip(groups, key, strict=True)) | summarize(frame))
    return pd.DataFrame(rows)


def paired_difference(
    left: pd.DataFrame, right: pd.DataFrame, *, seed: int, replicates: int
) -> dict[str, float | int]:
    joined = left[KEYS + ["observed_growth_ha_day", "predicted_growth_ha_day"]].merge(
        right[KEYS + ["observed_growth_ha_day", "predicted_growth_ha_day"]],
        on=KEYS,
        suffixes=("_a", "_b"),
        validate="one_to_one",
    )
    if len(joined) != len(left) or len(joined) != len(right):
        raise ValueError("paired prediction rows do not match exactly")
    if not np.allclose(
        joined["observed_growth_ha_day_a"],
        joined["observed_growth_ha_day_b"],
        rtol=0,
        atol=1e-9,
    ):
        raise ValueError("paired predictions carry different targets")
    joined["abs_error_a"] = (
        joined["predicted_growth_ha_day_a"] - joined["observed_growth_ha_day_a"]
    ).abs()
    joined["abs_error_b"] = (
        joined["predicted_growth_ha_day_b"] - joined["observed_growth_ha_day_b"]
    ).abs()
    per_event = joined.groupby("event_id", sort=True)[["abs_error_a", "abs_error_b"]].mean()
    differences = (per_event["abs_error_a"] - per_event["abs_error_b"]).to_numpy()
    rng = np.random.default_rng(seed)
    boot = np.empty(replicates)
    for index in range(replicates):
        boot[index] = differences[rng.integers(0, len(differences), len(differences))].mean()
    return {
        "events": int(len(differences)),
        "event_weighted_mae_difference": float(differences.mean()),
        "ci_low": float(np.quantile(boot, 0.025)),
        "ci_high": float(np.quantile(boot, 0.975)),
        "bootstrap_seed": seed,
        "bootstrap_replicates": replicates,
    }


def reproduce_paired(predictions: pd.DataFrame) -> pd.DataFrame:
    group_columns = [
        "horizon_days",
        "evaluation_population",
        "territory_stratum",
        "training_scope",
    ]
    output: list[dict[str, Any]] = []
    seed, replicates = 42, 1000
    for keys, group in predictions.groupby(group_columns, sort=True):
        by_model = {name: frame for name, frame in group.groupby("model", sort=True)}
        for index, left_name in enumerate(MODEL_ORDER):
            for right_name in MODEL_ORDER[index + 1 :]:
                stats = paired_difference(
                    by_model[left_name], by_model[right_name], seed=seed, replicates=replicates
                )
                output.append(
                    dict(zip(group_columns, keys, strict=True))
                    | {"comparison": f"{left_name} - {right_name}"}
                    | stats
                )
                seed += 1

    common = predictions.loc[predictions["evaluation_population"].eq("matopiba_common_test")]
    for (horizon, model), group in common.groupby(["horizon_days", "model"], sort=True):
        by_scope = {scope: frame for scope, frame in group.groupby("training_scope", sort=True)}
        stats = paired_difference(
            by_scope["brazil_train"],
            by_scope["matopiba_train"],
            seed=seed,
            replicates=replicates,
        )
        output.append(
            {
                "horizon_days": int(horizon),
                "evaluation_population": "matopiba_common_test",
                "territory_stratum": "MATOPIBA_selected_event",
                "training_scope": "brazil_train_minus_matopiba_train",
                "comparison": "brazil_train - matopiba_train",
                "model": model,
                **stats,
            }
        )
        seed += 1
    return pd.DataFrame(output)


def compare_frames(
    independent: pd.DataFrame,
    original: pd.DataFrame,
    *,
    keys: list[str],
    values: list[str],
    tolerance: float = 1e-10,
) -> dict[str, Any]:
    merged = independent.merge(
        original[keys + values],
        on=keys,
        suffixes=("_new", "_recorded"),
        how="outer",
        indicator=True,
        validate="one_to_one",
    )
    if not merged["_merge"].eq("both").all():
        raise ValueError("independent and recorded outputs have different row keys")
    differences = {}
    for column in values:
        delta = np.abs(merged[f"{column}_new"] - merged[f"{column}_recorded"])
        max_delta = float(delta.max())
        differences[column] = max_delta
        if max_delta > tolerance:
            raise ValueError(f"{column} differs by {max_delta}, tolerance={tolerance}")
    return {"rows_compared": int(len(merged)), "max_abs_differences": differences}


def read_parquet(path: Path) -> pd.DataFrame:
    return duckdb.connect().execute("SELECT * FROM read_parquet(?)", [str(path)]).fetchdf()


def run(args: argparse.Namespace) -> dict[str, Any]:
    evaluation = Path(args.evaluation)
    locks = Path(args.locked_keys)
    output = Path(args.output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("reproduction output must be a new or empty directory")
    output.mkdir(parents=True, exist_ok=True)
    manifest = verify_manifest(evaluation, "evaluation_manifest.json")
    lock_manifest = verify_manifest(locks, "manifest.json")
    predictions_path = evaluation / "predictions.parquet"
    predictions = read_parquet(predictions_path)
    if set(predictions["partition"].unique()) != {"test"}:
        raise ValueError("BR-07 prediction file contains an unexpected partition")
    if predictions[["observed_growth_ha_day", "predicted_growth_ha_day"]].isna().any().any():
        raise ValueError("prediction output contains missing target/prediction values")

    national_keys = read_parquet(locks / "locked_brazil_test_keys.parquet")
    common_keys = read_parquet(locks / "locked_matopiba_common_test_keys.parquet")
    for horizon, expected in lock_manifest["national_test_keys"].items():
        subset = national_keys.loc[national_keys["horizon_days"].eq(int(horizon))]
        if (
            len(subset) != expected["references"]
            or subset["event_id"].nunique() != expected["events"]
        ):
            raise ValueError(f"national key count mismatch for h={horizon}")
    for horizon, expected in lock_manifest["common_matopiba_test_keys"].items():
        subset = common_keys.loc[common_keys["horizon_days"].eq(int(horizon))]
        if (
            len(subset) != expected["references"]
            or subset["event_id"].nunique() != expected["events"]
        ):
            raise ValueError(f"common key count mismatch for h={horizon}")

    metrics = reproduce_metrics(predictions)
    original_metrics = pd.read_csv(evaluation / "metrics.csv")
    metrics_check = compare_frames(
        metrics,
        original_metrics,
        keys=[
            "horizon_days",
            "evaluation_population",
            "territory_stratum",
            "training_scope",
            "model",
        ],
        values=METRIC_COLUMNS,
    )
    paired = reproduce_paired(predictions)
    original_paired = pd.read_csv(evaluation / "paired_event_comparisons.csv")
    paired_keys = [
        "horizon_days",
        "evaluation_population",
        "territory_stratum",
        "training_scope",
        "comparison",
    ]
    if "model" in original_paired:
        paired_keys.append("model")
    paired_check = compare_frames(
        paired,
        original_paired,
        keys=paired_keys,
        values=[
            "events",
            "event_weighted_mae_difference",
            "ci_low",
            "ci_high",
            "bootstrap_seed",
            "bootstrap_replicates",
        ],
    )
    metrics.to_csv(output / "independent_metrics.csv", index=False)
    paired.to_csv(output / "independent_paired_comparisons.csv", index=False)
    summary = {
        "method": (
            "DuckDB Parquet read + independent NumPy/Pandas metric and "
            "event-bootstrap implementation"
        ),
        "br07_evaluator_imported": False,
        "models_refit": False,
        "evaluation_manifest_sha256": digest(evaluation / "evaluation_manifest.json"),
        "lock_manifest_sha256": digest(locks / "manifest.json"),
        "prediction_sha256": digest(predictions_path),
        "input_prediction_partition": sorted(map(str, predictions["partition"].unique())),
        "national_key_counts": lock_manifest["national_test_keys"],
        "common_key_counts": lock_manifest["common_matopiba_test_keys"],
        "metrics_reproduction": metrics_check,
        "paired_comparison_reproduction": paired_check,
        "source_br07_output_hashes_verified": True,
        "source_manifest_test_metrics_generated": manifest["test_metrics_generated"],
        "output_hashes": {
            name: digest(output / name)
            for name in ["independent_metrics.csv", "independent_paired_comparisons.csv"]
        },
    }
    (output / "reproduction_manifest.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evaluation")
    parser.add_argument("locked_keys")
    parser.add_argument("output")
    args = parser.parse_args()
    print(json.dumps(run(args), indent=2))


if __name__ == "__main__":
    main()
