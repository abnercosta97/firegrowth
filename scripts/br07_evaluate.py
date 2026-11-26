"""Lock BR-07 test keys and evaluate frozen models on the 2026 test period."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import duckdb
import joblib
import numpy as np
import pandas as pd

from firegrowth.data import read_table
from firegrowth.models import _feature_matrix
from firegrowth.pipeline import _sha256, _write_parquet, build_supervised
from firegrowth.splits import assign_evaluation, validate_prediction_keys

KEYS = ["event_id", "reference_date", "horizon_days"]
BASELINES = ("zero", "last_value", "moving_average")
MODELS = (*BASELINES, "ridge", "decision_tree")


def _manifest(root: Path) -> dict[str, Any]:
    return json.loads((root / "manifest.json").read_text(encoding="utf-8"))


def _verify_output_hashes(root: Path, manifest: dict[str, Any]) -> None:
    for relative, expected in manifest["output_hashes"].items():
        path = root / relative
        if not path.is_file() or _sha256(path) != expected:
            raise ValueError(f"source benchmark output hash mismatch: {path}")


def _eligible_test_rows(benchmark: Path, horizon: int) -> pd.DataFrame:
    manifest = _manifest(benchmark)
    daily = duckdb.connect().execute(
        "SELECT * FROM read_parquet(?)", [str(benchmark / "event_daily.parquet")]
    ).fetchdf()
    coverage = read_table(manifest["dataset_root"], "coverage")
    target_protocol = manifest["target_protocol"]
    config = manifest["configuration"]
    supervised = build_supervised(
        daily,
        coverage,
        horizon,
        moving_average_window=int(config["moving_average_window"]),
        area_monotonic_tolerance_ha=float(config["area_monotonic_tolerance_ha"]),
        target_protocol=target_protocol,
    )
    partition_config = config["partitions"]
    supervised = assign_evaluation(
        supervised,
        train_end=str(partition_config["train_end"]),
        validation_end=str(partition_config["validation_end"]),
        purge_scope=str(partition_config["purge_scope"]),
    )
    selected = supervised.loc[
        supervised["partition"].eq("test") & supervised["evaluable"].fillna(False)
    ].copy()
    if selected.empty:
        raise ValueError(f"no eligible test rows for h={horizon}")
    return selected


def lock_keys(args: argparse.Namespace) -> dict[str, Any]:
    brazil = Path(args.brazil_benchmark)
    matopiba = Path(args.matopiba_benchmark)
    br05 = Path(args.br05_contrast)
    output = Path(args.output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("use a new empty BR-07 lock directory")
    output.mkdir(parents=True, exist_ok=True)
    brazil_manifest = _manifest(brazil)
    matopiba_manifest = _manifest(matopiba)
    _verify_output_hashes(brazil, brazil_manifest)
    _verify_output_hashes(matopiba, matopiba_manifest)
    if brazil_manifest["configuration"] != matopiba_manifest["configuration"]:
        raise ValueError("Brazil and MATOPIBA benchmark protocols are not identical")

    regional_locked = duckdb.connect().execute(
        "SELECT * FROM read_parquet(?)",
        [str(br05 / "locked_common_test_keys.parquet")],
    ).fetchdf()
    all_national: list[pd.DataFrame] = []
    all_regional: list[pd.DataFrame] = []
    for horizon in map(int, brazil_manifest["horizons_days"]):
        brazil_rows = _eligible_test_rows(brazil, horizon)
        regional_rows = _eligible_test_rows(matopiba, horizon)
        national_keys = brazil_rows[KEYS].copy()
        matopiba_keys = regional_rows[KEYS].copy()
        locked_keys = regional_locked.loc[
            regional_locked["horizon_days"].eq(horizon), KEYS
        ].copy()
        if set(map(tuple, matopiba_keys.to_numpy())) != set(map(tuple, locked_keys.to_numpy())):
            raise ValueError(f"BR-05 locked MATOPIBA keys changed for h={horizon}")

        matopiba_manifest_for_ids = _manifest(matopiba)
        matopiba_ids = set(
            duckdb.connect().execute(
                "SELECT event_id FROM read_parquet(?)",
                [str(Path(matopiba_manifest_for_ids["dataset_root"]) / "data/events.parquet")],
            ).fetchdf()["event_id"].astype(str)
        )
        national_matopiba = national_keys.loc[
            national_keys["event_id"].astype(str).isin(matopiba_ids)
        ]
        if set(map(tuple, national_matopiba.to_numpy())) != set(map(tuple, locked_keys.to_numpy())):
            raise ValueError(f"common test keys are not identical in Brazil for h={horizon}")
        all_national.append(national_keys)
        all_regional.append(locked_keys)

    national_frame = pd.concat(all_national, ignore_index=True).sort_values(KEYS)
    regional_frame = pd.concat(all_regional, ignore_index=True).sort_values(KEYS)
    _write_parquet(national_frame, output / "locked_brazil_test_keys.parquet")
    _write_parquet(regional_frame, output / "locked_matopiba_common_test_keys.parquet")
    report = {
        "protocol_version": brazil_manifest["protocol_version"],
        "target_protocol": brazil_manifest["target_protocol"],
        "brazil_manifest_sha256": _sha256(brazil / "manifest.json"),
        "matopiba_manifest_sha256": _sha256(matopiba / "manifest.json"),
        "br05_locked_keys_sha256": _sha256(br05 / "locked_common_test_keys.parquet"),
        "national_test_keys": {
            str(h): {
                "references": int(len(national_frame.loc[national_frame.horizon_days.eq(h)])),
                "events": int(
                    national_frame.loc[national_frame.horizon_days.eq(h), "event_id"].nunique()
                ),
            }
            for h in map(int, brazil_manifest["horizons_days"])
        },
        "common_matopiba_test_keys": {
            str(h): {
                "references": int(len(regional_frame.loc[regional_frame.horizon_days.eq(h)])),
                "events": int(
                    regional_frame.loc[regional_frame.horizon_days.eq(h), "event_id"].nunique()
                ),
            }
            for h in map(int, brazil_manifest["horizons_days"])
        },
        "keys_contain_target_values": False,
        "test_predictions_generated": False,
        "test_metrics_generated": False,
        "key_rule": "C2, group-purged test partition, exact future front at t+h",
        "output_hashes": {
            name: _sha256(output / name)
            for name in (
                "locked_brazil_test_keys.parquet",
                "locked_matopiba_common_test_keys.parquet",
            )
        },
    }
    (output / "manifest.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _metric_row(frame: pd.DataFrame) -> dict[str, float | int]:
    error = frame["predicted_growth_ha_day"].to_numpy(float) - frame[
        "observed_growth_ha_day"
    ].to_numpy(float)
    grouped = frame.assign(
        abs_error=np.abs(error), squared_error=np.square(error), error=error
    ).groupby("event_id")
    return {
        "references": int(len(frame)),
        "events": int(frame["event_id"].nunique()),
        "mae_row": float(np.mean(np.abs(error))),
        "rmse_row": float(np.sqrt(np.mean(np.square(error)))),
        "bias_row": float(np.mean(error)),
        "mae_event_weighted": float(grouped["abs_error"].mean().mean()),
        "rmse_event_weighted": float(np.sqrt(grouped["squared_error"].mean()).mean()),
        "bias_event_weighted": float(grouped["error"].mean().mean()),
    }


def _paired_ci(
    left: pd.DataFrame,
    right: pd.DataFrame,
    *,
    left_name: str,
    right_name: str,
    seed: int,
    replicates: int,
) -> dict[str, Any]:
    keys = KEYS
    paired = left[keys + ["observed_growth_ha_day", "predicted_growth_ha_day"]].merge(
        right[keys + ["observed_growth_ha_day", "predicted_growth_ha_day"]],
        on=keys,
        suffixes=("_left", "_right"),
        validate="one_to_one",
    )
    if not np.allclose(
        paired["observed_growth_ha_day_left"],
        paired["observed_growth_ha_day_right"],
        atol=1e-9,
        rtol=0,
    ):
        raise ValueError("paired models have different test targets")
    paired["abs_left"] = (
        paired["predicted_growth_ha_day_left"] - paired["observed_growth_ha_day_left"]
    ).abs()
    paired["abs_right"] = (
        paired["predicted_growth_ha_day_right"] - paired["observed_growth_ha_day_right"]
    ).abs()
    event_differences = (
        paired.groupby("event_id")[["abs_left", "abs_right"]].mean()["abs_left"]
        - paired.groupby("event_id")[["abs_left", "abs_right"]].mean()["abs_right"]
    ).to_numpy()
    rng = np.random.default_rng(seed)
    samples = np.array(
        [
            event_differences[
                rng.integers(0, len(event_differences), len(event_differences))
            ].mean()
            for _ in range(replicates)
        ]
    )
    return {
        "comparison": f"{left_name} - {right_name}",
        "events": int(len(event_differences)),
        "event_weighted_mae_difference": float(event_differences.mean()),
        "ci_low": float(np.quantile(samples, 0.025)),
        "ci_high": float(np.quantile(samples, 0.975)),
        "bootstrap_seed": seed,
        "bootstrap_replicates": replicates,
    }


def _base_predictions(frame: pd.DataFrame) -> dict[str, np.ndarray]:
    return {
        "zero": np.zeros(len(frame), dtype=float),
        "last_value": frame["last_growth_ha_day"].to_numpy(dtype=float),
        "moving_average": frame["moving_average_growth_ha_day"].to_numpy(dtype=float),
    }


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    brazil = Path(args.brazil_benchmark)
    matopiba = Path(args.matopiba_benchmark)
    lock_root = Path(args.lock_root)
    output = Path(args.output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("use a new empty BR-07 evaluation directory")
    output.mkdir(parents=True, exist_ok=True)
    brazil_manifest = _manifest(brazil)
    matopiba_manifest = _manifest(matopiba)
    lock_manifest = _manifest(lock_root)
    _verify_output_hashes(brazil, brazil_manifest)
    _verify_output_hashes(matopiba, matopiba_manifest)
    for relative, expected in lock_manifest["output_hashes"].items():
        if _sha256(lock_root / relative) != expected:
            raise ValueError(f"locked test key hash mismatch: {relative}")

    full_keys = duckdb.connect().execute(
        "SELECT * FROM read_parquet(?)", [str(lock_root / "locked_brazil_test_keys.parquet")]
    ).fetchdf()
    common_keys = duckdb.connect().execute(
        "SELECT * FROM read_parquet(?)",
        [str(lock_root / "locked_matopiba_common_test_keys.parquet")],
    ).fetchdf()
    matopiba_source = Path(matopiba_manifest["dataset_root"])
    matopiba_ids = set(
        duckdb.connect().execute(
            "SELECT event_id FROM read_parquet(?)", [str(matopiba_source / "data/events.parquet")]
        ).fetchdf()["event_id"].astype(str)
    )
    rng_seed, replicates = 42, 1000
    output_rows: list[pd.DataFrame] = []
    for horizon in map(int, brazil_manifest["horizons_days"]):
        brazil_test = _eligible_test_rows(brazil, horizon)
        matopiba_test = _eligible_test_rows(matopiba, horizon)
        b_keys = full_keys.loc[full_keys.horizon_days.eq(horizon), KEYS]
        c_keys = common_keys.loc[common_keys.horizon_days.eq(horizon), KEYS]
        brazil_test = brazil_test.merge(b_keys, on=KEYS, how="inner", validate="one_to_one")
        if len(brazil_test) != len(b_keys):
            raise ValueError(f"Brazil test rows do not match locked keys for h={horizon}")
        matopiba_test = matopiba_test.merge(c_keys, on=KEYS, how="inner", validate="one_to_one")
        if len(matopiba_test) != len(c_keys):
            raise ValueError(f"MATOPIBA test rows do not match locked keys for h={horizon}")
        brazil_common = brazil_test.loc[
            brazil_test.event_id.astype(str).isin(matopiba_ids)
        ].copy()
        if set(map(tuple, brazil_common[KEYS].to_numpy())) != set(map(tuple, c_keys.to_numpy())):
            raise ValueError(
                f"national model test subset does not match common keys for h={horizon}"
            )
        if not np.allclose(
            brazil_common.sort_values(KEYS)["target_growth_ha_day"].to_numpy(float),
            matopiba_test.sort_values(KEYS)["target_growth_ha_day"].to_numpy(float),
            atol=1e-9,
            rtol=0,
        ):
            raise ValueError(
                f"test targets differ between regional benchmark inputs for h={horizon}"
            )

        model_paths = {
            "brazil_train": brazil / "model_artifacts" / f"h{horizon}",
            "matopiba_train": matopiba / "model_artifacts" / f"h{horizon}",
        }
        estimators: dict[str, dict[str, Any]] = {
            scope: {
                model: joblib.load(path / f"{model}.joblib")
                for model in ("ridge", "decision_tree")
            }
            for scope, path in model_paths.items()
        }

        # Full national test: model trained on Brazil only, with a frozen
        # event-universe stratum based on MATOPIBA release v1.0.0 membership.
        national_features = _feature_matrix(brazil_test)
        national_outputs = _base_predictions(brazil_test)
        for model, estimator in estimators["brazil_train"].items():
            national_outputs[model] = np.maximum(estimator.predict(national_features), 0.0)
        national_stratum = np.where(
            brazil_test.event_id.astype(str).isin(matopiba_ids),
            "MATOPIBA_selected_event",
            "other_Brazil_selected_event",
        )
        for model, prediction in national_outputs.items():
            for stratum, mask in (
                ("all_Brazil_selected_events", np.ones(len(brazil_test), dtype=bool)),
                ("MATOPIBA_selected_event", national_stratum == "MATOPIBA_selected_event"),
                ("other_Brazil_selected_event", national_stratum == "other_Brazil_selected_event"),
            ):
                if not mask.any():
                    continue
                selected = brazil_test.loc[mask]
                output_rows.append(
                    pd.DataFrame(
                        {
                            **{key: selected[key].to_numpy() for key in KEYS},
                            "partition": "test",
                            "evaluation_population": "brazil_test",
                            "territory_stratum": stratum,
                            "training_scope": "brazil_train",
                            "model": model,
                            "observed_growth_ha_day": selected.target_growth_ha_day.to_numpy(float),
                            "predicted_growth_ha_day": prediction[mask],
                        }
                    )
                )

        # Common MATOPIBA test: compare frozen Brazil-trained and
        # MATOPIBA-trained estimators on exactly the same keys.
        for scope, frame in (("brazil_train", brazil_common), ("matopiba_train", matopiba_test)):
            features = _feature_matrix(frame)
            outputs = _base_predictions(frame)
            for model, estimator in estimators[scope].items():
                outputs[model] = np.maximum(estimator.predict(features), 0.0)
            for model, prediction in outputs.items():
                output_rows.append(
                    pd.DataFrame(
                        {
                            **{key: frame[key].to_numpy() for key in KEYS},
                            "partition": "test",
                            "evaluation_population": "matopiba_common_test",
                            "territory_stratum": "MATOPIBA_selected_event",
                            "training_scope": scope,
                            "model": model,
                            "observed_growth_ha_day": frame.target_growth_ha_day.to_numpy(float),
                            "predicted_growth_ha_day": prediction,
                        }
                    )
                )

    predictions = pd.concat(output_rows, ignore_index=True)
    validate_prediction_keys(
        predictions.assign(
            model=predictions["evaluation_population"]
            + ":"
            + predictions["training_scope"]
            + ":"
            + predictions["territory_stratum"]
            + ":"
            + predictions["model"]
        )
    )
    _write_parquet(predictions, output / "predictions.parquet")

    metric_rows: list[dict[str, Any]] = []
    group_columns = [
        "horizon_days",
        "evaluation_population",
        "territory_stratum",
        "training_scope",
        "model",
    ]
    for group_key, frame in predictions.groupby(group_columns, sort=True):
        metric_rows.append(dict(zip(group_columns, group_key, strict=True)) | _metric_row(frame))
    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(output / "metrics.csv", index=False)

    comparisons: list[dict[str, Any]] = []
    pair_seed = rng_seed
    for (horizon, population, stratum, scope), frame in predictions.groupby(
        ["horizon_days", "evaluation_population", "territory_stratum", "training_scope"],
        sort=True,
    ):
        model_frames = {name: rows for name, rows in frame.groupby("model")}
        for i, left_name in enumerate(MODELS):
            for right_name in MODELS[i + 1 :]:
                comparisons.append(
                    {
                        "horizon_days": int(horizon),
                        "evaluation_population": population,
                        "territory_stratum": stratum,
                        "training_scope": scope,
                        **_paired_ci(
                            model_frames[left_name],
                            model_frames[right_name],
                            left_name=left_name,
                            right_name=right_name,
                            seed=pair_seed,
                            replicates=replicates,
                        ),
                    }
                )
                pair_seed += 1
    # Explicit transfer comparison: Brazil-trained minus MATOPIBA-trained MAE
    # for each identical model on the locked common regional test keys.
    common_predictions = predictions.loc[
        predictions.evaluation_population.eq("matopiba_common_test")
    ]
    for (horizon, model), frame in common_predictions.groupby(["horizon_days", "model"], sort=True):
        by_scope = {scope: group for scope, group in frame.groupby("training_scope")}
        comparisons.append(
            {
                "horizon_days": int(horizon),
                "evaluation_population": "matopiba_common_test",
                "territory_stratum": "MATOPIBA_selected_event",
                "training_scope": "brazil_train_minus_matopiba_train",
                "model_a": "brazil_train",
                "model_b": "matopiba_train",
                "model": model,
                **_paired_ci(
                    by_scope["brazil_train"],
                    by_scope["matopiba_train"],
                    left_name="brazil_train",
                    right_name="matopiba_train",
                    seed=pair_seed,
                    replicates=replicates,
                ),
            }
        )
        pair_seed += 1
    pd.DataFrame(comparisons).to_csv(output / "paired_event_comparisons.csv", index=False)

    manifest = {
        "protocol_version": brazil_manifest["protocol_version"],
        "target_protocol": brazil_manifest["target_protocol"],
        "test_period": "2026-01-01 through data cutoff 2026-11-09",
        "brazil_manifest_sha256": _sha256(brazil / "manifest.json"),
        "matopiba_manifest_sha256": _sha256(matopiba / "manifest.json"),
        "test_key_lock_manifest_sha256": _sha256(lock_root / "manifest.json"),
        "matopiba_territory_source": {
            "dataset_revision": matopiba_manifest["dataset_revision"],
            "dataset_commit": matopiba_manifest["dataset_commit"],
            "selection": (
                "event_id selected by a front intersecting MATOPIBA; all event fronts retained"
            ),
            "boundary_version": "dados_geo.Munic_Matopiba",
        },
        "model_artifacts": {
            "brazil": {
                relative: value
                for relative, value in brazil_manifest["output_hashes"].items()
                if relative.endswith(".joblib")
            },
            "matopiba": {
                relative: value
                for relative, value in matopiba_manifest["output_hashes"].items()
                if relative.endswith(".joblib")
            },
        },
        "key_counts": lock_manifest["national_test_keys"],
        "common_matopiba_test_key_counts": lock_manifest["common_matopiba_test_keys"],
        "bootstrap": {"seed": rng_seed, "replicates": replicates},
        "metrics": ["row_mae_rmse_bias", "event_weighted_mae_rmse_bias"],
        "test_metrics_generated": True,
        "meteorology_included": False,
        "output_hashes": {
            path.name: _sha256(path)
            for path in sorted(output.iterdir())
            if path.is_file()
        },
    }
    (output / "evaluation_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    lock = sub.add_parser("lock-keys", help="freeze test keys only; do not calculate metrics")
    lock.add_argument("brazil_benchmark")
    lock.add_argument("matopiba_benchmark")
    lock.add_argument("br05_contrast")
    lock.add_argument("output")
    run_eval = sub.add_parser("evaluate", help="apply frozen estimators to locked 2026 test keys")
    run_eval.add_argument("brazil_benchmark")
    run_eval.add_argument("matopiba_benchmark")
    run_eval.add_argument("lock_root")
    run_eval.add_argument("output")
    args = parser.parse_args()
    result = lock_keys(args) if args.command == "lock-keys" else evaluate(args)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
