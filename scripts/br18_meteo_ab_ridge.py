#!/usr/bin/env python3
"""Run the prespecified historical-only vs historical+M1 Ridge comparison."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from firegrowth.data import read_table
from firegrowth.models import MODEL_FEATURES, _feature_matrix
from firegrowth.pipeline import build_supervised
from firegrowth.splits import assign_evaluation

KEYS = ["event_id", "reference_date", "horizon_days"]
METEO_FEATURES = ["prec_3d_mm", "tmax_3d_C"]


def sql_path(path: Path) -> str:
    return str(path).replace("'", "''")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def assert_same_keys(left: pd.DataFrame, right: pd.DataFrame, label: str) -> None:
    left_keys = set(map(tuple, left[KEYS].itertuples(index=False, name=None)))
    right_keys = set(map(tuple, right[KEYS].itertuples(index=False, name=None)))
    if left_keys != right_keys:
        raise SystemExit(
            f"{label}: key mismatch; left-only={len(left_keys - right_keys)}, "
            f"right-only={len(right_keys - left_keys)}"
        )


def historical_matrix(frame: pd.DataFrame) -> pd.DataFrame:
    return _feature_matrix(frame).reset_index(drop=True)


def augmented_matrix(frame: pd.DataFrame) -> pd.DataFrame:
    historic = historical_matrix(frame)
    meteo = frame[METEO_FEATURES].reset_index(drop=True).astype(float)
    values = meteo.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("M1 predictors must be finite on frozen common keys")
    return pd.concat([historic, meteo], axis=1)


def nonnegative_mae_scorer(estimator: Any, features: pd.DataFrame, target: np.ndarray) -> float:
    prediction = np.maximum(estimator.predict(features), 0.0)
    return -float(mean_absolute_error(target, prediction))


def metric_row(
    frame: pd.DataFrame,
    prediction: np.ndarray,
    *,
    horizon: int,
    split: str,
    stratum: str,
    model: str,
) -> dict[str, Any]:
    target = frame["target_growth_ha_day"].to_numpy(dtype=float)
    error = prediction - target
    per_event = (
        pd.DataFrame(
            {
                "event_id": frame.event_id.astype(str),
                "abs_error": np.abs(error),
                "sq_error": error**2,
            }
        )
        .groupby("event_id", sort=False)
        .mean()
    )
    return {
        "horizon_days": horizon,
        "split": split,
        "stratum": stratum,
        "model": model,
        "references": int(len(frame)),
        "events": int(frame.event_id.nunique()),
        "mae_row_ha_day": float(np.mean(np.abs(error))),
        "rmse_row_ha_day": float(np.sqrt(mean_squared_error(target, prediction))),
        "bias_row_ha_day": float(np.mean(error)),
        "mae_event_weighted_ha_day": float(per_event.abs_error.mean()),
        "rmse_event_weighted_ha_day": float(np.sqrt(per_event.sq_error).mean()),
    }


def paired_event_ci(
    frame: pd.DataFrame,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    *,
    horizon: int,
    split: str,
    stratum: str,
    seed: int,
    replicates: int,
) -> dict[str, Any]:
    paired = (
        pd.DataFrame(
            {
                "event_id": frame.event_id.astype(str),
                "abs_error_a": np.abs(frame.target_growth_ha_day.to_numpy(float) - pred_a),
                "abs_error_b": np.abs(frame.target_growth_ha_day.to_numpy(float) - pred_b),
            }
        )
        .groupby("event_id", sort=False)[["abs_error_a", "abs_error_b"]]
        .mean()
    )
    differences = (paired.abs_error_a - paired.abs_error_b).to_numpy(dtype=float)
    rng = np.random.default_rng(seed)
    samples = np.array(
        [
            differences[rng.integers(0, len(differences), len(differences))].mean()
            for _ in range(replicates)
        ]
    )
    return {
        "horizon_days": horizon,
        "split": split,
        "stratum": stratum,
        "comparison": "A_historical_minus_B_historical_plus_meteo",
        "events": int(len(differences)),
        "references": int(len(frame)),
        "event_weighted_mae_difference_ha_day": float(differences.mean()),
        "ci95_low": float(np.quantile(samples, 0.025)),
        "ci95_high": float(np.quantile(samples, 0.975)),
        "bootstrap_seed": seed,
        "bootstrap_replicates": replicates,
        "positive_favors": "B_historical_plus_meteo",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--frozen-keys", type=Path, required=True)
    parser.add_argument("--weather", type=Path, required=True)
    parser.add_argument("--test-predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        parser.error(f"output directory must be empty: {args.output}")

    benchmark_manifest_path = args.benchmark / "manifest.json"
    benchmark_manifest = json.loads(benchmark_manifest_path.read_text())
    config = benchmark_manifest["configuration"]
    target_protocol = benchmark_manifest["target_protocol"]
    dataset_root = Path(benchmark_manifest["dataset_root"])
    frozen_manifest_path = args.frozen_keys / "frozen_keys_manifest.json"
    frozen_manifest = json.loads(frozen_manifest_path.read_text())
    for path in (
        args.frozen_keys / "development_common_keys.parquet",
        args.frozen_keys / "test_brazil_common_keys.parquet",
        args.frozen_keys / "test_matopiba_common_keys.parquet",
    ):
        expected_hash = frozen_manifest["artifacts"][path.name]
        if sha256(path) != expected_hash:
            raise SystemExit(f"Frozen key artifact hash mismatch: {path}")

    con = duckdb.connect()
    dev_keys = con.execute(
        "SELECT * FROM read_parquet(?)", [str(args.frozen_keys / "development_common_keys.parquet")]
    ).fetchdf()
    brazil_test_keys = con.execute(
        "SELECT * FROM read_parquet(?)", [str(args.frozen_keys / "test_brazil_common_keys.parquet")]
    ).fetchdf()
    matopiba_test_keys = con.execute(
        "SELECT * FROM read_parquet(?)",
        [str(args.frozen_keys / "test_matopiba_common_keys.parquet")],
    ).fetchdf()
    weather = con.execute("SELECT * FROM read_parquet(?)", [str(args.weather)]).fetchdf()
    weather["reference_date"] = pd.to_datetime(weather.reference_date).dt.normalize()

    development: dict[int, pd.DataFrame] = {}
    test_brazil: dict[int, pd.DataFrame] = {}
    test_matopiba: dict[int, pd.DataFrame] = {}
    coverage = read_table(dataset_root, "coverage")
    # Match BR-07's reconstruction exactly: membership is assigned over the full
    # event population, then filtered to frozen test keys.
    test_daily_cache = con.execute(
        "SELECT * FROM read_parquet(?)", [str(args.benchmark / "event_daily.parquet")]
    ).fetchdf()
    if test_daily_cache.empty:
        raise SystemExit("No event_daily rows found for locked common test IDs")

    input_hashes: dict[str, str] = {
        str(benchmark_manifest_path): sha256(benchmark_manifest_path),
        str(args.benchmark / "event_daily.parquet"): sha256(args.benchmark / "event_daily.parquet"),
        str(frozen_manifest_path): sha256(frozen_manifest_path),
        str(args.weather): sha256(args.weather),
        str(args.test_predictions): sha256(args.test_predictions),
    }
    report_horizons: list[dict[str, Any]] = []
    all_metrics: list[dict[str, Any]] = []
    all_ci: list[dict[str, Any]] = []
    all_predictions: list[pd.DataFrame] = []
    for horizon in (1, 3):
        supervised_path = args.benchmark / f"supervised_h{horizon}.parquet"
        input_hashes[str(supervised_path)] = sha256(supervised_path)
        table = f"read_parquet('{sql_path(supervised_path)}')"
        keys_path = args.frozen_keys / "development_common_keys.parquet"
        dev = con.execute(
            f"""SELECT k.event_id, CAST(k.reference_date AS TIMESTAMP) AS reference_date,
                       k.horizon_days, k.partition, k.cohort,
                       s.target_growth_ha_day, s.cumulative_area_ha,
                       s.last_growth_ha_day, s.moving_average_growth_ha_day,
                       s.gap_days, s.prior_observation_count, s.consecutive_history,
                       w.prec_3d_mm, w.tmax_3d_C
                FROM read_parquet('{sql_path(keys_path)}') k
                INNER JOIN {table} s ON s.event_id=k.event_id
                    AND CAST(s.reference_date AS DATE)=CAST(k.reference_date AS DATE)
                INNER JOIN weather w ON w.event_id=k.event_id
                                    AND w.reference_date=CAST(k.reference_date AS DATE)
                WHERE k.horizon_days={horizon}
                ORDER BY k.partition,k.event_id,k.reference_date"""
        ).fetchdf()
        expected_dev = dev_keys.loc[dev_keys.horizon_days.eq(horizon)]
        assert_same_keys(dev, expected_dev, f"development h={horizon}")
        if dev.duplicated(KEYS).any() or dev["target_growth_ha_day"].isna().any():
            raise SystemExit(f"Development rows are duplicated or target-missing for h={horizon}")
        development[horizon] = dev

        supervised_test = build_supervised(
            test_daily_cache,
            coverage,
            horizon,
            moving_average_window=int(config["moving_average_window"]),
            area_monotonic_tolerance_ha=float(config["area_monotonic_tolerance_ha"]),
            target_protocol=target_protocol,
        )
        partitions = config["partitions"]
        supervised_test = assign_evaluation(
            supervised_test,
            train_end=str(partitions["train_end"]),
            validation_end=str(partitions["validation_end"]),
            purge_scope=str(partitions["purge_scope"]),
        )
        supervised_test = supervised_test.loc[
            supervised_test.partition.eq("test") & supervised_test.evaluable.fillna(False)
        ].copy()
        supervised_test["horizon_days"] = horizon
        expected_test = brazil_test_keys.loc[brazil_test_keys.horizon_days.eq(horizon), KEYS]
        reconstructed_keys = set(
            map(tuple, supervised_test[KEYS].itertuples(index=False, name=None))
        )
        frozen_keys = set(map(tuple, expected_test.itertuples(index=False, name=None)))
        if not frozen_keys.issubset(reconstructed_keys):
            raise SystemExit(
                f"reconstructed test source h={horizon}: "
                f"frozen keys absent={len(frozen_keys - reconstructed_keys)}"
            )
        selected_test = expected_test.merge(
            supervised_test[
                KEYS
                + [
                    "target_growth_ha_day",
                    "cumulative_area_ha",
                    "last_growth_ha_day",
                    "moving_average_growth_ha_day",
                    "gap_days",
                    "prior_observation_count",
                    "consecutive_history",
                ]
            ],
            on=KEYS,
            how="left",
            validate="one_to_one",
        ).merge(
            weather[KEYS[:2] + METEO_FEATURES + ["status"]],
            on=KEYS[:2],
            how="left",
            validate="one_to_one",
        )
        if selected_test["status"].ne("complete").any():
            raise SystemExit(f"Incomplete weather in frozen test h={horizon}")
        selected_test = selected_test.drop(columns="status")
        strata = brazil_test_keys.loc[
            brazil_test_keys.horizon_days.eq(horizon), KEYS + ["territory_stratum"]
        ]
        selected_test = selected_test.merge(strata, on=KEYS, how="left", validate="one_to_one")

        pred = con.execute(
            """SELECT event_id, CAST(reference_date AS TIMESTAMP) AS reference_date,
                      horizon_days, min(observed_growth_ha_day) AS target_min,
                      max(observed_growth_ha_day) AS target_max
               FROM read_parquet(?) WHERE partition='test' AND horizon_days=?
               GROUP BY 1,2,3""",
            [str(args.test_predictions), horizon],
        ).fetchdf()
        target_check = selected_test[KEYS + ["target_growth_ha_day"]].merge(
            pred, on=KEYS, how="left", validate="one_to_one"
        )
        if target_check[["target_min", "target_max"]].isna().any().any():
            raise SystemExit(f"Frozen test targets missing from benchmark predictions h={horizon}")
        if not (
            np.allclose(target_check.target_min, target_check.target_max, atol=1e-9, rtol=0)
            and np.allclose(
                target_check.target_growth_ha_day,
                target_check.target_min,
                atol=1e-9,
                rtol=0,
            )
        ):
            raise SystemExit(f"Reconstructed test targets disagree with BR-07 h={horizon}")
        test_brazil[horizon] = selected_test
        regional = matopiba_test_keys.loc[matopiba_test_keys.horizon_days.eq(horizon)]
        test_matopiba[horizon] = selected_test.merge(
            regional[KEYS], on=KEYS, how="inner", validate="one_to_one"
        )
        assert_same_keys(test_matopiba[horizon], regional, f"MATOPIBA frozen test h={horizon}")

    for horizon in (1, 3):
        dev = development[horizon]
        train = dev.loc[dev.partition.eq("train")].reset_index(drop=True)
        validation = dev.loc[dev.partition.eq("validation")].reset_index(drop=True)
        if set(train.event_id) & set(validation.event_id):
            raise SystemExit(f"Event leakage across train/validation h={horizon}")
        if not np.isfinite(train.target_growth_ha_day.to_numpy(float)).all():
            raise SystemExit(f"Non-finite training target h={horizon}")
        folds = config["models"]["temporal_cv_folds"]
        from firegrowth.models import temporal_group_splits

        cv, cv_summary = temporal_group_splits(train, folds)
        y_train = train.target_growth_ha_day.to_numpy(float)
        alphas = [float(value) for value in config["models"]["ridge_alphas"]]
        model_results: dict[str, dict[str, Any]] = {}
        matrices: dict[str, dict[str, pd.DataFrame]] = {
            "A_historical": {
                "train": historical_matrix(train),
                "validation": historical_matrix(validation),
                "test": historical_matrix(test_brazil[horizon]),
            },
            "B_historical_plus_meteo": {
                "train": augmented_matrix(train),
                "validation": augmented_matrix(validation),
                "test": augmented_matrix(test_brazil[horizon]),
            },
        }
        for name, split_matrices in matrices.items():
            search = GridSearchCV(
                make_pipeline(StandardScaler(), Ridge()),
                {"ridge__alpha": alphas},
                scoring=nonnegative_mae_scorer,
                cv=cv,
                refit=True,
                n_jobs=1,
                error_score="raise",
                return_train_score=False,
            )
            search.fit(split_matrices["train"], y_train)
            model_results[name] = {
                "estimator": search.best_estimator_,
                "best_alpha": float(search.best_params_["ridge__alpha"]),
                "best_cv_mae_ha_day": -float(search.best_score_),
                "feature_columns": list(split_matrices["train"].columns),
            }

        predictions: dict[str, dict[str, np.ndarray]] = {}
        for name, result in model_results.items():
            estimator = result["estimator"]
            predictions[name] = {
                split: np.maximum(estimator.predict(matrices[name][split]), 0.0)
                for split in ("validation", "test")
            }

        metric_rows: list[dict[str, Any]] = []
        ci_rows: list[dict[str, Any]] = []
        prediction_frames: list[pd.DataFrame] = []
        split_frames = {
            "validation": validation,
            "test": test_brazil[horizon],
        }
        for split, frame in split_frames.items():
            a = predictions["A_historical"][split]
            b = predictions["B_historical_plus_meteo"][split]
            if len(a) != len(b) or len(a) != len(frame):
                raise SystemExit(f"A/B key count mismatch in {split} h={horizon}")
            for stratum, mask in (
                ("all_Brazil", np.ones(len(frame), dtype=bool)),
                (
                    "MATOPIBA_selected_event",
                    frame["territory_stratum"].eq("MATOPIBA_selected_event").to_numpy()
                    if split == "test"
                    else frame["cohort"].eq("matopiba_release").to_numpy(),
                ),
                (
                    "other_Brazil_selected_event",
                    frame["territory_stratum"].eq("other_Brazil_selected_event").to_numpy()
                    if split == "test"
                    else frame["cohort"].eq("other_brazil_selected").to_numpy(),
                ),
            ):
                if not mask.any():
                    continue
                subset = frame.loc[mask].reset_index(drop=True)
                for name, forecast in (
                    ("A_historical", a[mask]),
                    ("B_historical_plus_meteo", b[mask]),
                ):
                    metric_rows.append(
                        metric_row(
                            subset,
                            forecast,
                            horizon=horizon,
                            split=split,
                            stratum=stratum,
                            model=name,
                        )
                    )
                ci_rows.append(
                    paired_event_ci(
                        subset,
                        a[mask],
                        b[mask],
                        horizon=horizon,
                        split=split,
                        stratum=stratum,
                        seed=int(config["bootstrap"]["seed"]),
                        replicates=int(config["bootstrap"]["replicates"]),
                    )
                )
            prediction_frames.append(
                pd.DataFrame(
                    {
                        "event_id": frame.event_id.astype(str).to_numpy(),
                        "reference_date": pd.to_datetime(frame.reference_date).to_numpy(),
                        "horizon_days": horizon,
                        "split": split,
                        "stratum": frame["territory_stratum"].to_numpy()
                        if split == "test"
                        else frame["cohort"].to_numpy(),
                        "observed_growth_ha_day": frame.target_growth_ha_day.to_numpy(float),
                        "prediction_A_historical": a,
                        "prediction_B_historical_plus_meteo": b,
                    }
                )
            )

        model_results_for_report = {
            name: {k: v for k, v in result.items() if k != "estimator"}
            for name, result in model_results.items()
        }
        report_horizon = {
            "horizon_days": horizon,
            "train_rows": int(len(train)),
            "train_events": int(train.event_id.nunique()),
            "validation_rows": int(len(validation)),
            "test_brazil_rows": int(len(test_brazil[horizon])),
            "test_matopiba_rows": int(len(test_matopiba[horizon])),
            "cv_folds": cv_summary,
            "models": model_results_for_report,
            "metrics": metric_rows,
            "paired_event_bootstrap": ci_rows,
        }
        report_horizons.append(report_horizon)
        all_metrics.extend(metric_rows)
        all_ci.extend(ci_rows)
        all_predictions.extend(prediction_frames)

    metrics_path = args.output / "metrics.csv"
    pd.DataFrame(all_metrics).to_csv(metrics_path, index=False)
    ci_path = args.output / "paired_event_bootstrap.csv"
    pd.DataFrame(all_ci).to_csv(ci_path, index=False)
    predictions_path = args.output / "predictions.parquet"
    con.register("predictions_frame", pd.concat(all_predictions, ignore_index=True))
    con.execute(
        f"COPY predictions_frame TO '{sql_path(predictions_path)}' "
        "(FORMAT PARQUET, COMPRESSION ZSTD)"
    )
    report_path = args.output / "ab_report.json"
    report: dict[str, Any] = {
        "protocol": (
            "M1 Ridge A/B, trained only on 2025 train common keys; no validation/test fitting"
        ),
        "primary_hypothesis": "Ridge h=1 Brazil; G=MAE_event(A)-MAE_event(B), positive favors B",
        "secondary_horizon": 3,
        "same_keys": True,
        "target_protocol": target_protocol,
        "history_cohort": "C2",
        "frozen_keys_manifest_sha256": sha256(frozen_manifest_path),
        "benchmark_manifest_sha256": sha256(benchmark_manifest_path),
        "inputs": input_hashes,
        "models": {
            "A_historical": list(MODEL_FEATURES),
            "B_historical_plus_meteo": list(MODEL_FEATURES) + METEO_FEATURES,
        },
        "bootstrap": {
            "seed": int(config["bootstrap"]["seed"]),
            "replicates": int(config["bootstrap"]["replicates"]),
        },
        "horizons": report_horizons,
        "artifacts": {
            metrics_path.name: sha256(metrics_path),
            ci_path.name: sha256(ci_path),
            predictions_path.name: sha256(predictions_path),
        },
    }
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
