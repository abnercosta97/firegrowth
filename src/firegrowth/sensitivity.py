"""Run C3/C4 history-cohort sensitivities on a frozen primary preparation."""

from __future__ import annotations

import importlib.metadata
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .evaluation import _paired_comparisons
from .metrics import regression_metrics
from .models import fit_predict_models
from .pipeline import _sha256, _write_parquet
from .splits import validate_prediction_keys


def _read_parquet(path: Path) -> pd.DataFrame:
    import duckdb

    return duckdb.connect(database=":memory:").execute(
        "SELECT * FROM read_parquet(?)", [str(path)]
    ).fetchdf()


def cohort_mask(frame: pd.DataFrame, cohort: str) -> pd.Series:
    """Return the independent history rule for C2, C3 or C4."""
    if cohort == "C2":
        return frame["prior_observation_count"].ge(1)
    if cohort == "C3":
        return frame["prior_observation_count"].ge(2)
    if cohort == "C4":
        return frame["gap_days"].eq(1)
    raise ValueError(f"unsupported history cohort: {cohort}")


def run_cohort_sensitivities(
    benchmark_root: str | Path, report_root: str | Path
) -> dict[str, Any]:
    """Fit/evaluate declared sensitivity cohorts without accessing 2026 rows."""
    benchmark, report = Path(benchmark_root), Path(report_root)
    if report.exists() and any(report.iterdir()):
        raise FileExistsError("use a new empty sensitivity report directory")
    report.mkdir(parents=True, exist_ok=True)
    source_manifest_path = benchmark / "manifest.json"
    source_manifest = json.loads(source_manifest_path.read_text(encoding="utf-8"))
    config = source_manifest["configuration"]
    cohorts = [str(value) for value in config.get("sensitivity_history_cohorts", ["C3", "C4"])]
    partitions = [str(value) for value in config["evaluation_partitions"]]
    model_config = dict(config["models"])
    baselines = [str(value) for value in config["baselines"]]
    horizons = [int(value) for value in source_manifest["horizons_days"]]
    bootstrap = config.get("bootstrap", {})
    seed = int(bootstrap.get("seed", 42))
    replicates = int(bootstrap.get("replicates", 1000))
    all_summaries: dict[str, Any] = {}

    for cohort in cohorts:
        cohort_root = report / cohort
        cohort_root.mkdir()
        all_predictions: list[pd.DataFrame] = []
        all_metrics: list[dict[str, Any]] = []
        search_results: dict[str, Any] = {}
        for horizon in horizons:
            table_path = benchmark / f"supervised_h{horizon}.parquet"
            table = _read_parquet(table_path)
            eligible = table.loc[
                table["target_evaluable"].fillna(False)
                & cohort_mask(table, cohort)
                & table["partition"].isin(partitions)
            ].copy()
            if "last_value" in baselines:
                eligible = eligible.loc[eligible["last_growth_ha_day"].notna()]
            if "moving_average" in baselines:
                eligible = eligible.loc[eligible["moving_average_growth_ha_day"].notna()]
            by_partition = {
                partition: eligible.loc[eligible["partition"].eq(partition)].copy()
                for partition in partitions
            }
            if by_partition.get("train", pd.DataFrame()).empty:
                raise ValueError(f"{cohort}/h{horizon}: no train rows after cohort filtering")
            evaluation_frames = {
                key: value for key, value in by_partition.items() if not value.empty
            }
            if "validation" not in evaluation_frames:
                raise ValueError(f"{cohort}/h{horizon}: no validation rows after cohort filtering")
            model_predictions, search_summary, _ = fit_predict_models(
                by_partition["train"],
                evaluation_frames,
                model_config,
                artifact_dir=str(cohort_root / "model_artifacts" / f"h{horizon}"),
            )
            search_results[str(horizon)] = search_summary

            for partition, frame in evaluation_frames.items():
                truth = frame["target_growth_ha_day"].to_numpy(float)
                predictions: dict[str, np.ndarray] = {}
                for model in baselines:
                    if model == "zero":
                        predictions[model] = np.zeros(len(frame), dtype=float)
                    elif model == "last_value":
                        predictions[model] = frame["last_growth_ha_day"].to_numpy(float)
                    elif model == "moving_average":
                        predictions[model] = frame["moving_average_growth_ha_day"].to_numpy(float)
                for model, split_predictions in model_predictions.items():
                    predictions[model] = split_predictions[partition]
                for model, prediction in predictions.items():
                    scores = regression_metrics(truth, prediction)
                    all_metrics.append(
                        {
                            "cohort": cohort,
                            "horizon_days": horizon,
                            "partition": partition,
                            "model": model,
                            **scores,
                        }
                    )
                    all_predictions.append(
                        pd.DataFrame(
                            {
                                "event_id": frame["event_id"].to_numpy(),
                                "reference_date": frame["reference_date"].dt.date,
                                "horizon_days": horizon,
                                "partition": partition,
                                "cohort": cohort,
                                "model": model,
                                "observed_growth_ha_day": truth,
                                "predicted_growth_ha_day": prediction,
                            }
                        )
                    )

        predictions_frame = pd.concat(all_predictions, ignore_index=True)
        validate_prediction_keys(
            predictions_frame.drop(columns="cohort")
        )
        metrics_frame = pd.DataFrame(all_metrics)
        _write_parquet(predictions_frame, cohort_root / "predictions.parquet")
        metrics_frame.to_csv(cohort_root / "metrics.csv", index=False)
        _paired_comparisons(
            predictions_frame.drop(columns="cohort"), seed, replicates
        ).to_csv(cohort_root / "paired_event_comparisons.csv", index=False)
        (cohort_root / "model_search.json").write_text(
            json.dumps(search_results, indent=2, default=str), encoding="utf-8"
        )
        all_summaries[cohort] = {
            "prediction_rows": int(len(predictions_frame)),
            "evaluated_partitions": sorted(predictions_frame["partition"].unique().tolist()),
            "model_search_results": search_results,
        }

    manifest = {
        "protocol_version": source_manifest.get("protocol_version"),
        "target_protocol": source_manifest.get("target_protocol"),
        "source_benchmark_manifest_sha256": _sha256(source_manifest_path),
        "source_supervised_sha256": {
            f"supervised_h{h}.parquet": _sha256(benchmark / f"supervised_h{h}.parquet")
            for h in horizons
        },
        "cohorts": cohorts,
        "partitions": partitions,
        "target_year_2026_evaluated": False,
        "bootstrap": {"seed": seed, "replicates": replicates},
        "software": {
            name: importlib.metadata.version(name)
            for name in ("scikit-learn", "numpy", "pandas", "scipy", "joblib")
        },
        "cohort_results": all_summaries,
        "output_hashes": {
            path.relative_to(report).as_posix(): _sha256(path)
            for path in sorted(report.rglob("*"))
            if path.is_file()
        },
    }
    (report / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
