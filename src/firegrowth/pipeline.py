"""Preparação de dados e execução do benchmark mínimo."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from shapely import from_wkt, to_wkt
from shapely.ops import transform, unary_union

from .data import manifest_file_entries, read_table, validate_release
from .geometry import (
    _TO_EQUAL_AREA,
    AREA_MONOTONIC_TOLERANCE_HA,
    GEOMETRY_REPAIR_POLICY,
)
from .metrics import event_evaluation, regression_metrics
from .models import fit_predict_models
from .splits import assign_evaluation, validate_membership_keys, validate_prediction_keys


def _write_parquet(frame: pd.DataFrame, path: Path) -> None:
    """Write Parquet through DuckDB so pyarrow is not required."""
    import duckdb

    path.parent.mkdir(parents=True, exist_ok=True)
    connection = duckdb.connect(database=":memory:")
    connection.register("frame", frame)
    connection.execute("COPY frame TO ? (FORMAT PARQUET)", [str(path)])
    connection.close()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare_event_daily(dataset_root: str | Path, output_root: str | Path) -> dict[str, object]:
    """Build one row per observed event-day with cumulative union area."""
    started = time.perf_counter()
    root = Path(dataset_root)
    out = Path(output_root)
    validation = validate_release(root)
    if not validation["valid"]:
        raise ValueError(validation["errors"])
    fronts = read_table(root, "fronts")
    fronts["observation_date"] = pd.to_datetime(fronts["observation_date_utc"]).dt.normalize()
    fronts = fronts.sort_values(["event_id", "observation_date", "front_id"])
    rows: list[dict[str, object]] = []
    for (event_id, day), group in fronts.groupby(["event_id", "observation_date"], sort=False):
        geometries = [from_wkt(value) for value in group["geometry"] if value]
        if not geometries:
            continue
        daily_union = unary_union(geometries)
        previous = (
            rows[-1]["_cumulative_geometry"] if rows and rows[-1]["event_id"] == event_id else None
        )
        cumulative = daily_union if previous is None else unary_union([previous, daily_union])
        projected = transform(_TO_EQUAL_AREA, cumulative)
        rows.append(
            {
                "event_id": event_id,
                "observation_date": day.date(),
                "front_count": int(len(group)),
                "contributing_front_ids": json.dumps(
                    group["front_id"].astype(str).tolist(), ensure_ascii=False
                ),
                "daily_union_wkt": to_wkt(daily_union, rounding_precision=8),
                "cumulative_area_ha": float(projected.area / 10_000),
                "has_front": True,
                "_cumulative_geometry": cumulative,
            }
        )
    daily = pd.DataFrame(rows)
    if daily.empty:
        raise ValueError("no valid front geometries were found")
    daily = daily.drop(columns=["_cumulative_geometry"])
    _write_parquet(daily, out / "event_daily.parquet")
    manifest = {
        "input": str(root),
        "rows": int(len(daily)),
        "events": int(daily["event_id"].nunique()),
        "date_min": str(daily["observation_date"].min()),
        "date_max": str(daily["observation_date"].max()),
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }
    (out / "prepare_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def build_supervised(
    event_daily: pd.DataFrame,
    coverage: pd.DataFrame,
    horizon_days: int,
    moving_average_window: int = 3,
    area_monotonic_tolerance_ha: float = AREA_MONOTONIC_TOLERANCE_HA,
    target_protocol: str = "conditional_exact_future_observation",
) -> pd.DataFrame:
    """Build leakage-safe rows under an explicit target-observability protocol.

    The benchmark uses the conditional-on-redetection protocol: a target is
    available only when the exact future observation date exists. Historical
    attributes are computed from observations at or before the reference date;
    no future row is used to build them.
    """
    if horizon_days < 1:
        raise ValueError("horizon_days must be positive")
    if moving_average_window < 1:
        raise ValueError("moving_average_window must be positive")
    if area_monotonic_tolerance_ha < 0:
        raise ValueError("area_monotonic_tolerance_ha must be nonnegative")
    if target_protocol not in {
        "conditional_exact_future_observation",
        "conditional_exact_future_front",
    }:
        raise ValueError(f"unsupported target_protocol: {target_protocol}")
    work = event_daily.copy()
    work["reference_date"] = pd.to_datetime(work["observation_date"]).dt.normalize()
    work = work.sort_values(["event_id", "reference_date"]).reset_index(drop=True)
    duplicate_dates = work.duplicated(["event_id", "reference_date"], keep=False)
    if duplicate_dates.any():
        examples = work.loc[duplicate_dates, ["event_id", "reference_date"]].head(5)
        raise ValueError(f"duplicate event/reference dates: {examples.to_dict('records')}")

    grouped = work.groupby("event_id", sort=False)
    work["previous_observation_date"] = grouped["reference_date"].shift(1)
    work["gap_days"] = (work["reference_date"] - work["previous_observation_date"]).dt.days
    work["prior_observation_count"] = grouped.cumcount()
    work["observed_days_at_reference"] = work["prior_observation_count"] + 1
    work["increment_since_previous_ha"] = grouped["cumulative_area_ha"].diff()
    if (
        not np.isfinite(work["cumulative_area_ha"]).all()
        or work["cumulative_area_ha"].lt(0).any()
        or work["increment_since_previous_ha"].lt(-area_monotonic_tolerance_ha).any()
    ):
        raise ValueError("cumulative areas must be finite, nonnegative and monotonic")
    work["mean_growth_since_previous_ha_day"] = (
        work["increment_since_previous_ha"] / work["gap_days"]
    ).where(work["gap_days"].gt(0))
    work["daily_growth_ha_day"] = work["mean_growth_since_previous_ha_day"].where(
        work["gap_days"].eq(1)
    )
    # This interval ends at the current reference date and is therefore
    # available at emission time. The old implementation shifted it back.
    work["last_growth_ha_day"] = work["mean_growth_since_previous_ha_day"]
    work["moving_average_growth_ha_day"] = grouped["mean_growth_since_previous_ha_day"].transform(
        lambda values: values.rolling(moving_average_window, min_periods=1).mean()
    )
    work["has_previous_observation"] = work["prior_observation_count"].gt(0)
    work["history2_available"] = work["prior_observation_count"].ge(2)
    work["consecutive_history"] = work["gap_days"].eq(1)
    work["reference_front_observed"] = (
        work["has_front"].fillna(False).astype(bool)
        if "has_front" in work
        else True
    )

    target_columns = ["event_id", "reference_date", "cumulative_area_ha"]
    target = work[target_columns].rename(
        columns={"reference_date": "target_date", "cumulative_area_ha": "target_area_ha"}
    )
    target["target_front_observed"] = (
        work["has_front"].fillna(False).astype(bool).to_numpy()
        if "has_front" in work
        else True
    )
    target["reference_date"] = target["target_date"] - pd.Timedelta(days=horizon_days)
    target = target.rename(columns={"target_date": "future_observation_date"})
    result = work.merge(target, on=["event_id", "reference_date"], how="left")
    result["horizon_days"] = horizon_days
    result["target_protocol"] = target_protocol
    result["target_end_expected"] = result["reference_date"] + pd.Timedelta(days=horizon_days)
    result["target_observed"] = result["future_observation_date"].notna()
    result["target_front_observed"] = result["target_front_observed"].fillna(False).astype(bool)
    cutoff = pd.to_datetime(coverage["date_utc"]).max()
    result["insufficient_followup_at_cutoff"] = result["target_end_expected"].gt(cutoff)
    result["target_increment_ha"] = result["target_area_ha"] - result["cumulative_area_ha"]
    result["target_growth_ha_day"] = result["target_increment_ha"] / horizon_days

    coverage_table = coverage.copy()
    coverage_table["coverage_date"] = pd.to_datetime(coverage_table["date_utc"]).dt.normalize()
    coverage_table = coverage_table.drop_duplicates("coverage_date", keep="last")

    def coverage_state(date_values: pd.Series) -> pd.Series:
        lookup = coverage_table.set_index("coverage_date")
        states: list[str] = []
        for value in date_values:
            if pd.isna(value) or value not in lookup.index:
                states.append("coverage_unknown")
                continue
            row = lookup.loc[value]
            complete = row.get("processing_complete")
            observed = row.get("observation_available")
            known_gap = row.get("known_gap", False)
            if pd.isna(complete) or pd.isna(observed) or pd.isna(known_gap) or bool(known_gap):
                states.append("coverage_unknown")
            elif bool(complete) and bool(observed):
                states.append("available")
            else:
                states.append("coverage_unavailable")
        return pd.Series(states, index=date_values.index, dtype="string")

    result["reference_coverage_state"] = coverage_state(result["reference_date"])
    result["target_coverage_state"] = coverage_state(result["future_observation_date"])
    coverage_index = coverage_table.set_index("coverage_date")
    for field in ("processing_complete", "observation_available", "known_gap"):
        if field in coverage_index:
            result[f"reference_{field}"] = result["reference_date"].map(coverage_index[field])
            result[f"target_{field}"] = result["future_observation_date"].map(
                coverage_index[field]
            )
    result["reference_covered"] = result["reference_coverage_state"].eq("available")
    result["target_covered"] = result["target_coverage_state"].eq("available")
    result["eligible_history_at_reference"] = result["has_previous_observation"]
    result["coverage_filter_applied"] = target_protocol == "conditional_exact_future_observation"
    target_is_observed = result["target_observed"] & result["target_front_observed"]
    result["evaluable"] = (
        result["reference_front_observed"]
        & target_is_observed
        & result["target_growth_ha_day"].notna()
    )
    if target_protocol == "conditional_exact_future_observation":
        result["evaluable"] &= result["reference_covered"] & result["target_covered"]
    # Compatibility alias: eligibility means target evaluability, not history.
    result["eligible"] = result["evaluable"]

    result["primary_exclusion_reason"] = "eligible"
    result.loc[~result["has_previous_observation"], "primary_exclusion_reason"] = (
        "no_previous_history"
    )
    result.loc[
        result["has_previous_observation"] & ~result["reference_front_observed"],
        "primary_exclusion_reason",
    ] = "missing_reference_front"
    result.loc[
        result["has_previous_observation"]
        & result["reference_front_observed"]
        & ~target_is_observed,
        "primary_exclusion_reason",
    ] = (
        "missing_exact_future_front"
        if target_protocol == "conditional_exact_future_front"
        else "missing_exact_future_observation"
    )
    if target_protocol == "conditional_exact_future_observation":
        result.loc[
            result["has_previous_observation"]
            & result["target_observed"]
            & result["target_coverage_state"].eq("coverage_unknown"),
            "primary_exclusion_reason",
        ] = "coverage_unknown"
        result.loc[
            result["has_previous_observation"]
            & result["target_observed"]
            & result["target_coverage_state"].eq("coverage_unavailable"),
            "primary_exclusion_reason",
        ] = "coverage_unavailable"
        result.loc[
            result["has_previous_observation"]
            & result["target_observed"]
            & result["target_coverage_state"].eq("available")
            & result["reference_coverage_state"].ne("available"),
            "primary_exclusion_reason",
        ] = (
            result["reference_coverage_state"]
            .map(
                {
                    "coverage_unknown": "coverage_unknown",
                    "coverage_unavailable": "coverage_unavailable",
                }
            )
            .fillna("coverage_unavailable")
        )
    result["eligibility_reason"] = result["primary_exclusion_reason"]
    result.loc[
        result["has_previous_observation"] & result["insufficient_followup_at_cutoff"],
        "primary_exclusion_reason",
    ] = "insufficient_followup_at_cutoff"
    result["eligibility_reason"] = result["primary_exclusion_reason"]
    return result.drop(columns=["target_area_ha"])


def run_benchmark(
    dataset_root: str | Path,
    output_root: str | Path,
    horizons: list[int],
    dataset_revision: str | None = None,
    dataset_commit: str | None = None,
    protocol_version: str | None = None,
    config: dict[str, object] | None = None,
    config_sha256: str | None = None,
) -> dict[str, object]:
    """Prepare supervised tables, run baselines and write a reproducible report."""
    root, out = Path(dataset_root), Path(output_root)
    config = config or {}
    horizons = [int(value) for value in config.get("horizons_days", horizons)]
    dataset_revision = dataset_revision or config.get("dataset_revision")
    dataset_commit = dataset_commit or config.get("dataset_commit")
    protocol_version = str(protocol_version or config.get("protocol_version", "benchmark-v0.2.2"))
    partition_config = config.get("partitions", {})
    if not isinstance(partition_config, dict):
        raise TypeError("config.partitions must be a mapping")
    train_end = str(partition_config.get("train_end", "2025-09-30"))
    validation_end = str(partition_config.get("validation_end", "2025-12-31"))
    purge_scope = str(partition_config.get("purge_scope", "group"))
    moving_average_window = int(config.get("moving_average_window", 3))
    history_policy = str(config.get("history_policy", "at_or_before_reference"))
    if history_policy != "at_or_before_reference":
        raise ValueError("unsupported history_policy")
    target_protocol = str(config.get("target_protocol", "conditional_exact_future_observation"))
    supported_target_protocols = {
        "conditional_exact_future_observation",
        "conditional_exact_future_front",
    }
    if target_protocol not in supported_target_protocols:
        raise ValueError("unsupported target_protocol")
    coverage_policy = str(config.get("coverage_policy", "reference_and_target_endpoints_only"))
    expected_coverage_policy = {
        "conditional_exact_future_observation": "reference_and_target_endpoints_only",
        "conditional_exact_future_front": "front_rows_exact_future; bundle_flags_audit_only",
    }[target_protocol]
    if coverage_policy != expected_coverage_policy:
        raise ValueError("unsupported coverage_policy")
    area_crs = str(config.get("area_crs", "EPSG:6933"))
    if area_crs != "EPSG:6933":
        raise ValueError("only EPSG:6933 is supported for area calculations")
    area_tolerance = float(config.get("area_monotonic_tolerance_ha", AREA_MONOTONIC_TOLERANCE_HA))
    baselines = tuple(config.get("baselines", ("zero", "last_value", "moving_average")))
    supported_baselines = {"zero", "last_value", "moving_average"}
    if not baselines or not set(baselines).issubset(supported_baselines):
        raise ValueError("config.baselines contains an unsupported model")
    metrics_config = tuple(config.get("metrics", ("mae", "rmse", "bias")))
    if set(metrics_config) != {"mae", "rmse", "bias"}:
        raise ValueError("config.metrics must contain mae, rmse and bias")
    bootstrap_config = config.get("bootstrap", {})
    if not isinstance(bootstrap_config, dict):
        raise TypeError("config.bootstrap must be a mapping")
    bootstrap_seed = int(bootstrap_config.get("seed", 42))
    bootstrap_replicates = int(bootstrap_config.get("replicates", 1000))
    model_config = config.get("models", {})
    if not isinstance(model_config, dict):
        raise TypeError("config.models must be a mapping")
    if model_config.get("enabled", True) is not True:
        raise ValueError("v0.2.3 requires the configured regression and tree models")
    area_measurement_scope = str(
        config.get("area_measurement_scope", "full_event_footprint_for_region_intersecting_events")
    )
    if area_measurement_scope != "full_event_footprint_for_region_intersecting_events":
        raise ValueError("unsupported area_measurement_scope; geometry clipping is not implemented")
    evaluation_partitions = tuple(
        str(value) for value in config.get("evaluation_partitions", ("train", "validation", "test"))
    )
    if (
        not evaluation_partitions
        or len(set(evaluation_partitions)) != len(evaluation_partitions)
        or not set(evaluation_partitions).issubset({"train", "validation", "test"})
    ):
        raise ValueError(
            "evaluation_partitions must be a nonempty unique subset of "
            "train/validation/test"
        )
    history_cohort = str(config.get("history_cohort", config.get("primary_history_cohort", "C2")))
    if history_cohort not in {"C2", "C3", "C4"}:
        raise ValueError("history_cohort must be one of C2, C3 or C4")
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("use a new empty run directory; previous runs are immutable")
    out.mkdir(parents=True, exist_ok=True)
    source_manifest = json.loads((root / "manifest.json").read_text())
    verified_inputs = {}
    for name, relative_path, entry in manifest_file_entries(source_manifest):
        actual = _sha256(root / relative_path)
        if actual != entry["sha256"]:
            raise ValueError(f"input checksum mismatch: {name}")
        verified_inputs[name] = actual
    daily_path = out / "event_daily.parquet"
    if not daily_path.exists():
        prepare_event_daily(root, out)
    import duckdb

    connection = duckdb.connect(database=":memory:")
    daily = connection.execute("SELECT * FROM read_parquet(?)", [str(daily_path)]).fetchdf()
    coverage = read_table(root, "coverage")
    all_metrics: list[dict[str, object]] = []
    all_predictions: list[pd.DataFrame] = []
    all_exclusions: list[pd.DataFrame] = []
    model_search_results: dict[str, dict[str, object]] = {}
    for horizon in horizons:
        supervised = build_supervised(
            daily,
            coverage,
            horizon,
            moving_average_window=moving_average_window,
            area_monotonic_tolerance_ha=area_tolerance,
            target_protocol=target_protocol,
        )
        supervised = assign_evaluation(
            supervised,
            train_end=train_end,
            validation_end=validation_end,
            purge_scope=purge_scope,
        )
        validate_membership_keys(supervised)
        cohort_mask = {
            "C2": supervised["has_previous_observation"],
            "C3": supervised["prior_observation_count"].ge(2),
            "C4": supervised["gap_days"].eq(1),
        }[history_cohort]
        supervised["history_cohort"] = history_cohort
        supervised["history_cohort_eligible"] = cohort_mask
        supervised["evaluable"] = (
            supervised["target_evaluable"]
            & supervised["history_cohort_eligible"]
            & supervised["partition"].ne("excluded")
        )
        excluded = supervised["partition_exclusion_reason"].ne("")
        supervised.loc[excluded, "primary_exclusion_reason"] = supervised.loc[
            excluded, "partition_exclusion_reason"
        ]
        supervised["eligibility_reason"] = supervised["primary_exclusion_reason"]
        evaluation_supervised = supervised.loc[
            supervised["partition"].isin(evaluation_partitions)
        ].copy()
        all_exclusions.append(
            evaluation_supervised.loc[
                ~evaluation_supervised["evaluable"],
                [
                    "event_id",
                    "reference_date",
                    "horizon_days",
                    "eligibility_reason",
                    "primary_exclusion_reason",
                    "partition_exclusion_reason",
                    "group_crosses_partition",
                    "target_crosses_partition",
                ],
            ]
        )
        _write_parquet(evaluation_supervised, out / f"supervised_h{horizon}.parquet")
        eligible_by_partition: dict[str, pd.DataFrame] = {}
        for name in evaluation_partitions:
            part = supervised.loc[supervised["partition"].eq(name)]
            if part.empty:
                continue
            # The leaderboard must compare all models on the same cases.  A
            # missing history value therefore excludes the row from the common
            # cohort rather than silently giving each model a different n.
            eligible = part.loc[part["evaluable"] & part["eligible_history_at_reference"]].copy()
            if "last_value" in baselines:
                eligible = eligible.loc[eligible["last_growth_ha_day"].notna()]
            if "moving_average" in baselines:
                eligible = eligible.loc[eligible["moving_average_growth_ha_day"].notna()]
            eligible_by_partition[name] = eligible

        if "train" not in eligible_by_partition:
            raise ValueError("evaluation_partitions must include train for model fitting")
        model_predictions, search_summary, _ = fit_predict_models(
            eligible_by_partition["train"],
            eligible_by_partition,
            model_config,
            artifact_dir=str(out / "model_artifacts" / f"h{horizon}"),
        )
        model_search_results[str(horizon)] = search_summary
        for name, eligible in eligible_by_partition.items():
            for model in baselines:
                if model == "zero":
                    prediction = np.zeros(len(eligible), dtype=float)
                else:
                    column = (
                        "last_growth_ha_day"
                        if model == "last_value"
                        else "moving_average_growth_ha_day"
                    )
                    prediction = eligible[column].to_numpy(float)
                scores = regression_metrics(
                    eligible["target_growth_ha_day"].to_numpy(float), prediction
                )
                all_metrics.append(
                    {"horizon_days": horizon, "partition": name, "model": model, **scores}
                )
                all_predictions.append(
                    pd.DataFrame(
                        {
                            "event_id": eligible["event_id"].to_numpy(),
                            "reference_date": eligible["reference_date"].dt.date,
                            "horizon_days": horizon,
                            "partition": name,
                            "model": model,
                            "observed_growth_ha_day": eligible["target_growth_ha_day"].to_numpy(
                                float
                            ),
                            "predicted_growth_ha_day": prediction,
                        }
                    )
                )
            for model, split_predictions in model_predictions.items():
                prediction = split_predictions[name]
                scores = regression_metrics(
                    eligible["target_growth_ha_day"].to_numpy(float), prediction
                )
                all_metrics.append(
                    {"horizon_days": horizon, "partition": name, "model": model, **scores}
                )
                all_predictions.append(
                    pd.DataFrame(
                        {
                            "event_id": eligible["event_id"].to_numpy(),
                            "reference_date": eligible["reference_date"].dt.date,
                            "horizon_days": horizon,
                            "partition": name,
                            "model": model,
                            "observed_growth_ha_day": eligible[
                                "target_growth_ha_day"
                            ].to_numpy(float),
                            "predicted_growth_ha_day": prediction,
                        }
                    )
                )
    metrics = pd.DataFrame(all_metrics)
    predictions = (
        pd.concat(all_predictions, ignore_index=True) if all_predictions else pd.DataFrame()
    )
    if not predictions.empty:
        validate_prediction_keys(predictions)
    _write_parquet(predictions, out / "predictions.parquet")
    metrics.to_csv(out / "metrics.csv", index=False)
    if not predictions.empty:
        event_evaluation(predictions, seed=bootstrap_seed, replicates=bootstrap_replicates).to_csv(
            out / "event_metrics.csv", index=False
        )
    _write_parquet(pd.concat(all_exclusions, ignore_index=True), out / "exclusions.parquet")
    manifest = {
        "dataset_root": str(root),
        "horizons_days": horizons,
        "dataset_revision": dataset_revision,
        "dataset_commit": dataset_commit,
        "revision_provenance": "caller_declared; file hashes verified against local manifest",
        "verified_input_hashes": verified_inputs,
        "input_manifest_sha256": _sha256(root / "manifest.json")
        if (root / "manifest.json").exists()
        else None,
        "execution_utc": datetime.now(UTC).isoformat(),
        "protocol_version": protocol_version,
        "target_protocol": target_protocol,
        "coverage_policy": coverage_policy,
        "configuration": {
            "horizons_days": horizons,
            "partitions": {
                "train_end": train_end,
                "validation_end": validation_end,
                "purge_scope": purge_scope,
            },
            "evaluation_partitions": list(evaluation_partitions),
            "moving_average_window": moving_average_window,
            "history_policy": history_policy,
            "history_cohort": history_cohort,
            "primary_history_cohort": str(config.get("primary_history_cohort", "C2")),
            "sensitivity_history_cohorts": [
                str(value) for value in config.get("sensitivity_history_cohorts", ["C3", "C4"])
            ],
            "area_crs": area_crs,
            "area_monotonic_tolerance_ha": area_tolerance,
            "baselines": list(baselines),
            "models": model_config,
            "area_measurement_scope": area_measurement_scope,
            "metrics": list(metrics_config),
            "bootstrap": {
                "seed": bootstrap_seed,
                "replicates": bootstrap_replicates,
            },
        },
        "config_sha256": config_sha256 or _config_sha256(config),
        "geometry_tolerance_ha": area_tolerance,
        "geometry_repair_policy": GEOMETRY_REPAIR_POLICY,
        "event_daily_sha256": _sha256(daily_path),
        "prediction_rows": int(len(predictions)),
        "metrics_rows": int(len(metrics)),
        "model_search_results": model_search_results,
        "model_artifacts": [
            path.relative_to(out).as_posix()
            for path in sorted(out.rglob("*.joblib"))
        ],
        "output_hashes": {
            path.relative_to(out).as_posix(): _sha256(path)
            for path in sorted(out.rglob("*"))
            if path.is_file() and path.name != "manifest.json"
        },
        "code_sha256": _source_sha256(),
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "packages": {
                package: importlib.metadata.version(package)
                for package in (
                    "duckdb",
                    "numpy",
                    "pandas",
                    "pyproj",
                    "PyYAML",
                    "scikit-learn",
                    "scipy",
                    "shapely",
                )
            },
            "uv_lock_sha256": _sha256(Path(__file__).resolve().parents[2] / "uv.lock"),
            "pyproject_sha256": _sha256(Path(__file__).resolve().parents[2] / "pyproject.toml"),
        },
        "git": _git_provenance(),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def load_config(path: str | Path) -> dict[str, object]:
    """Load a YAML benchmark configuration."""
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def _config_sha256(config: dict[str, object]) -> str:
    payload = json.dumps(config, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _source_sha256() -> str:
    digest = hashlib.sha256()
    source_root = Path(__file__).resolve().parent
    for path in sorted(source_root.glob("*.py")):
        digest.update(path.name.encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _git_provenance() -> dict[str, object]:
    repository = Path(__file__).resolve().parents[2]
    try:
        commit = subprocess.run(
            ["git", "-C", str(repository), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "-C", str(repository), "status", "--porcelain"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return {"available": False}
    return {
        "available": True,
        "commit": commit,
        "dirty": bool(status.strip()),
        "status_sha256": hashlib.sha256(status.encode("utf-8")).hexdigest(),
    }
