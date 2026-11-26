"""Revisão reproduzível do dataset observacional antes da meteorologia."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .analysis import _figures, build_event_summary
from .audit import (
    _coverage_audit,
    _duration_audit,
    _geometry_audit,
    _relational_audit,
)
from .data import manifest_file_entries, read_table, validate_release
from .evaluation import (
    _large_event_sensitivity,
    _paired_comparisons,
    _prediction_metrics,
    _read_parquet,
)
from .pipeline import _sha256, _write_parquet


def _write_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)


def _visual_contact_sheet(sample_daily: pd.DataFrame, sample: pd.DataFrame, out: Path) -> None:
    """Render sampled trajectories for a bounded human spatial inspection."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon as PatchPolygon
    from shapely import wkt

    out.mkdir(parents=True, exist_ok=True)
    event_ids = sample["event_id"].astype(str).tolist()
    fig, axes = plt.subplots(5, 6, figsize=(18, 15), constrained_layout=True)
    axes = axes.ravel()

    def draw_geometry(ax, geometry, color: tuple[float, ...]) -> None:
        if geometry.geom_type == "Polygon":
            ax.add_patch(
                PatchPolygon(
                    list(geometry.exterior.coords),
                    facecolor=color,
                    edgecolor="black",
                    linewidth=0.35,
                    alpha=0.65,
                )
            )
        elif geometry.geom_type in {"MultiPolygon", "GeometryCollection"}:
            for part in geometry.geoms:
                draw_geometry(ax, part, color)

    for ax, event_id in zip(axes, event_ids, strict=False):
        frame = sample_daily.loc[sample_daily["event_id"].astype(str).eq(event_id)].copy()
        geometries = [wkt.loads(value) for value in frame["daily_union_wkt"]]
        colors = plt.cm.viridis(np.linspace(0.15, 0.9, max(len(geometries), 1)))
        for geometry, color in zip(geometries, colors, strict=False):
            draw_geometry(ax, geometry, color)
        bounds = [geometry.bounds for geometry in geometries if not geometry.is_empty]
        if bounds:
            xmin = min(value[0] for value in bounds)
            ymin = min(value[1] for value in bounds)
            xmax = max(value[2] for value in bounds)
            ymax = max(value[3] for value in bounds)
            dx = max((xmax - xmin) * 0.05, 1e-6)
            dy = max((ymax - ymin) * 0.05, 1e-6)
            ax.set_xlim(xmin - dx, xmax + dx)
            ax.set_ylim(ymin - dy, ymax + dy)
        label = sample.loc[sample["event_id"].astype(str).eq(event_id), "review_stratum"].iloc[0]
        ax.set_title(f"{event_id}\n{label}", fontsize=6)
        ax.set_axis_off()
    for ax in axes[len(event_ids) :]:
        ax.set_axis_off()
    fig.savefig(out / "visual_sample_trajectories.png", dpi=180)
    plt.close(fig)


def _source_hashes(root: Path) -> tuple[dict[str, object], dict[str, object]]:
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    rows: list[dict[str, object]] = []
    verified: dict[str, str] = {}
    for name, relative_path, entry in manifest_file_entries(manifest):
        path = root / relative_path
        exists = path.exists()
        actual = _sha256(path) if exists else None
        expected = entry.get("sha256")
        verified[name] = actual or ""
        rows.append(
            {
                "file": name,
                "path": str(path),
                "exists": exists,
                "expected_sha256": expected,
                "actual_sha256": actual,
                "hash_match": bool(exists and actual == expected),
                "manifest_rows": entry.get("rows"),
            }
        )
    result = {
        "manifest_sha256": _sha256(root / "manifest.json"),
        "dataset_revision": manifest.get("release_version", manifest.get("revision")),
        "extraction_id": manifest.get("extraction_id"),
        "period": manifest.get("period"),
        "lineage_available": manifest.get("lineage_available"),
        "coverage_available": manifest.get("coverage_available"),
        "publication": manifest.get("publication"),
        "all_hashes_match": all(row["hash_match"] for row in rows),
        "files": rows,
    }
    return result, {"manifest": manifest, "verified_inputs": verified}


def _date_counts(daily: pd.DataFrame, fronts: pd.DataFrame) -> pd.DataFrame:
    daily_dates = pd.to_datetime(daily["observation_date"]).dt.date
    front_dates = pd.to_datetime(fronts["observation_date_utc"]).dt.date
    days = sorted(set(daily_dates.dropna()) | set(front_dates.dropna()))
    daily_count = daily_dates.value_counts()
    front_count = front_dates.value_counts()
    return pd.DataFrame(
        {
            "date": days,
            "event_daily_rows": [int(daily_count.get(day, 0)) for day in days],
            "front_rows": [int(front_count.get(day, 0)) for day in days],
        }
    )


def _transition_table(event_daily: pd.DataFrame) -> pd.DataFrame:
    daily = event_daily.copy()
    daily["observation_date"] = pd.to_datetime(daily["observation_date"])
    daily = daily.sort_values(["event_id", "observation_date"]).reset_index(drop=True)
    grouped = daily.groupby("event_id", sort=False)
    daily["previous_observation_date"] = grouped["observation_date"].shift(1)
    daily["gap_days"] = (daily["observation_date"] - daily["previous_observation_date"]).dt.days
    daily["area_increment_ha"] = grouped["cumulative_area_ha"].diff()
    daily["mean_growth_ha_day"] = daily["area_increment_ha"] / daily["gap_days"]
    daily["daily_growth_ha_day"] = daily["mean_growth_ha_day"].where(daily["gap_days"].eq(1))
    daily["is_first_observation"] = daily["previous_observation_date"].isna()
    return daily[
        [
            "event_id",
            "previous_observation_date",
            "observation_date",
            "gap_days",
            "area_increment_ha",
            "mean_growth_ha_day",
            "daily_growth_ha_day",
            "is_first_observation",
            "cumulative_area_ha",
            "contributing_front_ids",
        ]
    ]


def _distribution_table(transitions: pd.DataFrame, tolerance: float) -> pd.DataFrame:
    specifications = [
        ("area_increment_ha", "increment_ha"),
        ("mean_growth_ha_day", "mean_growth_ha_day"),
        ("daily_growth_ha_day", "daily_growth_ha_day"),
        ("gap_days", "gap_days"),
    ]
    rows: list[dict[str, object]] = []
    for column, measure in specifications:
        values = (
            pd.to_numeric(transitions[column], errors="coerce")
            .replace([np.inf, -np.inf], np.nan)
            .dropna()
        )
        rows.append(
            {
                "measure": measure,
                "n_valid": int(values.size),
                "n_missing": int(transitions[column].isna().sum()),
                "mean": float(values.mean()) if not values.empty else None,
                "median": float(values.median()) if not values.empty else None,
                "p25": float(values.quantile(0.25)) if not values.empty else None,
                "p75": float(values.quantile(0.75)) if not values.empty else None,
                "p90": float(values.quantile(0.90)) if not values.empty else None,
                "p95": float(values.quantile(0.95)) if not values.empty else None,
                "p99": float(values.quantile(0.99)) if not values.empty else None,
                "minimum": float(values.min()) if not values.empty else None,
                "maximum": float(values.max()) if not values.empty else None,
                "negative_beyond_tolerance": int((values < -tolerance).sum()),
                "near_zero_within_tolerance": int((values.abs() <= tolerance).sum()),
            }
        )
    return pd.DataFrame(rows)


def _visual_sample(
    profiles: pd.DataFrame,
    discrepancies: pd.DataFrame,
    seed: int,
) -> pd.DataFrame:
    profiles = profiles.copy()
    profiles["max_growth_ha_day"] = pd.to_numeric(profiles["max_growth_ha_day"], errors="coerce")
    selected: dict[str, str] = {}

    for event_id in discrepancies["event_id"].astype(str).head(10):
        selected.setdefault(event_id, "duration_discrepancy")
    for event_id in profiles.nlargest(10, "max_growth_ha_day")["event_id"].astype(str).tolist():
        selected.setdefault(event_id, "large_growth")

    remainder = profiles.loc[~profiles["event_id"].astype(str).isin(selected)].copy()
    if not remainder.empty:
        # Controls are explicitly stratified by retrospective final area and
        # observed duration.  The strata are only for visual coverage; they
        # are never used as model attributes or eligibility criteria.
        area_rank = remainder["final_area_ha"].rank(method="first", pct=True)
        remainder["area_stratum"] = pd.cut(
            area_rank,
            bins=[0, 0.2, 0.4, 0.6, 0.8, 1.0],
            labels=["area_q1", "area_q2", "area_q3", "area_q4", "area_q5"],
            include_lowest=True,
        )
        remainder["duration_stratum"] = np.where(
            pd.to_numeric(remainder["observed_span_days"], errors="coerce") <= 3,
            "duration_1_3d",
            "duration_gt3d",
        )
        remainder["control_stratum"] = (
            remainder["area_stratum"].astype(str)
            + "__"
            + remainder["duration_stratum"]
        )
        rng = np.random.default_rng(seed)
        strata = sorted(remainder["control_stratum"].dropna().unique())
        chosen: list[str] = []
        # One random event per non-empty stratum, then fill any remaining
        # slots from the unselected pool.  This is sampling without replacement.
        for stratum in strata:
            candidates = remainder.loc[remainder["control_stratum"].eq(stratum)]
            if len(chosen) >= 10:
                break
            chosen.append(str(rng.choice(candidates["event_id"].astype(str).to_numpy())))
        if len(chosen) < 10:
            remaining_ids = remainder.loc[
                ~remainder["event_id"].astype(str).isin(chosen), "event_id"
            ].astype(str)
            extra = rng.choice(
                remaining_ids.to_numpy(),
                size=min(10 - len(chosen), len(remaining_ids)),
                replace=False,
            )
            chosen.extend(str(event_id) for event_id in extra)
        for event_id in chosen:
            stratum = remainder.loc[
                remainder["event_id"].astype(str).eq(event_id), "control_stratum"
            ].iloc[0]
            selected.setdefault(event_id, f"stratified_control:{stratum}")
    sample = profiles.loc[profiles["event_id"].astype(str).isin(selected)].copy()
    sample["review_stratum"] = sample["event_id"].astype(str).map(selected)
    return sample.sort_values(["review_stratum", "event_id"])


def _assign_area_bin(frame: pd.DataFrame) -> tuple[pd.Series, list[float]]:
    values = pd.to_numeric(frame["cumulative_area_ha"], errors="coerce")
    development = values.loc[frame["partition"].eq("train")].dropna()
    if development.empty:
        development = values.dropna()
    boundaries = sorted(
        set(float(value) for value in development.quantile([0, 0.25, 0.5, 0.75, 1]))
    )
    if len(boundaries) < 2:
        return pd.Series("all", index=frame.index, dtype="string"), boundaries
    # Training quantiles define the cut points, but validation/test values are
    # allowed outside the training range.  Open outer intervals prevent those
    # observations from silently becoming unbinned.
    edges = [-np.inf, *boundaries[1:-1], np.inf]
    labels = ["q1", "q2", "q3", "q4"][: len(edges) - 1]
    return (
        pd.cut(values, bins=edges, labels=labels, include_lowest=True).astype("string"),
        boundaries,
    )


def _selection_outputs(supervised: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    independent_rows: list[dict[str, object]] = []
    funnel_rows: list[dict[str, object]] = []
    stage_names = [
        ("candidates", pd.Series(True, index=supervised.index)),
        ("history", supervised["has_previous_observation"]),
        ("exact_future_observation", supervised["target_observed"]),
        (
            "endpoint_coverage",
            supervised["reference_covered"] & supervised["target_covered"],
        ),
        ("partition_assigned", supervised["partition"].ne("excluded")),
        ("evaluable", supervised["evaluable"]),
    ]
    cumulative = pd.Series(True, index=supervised.index)
    previous_count = len(supervised)
    for order, (name, independent) in enumerate(stage_names, start=1):
        independent_rows.append(
            {
                "horizon_days": int(supervised["horizon_days"].iloc[0]),
                "condition": name,
                "references": int(independent.sum()),
                "events": int(supervised.loc[independent, "event_id"].nunique()),
            }
        )
        cumulative &= independent
        current_count = int(cumulative.sum())
        funnel_rows.append(
            {
                "horizon_days": int(supervised["horizon_days"].iloc[0]),
                "stage_order": order,
                "stage": name,
                "references": current_count,
                "events": int(supervised.loc[cumulative, "event_id"].nunique()),
                "retention_of_candidates_pct": 100 * current_count / len(supervised)
                if len(supervised)
                else None,
                "retention_of_previous_stage_pct": 100 * current_count / previous_count
                if previous_count
                else None,
            }
        )
        previous_count = current_count

    work = supervised.copy()
    work["reference_month"] = pd.to_datetime(work["reference_date"]).dt.to_period("M").astype(str)
    work["area_bin"], boundaries = _assign_area_bin(work)
    work["history_bin"] = pd.cut(
        work["prior_observation_count"],
        bins=[-1, 0, 1, 2, np.inf],
        labels=["none", "one_prior", "two_priors", "three_or_more"],
    ).astype("string")
    work["gap_bin"] = pd.cut(
        work["gap_days"],
        bins=[-np.inf, 0, 1, 3, np.inf],
        labels=["unknown_or_first", "one_day", "two_to_three_days", "four_or_more_days"],
    ).astype("string")
    grouped = work.groupby(
        ["horizon_days", "reference_month", "partition", "area_bin", "history_bin", "gap_bin"],
        dropna=False,
        observed=False,
    )
    retention = grouped.agg(
        references=("event_id", "size"),
        events=("event_id", "nunique"),
        evaluable_references=("evaluable", "sum"),
    ).reset_index()
    retention["retention_pct"] = 100 * retention["evaluable_references"] / retention["references"]
    retention["area_bin_boundaries"] = json.dumps(boundaries)
    return pd.DataFrame(independent_rows), pd.DataFrame(funnel_rows), retention


def _quality_checks(
    events: pd.DataFrame,
    fronts: pd.DataFrame,
    daily: pd.DataFrame,
    coverage: pd.DataFrame,
    validation: dict[str, object],
    relational: dict[str, object],
    front_geometry: dict[str, object],
    event_geometry: dict[str, object],
    daily_geometry: dict[str, object],
) -> pd.DataFrame:
    checks = [
        ("release_validation", bool(validation["valid"]), json.dumps(validation)),
        (
            "event_ids_unique_non_null",
            not events["event_id"].isna().any() and not events["event_id"].duplicated().any(),
            "events.event_id",
        ),
        (
            "front_ids_unique_non_null",
            not fronts["front_id"].isna().any() and not fronts["front_id"].duplicated().any(),
            "fronts.front_id",
        ),
        (
            "fronts_have_parent_event",
            relational["fronts_orphan_event"] == 0,
            str(relational["fronts_orphan_event"]),
        ),
        (
            "daily_dates_valid",
            relational["event_daily_invalid_date"] == 0,
            str(relational["event_daily_invalid_date"]),
        ),
        (
            "daily_event_date_unique",
            relational["event_daily_duplicate_event_date"] == 0,
            str(relational["event_daily_duplicate_event_date"]),
        ),
        (
            "daily_area_monotonic",
            relational["event_daily_area_reductions"] == 0,
            str(relational["event_daily_area_reductions"]),
        ),
        (
            "daily_front_contributors_match",
            relational["contributor_mismatches"] == 0,
            str(relational["contributor_mismatches"]),
        ),
        (
            "front_geometry_valid_polygonal",
            front_geometry["invalid"] == 0
            and front_geometry["malformed_wkt"] == 0
            and front_geometry["non_polygonal"] == 0,
            json.dumps(front_geometry),
        ),
        (
            "event_geometry_valid_polygonal",
            event_geometry["invalid"] == 0
            and event_geometry["malformed_wkt"] == 0
            and event_geometry["non_polygonal"] == 0,
            json.dumps(event_geometry),
        ),
        (
            "daily_geometry_valid_polygonal",
            daily_geometry["invalid"] == 0
            and daily_geometry["malformed_wkt"] == 0
            and daily_geometry["non_polygonal"] == 0,
            json.dumps(daily_geometry),
        ),
        ("coverage_has_expected_rows", len(coverage) >= 1, str(len(coverage))),
    ]
    return pd.DataFrame(checks, columns=["check", "passed", "evidence"])


def _code_sha256() -> str:
    digest = hashlib.sha256()
    root = Path(__file__).resolve().parent
    for path in sorted(root.glob("*.py")):
        digest.update(path.name.encode())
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
            ["git", "-C", str(repository), "status", "--short"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        return {"available": True, "commit": commit, "dirty": bool(status.strip())}
    except (OSError, subprocess.CalledProcessError):
        return {"available": False}


def _output_hashes(root: Path) -> dict[str, str]:
    return {
        str(path.relative_to(root)): _sha256(path)
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.name != "review_manifest.json"
    }


def _declared_hashes(
    root: Path, manifest: dict[str, object]
) -> tuple[bool, list[dict[str, object]]]:
    """Verify every declared benchmark output before consuming it."""
    rows: list[dict[str, object]] = []
    for relative, expected in manifest.get("output_hashes", {}).items():
        path = root / str(relative)
        actual = _sha256(path) if path.is_file() else None
        rows.append(
            {
                "file": str(relative),
                "exists": path.is_file(),
                "expected_sha256": expected,
                "actual_sha256": actual,
                "hash_match": bool(path.is_file() and actual == expected),
            }
        )
    return all(row["hash_match"] for row in rows), rows


def run_observational_review(
    dataset_root: str | Path,
    benchmark_root: str | Path,
    report_root: str | Path,
    seed: int = 42,
    bootstrap_replicates: int = 1000,
) -> dict[str, object]:
    """Execute A0–A6 and write evidence for the scientific A7 decision."""
    root, benchmark, report = Path(dataset_root), Path(benchmark_root), Path(report_root)
    if report.exists() and any(report.iterdir()):
        raise FileExistsError("use a new empty observational-review directory")
    report.mkdir(parents=True, exist_ok=True)
    validation = validate_release(root)
    if not validation["valid"]:
        raise ValueError(validation["errors"])
    source_verification, source_context = _source_hashes(root)
    benchmark_manifest = json.loads((benchmark / "manifest.json").read_text(encoding="utf-8"))
    benchmark_outputs_match, benchmark_output_hashes = _declared_hashes(
        benchmark, benchmark_manifest
    )
    verified_match = source_verification["all_hashes_match"] and benchmark_outputs_match and all(
        benchmark_manifest.get("verified_input_hashes", {}).get(name) == actual
        for name, actual in source_context["verified_inputs"].items()
    )
    source_verification["benchmark_manifest_sha256"] = _sha256(benchmark / "manifest.json")
    source_verification["benchmark_output_hashes"] = benchmark_output_hashes
    source_verification["benchmark_output_hashes_match"] = benchmark_outputs_match
    source_verification["benchmark_input_hashes_match_source"] = verified_match
    (report / "input_verification.json").write_text(
        json.dumps(source_verification, indent=2, default=str), encoding="utf-8"
    )
    if not verified_match:
        raise ValueError("dataset and benchmark input hashes do not reconcile")

    events = read_table(root, "events")
    fronts = read_table(root, "fronts")
    coverage = read_table(root, "coverage")
    sensors = read_table(root, "front_sensors")
    daily = _read_parquet(benchmark / "event_daily.parquet")
    profiles = build_event_summary(events, fronts, sensors, daily)
    transitions = _transition_table(daily)
    coverage_summary, special_coverage = _coverage_audit(
        coverage,
        benchmark_manifest.get("configuration", {}).get("reference_period", "2025-01-01"),
        json.loads((root / "manifest.json").read_text(encoding="utf-8"))["period"]["end"],
    )
    duration_summary, discrepancies = _duration_audit(events, daily)
    relational_summary, contributor_details = _relational_audit(events, fronts, daily)
    front_geometry, _ = _geometry_audit(fronts, "geometry", "front_id")
    event_geometry, _ = _geometry_audit(events, "geometry", "event_id")
    daily_geometry_frame = daily.assign(
        audit_id=daily["event_id"].astype(str) + "|" + daily["observation_date"].astype(str)
    )
    daily_geometry, _ = _geometry_audit(daily_geometry_frame, "daily_union_wkt", "audit_id")

    _write_parquet(profiles, report / "event_profiles.parquet")
    _write_parquet(transitions, report / "transitions.parquet")
    _write_parquet(contributor_details, report / "contributor_audit.parquet")
    _write_csv(_date_counts(daily, fronts), report / "coverage_calendar.csv")
    _write_csv(discrepancies, report / "temporal_discrepancies.csv")
    _write_csv(special_coverage, report / "special_coverage_dates.csv")
    _write_csv(
        _distribution_table(
            transitions, float(benchmark_manifest.get("geometry_tolerance_ha", 1e-6))
        ),
        report / "growth_summary.csv",
    )
    _write_csv(
        profiles.groupby(["type_code", "type_label"], dropna=False)
        .agg(
            events=("event_id", "nunique"),
            median_duration_days=("observed_span_days", "median"),
            n_valid_growth=("n_valid_growth", "sum"),
        )
        .reset_index(),
        report / "event_profile_statistics.csv",
    )
    sample = _visual_sample(profiles, discrepancies, seed)
    _write_csv(sample, report / "visual_sample.csv")
    _write_parquet(
        daily.loc[daily["event_id"].astype(str).isin(sample["event_id"].astype(str))],
        report / "visual_sample_event_daily.parquet",
    )

    independent_parts: list[pd.DataFrame] = []
    funnel_parts: list[pd.DataFrame] = []
    retention_parts: list[pd.DataFrame] = []
    supervised_parts: list[pd.DataFrame] = []
    for path in sorted(benchmark.glob("supervised_h*.parquet")):
        supervised = _read_parquet(path)
        supervised_parts.append(supervised)
        independent, funnel, retention = _selection_outputs(supervised)
        independent_parts.append(independent)
        funnel_parts.append(funnel)
        retention_parts.append(retention)
    independent_counts = pd.concat(independent_parts, ignore_index=True)
    cumulative_funnel = pd.concat(funnel_parts, ignore_index=True)
    retention = pd.concat(retention_parts, ignore_index=True)
    _write_csv(independent_counts, report / "independent_counts.csv")
    _write_csv(cumulative_funnel, report / "cumulative_funnel.csv")
    _write_csv(retention, report / "retention_by_stratum.csv")
    exclusion_reasons = (
        pd.concat(supervised_parts, ignore_index=True)
        .groupby(["horizon_days", "primary_exclusion_reason"], dropna=False)
        .agg(references=("event_id", "size"), events=("event_id", "nunique"))
        .reset_index()
    )
    _write_csv(exclusion_reasons, report / "exclusion_reasons.csv")

    predictions = _read_parquet(benchmark / "predictions.parquet")
    _write_csv(
        _prediction_metrics(predictions, "row"), report / "baseline_metrics_row_weighted.csv"
    )
    _write_csv(
        _prediction_metrics(predictions, "event"), report / "baseline_metrics_event_weighted.csv"
    )
    _write_csv(
        _paired_comparisons(predictions, seed, bootstrap_replicates),
        report / "baseline_paired_comparisons.csv",
    )
    _write_csv(
        _large_event_sensitivity(predictions), report / "baseline_large_event_sensitivity.csv"
    )

    figures_daily = transitions.rename(columns={"mean_growth_ha_day": "growth_ha_day"})
    figures_daily = daily.merge(
        figures_daily[["event_id", "observation_date", "gap_days", "growth_ha_day"]],
        on=["event_id", "observation_date"],
        how="left",
    )
    target_for_figures = pd.concat(supervised_parts, ignore_index=True)
    _figures(profiles, figures_daily, target_for_figures, report / "figures")
    _visual_contact_sheet(
        daily.loc[daily["event_id"].astype(str).isin(sample["event_id"].astype(str))],
        sample,
        report / "figures",
    )

    quality_checks = _quality_checks(
        events,
        fronts,
        daily,
        coverage,
        validation,
        relational_summary,
        front_geometry,
        event_geometry,
        daily_geometry,
    )
    _write_csv(quality_checks, report / "quality_checks.csv")
    (report / "coverage_summary.json").write_text(
        json.dumps(coverage_summary, indent=2, default=str), encoding="utf-8"
    )
    (report / "duration_summary.json").write_text(
        json.dumps(duration_summary, indent=2, default=str), encoding="utf-8"
    )
    (report / "relational_summary.json").write_text(
        json.dumps(relational_summary, indent=2, default=str), encoding="utf-8"
    )

    final_funnel = cumulative_funnel.loc[cumulative_funnel["stage"].eq("evaluable")]
    lines = [
        "# Revisão analítica observacional A0–A7",
        "",
        (
            "Execução sem meteorologia. O alvo representa extensão observada pelo "
            "catálogo, não área queimada física."
        ),
        "",
        "## Entradas",
        "",
        (
            f"- Eventos: **{len(events):,}**; frentes: **{len(fronts):,}**; "
            f"evento–dias: **{len(daily):,}**."
        ),
        f"- Hashes de entrada e benchmark reconciliados: **{'sim' if verified_match else 'não'}**.",
        (
            f"- Linhagem autoritativa no manifesto: "
            f"**{source_verification.get('lineage_available')}**."
        ),
        "- 2026 foi previamente examinado: **sim**; não é teste intocado.",
        "",
        "## Integridade e cobertura",
        "",
        (
            f"- Datas de cobertura: **{coverage_summary['coverage_rows']:,}**; "
            f"datas esperadas no período: **{coverage_summary['expected_days']:,}**."
        ),
        f"- Datas ausentes no calendário: **{coverage_summary['missing_date_count']:,}**.",
        (
            f"- Registros com algum flag desconhecido: "
            f"**{coverage_summary['unknown_flag_rows']:,}**."
        ),
        (
            f"- Divergências entre duração catalogada e reconstruída: "
            f"**{duration_summary['duration_discrepancy_events']:,}**."
        ),
        (
            f"- Máxima divergência absoluta: "
            f"**{duration_summary['max_absolute_difference_days']} dias**."
        ),
        (
            f"- Inconsistências de contribuintes no evento–dia: "
            f"**{relational_summary['contributor_mismatches']:,}**."
        ),
        "",
        "## População e funil cumulativo",
        "",
    ]
    for row in final_funnel.itertuples(index=False):
        lines.append(
            f"- Horizonte {row.horizon_days} dias: **{row.references:,}** referências avaliáveis, "
            f"**{row.events:,}** eventos distintos."
        )
    lines += [
        "",
        (
            "O funil cumulativo foi calculado separadamente das contagens "
            "independentes. A seleção é condicionada à existência de histórico, "
            "cobertura e redetecção futura; não deve ser extrapolada ao catálogo inteiro."
        ),
        "",
        "## Crescimento",
        "",
        (
            "As transições separam incremento em hectares, taxa média no intervalo "
            "e taxa consecutiva de um dia. Intervalos irregulares não foram interpolados."
        ),
        "",
        "## Baselines",
        "",
        (
            "As métricas por linha, por evento, pareadas e por tamanho estão nos "
            "quatro arquivos `baseline_*.csv`. O ranking pode mudar com a ponderação "
            "e com o 1% superior dos alvos; não foi declarada superioridade universal."
        ),
        "",
        "## Limitações e decisão",
        "",
        (
            "- A ausência de linhagem e a associação incompleta de detecções "
            "limitam inferências sobre continuidade física."
        ),
        "- `processing_complete` e `known_gap=False` não provam cobertura física completa.",
        "- Tipos consolidados são descritivos e não causas.",
        "- A revisão não inclui meteorologia nem validação externa independente.",
        "- A etapa A7 exige revisão científica humana dos artefatos antes da F6.",
    ]
    (report / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    manifest = {
        "analysis_protocol": "observational-review-v1-a0-a7",
        "dataset_root": str(root),
        "benchmark_root": str(benchmark),
        "dataset_manifest_sha256": source_verification["manifest_sha256"],
        "benchmark_manifest_sha256": source_verification["benchmark_manifest_sha256"],
        "dataset_revision": benchmark_manifest.get("dataset_revision"),
        "dataset_commit": benchmark_manifest.get("dataset_commit"),
        "verified_input_hashes": source_context["verified_inputs"],
        "input_hashes_match": verified_match,
        "seed": seed,
        "bootstrap_replicates": bootstrap_replicates,
        "counts": {
            "events": int(len(events)),
            "fronts": int(len(fronts)),
            "event_daily_rows": int(len(daily)),
            "predictions": int(len(predictions)),
        },
        "meteorology_included": False,
        "code_sha256": _code_sha256(),
        "python": sys.version,
        "platform": platform.platform(),
        "git": _git_provenance(),
        "output_hashes": _output_hashes(report),
    }
    (report / "review_manifest.json").write_text(
        json.dumps(manifest, indent=2, default=str), encoding="utf-8"
    )
    return manifest
