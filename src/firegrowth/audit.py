"""Auditoria científica de cobertura, geometria e duração reconstruída."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Geod
from shapely import from_wkt
from shapely.ops import transform, unary_union

from .data import manifest_file_entries, read_table, validate_release
from .geometry import (
    _TO_EQUAL_AREA,
    AREA_MONOTONIC_TOLERANCE_HA,
    GEOMETRY_REPAIR_POLICY,
)

_GEOD = Geod(ellps="WGS84")
_POLYGON_TYPES = {"Polygon", "MultiPolygon"}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_parquet(path: Path) -> pd.DataFrame:
    import duckdb

    return (
        duckdb.connect(database=":memory:")
        .execute("SELECT * FROM read_parquet(?)", [str(path)])
        .fetchdf()
    )


def _geometry_audit(frame: pd.DataFrame, column: str, identifier: str) -> tuple[dict, pd.DataFrame]:
    rows = []
    for key, value in zip(frame[identifier], frame[column], strict=True):
        record = {
            "id": str(key),
            "geometry_type": None,
            "valid": False,
            "empty": False,
            "polygonal": False,
        }
        if (
            value is None
            or (isinstance(value, float) and np.isnan(value))
            or not str(value).strip()
        ):
            record["status"] = "missing_or_empty"
        else:
            try:
                geometry = from_wkt(value)
                record["geometry_type"] = geometry.geom_type
                record["valid"] = bool(geometry.is_valid)
                record["empty"] = bool(geometry.is_empty)
                record["polygonal"] = geometry.geom_type in _POLYGON_TYPES
                record["status"] = (
                    "empty_geometry"
                    if record["empty"]
                    else "valid_polygonal"
                    if record["valid"] and record["polygonal"]
                    else "invalid"
                    if not record["valid"]
                    else "non_polygonal"
                )
            except Exception as exc:  # noqa: BLE001 - audit must record malformed WKT
                record["status"] = "malformed_wkt"
                record["error"] = type(exc).__name__
        rows.append(record)
    details = pd.DataFrame(rows)
    summary = {
        "rows": int(len(details)),
        "missing_or_empty": int(details.status.eq("missing_or_empty").sum()),
        "empty_geometry": int(details.status.eq("empty_geometry").sum()),
        "malformed_wkt": int(details.status.eq("malformed_wkt").sum()),
        "invalid": int(details.status.eq("invalid").sum()),
        "non_polygonal": int(details.status.eq("non_polygonal").sum()),
        "valid_polygonal": int(details.status.eq("valid_polygonal").sum()),
        "geometry_types": details.geometry_type.value_counts(dropna=False).to_dict(),
    }
    return summary, details


def _coverage_audit(coverage: pd.DataFrame, start: str, end: str) -> tuple[dict, pd.DataFrame]:
    table = coverage.copy()
    table["date_utc"] = pd.to_datetime(table["date_utc"]).dt.date
    expected = pd.date_range(start, end, freq="D").date
    present = set(table["date_utc"])
    missing = sorted(set(expected) - present)
    special_dates = pd.to_datetime(["2025-01-15", "2026-02-28"]).date
    special = table[table["date_utc"].isin(special_dates)].copy()
    summary = {
        "expected_days": len(expected),
        "coverage_rows": int(len(table)),
        "missing_dates": [str(value) for value in missing],
        "missing_date_count": len(missing),
        "processing_complete_true": int(table["processing_complete"].fillna(False).sum()),
        "observation_available_true": int(table["observation_available"].fillna(False).sum()),
        "known_gap_true": int(table["known_gap"].fillna(False).sum()),
        "unknown_flag_rows": int(
            table[["processing_complete", "observation_available", "known_gap"]]
            .isna()
            .any(axis=1)
            .sum()
        ),
        "interpretation": (
            "Flags describe the available coverage record; processing_complete is not assumed "
            "to prove front-chain completeness or sensor opportunity."
        ),
    }
    return summary, special


def _duration_audit(events: pd.DataFrame, event_daily: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    daily = event_daily.copy()
    daily["observation_date"] = pd.to_datetime(daily["observation_date"])
    observed = (
        daily.groupby("event_id")
        .agg(
            first_observation=("observation_date", "min"),
            last_observation=("observation_date", "max"),
            observed_days=("observation_date", "nunique"),
        )
        .reset_index()
    )
    observed["reconstructed_duration_days"] = (
        observed["last_observation"] - observed["first_observation"]
    ).dt.days + 1
    catalog = events[["event_id", "date_min_utc", "date_max_utc", "type_label"]].copy()
    catalog["date_min_utc"] = pd.to_datetime(catalog["date_min_utc"])
    catalog["date_max_utc"] = pd.to_datetime(catalog["date_max_utc"])
    catalog["catalog_duration_days"] = (
        catalog["date_max_utc"] - catalog["date_min_utc"]
    ).dt.days + 1
    result = catalog.merge(observed, on="event_id", how="inner")
    result["duration_difference_days"] = (
        result["catalog_duration_days"] - result["reconstructed_duration_days"]
    )
    discrepancies = result[result["duration_difference_days"].ne(0)].copy()
    special = result[
        (result["type_label"] == "Nova Queima Isolada") & result["observed_days"].gt(1)
    ]
    summary = {
        "events_compared": int(len(result)),
        "duration_discrepancy_events": int(len(discrepancies)),
        "max_absolute_difference_days": float(discrepancies["duration_difference_days"].abs().max())
        if not discrepancies.empty
        else 0.0,
        "multiday_nova_queima_isolada": int(len(special)),
    }
    return summary, discrepancies


def _area_sample(event_daily: pd.DataFrame, sample_size: int = 100) -> pd.DataFrame:
    daily = event_daily.copy()
    daily["observation_date"] = pd.to_datetime(daily["observation_date"])
    final = daily.sort_values(["event_id", "observation_date"]).groupby("event_id").tail(1)
    if final.empty:
        return pd.DataFrame()

    # The audit sample is reproducible and covers both the area distribution and
    # the east-west extent of MATOPIBA. Quantile bins avoid a sample dominated by
    # the numerous small events while keeping the method independent of row order.
    final = final.copy()
    final["area_bin"] = pd.qcut(final["cumulative_area_ha"], q=5, labels=False, duplicates="drop")
    centroids = [from_wkt(value).centroid for value in final["daily_union_wkt"]]
    final["centroid_longitude"] = [point.x for point in centroids]
    final["location_bin"] = pd.qcut(
        final["centroid_longitude"], q=4, labels=False, duplicates="drop"
    )
    final["sampling_stratum"] = (
        final["area_bin"].astype("string") + "_" + final["location_bin"].astype("string")
    )

    sample_parts: list[pd.DataFrame] = []
    for _, group in final.groupby("sampling_stratum", dropna=False, sort=True):
        sample_parts.append(group.sample(min(5, len(group)), random_state=42))
    sample = pd.concat(sample_parts, ignore_index=True) if sample_parts else final.iloc[0:0]
    if len(sample) < min(sample_size, len(final)):
        remaining = final.loc[~final["event_id"].isin(sample["event_id"])]
        extra = remaining.sample(min(sample_size - len(sample), len(remaining)), random_state=42)
        sample = pd.concat([sample, extra], ignore_index=True)
    ids = sample.head(sample_size)["event_id"].tolist()
    stratum_by_id = sample.set_index("event_id")["sampling_stratum"].to_dict()
    rows = []
    for event_id in ids:
        trajectory = daily[daily["event_id"] == event_id].sort_values("observation_date")
        try:
            geometry = unary_union([from_wkt(value) for value in trajectory["daily_union_wkt"]])
            equal_area_ha = transform(_TO_EQUAL_AREA, geometry).area / 10_000
            geodesic_ha = abs(_GEOD.geometry_area_perimeter(geometry)[0]) / 10_000
            rows.append(
                {
                    "event_id": event_id,
                    "sampling_stratum": stratum_by_id[event_id],
                    "observations": len(trajectory),
                    "cumulative_area_ha": float(trajectory.iloc[-1]["cumulative_area_ha"]),
                    "equal_area_recomputed_ha": float(equal_area_ha),
                    "geodesic_area_ha": float(geodesic_ha),
                    "relative_difference_percent": float(
                        (equal_area_ha - geodesic_ha) / geodesic_ha * 100
                    )
                    if geodesic_ha
                    else None,
                }
            )
        except Exception as exc:  # noqa: BLE001 - retain failed sample in audit
            rows.append(
                {
                    "event_id": event_id,
                    "sampling_stratum": stratum_by_id[event_id],
                    "error": type(exc).__name__,
                }
            )
    return pd.DataFrame(rows)


def _relational_audit(
    events: pd.DataFrame, fronts: pd.DataFrame, event_daily: pd.DataFrame
) -> tuple[dict, pd.DataFrame]:
    """Check IDs, dates, cumulative areas and union contributors."""
    events_ids = set(events["event_id"].dropna().astype(str))
    front_dates = pd.to_datetime(fronts["observation_date_utc"], errors="coerce").dt.normalize()
    daily = event_daily.copy()
    daily["observation_date"] = pd.to_datetime(
        daily["observation_date"], errors="coerce"
    ).dt.normalize()
    front_lookup = {
        (str(event_id), date): set(group["front_id"].dropna().astype(str))
        for (event_id, date), group in fronts.assign(_date=front_dates).groupby(
            ["event_id", "_date"]
        )
    }
    rows = []
    for row in daily.itertuples(index=False):
        key = (str(row.event_id), row.observation_date)
        try:
            contributors = set(json.loads(row.contributing_front_ids))
        except (TypeError, json.JSONDecodeError):
            contributors = set()
        expected = front_lookup.get(key, set())
        rows.append(
            {
                "event_id": str(row.event_id),
                "observation_date": row.observation_date,
                "front_count": int(row.front_count),
                "contributor_count": len(contributors),
                "source_front_count": len(expected),
                "missing_front_ids": sorted(expected - contributors),
                "extra_front_ids": sorted(contributors - expected),
                "contributors_match_source": contributors == expected,
            }
        )
    contributor_details = pd.DataFrame(rows)
    area_diff = (
        daily.sort_values(["event_id", "observation_date"])
        .groupby("event_id")["cumulative_area_ha"]
        .diff()
    )
    duplicate_daily = daily.duplicated(["event_id", "observation_date"], keep=False)
    summary = {
        "events_null_id": int(events["event_id"].isna().sum()),
        "events_duplicate_id": int(events["event_id"].duplicated().sum()),
        "fronts_null_id": int(fronts["front_id"].isna().sum()),
        "fronts_duplicate_id": int(fronts["front_id"].duplicated().sum()),
        "fronts_orphan_event": int((~fronts["event_id"].astype(str).isin(events_ids)).sum()),
        "fronts_invalid_date": int(front_dates.isna().sum()),
        "event_daily_invalid_date": int(daily["observation_date"].isna().sum()),
        "event_daily_duplicate_event_date": int(duplicate_daily.sum()),
        "event_daily_nonfinite_area": int((~np.isfinite(daily["cumulative_area_ha"])).sum()),
        "event_daily_negative_area": int(daily["cumulative_area_ha"].lt(0).sum()),
        "event_daily_area_reductions": int(area_diff.lt(-AREA_MONOTONIC_TOLERANCE_HA).sum()),
        "event_daily_rows": int(len(daily)),
        "contributor_rows_checked": int(len(contributor_details)),
        "contributor_mismatches": int((~contributor_details["contributors_match_source"]).sum()),
    }
    return summary, contributor_details


def _dataset_provenance(
    manifest: dict,
    *,
    dataset_revision: str | None = None,
    dataset_commit: str | None = None,
) -> dict[str, str | None]:
    """Report only provenance declared by the caller or dataset manifest."""
    return {
        "dataset_id": manifest.get("dataset_id"),
        "dataset_revision": dataset_revision
        or manifest.get("release_version")
        or manifest.get("revision"),
        "dataset_commit": dataset_commit,
        "dataset_commit_source": "caller" if dataset_commit else "not_declared",
    }


def run_scientific_audit(
    dataset_root: str | Path,
    benchmark_root: str | Path,
    report_root: str | Path,
    *,
    dataset_revision: str | None = None,
    dataset_commit: str | None = None,
    audit_protocol_version: str = "scientific-audit-v0.2.2",
) -> dict[str, object]:
    """Generate a non-destructive audit report for the corrected benchmark."""
    root, benchmark, report = Path(dataset_root), Path(benchmark_root), Path(report_root)
    if report.exists() and any(report.iterdir()):
        raise FileExistsError("use a new empty audit directory")
    report.mkdir(parents=True, exist_ok=True)
    validation = validate_release(root)
    if not validation["valid"]:
        raise ValueError(validation["errors"])
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    events = read_table(root, "events")
    fronts = read_table(root, "fronts")
    coverage = read_table(root, "coverage")
    daily = _read_parquet(benchmark / "event_daily.parquet")
    front_geometry, front_details = _geometry_audit(fronts, "geometry", "front_id")
    event_geometry, event_details = _geometry_audit(events, "geometry", "event_id")
    coverage_summary, special_coverage = _coverage_audit(
        coverage, manifest["period"]["start"], manifest["period"]["end"]
    )
    duration_summary, discrepancies = _duration_audit(events, daily)
    area_sample = _area_sample(daily)
    relational_summary, contributor_details = _relational_audit(events, fronts, daily)
    daily_geometry_frame = daily.assign(
        audit_id=daily["event_id"].astype(str) + "|" + daily["observation_date"].astype(str)
    )
    daily_geometry, daily_geometry_details = _geometry_audit(
        daily_geometry_frame, "daily_union_wkt", "audit_id"
    )
    summary = {
        "protocol": audit_protocol_version,
        **_dataset_provenance(
            manifest,
            dataset_revision=dataset_revision,
            dataset_commit=dataset_commit,
        ),
        "source_manifest_sha256": _sha256(root / "manifest.json"),
        "verified_input_hashes": {
            name: _sha256(root / relative_path)
            for name, relative_path, _ in manifest_file_entries(manifest)
        },
        "dataset_validation": validation,
        "coverage": coverage_summary,
        "front_geometry": front_geometry,
        "event_geometry": event_geometry,
        "duration": duration_summary,
        "relational": relational_summary,
        "event_daily_geometry": daily_geometry,
        "area_sample": {
            "sample_rows": int(len(area_sample)),
            "failed_rows": int(area_sample.get("error", pd.Series(dtype=object)).notna().sum()),
            "method": "five area quantiles x four longitude quantiles, up to five per stratum",
            "comparison": "EPSG:6933 equal-area versus WGS84 ellipsoidal geodesic area",
            "seed": 42,
        },
        "geometry_tolerance_ha": AREA_MONOTONIC_TOLERANCE_HA,
        "geometry_repair_policy": GEOMETRY_REPAIR_POLICY,
        "front_ids_preserved_in_event_daily": "contributing_front_ids" in daily.columns,
        "conclusions": [
            (
                "Coverage flags are evidence of the coverage table, not proof of complete "
                "front processing."
            ),
            (
                "The conditional exact-future-observation protocol remains the conservative "
                "target protocol."
            ),
            (
                "Area comparison is a deterministic sample audit and does not validate "
                "burned area physics."
            ),
        ],
    }
    (report / "audit_report.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8"
    )
    special_coverage.to_csv(report / "coverage_special_dates.csv", index=False)
    front_details.to_csv(report / "front_geometry_details.csv", index=False)
    event_details.to_csv(report / "event_geometry_details.csv", index=False)
    discrepancies.to_csv(report / "duration_discrepancies.csv", index=False)
    area_sample.to_csv(report / "area_comparison_sample.csv", index=False)
    contributor_details.to_csv(report / "event_daily_id_audit.csv", index=False)
    daily_geometry_details.to_csv(report / "event_daily_geometry_details.csv", index=False)
    return summary
