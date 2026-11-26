#!/usr/bin/env python3
"""Combine daily event-weather partitions and run structural QA."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import duckdb


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def audit_daily_provenance(con: duckdb.DuckDBPyConnection, source: str) -> int:
    """Validate retained per-day fractions and their relationship to aggregates."""
    checked = 0
    cursor = con.execute(
        f"SELECT status, prec_3d_mm, tmax_3d_C, prec_coverage_min, "
        f"tmax_coverage_min, daily_provenance_json FROM {source}"
    )
    while batch := cursor.fetchmany(10_000):
        for status, precip_value, tmax_value, precip_min, tmax_min, payload in batch:
            provenance = json.loads(payload)
            products = {
                "precipitation": (provenance.get("precipitation"), precip_value, precip_min),
                "tmax": (provenance.get("tmax"), tmax_value, tmax_min),
            }
            product_complete = {}
            for name, (days, aggregate, stored_min) in products.items():
                if not isinstance(days, list) or len(days) != 3:
                    raise SystemExit(f"QA failed: {name} must retain exactly 3 daily records")
                fractions = []
                daily_ok = True
                for day in days:
                    fraction = day.get("coverage")
                    if not isinstance(fraction, (int, float)) or not math.isfinite(fraction):
                        raise SystemExit(f"QA failed: non-finite/missing {name} coverage")
                    if not 0 <= fraction <= 1:
                        raise SystemExit(f"QA failed: {name} coverage outside [0,1]: {fraction}")
                    fractions.append(float(fraction))
                    value = day.get("mean")
                    value_ok = isinstance(value, (int, float)) and math.isfinite(value)
                    daily_ok &= value_ok and fraction >= 0.90
                    cell_count = day.get("valid_cells")
                    if not isinstance(cell_count, int) or cell_count < 0:
                        raise SystemExit(f"QA failed: invalid {name} valid-cell count")
                expected_min = min(fractions)
                if stored_min is None or not math.isclose(
                    float(stored_min), expected_min, rel_tol=1e-9, abs_tol=1e-12
                ):
                    raise SystemExit(
                        f"QA failed: {name} minimum coverage disagrees with daily records"
                    )
                if (aggregate is not None) != daily_ok:
                    raise SystemExit(
                        f"QA failed: {name} aggregate/status disagrees with daily coverage"
                    )
                product_complete[name] = daily_ok
            expected_status = "complete" if all(product_complete.values()) else "incomplete"
            if status != expected_status:
                raise SystemExit(f"QA failed: status {status!r} should be {expected_status!r}")
            checked += 1
    return checked


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--part-dir", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    parts: list[Path] = []
    association_manifests = []
    for directory in args.part_dir:
        run_manifest = directory / "association_manifest.json"
        if not run_manifest.is_file():
            raise SystemExit(f"missing run manifest: {run_manifest}")
        summary = json.loads(run_manifest.read_text())
        if summary.get("limit_per_day", 0) != 0:
            raise SystemExit(f"refusing development-capped run: {run_manifest}")
        association_manifests.append({"path": str(run_manifest), "sha256": sha256(run_manifest)})
        for row in summary["daily_parts"]:
            part = directory / row["part"]
            if not part.is_file() or sha256(part) != row["sha256"]:
                raise SystemExit(f"missing or changed partition: {part}")
            parts.append(part)
    if not parts:
        raise SystemExit("no daily Parquet partitions found")
    args.output.mkdir(parents=True, exist_ok=True)
    output = args.output / "event_weather.parquet"
    quoted = ",".join("'" + str(path).replace("'", "''") + "'" for path in parts)
    con = duckdb.connect()
    source = f"read_parquet([{quoted}], union_by_name=true)"
    rows, keys, duplicates, complete, incomplete, missing_features = con.execute(
        f"""SELECT count(*), count(DISTINCT (event_id, reference_date)),
                   count(*)-count(DISTINCT (event_id, reference_date)),
                   count(*) FILTER (WHERE status='complete'),
                   count(*) FILTER (WHERE status<>'complete'),
                   count(*) FILTER (WHERE status='complete' AND
                       (prec_3d_mm IS NULL OR tmax_3d_C IS NULL OR
                        prec_coverage_min < 0.90 OR tmax_coverage_min < 0.90))
            FROM {source}"""
    ).fetchone()
    if duplicates or rows != keys or missing_features:
        raise SystemExit(
            f"QA failed: rows={rows}, unique_keys={keys}, duplicates={duplicates}, "
            f"complete_with_missing_or_low_coverage={missing_features}"
        )
    provenance_rows = audit_daily_provenance(con, source)
    if provenance_rows != rows:
        raise SystemExit(f"QA failed: audited {provenance_rows} provenance rows for {rows} records")
    con.execute(
        f"COPY (SELECT * FROM {source} ORDER BY reference_date, event_id) "
        f"TO '{str(output).replace(chr(39), chr(39) * 2)}' "
        "(FORMAT PARQUET, COMPRESSION ZSTD)"
    )
    ranges = con.execute(
        f"""SELECT min(reference_date), max(reference_date),
                   min(prec_3d_mm), max(prec_3d_mm), min(tmax_3d_C), max(tmax_3d_C),
                   min(prec_coverage_min), min(tmax_coverage_min)
            FROM read_parquet('{str(output).replace(chr(39), chr(39) * 2)}')"""
    ).fetchone()
    monthly = con.execute(
        f"""SELECT strftime('%Y-%m', CAST(reference_date AS DATE)) AS month,
                   count(*) AS reference_rows,
                   count(DISTINCT event_id) AS events,
                   count(*) FILTER (WHERE prec_3d_mm IS NOT NULL) AS precip_available,
                   count(*) FILTER (WHERE tmax_3d_C IS NOT NULL) AS tmax_available,
                   count(*) FILTER (WHERE prec_3d_mm IS NOT NULL AND tmax_3d_C IS NOT NULL)
                       AS common_complete,
                   count(*) FILTER (WHERE status='incomplete') AS incomplete,
                   count(*) FILTER (WHERE status='complete' AND prec_3d_mm=0) AS valid_zero_rain,
                   min(prec_coverage_min) AS prec_coverage_min,
                   min(tmax_coverage_min) AS tmax_coverage_min
            FROM {source} GROUP BY 1 ORDER BY 1"""
    ).fetchdf()
    coverage_path = args.output / "coverage_by_month.csv"
    monthly.to_csv(coverage_path, index=False, quoting=csv.QUOTE_MINIMAL)
    report = {
        "output": output.name,
        "output_sha256": sha256(output),
        "rows": rows,
        "unique_event_date_keys": keys,
        "duplicates": duplicates,
        "complete_rows": complete,
        "incomplete_rows": incomplete,
        "complete_rows_with_missing_features_or_coverage_below_0.90": missing_features,
        "reference_date_min_max": [str(ranges[0]), str(ranges[1])],
        "prec_3d_mm_min_max": [ranges[2], ranges[3]],
        "tmax_3d_C_min_max": [ranges[4], ranges[5]],
        "coverage_minima": [ranges[6], ranges[7]],
        "input_runs": association_manifests,
        "partition_count": len(parts),
        "daily_provenance_rows_audited": provenance_rows,
        "coverage_by_month": coverage_path.name,
        "coverage_by_month_sha256": sha256(coverage_path),
        "interpretation": (
            "Derived from local snapshots; STAC byte mismatches remain in input asset manifests."
        ),
    }
    manifest = args.output / "final_manifest.json"
    manifest.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
