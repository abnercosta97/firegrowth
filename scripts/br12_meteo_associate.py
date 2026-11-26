#!/usr/bin/env python3
"""Build event-date weather features from a frozen local meteorology snapshot."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd
import shapely
from br11_meteo_association_pilot import open_raster, zonal_area_mean
from shapely import wkt

EVENT_DAILY = Path(
    "/mnt/dados/publicacoes/brazil-fire-events-2025-2026/derived/"
    "national-benchmark-v0.2.3/20261124T1824Z/benchmark/event_daily.parquet"
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_index(
    manifest: Path,
) -> tuple[list[dict[str, Any]], dict[tuple[str, str, str], dict[str, Any]]]:
    rows = [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
    return rows, {(r["collection"], r["date"], r["asset_key"]): r for r in rows}


def eligible_ids(con: duckdb.DuckDBPyConnection, event_daily: Path, day: date) -> list[str]:
    path = str(event_daily).replace("'", "''")
    return [
        str(r[0])
        for r in con.execute(f"""
        SELECT t.event_id
        FROM read_parquet('{path}') t
        WHERE t.observation_date = DATE '{day.isoformat()}'
          AND EXISTS (
              SELECT 1 FROM read_parquet('{path}') p
              WHERE p.event_id=t.event_id AND p.observation_date<t.observation_date
          )
        ORDER BY t.event_id
    """).fetchall()
    ]


def cumulative_geometries(
    con: duckdb.DuckDBPyConnection, event_daily: Path, ids: list[str], day: date
) -> dict[str, tuple[Any, str]]:
    path = str(event_daily).replace("'", "''")
    if not ids:
        return {}
    quoted = ",".join("'" + item.replace("'", "''") + "'" for item in ids)
    rows = con.execute(f"""
        SELECT event_id, daily_union_wkt
        FROM read_parquet('{path}')
        WHERE event_id IN ({quoted}) AND observation_date <= DATE '{day.isoformat()}'
        ORDER BY event_id, observation_date
    """).fetchall()
    pieces: dict[str, list[Any]] = {item: [] for item in ids}
    for event_id, geometry_wkt in rows:
        if geometry_wkt:
            geometry = wkt.loads(geometry_wkt)
            if not geometry.is_valid:
                geometry = shapely.make_valid(geometry)
            pieces[str(event_id)].append(geometry)
    output = {}
    for event_id, geoms in pieces.items():
        cumulative = shapely.union_all(geoms)
        output[event_id] = (cumulative, hashlib.sha256(shapely.to_wkb(cumulative)).hexdigest())
    return output


def assert_snapshot(rows: list[dict[str, Any]]) -> None:
    absent = []
    changed = []
    for row in rows:
        path = Path(row["local_path"])
        if not path.is_file():
            absent.append(str(path))
        elif (
            path.stat().st_size != row["size_bytes_observed"]
            or sha256(path) != row["sha256_observed"]
        ):
            changed.append(str(path))
    if absent or changed:
        raise RuntimeError(
            json.dumps(
                {"missing_local_assets": absent[:20], "changed_after_snapshot": changed[:20]},
                indent=2,
            )
        )


def product_days(
    geometries: dict[str, tuple[Any, str]],
    index: dict,
    collection: str,
    key: str,
    days: list[date],
    reference_date: date,
) -> dict[str, dict[str, Any]]:
    by_event: dict[str, list[dict[str, Any]]] = {event_id: [] for event_id in geometries}
    for day in days:
        item = index.get((collection, day.isoformat(), key))
        if item is None or not Path(item["local_path"]).is_file():
            for stats in by_event.values():
                stats.append(
                    {
                        "mean": None,
                        "coverage": 0.0,
                        "valid_cells": 0,
                        "date": day.isoformat(),
                        "missing_asset": True,
                    }
                )
            continue
        start_text = item.get("start_datetime")
        end_text = item.get("end_datetime")
        if not start_text or not end_text:
            raise ValueError(f"Missing STAC validity interval for {item['item_id']}")
        start_at = datetime.fromisoformat(start_text.replace("Z", "+00:00"))
        end_at = datetime.fromisoformat(end_text.replace("Z", "+00:00"))
        if start_at.utcoffset() is None or end_at.utcoffset() is None:
            raise ValueError(f"STAC validity interval must be timezone-aware: {item['item_id']}")
        closing_cutoff = datetime.combine(reference_date + timedelta(days=1), time.min, tzinfo=UTC)
        if end_at < start_at or end_at >= closing_cutoff:
            raise ValueError(
                f"Asset interval {start_text}/{end_text} reaches beyond UTC close "
                f"of reference date {reference_date}: {item['item_id']}"
            )
        with open_raster(Path(item["local_path"]), key) as ds:
            for event_id, (geometry, _) in geometries.items():
                stats = zonal_area_mean(geometry, ds)
                stats["date"] = day.isoformat()
                stats["item_id"] = item["item_id"]
                stats["start_datetime"] = start_text
                stats["end_datetime"] = end_text
                stats["observed_sha256"] = item["sha256_observed"]
                stats["integrity_status"] = item.get("integrity_status")
                by_event[event_id].append(stats)
    results = {}
    for event_id, daily in by_event.items():
        complete = len(daily) == 3 and all(
            item.get("mean") is not None and item["coverage"] >= 0.90 for item in daily
        )
        valid_means = [item["mean"] for item in daily if item.get("mean") is not None]
        results[event_id] = {
            "complete": complete,
            "daily": daily,
            "aggregate": (sum(valid_means) if key == "merge_daily" else sum(valid_means) / 3)
            if complete
            else None,
            "coverage_min": min((item["coverage"] for item in daily), default=0.0),
            "valid_cells_min": min((item["valid_cells"] for item in daily), default=0),
        }
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--asset-manifest", type=Path, required=True)
    parser.add_argument("--event-daily", type=Path, default=EVENT_DAILY)
    parser.add_argument("--start", type=date.fromisoformat, default=date(2025, 1, 1))
    parser.add_argument("--end", type=date.fromisoformat, default=date(2025, 12, 31))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--limit-per-day",
        type=int,
        default=0,
        help="development-only cap, 0 means all eligible event-date rows",
    )
    args = parser.parse_args()
    if args.end < args.start or args.start < date(2025, 1, 1) or args.end > date(2026, 11, 9):
        parser.error("supported reference dates are 2025-01-01 through 2026-11-09")
    rows, index = load_index(args.asset_manifest)
    assert_snapshot(rows)
    con = duckdb.connect()
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        parser.error(f"output directory must be empty; use a new run directory: {args.output}")
    daily_summaries = []
    day = args.start
    while day <= args.end:
        ids = eligible_ids(con, args.event_daily, day)
        if args.limit_per_day:
            ids = ids[: args.limit_per_day]
        if not ids:
            day += timedelta(days=1)
            continue
        geometries = cumulative_geometries(con, args.event_daily, ids, day)
        window = [day - timedelta(days=n) for n in (3, 2, 1)]
        prec = product_days(geometries, index, "prec_merge_daily-1", "merge_daily", window, day)
        tmax = product_days(geometries, index, "samet_daily-1", "tmax", window, day)
        records = []
        for event_id, (_geometry, geom_hash) in geometries.items():
            p = prec[event_id]
            tx = tmax[event_id]
            reasons = []
            for label, product in (("precip", p), ("tmax", tx)):
                for item in product["daily"]:
                    if item.get("missing_asset"):
                        reasons.append(f"{label}:missing_asset:{item['date']}")
                    elif item.get("mean") is None:
                        reasons.append(f"{label}:no_valid_overlap:{item['date']}")
                    elif item["coverage"] < 0.90:
                        reasons.append(f"{label}:coverage_below_0.90:{item['date']}")
            records.append(
                {
                    "event_id": event_id,
                    "reference_date": day.isoformat(),
                    "window_start": window[0].isoformat(),
                    "window_end": window[-1].isoformat(),
                    "prec_3d_mm": p["aggregate"],
                    "tmax_3d_C": tx["aggregate"],
                    "prec_coverage_min": p["coverage_min"],
                    "tmax_coverage_min": tx["coverage_min"],
                    "prec_valid_cells_min": p["valid_cells_min"],
                    "tmax_valid_cells_min": tx["valid_cells_min"],
                    "geometry_sha256": geom_hash,
                    "snapshot_id": args.asset_manifest.parent.name,
                    "status": "complete" if p["complete"] and tx["complete"] else "incomplete",
                    "exclusion_reason": ";".join(reasons) or None,
                    "daily_provenance_json": json.dumps(
                        {"precipitation": p["daily"], "tmax": tx["daily"]}, sort_keys=True
                    ),
                }
            )
        part = args.output / f"event_weather_{day.strftime('%Y%m%d')}.parquet"
        part_con = duckdb.connect()
        part_con.register("weather_rows", pd.DataFrame.from_records(records))
        part_con.execute(
            f"COPY (SELECT * FROM weather_rows ORDER BY event_id) TO '{part}' "
            "(FORMAT PARQUET, COMPRESSION ZSTD)"
        )
        part_con.close()
        part_sha = sha256(part)
        complete_count = sum(record["status"] == "complete" for record in records)
        daily_summaries.append(
            {
                "reference_date": day.isoformat(),
                "rows": len(records),
                "complete": complete_count,
                "incomplete": len(records) - complete_count,
                "part": part.name,
                "sha256": part_sha,
            }
        )
        print(json.dumps(daily_summaries[-1]), flush=True)
        day += timedelta(days=1)
    summary = {
        "protocol": (
            "M1; three civil-date assets t-3,t-2,t-1; cumulative geometry through t; "
            "area-weighted overlap in EPSG:6933; >=90% valid area each product/day"
        ),
        "snapshot_id": args.asset_manifest.parent.name,
        "snapshot_manifest_sha256": sha256(args.asset_manifest),
        "association_script_sha256": sha256(Path(__file__)),
        "zonal_script_sha256": sha256(Path(__file__).with_name("br11_meteo_association_pilot.py")),
        "uv_lock_sha256": sha256(Path(__file__).parents[1] / "uv.lock"),
        "event_daily_path": str(args.event_daily),
        "event_daily_sha256": sha256(args.event_daily),
        "start_reference_date": args.start.isoformat(),
        "end_reference_date": args.end.isoformat(),
        "limit_per_day": args.limit_per_day,
        "reference_rows": sum(item["rows"] for item in daily_summaries),
        "complete_rows": sum(item["complete"] for item in daily_summaries),
        "incomplete_rows": sum(item["incomplete"] for item in daily_summaries),
        "daily_parts": daily_summaries,
    }
    summary_path = args.output / "association_manifest.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(
        json.dumps(
            {
                "summary": str(summary_path),
                "reference_rows": summary["reference_rows"],
                "complete": summary["complete_rows"],
                "incomplete": summary["incomplete_rows"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
