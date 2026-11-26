#!/usr/bin/env python3
"""Small, deterministic M1 spatial-temporal association pilot.

Uses local snapshotted bytes, not STAC downloads at extraction time. Rows are
one per event/reference date; no response variable or future geometry is read.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
import rasterio
import shapely
from pyproj import Transformer
from rasterio.windows import Window
from shapely import wkt

EVENT_DAILY = Path(
    "/mnt/dados/publicacoes/brazil-fire-events-2025-2026/derived/"
    "national-benchmark-v0.2.3/20261124T1824Z/benchmark/event_daily.parquet"
)
PROJECTOR = Transformer.from_crs("EPSG:4326", "EPSG:6933", always_xy=True)


def open_raster(path: Path, key: str) -> rasterio.DatasetReader:
    if key == "tmax":
        path = Path(f'NETCDF:"{path}":tmax')
    ds = rasterio.open(path)
    if key == "merge_daily":
        element = ds.tags(1).get("GRIB_ELEMENT", "").upper()
        unit = ds.tags(1).get("GRIB_UNIT", "")
        if element != "PREC":
            ds.close()
            raise ValueError(f"GRIB band 1 is {element!r}, expected PREC: {path}")
        if "kg/(m^2)" not in unit:
            ds.close()
            raise ValueError(f"Unexpected MERGE unit {unit!r}: {path}")
    elif key == "tmax" and ds.tags(1).get("NETCDF_VARNAME") != "tmax":
        ds.close()
        raise ValueError(f"NetCDF subdataset is not the tmax variable: {path}")
    return ds


def zonal_area_mean(geometry: Any, ds: rasterio.DatasetReader) -> dict[str, Any]:
    """Exact planar overlap of projected grid cells and event geometry."""
    cf_tags = ds.tags()
    has_cf_geographic_axes = (
        cf_tags.get("lat#units") == "degrees_north"
        and cf_tags.get("lon#units") == "degrees_east"
        and cf_tags.get("lat#standard_name") == "latitude"
        and cf_tags.get("lon#standard_name") == "longitude"
    )
    if (ds.crs is None and not has_cf_geographic_axes) or (
        ds.crs is not None and not ds.crs.is_geographic
    ):
        raise ValueError(f"Expected geographic raster grid, got {ds.crs}")
    transform = ds.transform
    minx, miny, maxx, maxy = geometry.bounds
    col0 = max(0, int(math.floor((minx - transform.c) / transform.a)))
    col1 = min(ds.width, int(math.ceil((maxx - transform.c) / transform.a)))
    row0 = max(0, int(math.floor((transform.f - maxy) / -transform.e)))
    row1 = min(ds.height, int(math.ceil((transform.f - miny) / -transform.e)))
    projected = shapely.transform(geometry, PROJECTOR.transform, interleaved=False)
    area_total = float(shapely.area(projected))
    if col1 <= col0 or row1 <= row0 or area_total <= 0:
        return {"mean": None, "coverage": 0.0, "valid_cells": 0}

    cols = np.arange(col0, col1)
    rows = np.arange(row0, row1)
    lon_edges = transform.c + np.arange(col0, col1 + 1) * transform.a
    lat_edges = transform.f + np.arange(row0, row1 + 1) * transform.e
    x_edges, _ = PROJECTOR.transform(lon_edges, np.full_like(lon_edges, float(lat_edges[0])))
    _, y_edges = PROJECTOR.transform(np.full_like(lat_edges, float(lon_edges[0])), lat_edges)
    left = np.broadcast_to(x_edges[:-1][None, :], (len(rows), len(cols)))
    right = np.broadcast_to(x_edges[1:][None, :], (len(rows), len(cols)))
    top = np.broadcast_to(y_edges[:-1][:, None], (len(rows), len(cols)))
    bottom = np.broadcast_to(y_edges[1:][:, None], (len(rows), len(cols)))
    cells = shapely.box(left, bottom, right, top)
    overlap = np.asarray(shapely.area(shapely.intersection(projected, cells))).reshape(
        len(rows), len(cols)
    )
    values = ds.read(1, window=Window(col0, row0, col1 - col0, row1 - row0), masked=True)
    data = np.asarray(values.data, dtype=float)
    valid = ~np.ma.getmaskarray(values) & np.isfinite(data)
    if ds.nodata is not None:
        valid &= data != ds.nodata
    weighted = overlap * valid
    covered = float(weighted.sum())
    nvalid = int(np.count_nonzero(valid & (overlap > 0)))
    if covered <= 0:
        return {"mean": None, "coverage": 0.0, "valid_cells": nvalid}
    mean = float((data[valid] * overlap[valid]).sum() / covered)
    coverage = covered / area_total
    if not math.isfinite(coverage) or coverage < 0 or coverage > 1 + 1e-6:
        raise ValueError(f"Invalid spatial coverage fraction: {coverage}")
    return {"mean": mean, "coverage": min(1.0, coverage), "valid_cells": nvalid}


def read_rows(
    args: argparse.Namespace,
) -> tuple[list[dict[str, Any]], dict[tuple[str, str], dict[str, Any]]]:
    rows = [
        json.loads(line) for line in args.asset_manifest.read_text().splitlines() if line.strip()
    ]
    index = {(row["collection"], row["date"], row["asset_key"]): row for row in rows}
    ids: list[str] = []
    con = duckdb.connect()
    query = f"""
      SELECT t.event_id
      FROM read_parquet('{args.event_daily}') t
      WHERE t.observation_date = DATE '{args.reference_date}'
        AND EXISTS (SELECT 1 FROM read_parquet('{args.event_daily}') p
                    WHERE p.event_id=t.event_id AND p.observation_date<t.observation_date)
      ORDER BY t.event_id LIMIT {args.limit}
    """
    ids = [str(row[0]) for row in con.execute(query).fetchall()]
    if not ids:
        raise RuntimeError(f"No eligible event/reference rows for {args.reference_date}")
    quoted = ",".join("'" + item.replace("'", "''") + "'" for item in ids)
    hist = con.execute(f"""
      SELECT event_id, observation_date, daily_union_wkt
      FROM read_parquet('{args.event_daily}')
      WHERE event_id IN ({quoted}) AND observation_date <= DATE '{args.reference_date}'
      ORDER BY event_id, observation_date
    """).fetchall()
    geometries: dict[str, Any] = {}
    cumulatives: dict[str, list[Any]] = {item: [] for item in ids}
    for event_id, _, geom_wkt in hist:
        if geom_wkt:
            geom = wkt.loads(geom_wkt)
            if not geom.is_valid:
                geom = shapely.make_valid(geom)
            cumulatives[str(event_id)].append(geom)
    for event_id, pieces in cumulatives.items():
        geometries[event_id] = shapely.union_all(pieces)
    output = []
    for event_id in ids:
        geom = geometries[event_id]
        geom_hash = hashlib.sha256(shapely.to_wkb(geom)).hexdigest()
        output.append(
            {
                "event_id": event_id,
                "reference_date": args.reference_date,
                "geometry": geom,
                "geometry_sha256": geom_hash,
            }
        )
    return output, index


def summarize_product(
    geom: Any,
    index: dict[tuple[str, str, str], dict[str, Any]],
    collection: str,
    key: str,
    days: list[date],
) -> dict[str, Any]:
    daily = []
    reasons = []
    provenance = []
    for day in days:
        row = index.get((collection, day.isoformat(), key))
        if not row:
            daily.append({"mean": None, "coverage": 0.0, "valid_cells": 0})
            reasons.append(f"missing_stac_item:{day}")
            continue
        path = Path(row["local_path"])
        if not path.is_file():
            daily.append({"mean": None, "coverage": 0.0, "valid_cells": 0})
            reasons.append(f"missing_local_asset:{day}")
            continue
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != row.get("sha256_observed"):
            daily.append({"mean": None, "coverage": 0.0, "valid_cells": 0})
            reasons.append(f"local_sha256_changed:{day}")
            continue
        with open_raster(path, key) as ds:
            stats = zonal_area_mean(geom, ds)
        provenance.append(
            {
                "date": day.isoformat(),
                "item_id": row["item_id"],
                "asset_key": key,
                "sha256_observed": actual,
                "integrity_status": row.get("integrity_status"),
            }
        )
        if stats["mean"] is None:
            reasons.append(f"no_valid_overlap:{day}")
            daily.append(stats)
        elif stats["coverage"] < 0.90:
            reasons.append(f"coverage_below_0.90:{day}")
            daily.append(stats)
        else:
            daily.append(stats)
    complete = len(daily) == 3 and all(
        x is not None and x.get("mean") is not None and x["coverage"] >= 0.90 for x in daily
    )
    values = [x["mean"] for x in daily if x and x.get("mean") is not None]
    coverage = [x["coverage"] for x in daily]
    return {
        "values": values,
        "complete": complete,
        "aggregate": (sum(values) if key == "merge_daily" else sum(values) / 3)
        if complete
        else None,
        "coverage_min": min(coverage) if coverage else 0.0,
        "valid_cells_min": min((x["valid_cells"] for x in daily), default=0),
        "reasons": reasons,
        "provenance": provenance,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--asset-manifest", type=Path, required=True)
    parser.add_argument("--event-daily", type=Path, default=EVENT_DAILY)
    parser.add_argument("--reference-date", type=date.fromisoformat, required=True)
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.limit < 1 or args.limit > 100:
        parser.error("pilot --limit must be 1..100")
    references, index = read_rows(args)
    days = [args.reference_date - timedelta(days=i) for i in (3, 2, 1)]
    records = []
    for ref in references:
        precip = summarize_product(
            ref["geometry"], index, "prec_merge_daily-1", "merge_daily", days
        )
        tmax = summarize_product(ref["geometry"], index, "samet_daily-1", "tmax", days)
        reasons = ["precip:" + item for item in precip["reasons"]]
        reasons.extend("tmax:" + item for item in tmax["reasons"])
        if not precip["complete"]:
            reasons.append("precip_window_incomplete_or_coverage")
        if not tmax["complete"]:
            reasons.append("tmax_window_incomplete_or_coverage")
        records.append(
            {
                "event_id": ref["event_id"],
                "reference_date": args.reference_date.isoformat(),
                "window_start": days[0].isoformat(),
                "window_end": days[-1].isoformat(),
                "prec_3d_mm": precip["aggregate"],
                "tmax_3d_C": tmax["aggregate"],
                "prec_coverage_min": precip["coverage_min"],
                "tmax_coverage_min": tmax["coverage_min"],
                "prec_valid_cells_min": precip["valid_cells_min"],
                "tmax_valid_cells_min": tmax["valid_cells_min"],
                "geometry_sha256": ref["geometry_sha256"],
                "snapshot_id": args.asset_manifest.parent.name,
                "status": "complete" if precip["complete"] and tmax["complete"] else "incomplete",
                "exclusion_reason": ";".join(reasons) or None,
                "daily_provenance_json": json.dumps(
                    {"precipitation": precip["provenance"], "tmax": tmax["provenance"]},
                    sort_keys=True,
                ),
            }
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.register("pilot", pd.DataFrame.from_records(records))
    con.execute(
        f"COPY (SELECT * FROM pilot ORDER BY event_id) TO '{args.output}' "
        "(FORMAT PARQUET, COMPRESSION ZSTD)"
    )
    print(
        json.dumps(
            {
                "rows": len(records),
                "complete": sum(r["status"] == "complete" for r in records),
                "incomplete": sum(r["status"] != "complete" for r in records),
                "output": str(args.output),
                "days": [d.isoformat() for d in days],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
