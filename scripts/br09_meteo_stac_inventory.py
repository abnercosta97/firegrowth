#!/usr/bin/env python3
"""Inventory INPE STAC daily MERGE/SAMeT assets needed by the M1 2025 window."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import requests

STAC = "https://data.inpe.br/bdc/stac/v1"


def items_for(collection: str, start: date, end: date) -> list[dict[str, Any]]:
    url = f"{STAC}/collections/{collection}/items"
    params: dict[str, Any] | None = {
        "datetime": f"{start.isoformat()}T00:00:00Z/{end.isoformat()}T23:59:59Z",
        "limit": 1000,
    }
    found: list[dict[str, Any]] = []
    with requests.Session() as session:
        while url:
            response = session.get(url, params=params, timeout=90)
            response.raise_for_status()
            page = response.json()
            found.extend(page.get("features", []))
            url = next(
                (link["href"] for link in page.get("links", []) if link.get("rel") == "next"),
                "",
            )
            params = None
    return found


def sha256_asset(asset: dict[str, Any]) -> str | None:
    """Decode STAC multihash when it is a SHA-256 digest (0x12 0x20)."""
    value = asset.get("checksum:multihash", "")
    if value.startswith("1220") and len(value) == 68:
        return value[4:]
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start", type=date.fromisoformat, default=date(2024, 12, 29))
    parser.add_argument("--end", type=date.fromisoformat, default=date(2025, 12, 31))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    expected = {
        (args.start + timedelta(days=i)).isoformat()
        for i in range((args.end - args.start).days + 1)
    }
    rows: list[dict[str, Any]] = []
    collections = [
        ("samet_daily-1", "tmax"),
        ("prec_merge_daily-1", "merge_daily"),
        ("prec_merge_daily-1", "ctl"),
    ]
    for collection, asset_key in collections:
        for item in items_for(collection, args.start, args.end):
            compact_date = item.get("id", "").rsplit("_", 1)[-1]
            try:
                item_date = date.fromisoformat(
                    f"{compact_date[:4]}-{compact_date[4:6]}-{compact_date[6:8]}"
                ).isoformat()
            except ValueError:
                continue
            if item_date not in expected:
                continue
            asset = item.get("assets", {}).get(asset_key)
            if asset is None:
                rows.append(
                    {
                        "collection": collection,
                        "item_id": item["id"],
                        "date": item_date,
                        "asset_key": asset_key,
                        "asset_missing": True,
                    }
                )
                continue
            props = item.get("properties", {})
            rows.append(
                {
                    "collection": collection,
                    "item_id": item["id"],
                    "date": item_date,
                    "item_datetime": props.get("datetime"),
                    "start_datetime": props.get("start_datetime"),
                    "end_datetime": props.get("end_datetime"),
                    "item_created": props.get("created"),
                    "item_updated": props.get("updated"),
                    "asset_key": asset_key,
                    "href": asset.get("href"),
                    "media_type": asset.get("type"),
                    "roles": asset.get("roles"),
                    "size_bytes_stac": asset.get("bdc:size"),
                    "sha256_stac": sha256_asset(asset),
                    "checksum_multihash": asset.get("checksum:multihash"),
                    "created": asset.get("created"),
                    "updated": asset.get("updated"),
                    "bands": asset.get("eo:bands"),
                }
            )
    rows.sort(key=lambda row: (row["collection"], row["date"], row["asset_key"]))
    lines = "".join(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n" for row in rows)
    inventory = args.output / "stac_assets.jsonl"
    inventory.write_text(lines)
    by_col: dict[str, set[str]] = {}
    by_asset: dict[str, set[str]] = {}
    missing_asset = []
    for row in rows:
        if row.get("asset_missing"):
            missing_asset.append(row)
            continue
        by_col.setdefault(row["collection"], set()).add(row["date"])
        by_asset.setdefault(row["collection"] + ":" + row["asset_key"], set()).add(row["date"])
    summary = {
        "stac_api": STAC,
        "stac_docs": "https://data.inpe.br/docs/stac/",
        "generated_utc": datetime.now(UTC).isoformat(),
        "window_item_dates_inclusive": [args.start.isoformat(), args.end.isoformat()],
        "expected_item_dates": len(expected),
        "rows": len(rows),
        "dates_per_collection": {key: len(value) for key, value in sorted(by_col.items())},
        "assets_per_collection_key": {key: len(value) for key, value in sorted(by_asset.items())},
        "missing_dates_per_collection": {
            collection: sorted(expected - by_col.get(collection, set()))
            for collection, _ in collections
        },
        "missing_assets": missing_asset,
        "inventory_jsonl": inventory.name,
        "inventory_sha256": hashlib.sha256(inventory.read_bytes()).hexdigest(),
        "scope_note": (
            "STAC metadata inventory only; does not download/pin bytes "
            "or establish operational availability."
        ),
    }
    (args.output / "inventory_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
