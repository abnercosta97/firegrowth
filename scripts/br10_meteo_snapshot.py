#!/usr/bin/env python3
"""Download a local, content-hashed snapshot from an archived STAC inventory.

STAC checksum mismatches are recorded, not repaired or silently accepted as matches:
the snapshot identifies the bytes actually returned by the asset URL.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import requests

_thread = threading.local()


def session() -> requests.Session:
    if not hasattr(_thread, "session"):
        _thread.session = requests.Session()
        _thread.session.headers["User-Agent"] = "CAPCAT-meteo-audit/1.0"
    return _thread.session


def extension(row: dict[str, Any]) -> str:
    return {"tmax": ".nc", "merge_daily": ".grib2", "ctl": ".ctl"}[row["asset_key"]]


def fetch(row: dict[str, Any], root: Path) -> dict[str, Any]:
    dest = root / row["collection"] / row["date"] / (row["asset_key"] + extension(row))
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    if dest.exists():
        digest = hashlib.sha256(dest.read_bytes()).hexdigest()
        size = dest.stat().st_size
    else:
        h = hashlib.sha256()
        size = 0
        try:
            with session().get(row["href"], stream=True, timeout=(30, 180)) as response:
                response.raise_for_status()
                with part.open("wb") as stream:
                    for chunk in response.iter_content(1024 * 1024):
                        if chunk:
                            stream.write(chunk)
                            h.update(chunk)
                            size += len(chunk)
            digest = h.hexdigest()
            os.replace(part, dest)
        except Exception:
            part.unlink(missing_ok=True)
            raise
    stac_size = row.get("size_bytes_stac")
    stac_hash = row.get("sha256_stac")
    return {
        **row,
        "local_path": str(dest),
        "size_bytes_observed": size,
        "sha256_observed": digest,
        "size_matches_stac": size == stac_size if stac_size is not None else None,
        "sha256_matches_stac": digest == stac_hash if stac_hash else None,
        "integrity_status": (
            "matches_stac" if size == stac_size and digest == stac_hash else "differs_from_stac"
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.workers < 1 or args.workers > 12:
        parser.error("--workers must be between 1 and 12")
    rows = [json.loads(line) for line in args.inventory.read_text().splitlines() if line.strip()]
    args.output.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(fetch, row, args.output / "raw"): row for row in rows}
        for future in as_completed(futures):
            row = futures[future]
            try:
                results.append(future.result())
            except Exception as exc:
                errors.append(
                    {
                        "collection": row["collection"],
                        "date": row["date"],
                        "asset_key": row["asset_key"],
                        "error": repr(exc),
                    }
                )
    results.sort(key=lambda item: (item["collection"], item["date"], item["asset_key"]))
    manifest_path = args.output / "asset_manifest.jsonl"
    manifest_path.write_text(
        "".join(json.dumps(item, sort_keys=True, ensure_ascii=False) + "\n" for item in results)
    )
    (args.output / "download_errors.json").write_text(json.dumps(errors, indent=2) + "\n")
    summary = {
        "snapshot_kind": "local observation of bytes returned by current STAC asset URLs",
        "not_claimed": (
            "Does not assert observed bytes match STAC checksums "
            "or historical operational availability."
        ),
        "inventory": str(args.inventory),
        "requested_assets": len(rows),
        "downloaded_assets": len(results),
        "errors": len(errors),
        "stac_integrity_matches": sum(r["integrity_status"] == "matches_stac" for r in results),
        "stac_integrity_mismatches": sum(
            r["integrity_status"] == "differs_from_stac" for r in results
        ),
        "observed_bytes_total": sum(r["size_bytes_observed"] for r in results),
        "asset_manifest": manifest_path.name,
        "errors_file": "download_errors.json",
        "errors_detail": errors,
    }
    summary["asset_manifest_sha256"] = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    (args.output / "snapshot_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
