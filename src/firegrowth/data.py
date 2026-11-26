"""Leitura e validação do dataset MATOPIBA."""

from __future__ import annotations

from pathlib import Path, PurePosixPath
from typing import Any

import duckdb
import pandas as pd

REQUIRED = {
    "events": {"event_id", "date_min_utc", "geometry"},
    "fronts": {"front_id", "event_id", "observation_date_utc", "geometry"},
    "coverage": {"date_utc", "processing_complete", "observation_available"},
}


def manifest_file_entries(manifest: dict[str, Any]) -> list[tuple[str, str, dict[str, Any]]]:
    """Normalize legacy filename maps and Hugging Face path-entry arrays.

    Returns ``(logical_name, relative_path, entry)`` without allowing paths to
    escape the dataset root.
    """
    files = manifest.get("files")
    if isinstance(files, dict):
        candidates = [
            (str(name), str(entry.get("path", f"data/{name}")), entry)
            for name, entry in files.items()
            if isinstance(entry, dict)
        ]
        if len(candidates) != len(files):
            raise ValueError("manifest files mapping entries must be objects")
    elif isinstance(files, list):
        candidates = []
        for entry in files:
            if not isinstance(entry, dict) or not isinstance(entry.get("path"), str):
                raise ValueError("manifest files array entries require a string path")
            candidates.append((entry["path"], entry["path"], entry))
    else:
        raise ValueError("manifest files must be an object or an array")

    normalized: list[tuple[str, str, dict[str, Any]]] = []
    seen_paths: set[str] = set()
    for logical_name, relative_path, entry in candidates:
        path = PurePosixPath(relative_path)
        if path.is_absolute() or ".." in path.parts or not path.parts:
            raise ValueError(f"manifest contains unsafe relative path: {relative_path!r}")
        normalized_path = path.as_posix()
        if normalized_path in seen_paths:
            raise ValueError(f"manifest contains duplicate file path: {normalized_path}")
        if not isinstance(entry.get("sha256"), str):
            raise ValueError(f"manifest entry has no sha256: {logical_name}")
        seen_paths.add(normalized_path)
        normalized.append((logical_name, normalized_path, entry))
    return normalized


def read_table(root: str | Path, name: str) -> pd.DataFrame:
    """Read one release table from a local dataset directory."""
    path = Path(root) / "data" / f"{name}.parquet"
    if not path.exists():
        raise FileNotFoundError(path)
    return (
        duckdb.connect(database=":memory:")
        .execute("SELECT * FROM read_parquet(?)", [str(path)])
        .fetchdf()
    )


def validate_release(root: str | Path) -> dict[str, object]:
    """Validate required tables, keys and front-to-event referential integrity."""
    tables = {name: read_table(root, name) for name in REQUIRED}
    errors: list[str] = []
    for name, columns in REQUIRED.items():
        missing = columns - set(tables[name].columns)
        if missing:
            errors.append(f"{name}: missing columns {sorted(missing)}")
    if not errors:
        events = tables["events"]
        fronts = tables["fronts"]
        if events["event_id"].isna().any() or events["event_id"].duplicated().any():
            errors.append("events.event_id must be unique and non-null")
        orphan = ~fronts["event_id"].isin(events["event_id"])
        if orphan.any():
            errors.append(f"fronts contains {int(orphan.sum())} orphan rows")
    return {
        "valid": not errors,
        "errors": errors,
        "rows": {name: int(table.shape[0]) for name, table in tables.items()},
    }
