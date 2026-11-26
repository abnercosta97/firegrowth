"""Reconcile BR/MATOPIBA inputs, compare 2025 validation, and lock test keys.

This script does not generate test predictions or test metrics. Test keys are
locked without copying target values; exact future-front presence is used only
to define the benchmark's conditional evaluation population.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from firegrowth.pipeline import _write_parquet
from firegrowth.splits import temporal_split

KEYS = ["event_id", "reference_date", "horizon_days"]
MODELS = ["zero", "last_value", "moving_average", "ridge", "decision_tree"]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def verify_outputs(root: Path, manifest: dict[str, Any]) -> None:
    for relative, expected in manifest["output_hashes"].items():
        path = root / relative
        if not path.is_file() or sha256(path) != expected:
            raise ValueError(f"benchmark output hash mismatch: {path}")


def reconcile_source_events_and_fronts(
    matopiba_root: Path, brazil_root: Path
) -> dict[str, Any]:
    con = duckdb.connect()
    m_events = matopiba_root / "data/events.parquet"
    b_events = brazil_root / "data/events.parquet"
    m_fronts = matopiba_root / "data/fronts.parquet"
    b_fronts = brazil_root / "data/fronts.parquet"
    event_counts = con.execute(
        """
        WITH m AS (SELECT * FROM read_parquet(?)), b AS (SELECT * FROM read_parquet(?))
        SELECT
          (SELECT count(*) FROM m) AS matopiba_events,
          (SELECT count(*) FROM b) AS brazil_events,
          (SELECT count(*) FROM m JOIN b USING (event_id)) AS shared_events,
          (SELECT count(*) FROM m LEFT JOIN b USING (event_id) WHERE b.event_id IS NULL)
            AS matopiba_events_missing_from_brazil,
          (SELECT count(*) FROM m JOIN b USING (event_id)
             WHERE m.date_min_utc IS DISTINCT FROM b.date_min_utc
                OR m.date_max_utc IS DISTINCT FROM b.date_max_utc)
            AS shared_event_date_mismatches
        """,
        [str(m_events), str(b_events)],
    ).fetchone()
    front_counts = con.execute(
        """
        WITH m AS (SELECT * FROM read_parquet(?)), b AS (SELECT * FROM read_parquet(?))
        SELECT
          (SELECT count(*) FROM m) AS matopiba_fronts,
          (SELECT count(*) FROM m LEFT JOIN b USING (front_id, event_id, observation_date_utc)
             WHERE b.front_id IS NULL) AS matopiba_fronts_missing_from_brazil,
          (SELECT count(*) FROM m JOIN b USING (front_id, event_id, observation_date_utc)
             WHERE m.geometry IS DISTINCT FROM b.geometry)
            AS shared_front_geometry_mismatches
        """,
        [str(m_fronts), str(b_fronts)],
    ).fetchone()
    result = {
        "events": dict(
            zip(
                ["matopiba_events", "brazil_events", "shared_events",
                 "matopiba_events_missing_from_brazil", "shared_event_date_mismatches"],
                map(int, event_counts),
                strict=True,
            )
        ),
        "fronts": dict(
            zip(
                ["matopiba_fronts", "matopiba_fronts_missing_from_brazil",
                 "shared_front_geometry_mismatches"],
                map(int, front_counts),
                strict=True,
            )
        ),
    }
    if any(
        result["events"][name]
        for name in ("matopiba_events_missing_from_brazil", "shared_event_date_mismatches")
    ) or any(
        result["fronts"][name]
        for name in ("matopiba_fronts_missing_from_brazil", "shared_front_geometry_mismatches")
    ):
        raise ValueError(f"regional source reconciliation failed: {result}")
    return result


def reconcile_daily_tables(matopiba_daily: Path, brazil_daily: Path) -> dict[str, Any]:
    con = duckdb.connect()
    result = con.execute(
        """
        WITH m AS (SELECT * FROM read_parquet(?)),
             b AS (
               SELECT b.* FROM read_parquet(?) b
               SEMI JOIN (SELECT DISTINCT event_id FROM m) ids USING (event_id)
             ),
             j AS (
               SELECT m.event_id AS m_event, b.event_id AS b_event,
                      m.observation_date AS m_date, b.observation_date AS b_date,
                      m.front_count AS m_front_count, b.front_count AS b_front_count,
                      m.contributing_front_ids AS m_front_ids,
                      b.contributing_front_ids AS b_front_ids,
                      m.cumulative_area_ha AS m_area, b.cumulative_area_ha AS b_area
               FROM m FULL JOIN b
                 ON m.event_id = b.event_id AND m.observation_date = b.observation_date
             )
        SELECT count(*) AS joined_rows,
               count(*) FILTER (WHERE m_event IS NULL OR b_event IS NULL) AS missing_daily_keys,
               count(*) FILTER (
                 WHERE m_front_count IS DISTINCT FROM b_front_count
                    OR m_front_ids IS DISTINCT FROM b_front_ids
               ) AS front_set_mismatches,
               count(*) FILTER (WHERE abs(m_area - b_area) > 0.000001) AS area_mismatches,
               max(abs(m_area - b_area)) AS max_abs_area_difference_ha
        FROM j
        """,
        [str(matopiba_daily), str(brazil_daily)],
    ).fetchone()
    summary = dict(
        zip(
            ["joined_rows", "missing_daily_keys", "front_set_mismatches",
             "area_mismatches", "max_abs_area_difference_ha"],
            result,
            strict=True,
        )
    )
    summary = {
        key: (None if pd.isna(value) else (float(value) if key.endswith("ha") else int(value)))
        for key, value in summary.items()
    }
    if any(
        summary[key]
        for key in ("missing_daily_keys", "front_set_mismatches", "area_mismatches")
    ):
        raise ValueError(f"derived event-day reconciliation failed: {summary}")
    return summary


def conditional_keys(daily_path: Path, horizons: list[int]) -> pd.DataFrame:
    daily = duckdb.connect().execute(
        "SELECT event_id, observation_date FROM read_parquet(?)",
        [str(daily_path)],
    ).fetchdf()
    daily["reference_date"] = pd.to_datetime(daily["observation_date"]).dt.normalize()
    daily = daily.sort_values(["event_id", "reference_date"]).reset_index(drop=True)
    daily["prior_observation_count"] = daily.groupby("event_id", sort=False).cumcount()
    observations = set(zip(daily["event_id"].astype(str), daily["reference_date"], strict=True))
    outputs = []
    for horizon in horizons:
        membership = daily[["event_id", "reference_date"]].copy()
        membership["target_end_expected"] = (
            membership["reference_date"] + pd.Timedelta(days=horizon)
        )
        membership["horizon_days"] = horizon
        parts = temporal_split(membership)
        assigned = pd.concat(
            [part.assign(partition=name) for name, part in parts.items()], ignore_index=True
        )
        eligible = assigned.loc[assigned["partition"].isin(["validation", "test"])].copy()
        # History is row-specific, not an event-level attribute.
        prior = daily.set_index(["event_id", "reference_date"])["prior_observation_count"]
        eligible["prior_observation_count"] = [
            prior.loc[(str(event_id), pd.Timestamp(reference_date))]
            for event_id, reference_date in zip(
                eligible["event_id"], eligible["reference_date"], strict=True
            )
        ]
        eligible = eligible.loc[eligible["prior_observation_count"].ge(1)]
        eligible["target_observed"] = [
            (str(event_id), pd.Timestamp(target_date)) in observations
            for event_id, target_date in zip(
                eligible["event_id"], eligible["target_end_expected"], strict=True
            )
        ]
        eligible = eligible.loc[eligible["target_observed"]]
        outputs.append(eligible[KEYS + ["partition"]])
    if not outputs:
        return pd.DataFrame(columns=KEYS + ["partition"])
    return pd.concat(outputs, ignore_index=True).sort_values(KEYS).reset_index(drop=True)


def summarize_metrics(frame: pd.DataFrame) -> dict[str, float | int]:
    error = frame["predicted_growth_ha_day"] - frame["observed_growth_ha_day"]
    by_event = frame.assign(abs_error=error.abs()).groupby("event_id")["abs_error"].mean()
    return {
        "rows": int(len(frame)),
        "events": int(frame["event_id"].nunique()),
        "mae": float(error.abs().mean()),
        "rmse": float(np.sqrt(np.mean(np.square(error)))),
        "bias": float(error.mean()),
        "event_weighted_mae": float(by_event.mean()),
    }


def compare_validation(
    brazil_predictions: Path,
    matopiba_predictions: Path,
    common_validation: pd.DataFrame,
    seed: int = 42,
    replicates: int = 1000,
) -> pd.DataFrame:
    con = duckdb.connect()
    b = con.execute("SELECT * FROM read_parquet(?)", [str(brazil_predictions)]).fetchdf()
    m = con.execute("SELECT * FROM read_parquet(?)", [str(matopiba_predictions)]).fetchdf()
    b = b.loc[b["partition"].eq("validation")]
    m = m.loc[m["partition"].eq("validation")]
    common = common_validation[KEYS]
    b = b.merge(common, on=KEYS, how="inner", validate="many_to_one")
    m = m.merge(common, on=KEYS, how="inner", validate="many_to_one")
    paired = b.merge(
        m,
        on=KEYS + ["model"],
        suffixes=("_brazil", "_matopiba"),
        validate="one_to_one",
    )
    if len(paired) != len(common) * len(MODELS):
        raise ValueError("regional validation predictions do not cover identical keys/models")
    if not np.allclose(
        paired["observed_growth_ha_day_brazil"],
        paired["observed_growth_ha_day_matopiba"],
        atol=1e-9,
        rtol=0,
    ):
        raise ValueError("regional target values differ on common validation keys")
    rows: list[dict[str, Any]] = []
    rng = np.random.default_rng(seed)
    for (horizon, model), group in paired.groupby(["horizon_days", "model"], sort=True):
        for scope, pred_column, truth_column in (
            (
                "brazil_train",
                "predicted_growth_ha_day_brazil",
                "observed_growth_ha_day_brazil",
            ),
            (
                "matopiba_train",
                "predicted_growth_ha_day_matopiba",
                "observed_growth_ha_day_matopiba",
            ),
        ):
            metrics = summarize_metrics(
                group[["event_id", pred_column, truth_column]].rename(
                    columns={
                        pred_column: "predicted_growth_ha_day",
                        truth_column: "observed_growth_ha_day",
                    }
                )
            )
            rows.append(
                {"horizon_days": int(horizon), "model": model, "training_scope": scope, **metrics}
            )

        b_err = (
            group.assign(
                b_abs=(
                    group["predicted_growth_ha_day_brazil"]
                    - group["observed_growth_ha_day_brazil"]
                ).abs(),
                m_abs=(
                    group["predicted_growth_ha_day_matopiba"]
                    - group["observed_growth_ha_day_matopiba"]
                ).abs(),
            )
            .groupby("event_id")[["b_abs", "m_abs"]]
            .mean()
        )
        ids = b_err.index.to_numpy()
        deltas = (b_err["b_abs"] - b_err["m_abs"]).to_numpy()
        boot = np.array(
            [deltas[rng.integers(0, len(deltas), len(deltas))].mean() for _ in range(replicates)]
        )
        rows.append(
            {
                "horizon_days": int(horizon),
                "model": model,
                "training_scope": "paired_brazil_minus_matopiba",
                "rows": int(len(group)),
                "events": int(len(ids)),
                "event_weighted_mae": float(deltas.mean()),
                "paired_event_mae_difference": float(deltas.mean()),
                "ci_low": float(np.quantile(boot, 0.025)),
                "ci_high": float(np.quantile(boot, 0.975)),
                "bootstrap_seed": seed,
                "bootstrap_replicates": replicates,
            }
        )
    return pd.DataFrame(rows)


def run(args: argparse.Namespace) -> dict[str, Any]:
    brazil_root = Path(args.brazil_benchmark)
    matopiba_root = Path(args.matopiba_benchmark)
    output = Path(args.output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("output directory must be new or empty")
    output.mkdir(parents=True, exist_ok=True)

    brazil_manifest = read_json(brazil_root / "manifest.json")
    matopiba_manifest = read_json(matopiba_root / "manifest.json")
    verify_outputs(brazil_root, brazil_manifest)
    verify_outputs(matopiba_root, matopiba_manifest)
    if brazil_manifest["configuration"] != matopiba_manifest["configuration"]:
        raise ValueError("regional runs do not share the exact scientific configuration")
    if brazil_manifest["target_protocol"] != matopiba_manifest["target_protocol"]:
        raise ValueError("regional target protocols differ")

    brazil_source = Path(brazil_manifest["dataset_root"])
    matopiba_source = Path(matopiba_manifest["dataset_root"])
    source_reconciliation = reconcile_source_events_and_fronts(matopiba_source, brazil_source)
    daily_reconciliation = reconcile_daily_tables(
        matopiba_root / "event_daily.parquet", brazil_root / "event_daily.parquet"
    )

    regional_keys: dict[str, pd.DataFrame] = {}
    for domain, root in (("brazil", brazil_root), ("matopiba", matopiba_root)):
        regional_keys[domain] = conditional_keys(
            root / "event_daily.parquet", [int(value) for value in brazil_manifest["horizons_days"]]
        )
    # The Brazil table is narrowed to the MATOPIBA event cohort before comparison.
    m_ids = set(
        duckdb.connect().execute(
            "SELECT event_id FROM read_parquet(?)", [str(matopiba_source / "data/events.parquet")]
        ).fetchdf()["event_id"].astype(str)
    )
    brazil_regional = regional_keys["brazil"].loc[
        regional_keys["brazil"]["event_id"].astype(str).isin(m_ids)
    ].copy()
    matopiba_keys = regional_keys["matopiba"]
    for partition in ("validation", "test"):
        left = set(
            map(
                tuple,
                brazil_regional.loc[brazil_regional.partition.eq(partition), KEYS].to_numpy(),
            )
        )
        right = set(
            map(tuple, matopiba_keys.loc[matopiba_keys.partition.eq(partition), KEYS].to_numpy())
        )
        if left != right:
            raise ValueError(f"conditional {partition} keys differ across regional releases")

    common_validation = matopiba_keys.loc[matopiba_keys.partition.eq("validation")].copy()
    common_test = matopiba_keys.loc[matopiba_keys.partition.eq("test"), KEYS].copy()
    validation_metrics = compare_validation(
        brazil_root / "predictions.parquet",
        matopiba_root / "predictions.parquet",
        common_validation,
    )
    validation_metrics.to_csv(output / "validation_common_metrics.csv", index=False)
    _write_parquet(common_validation, output / "common_validation_keys.parquet")
    _write_parquet(common_test, output / "locked_common_test_keys.parquet")

    def key_counts(frame: pd.DataFrame) -> dict[str, int]:
        return {"references": int(len(frame)), "events": int(frame["event_id"].nunique())}

    reconciliation = {
        "source": source_reconciliation,
        "derived_event_daily": daily_reconciliation,
        "common_validation_keys": {
            str(h): key_counts(common_validation.loc[common_validation.horizon_days.eq(h)])
            for h in brazil_manifest["horizons_days"]
        },
        "locked_common_test_keys": {
            str(h): key_counts(common_test.loc[common_test.horizon_days.eq(h)])
            for h in brazil_manifest["horizons_days"]
        },
    }
    (output / "reconciliation.json").write_text(
        json.dumps(reconciliation, indent=2), encoding="utf-8"
    )
    hashes = {
        path.name: sha256(path)
        for path in sorted(output.iterdir())
        if path.is_file()
    }
    result = {
        "protocol_version": brazil_manifest["protocol_version"],
        "target_protocol": brazil_manifest["target_protocol"],
        "brazil_manifest_sha256": sha256(brazil_root / "manifest.json"),
        "matopiba_manifest_sha256": sha256(matopiba_root / "manifest.json"),
        "source_reconciliation": source_reconciliation,
        "derived_event_daily_reconciliation": daily_reconciliation,
        "common_validation_keys": reconciliation["common_validation_keys"],
        "locked_common_test_keys": reconciliation["locked_common_test_keys"],
        "test_predictions_generated": False,
        "test_metrics_generated": False,
        "test_key_population_uses_exact_future_front_presence": True,
        "validation_bootstrap": {"seed": 42, "replicates": 1000},
        "output_hashes": hashes,
    }
    (output / "manifest.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("brazil_benchmark")
    parser.add_argument("matopiba_benchmark")
    parser.add_argument("output")
    args = parser.parse_args()
    print(json.dumps(run(args), indent=2))


if __name__ == "__main__":
    main()
