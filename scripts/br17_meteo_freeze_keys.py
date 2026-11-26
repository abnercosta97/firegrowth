#!/usr/bin/env python3
"""Reconcile and freeze common A/B keys for the corrected M1 association."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import duckdb

HISTORICAL_FEATURES = (
    "cumulative_area_ha",
    "last_growth_ha_day",
    "moving_average_growth_ha_day",
    "gap_days",
    "prior_observation_count",
    "consecutive_history",
)


def sql_path(path: Path) -> str:
    return str(path).replace("'", "''")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def assert_no_rows(con: duckdb.DuckDBPyConnection, query: str, label: str) -> None:
    rows = con.execute(query).fetchall()
    if rows:
        raise SystemExit(f"QA failed ({label}); sample rows: {rows[:10]}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weather", type=Path, required=True)
    parser.add_argument("--supervised-h1", type=Path, required=True)
    parser.add_argument("--supervised-h3", type=Path, required=True)
    parser.add_argument("--locked-brazil-test", type=Path, required=True)
    parser.add_argument("--locked-matopiba-test", type=Path, required=True)
    parser.add_argument("--test-predictions", type=Path, required=True)
    parser.add_argument("--matopiba-event-daily", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        parser.error(f"output directory must be empty: {args.output}")

    con = duckdb.connect()
    weather = f"read_parquet('{sql_path(args.weather)}')"
    region = f"read_parquet('{sql_path(args.matopiba_event_daily)}')"
    h1 = f"read_parquet('{sql_path(args.supervised_h1)}')"
    h3 = f"read_parquet('{sql_path(args.supervised_h3)}')"
    brazil_locked = f"read_parquet('{sql_path(args.locked_brazil_test)}')"
    matopiba_locked = f"read_parquet('{sql_path(args.locked_matopiba_test)}')"
    predictions = f"read_parquet('{sql_path(args.test_predictions)}')"
    con.execute(
        f"CREATE VIEW weather AS SELECT *, CAST(reference_date AS DATE) AS ref_day FROM {weather}"
    )
    con.execute(
        f"""CREATE VIEW development AS
            SELECT 1 AS horizon_days, * FROM {h1} WHERE partition IN ('train','validation')
            UNION ALL
            SELECT 3 AS horizon_days, * FROM {h3} WHERE partition IN ('train','validation')"""
    )

    assert_no_rows(
        con,
        """SELECT event_id, CAST(reference_date AS DATE), horizon_days, partition, count(*)
           FROM development GROUP BY 1,2,3,4 HAVING count(*)<>1""",
        "development keys are not unique",
    )
    assert_no_rows(
        con,
        """SELECT event_id, reference_date, horizon_days, partition
           FROM development
           WHERE coalesce(evaluable, false) IS DISTINCT FROM (
                 coalesce(history_cohort_eligible, false)
                 AND coalesce(target_evaluable, false)
                 AND partition<>'excluded')""",
        "C2 × target evaluability disagrees with `evaluable`",
    )
    assert_no_rows(
        con,
        """SELECT event_id, reference_date, horizon_days, history_cohort
           FROM development
           WHERE history_cohort IS DISTINCT FROM 'C2'
              OR history_cohort_eligible IS DISTINCT FROM (prior_observation_count>=1)""",
        "benchmark is not the declared C2 cohort",
    )
    assert_no_rows(
        con,
        """SELECT event_id, reference_date, horizon_days, target_growth_ha_day
           FROM development
           WHERE evaluable AND (target_growth_ha_day IS NULL
                                OR NOT isfinite(target_growth_ha_day))""",
        "C2 evaluable target is missing or non-finite",
    )

    feature_sql = " AND ".join(
        f"isfinite(CAST(f.{name} AS DOUBLE))" for name in HISTORICAL_FEATURES
    )
    funnel_path = args.output / "development_reconciliation.csv"
    con.execute(
        f"""COPY (
          SELECT f.horizon_days, f.partition,
                 CASE WHEN EXISTS (SELECT 1 FROM {region} r WHERE r.event_id=f.event_id)
                      THEN 'matopiba_release' ELSE 'other_brazil_selected' END AS cohort,
                 count(*) AS references_in_partition,
                 count(*) FILTER (WHERE f.history_cohort_eligible) AS c2_history_eligible,
                 count(*) FILTER (WHERE f.target_evaluable) AS target_evaluable,
                 count(*) FILTER (WHERE f.evaluable) AS c2_target_evaluable,
                 count(*) FILTER (WHERE f.evaluable AND {feature_sql})
                     AS c2_target_with_all_historical_features,
                 count(*) FILTER (WHERE f.evaluable AND w.event_id IS NOT NULL)
                     AS c2_target_with_weather_key,
                 count(*) FILTER (WHERE f.evaluable AND w.prec_3d_mm IS NOT NULL
                                           AND w.tmax_3d_C IS NOT NULL
                                           AND w.status='complete' AND {feature_sql})
                     AS common_ab_keys,
                 count(*) FILTER (WHERE f.evaluable AND w.event_id IS NULL)
                     AS c2_target_missing_weather_key,
                 count(*) FILTER (WHERE f.evaluable AND w.event_id IS NOT NULL
                                           AND w.status<>'complete')
                     AS c2_target_weather_incomplete
          FROM development f
          LEFT JOIN weather w ON w.event_id=f.event_id
                             AND w.ref_day=CAST(f.reference_date AS DATE)
          GROUP BY 1,2,3 ORDER BY 1,2,3
        ) TO '{sql_path(funnel_path)}' (HEADER, DELIMITER ',')"""
    )
    assert_no_rows(
        con,
        """SELECT f.event_id, f.reference_date, f.horizon_days
           FROM development f LEFT JOIN weather w
             ON w.event_id=f.event_id AND w.ref_day=CAST(f.reference_date AS DATE)
           WHERE f.evaluable AND w.event_id IS NULL""",
        "C2 target-evaluable development reference has no weather key",
    )
    assert_no_rows(
        con,
        f"""SELECT f.event_id, f.reference_date, f.horizon_days
           FROM development f LEFT JOIN weather w
             ON w.event_id=f.event_id AND w.ref_day=CAST(f.reference_date AS DATE)
           WHERE f.evaluable AND {feature_sql}
             AND w.status='complete'
             AND (w.prec_3d_mm IS NULL OR w.tmax_3d_C IS NULL
                  OR NOT isfinite(w.prec_3d_mm) OR NOT isfinite(w.tmax_3d_C))""",
        "complete weather row has invalid features",
    )

    dev_path = args.output / "development_common_keys.parquet"
    con.execute(
        f"""COPY (
          SELECT f.event_id, CAST(f.reference_date AS TIMESTAMP) AS reference_date,
                 f.horizon_days, f.partition,
                 CASE WHEN EXISTS (SELECT 1 FROM {region} r WHERE r.event_id=f.event_id)
                      THEN 'matopiba_release' ELSE 'other_brazil_selected' END AS cohort
          FROM development f
          JOIN weather w ON w.event_id=f.event_id
                        AND w.ref_day=CAST(f.reference_date AS DATE)
          WHERE f.evaluable AND {feature_sql}
            AND w.status='complete' AND w.prec_3d_mm IS NOT NULL AND w.tmax_3d_C IS NOT NULL
          ORDER BY f.horizon_days, f.partition, f.event_id, f.reference_date
        ) TO '{sql_path(dev_path)}' (FORMAT PARQUET, COMPRESSION ZSTD)"""
    )

    # Confirm that locked keys are exactly the keys on which the frozen historical
    # benchmark produced test predictions, before taking the meteorology intersection.
    con.execute(
        f"""CREATE VIEW pred_brazil AS
             SELECT DISTINCT event_id, CAST(reference_date AS TIMESTAMP) AS reference_date,
                    horizon_days
             FROM {predictions}
             WHERE partition='test' AND evaluation_population='brazil_test'"""
    )
    con.execute(
        f"""CREATE VIEW pred_matopiba AS
             SELECT DISTINCT event_id, CAST(reference_date AS TIMESTAMP) AS reference_date,
                    horizon_days
             FROM {predictions}
             WHERE partition='test' AND evaluation_population='matopiba_common_test'"""
    )
    for name, locked, predicted in (
        ("Brazil locked test != benchmark predictions", brazil_locked, "pred_brazil"),
        ("MATOPIBA locked test != benchmark predictions", matopiba_locked, "pred_matopiba"),
    ):
        assert_no_rows(
            con,
            f"""SELECT * FROM (
                  (SELECT event_id, CAST(reference_date AS TIMESTAMP) reference_date, horizon_days
                   FROM {locked} EXCEPT SELECT * FROM {predicted})
                  UNION ALL
                  (SELECT * FROM {predicted} EXCEPT
                   SELECT event_id, CAST(reference_date AS TIMESTAMP), horizon_days FROM {locked})
               ) discrepancy""",
            name,
        )
    assert_no_rows(
        con,
        f"""SELECT event_id, CAST(reference_date AS TIMESTAMP), horizon_days, count(*)
           FROM {brazil_locked} GROUP BY 1,2,3 HAVING count(*)<>1
           UNION ALL
           SELECT event_id, CAST(reference_date AS TIMESTAMP), horizon_days, count(*)
           FROM {matopiba_locked} GROUP BY 1,2,3 HAVING count(*)<>1""",
        "locked test key duplicates",
    )
    assert_no_rows(
        con,
        f"""SELECT m.event_id, m.reference_date, m.horizon_days
           FROM {matopiba_locked} m LEFT JOIN {brazil_locked} b
             ON b.event_id=m.event_id AND b.reference_date=m.reference_date
            AND b.horizon_days=m.horizon_days
           WHERE b.event_id IS NULL""",
        "MATOPIBA locked test keys are not a subset of Brazil locked test keys",
    )

    brazil_path = args.output / "test_brazil_common_keys.parquet"
    con.execute(
        f"""COPY (
          SELECT k.event_id, CAST(k.reference_date AS TIMESTAMP) reference_date,
                 k.horizon_days, 'test' AS partition, 'brazil_test' AS evaluation_population,
                 CASE WHEN EXISTS (SELECT 1 FROM {region} r WHERE r.event_id=k.event_id)
                      THEN 'MATOPIBA_selected_event' ELSE 'other_Brazil_selected_event'
                 END AS territory_stratum
          FROM {brazil_locked} k JOIN weather w
            ON w.event_id=k.event_id AND w.ref_day=CAST(k.reference_date AS DATE)
          WHERE w.status='complete' AND w.prec_3d_mm IS NOT NULL AND w.tmax_3d_C IS NOT NULL
          ORDER BY k.horizon_days, k.event_id, k.reference_date
        ) TO '{sql_path(brazil_path)}' (FORMAT PARQUET, COMPRESSION ZSTD)"""
    )
    matopiba_path = args.output / "test_matopiba_common_keys.parquet"
    con.execute(
        f"""COPY (
          SELECT k.event_id, CAST(k.reference_date AS TIMESTAMP) reference_date,
                 k.horizon_days, 'test' AS partition,
                 'matopiba_common_test' AS evaluation_population,
                 'MATOPIBA_selected_event' AS territory_stratum
          FROM {matopiba_locked} k JOIN weather w
            ON w.event_id=k.event_id AND w.ref_day=CAST(k.reference_date AS DATE)
          WHERE w.status='complete' AND w.prec_3d_mm IS NOT NULL AND w.tmax_3d_C IS NOT NULL
          ORDER BY k.horizon_days, k.event_id, k.reference_date
        ) TO '{sql_path(matopiba_path)}' (FORMAT PARQUET, COMPRESSION ZSTD)"""
    )

    counts = con.execute(
        f"""SELECT 'development' AS dataset, horizon_days, partition, cohort, count(*) AS rows
             FROM read_parquet('{sql_path(dev_path)}') GROUP BY 1,2,3,4
           UNION ALL
           SELECT 'test_brazil', horizon_days, partition, territory_stratum, count(*)
             FROM read_parquet('{sql_path(brazil_path)}') GROUP BY 1,2,3,4
           UNION ALL
           SELECT 'test_matopiba', horizon_days, partition, territory_stratum, count(*)
             FROM read_parquet('{sql_path(matopiba_path)}') GROUP BY 1,2,3,4
           ORDER BY 1,2,3,4"""
    ).fetchall()
    expected = {
        (1, "train", "matopiba_release"): 11742,
        (1, "train", "other_brazil_selected"): 18730,
        (1, "validation", "matopiba_release"): 6312,
        (1, "validation", "other_brazil_selected"): 14074,
        (3, "train", "matopiba_release"): 6993,
        (3, "train", "other_brazil_selected"): 10612,
        (3, "validation", "matopiba_release"): 3033,
        (3, "validation", "other_brazil_selected"): 7514,
        (1, "test", "MATOPIBA_selected_event"): 12752,
        (1, "test", "other_Brazil_selected_event"): 42857,
        (3, "test", "MATOPIBA_selected_event"): 7306,
        (3, "test", "other_Brazil_selected_event"): 26528,
    }
    actual: dict[tuple[int, str, str], int] = {}
    for dataset, horizon, partition, cohort, row_count in counts:
        if dataset == "development":
            actual[(horizon, partition, cohort)] = row_count
        elif dataset == "test_brazil":
            actual[(horizon, partition, cohort)] = row_count
    if actual != expected:
        raise SystemExit(f"QA failed: common-key counts differ from audited expectations: {actual}")

    artifacts = [dev_path, brazil_path, matopiba_path, funnel_path]
    input_paths = [
        args.weather,
        args.supervised_h1,
        args.supervised_h3,
        args.locked_brazil_test,
        args.locked_matopiba_test,
        args.test_predictions,
        args.matopiba_event_daily,
    ]
    manifest: dict[str, Any] = {
        "protocol": "M1 common A/B keys; no models fitted",
        "history_cohort": "C2: prior_observation_count >= 1",
        "development_rule": (
            "evaluable AND finite six historical predictors AND complete corrected meteo; "
            "preserve train/validation partition and horizon"
        ),
        "test_rule": (
            "preserve benchmark locked test keys and retain only complete corrected meteo; "
            "MATOPIBA keys must be a subset of Brazil keys"
        ),
        "temporal_support": (
            "source item labels t-3, t-2, t-1. SAMeT labels civil days; sampled MERGE items "
            "end at 12Z on label date and cover the preceding 24h. Thus the two products have "
            "overlapping but non-identical temporal support; neither uses item t. This limitation "
            "is documented, not a claim of operational availability or scientific equivalence."
        ),
        "floating_missingness_policy": (
            "no imputation; incomplete meteorology excluded from common A/B keys"
        ),
        "inputs": {str(path): sha256(path) for path in input_paths},
        "script_sha256": sha256(Path(__file__)),
        "expected_development_and_brazil_test_counts": {
            f"h{h}:{part}:{cohort}": n for (h, part, cohort), n in expected.items()
        },
        "artifact_counts": [
            {
                "dataset": dataset,
                "horizon_days": horizon,
                "partition": partition,
                "cohort_or_stratum": cohort,
                "rows": row_count,
            }
            for dataset, horizon, partition, cohort, row_count in counts
        ],
        "artifacts": {path.name: sha256(path) for path in artifacts},
    }
    manifest_path = args.output / "frozen_keys_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
