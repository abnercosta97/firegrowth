#!/usr/bin/env python3
"""Compare corrected M1 output and produce population/retention funnels."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import duckdb


def sql_path(path: Path) -> str:
    return str(path).replace("'", "''")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--corrected", type=Path, required=True)
    parser.add_argument("--matopiba-event-daily", type=Path, required=True)
    parser.add_argument("--supervised-h1", type=Path, required=True)
    parser.add_argument("--supervised-h3", type=Path, required=True)
    parser.add_argument("--locked-brazil-test", type=Path, required=True)
    parser.add_argument("--locked-matopiba-test", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        parser.error(f"output directory must be empty: {args.output}")
    con = duckdb.connect()
    old = f"read_parquet('{sql_path(args.previous)}')"
    new = f"read_parquet('{sql_path(args.corrected)}')"
    region = f"read_parquet('{sql_path(args.matopiba_event_daily)}')"
    con.execute(
        f"CREATE VIEW old_weather AS SELECT *, CAST(reference_date AS DATE) AS ref_day FROM {old}"
    )
    con.execute(
        f"CREATE VIEW new_weather AS SELECT *, CAST(reference_date AS DATE) AS ref_day FROM {new}"
    )

    key_audit = con.execute(
        """SELECT count(*) FILTER (WHERE o.event_id IS NULL) AS only_corrected,
                  count(*) FILTER (WHERE n.event_id IS NULL) AS only_previous,
                  count(*) FILTER (WHERE o.event_id IS NOT NULL AND n.event_id IS NOT NULL)
                      AS common_keys,
                  count(*) FILTER (WHERE o.event_id IS NOT NULL AND n.event_id IS NOT NULL
                                   AND o.geometry_sha256<>n.geometry_sha256)
                      AS geometry_hash_changes
           FROM old_weather o FULL OUTER JOIN new_weather n
             ON o.event_id=n.event_id AND o.ref_day=n.ref_day"""
    ).fetchone()
    if key_audit[0] or key_audit[1]:
        raise SystemExit(f"Key set changed between runs: {key_audit}")

    transition_path = args.output / "status_transitions.csv"
    con.execute(
        f"""COPY (
            SELECT o.status AS previous_status, n.status AS corrected_status, count(*) AS rows
            FROM old_weather o JOIN new_weather n USING(event_id, ref_day)
            GROUP BY 1,2 ORDER BY 1,2
        ) TO '{sql_path(transition_path)}' (HEADER, DELIMITER ',')"""
    )
    changed_rows_path = args.output / "changed_reference_rows.csv"
    con.execute(
        f"""COPY (
            SELECT o.event_id, o.ref_day AS reference_date,
                   o.status AS previous_status, n.status AS corrected_status,
                   o.prec_3d_mm AS previous_prec_3d_mm,
                   n.prec_3d_mm AS corrected_prec_3d_mm,
                   o.tmax_3d_C AS previous_tmax_3d_C,
                   n.tmax_3d_C AS corrected_tmax_3d_C,
                   o.prec_coverage_min AS previous_prec_coverage_min,
                   n.prec_coverage_min AS corrected_prec_coverage_min,
                   o.tmax_coverage_min AS previous_tmax_coverage_min,
                   n.tmax_coverage_min AS corrected_tmax_coverage_min,
                   o.exclusion_reason AS previous_exclusion_reason,
                   n.exclusion_reason AS corrected_exclusion_reason
            FROM old_weather o JOIN new_weather n USING(event_id, ref_day)
            WHERE o.status IS DISTINCT FROM n.status
               OR (o.prec_3d_mm IS NULL) IS DISTINCT FROM (n.prec_3d_mm IS NULL)
               OR (o.prec_3d_mm IS NOT NULL AND n.prec_3d_mm IS NOT NULL
                   AND abs(o.prec_3d_mm-n.prec_3d_mm)>1e-9)
               OR (o.tmax_3d_C IS NULL) IS DISTINCT FROM (n.tmax_3d_C IS NULL)
               OR (o.tmax_3d_C IS NOT NULL AND n.tmax_3d_C IS NOT NULL
                   AND abs(o.tmax_3d_C-n.tmax_3d_C)>1e-9)
               OR abs(o.prec_coverage_min-n.prec_coverage_min)>1e-9
               OR abs(o.tmax_coverage_min-n.tmax_coverage_min)>1e-9
            ORDER BY o.ref_day, o.event_id
        ) TO '{sql_path(changed_rows_path)}' (HEADER, DELIMITER ',')"""
    )
    monthly_path = args.output / "retention_by_month_and_cohort.csv"
    con.execute(f"""COPY (
        SELECT strftime('%Y-%m', n.ref_day) AS month,
               CASE WHEN EXISTS (SELECT 1 FROM {region} r WHERE r.event_id=n.event_id)
                    THEN 'matopiba_release' ELSE 'other_brazil_selected' END AS cohort,
               count(*) AS reference_count,
               count(DISTINCT n.event_id) AS events,
               count(*) FILTER (WHERE n.prec_3d_mm IS NOT NULL) AS precipitation_available,
               count(*) FILTER (WHERE n.tmax_3d_C IS NOT NULL) AS tmax_available,
               count(*) FILTER (WHERE n.prec_3d_mm IS NOT NULL AND n.tmax_3d_C IS NOT NULL)
                   AS common_meteo_complete,
               count(*) FILTER (WHERE n.status='incomplete') AS incomplete
        FROM new_weather n GROUP BY 1,2 ORDER BY 1,2
    ) TO '{sql_path(monthly_path)}' (HEADER, DELIMITER ',')""")

    supervised_path = args.output / "eligible_train_validation_funnel.csv"
    con.execute(f"""COPY (
        SELECT f.horizon_days, f.partition,
               CASE WHEN EXISTS (SELECT 1 FROM {region} r WHERE r.event_id=f.event_id)
                    THEN 'matopiba_release' ELSE 'other_brazil_selected' END AS cohort,
               count(*) AS references_in_partition,
               count(DISTINCT f.event_id) AS events,
               count(*) FILTER (WHERE f.history_cohort_eligible)
                   AS c2_history_eligible,
               count(*) FILTER (WHERE f.target_evaluable)
                   AS target_evaluable,
               count(*) FILTER (WHERE f.evaluable) AS c2_target_evaluable,
               count(*) FILTER (WHERE f.evaluable AND w.event_id IS NOT NULL)
                   AS c2_target_with_weather_key,
               count(*) FILTER (WHERE f.evaluable AND w.prec_3d_mm IS NOT NULL)
                   AS c2_target_with_precipitation,
               count(*) FILTER (WHERE f.evaluable AND w.tmax_3d_C IS NOT NULL)
                   AS c2_target_with_tmax,
               count(*) FILTER (WHERE f.evaluable AND w.prec_3d_mm IS NOT NULL
                                      AND w.tmax_3d_C IS NOT NULL)
                   AS c2_target_with_common_meteo,
               count(*) FILTER (WHERE f.evaluable AND w.event_id IS NULL)
                   AS c2_target_missing_weather_key
        FROM (
           SELECT 1 AS horizon_days, event_id, CAST(reference_date AS DATE) AS ref_day,
                  partition, eligible, history_cohort_eligible, target_evaluable, evaluable
           FROM read_parquet('{sql_path(args.supervised_h1)}')
           UNION ALL
           SELECT 3 AS horizon_days, event_id, CAST(reference_date AS DATE) AS ref_day,
                  partition, eligible, history_cohort_eligible, target_evaluable, evaluable
           FROM read_parquet('{sql_path(args.supervised_h3)}')
        ) f LEFT JOIN new_weather w ON w.event_id=f.event_id AND w.ref_day=f.ref_day
        GROUP BY 1,2,3 ORDER BY 1,2,3
    ) TO '{sql_path(supervised_path)}' (HEADER, DELIMITER ',')""")

    locked_path = args.output / "locked_test_weather_funnel.csv"
    con.execute(f"""COPY (
        WITH locked AS (
          SELECT 'brazil_locked_test' AS population, event_id,
                 CAST(reference_date AS DATE) AS ref_day, horizon_days
          FROM read_parquet('{sql_path(args.locked_brazil_test)}')
          UNION ALL
          SELECT 'matopiba_common_locked_test' AS population, event_id,
                 CAST(reference_date AS DATE) AS ref_day, horizon_days
          FROM read_parquet('{sql_path(args.locked_matopiba_test)}')
        )
        SELECT k.horizon_days, k.population,
               CASE WHEN EXISTS (SELECT 1 FROM {region} r WHERE r.event_id=k.event_id)
                    THEN 'matopiba_release' ELSE 'other_brazil_selected' END AS cohort,
               count(*) AS locked_test_references,
               count(DISTINCT k.event_id) AS events,
               count(*) FILTER (WHERE w.prec_3d_mm IS NOT NULL) AS with_precipitation,
               count(*) FILTER (WHERE w.tmax_3d_C IS NOT NULL) AS with_tmax,
               count(*) FILTER (WHERE w.prec_3d_mm IS NOT NULL AND w.tmax_3d_C IS NOT NULL)
                   AS common_meteo
        FROM locked k
        LEFT JOIN new_weather w ON w.event_id=k.event_id
                               AND w.ref_day=k.ref_day
        GROUP BY 1,2,3 ORDER BY 1,2,3
    ) TO '{sql_path(locked_path)}' (HEADER, DELIMITER ',')""")

    changes = con.execute(
        """SELECT count(*) FILTER (WHERE o.status<>n.status) AS status_changed,
                  count(*) FILTER (WHERE (o.prec_3d_mm IS NULL)
                                           IS DISTINCT FROM (n.prec_3d_mm IS NULL))
                      AS precip_availability_changed,
                  count(*) FILTER (WHERE o.prec_3d_mm IS NOT NULL AND n.prec_3d_mm IS NOT NULL
                                           AND abs(o.prec_3d_mm-n.prec_3d_mm)>1e-9)
                      AS precip_values_changed_over_1e_9,
                  count(*) FILTER (WHERE (o.tmax_3d_C IS NULL)
                                           IS DISTINCT FROM (n.tmax_3d_C IS NULL))
                      AS tmax_availability_changed,
                  count(*) FILTER (WHERE o.tmax_3d_C IS NOT NULL AND n.tmax_3d_C IS NOT NULL
                                           AND abs(o.tmax_3d_C-n.tmax_3d_C)>1e-9)
                      AS tmax_values_changed_over_1e_9,
                  max(abs(o.prec_coverage_min-n.prec_coverage_min))
                      AS max_precip_min_coverage_delta,
                  max(abs(o.tmax_coverage_min-n.tmax_coverage_min)) AS max_tmax_min_coverage_delta,
                  count(*) FILTER (WHERE n.status='complete' AND o.status='incomplete')
                      AS gained_complete,
                  count(*) FILTER (WHERE n.status='incomplete' AND o.status='complete')
                      AS lost_complete
           FROM old_weather o JOIN new_weather n USING(event_id, ref_day)"""
    ).fetchone()
    totals = con.execute(
        """SELECT count(*), count(DISTINCT (event_id,ref_day)),
                  count(*) FILTER (WHERE status='complete'),
                  count(*) FILTER (WHERE status='incomplete') FROM new_weather"""
    ).fetchone()
    report = {
        "previous_parquet_sha256": sha256(args.previous),
        "corrected_parquet_sha256": sha256(args.corrected),
        "inputs": {
            "matopiba_event_daily_sha256": sha256(args.matopiba_event_daily),
            "supervised_h1_sha256": sha256(args.supervised_h1),
            "supervised_h3_sha256": sha256(args.supervised_h3),
            "locked_brazil_test_sha256": sha256(args.locked_brazil_test),
            "locked_matopiba_test_sha256": sha256(args.locked_matopiba_test),
        },
        "corrected_rows": totals[0],
        "corrected_unique_keys": totals[1],
        "corrected_complete": totals[2],
        "corrected_incomplete": totals[3],
        "key_audit_only_corrected_only_previous_common_geometry_hash_changes": key_audit,
        "changes": changes,
        "artifacts": {
            "status_transitions": {"path": transition_path.name, "sha256": sha256(transition_path)},
            "changed_reference_rows": {
                "path": changed_rows_path.name,
                "sha256": sha256(changed_rows_path),
            },
            "monthly_cohort_funnel": {"path": monthly_path.name, "sha256": sha256(monthly_path)},
            "eligible_train_validation_funnel": {
                "path": supervised_path.name,
                "sha256": sha256(supervised_path),
            },
            "locked_test_funnel": {"path": locked_path.name, "sha256": sha256(locked_path)},
        },
    }
    report_path = args.output / "comparison_manifest.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
