"""Análise derivada de eventos com múltiplas datas observadas."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .analysis import _read_parquet, _write_csv, build_event_summary
from .data import read_table, validate_release
from .evaluation import (
    _large_event_sensitivity,
    _paired_comparisons,
    _prediction_metrics,
)
from .pipeline import _write_parquet, build_supervised
from .review import _selection_outputs
from .splits import assign_evaluation


def _duration_bin(values: pd.Series) -> pd.Series:
    return pd.cut(
        values,
        bins=[0, 1, 2, 3, 7, 14, 30, 60, 90, np.inf],
        labels=["1", "2", "3", "4–7", "8–14", "15–30", "31–60", "61–90", ">90"],
        include_lowest=True,
    ).astype(str)


def _plots(summary: pd.DataFrame, targets: pd.DataFrame, report: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figures = report / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    for column, filename, title in [
        ("duration_bin", "multiday_duration_bins.png", "Eventos multidiários por duração"),
        ("type_label", "multiday_types.png", "Eventos multidiários por tipo"),
    ]:
        counts = summary[column].value_counts().sort_index()
        fig, ax = plt.subplots(figsize=(8, 4))
        counts.plot(kind="bar", ax=ax)
        ax.set(title=title, xlabel=column, ylabel="Eventos")
        fig.tight_layout()
        fig.savefig(figures / filename, dpi=160)
        plt.close(fig)
    counts = targets.groupby("horizon_days")[
        ["history_target", "history2_target", "consecutive_target"]
    ].sum()
    fig, ax = plt.subplots(figsize=(8, 4))
    counts.plot(kind="bar", ax=ax)
    ax.set(title="Coortes elegíveis por horizonte", xlabel="Horizonte (dias)", ylabel="Referências")
    fig.tight_layout()
    fig.savefig(figures / "multiday_cohort_sizes.png", dpi=160)
    plt.close(fig)


def run_multiday_analysis(
    dataset_root: str | Path, benchmark_root: str | Path, report_root: str | Path
) -> dict[str, object]:
    """Generate the multiday cohort, targets, statistics and figures."""
    root, benchmark, report = Path(dataset_root), Path(benchmark_root), Path(report_root)
    if report.exists() and any(report.iterdir()):
        raise FileExistsError("use a new empty report directory")
    report.mkdir(parents=True, exist_ok=True)
    validation = validate_release(root)
    if not validation["valid"]:
        raise ValueError(validation["errors"])
    events = read_table(root, "events")
    fronts = read_table(root, "fronts")
    sensors = read_table(root, "front_sensors")
    coverage = read_table(root, "coverage")
    event_daily = _read_parquet(benchmark / "event_daily.parquet")
    benchmark_manifest = json.loads((benchmark / "manifest.json").read_text(encoding="utf-8"))
    configuration = benchmark_manifest.get("configuration", {})
    partition_config = configuration.get("partitions", {})
    horizons = configuration.get("horizons_days", [1, 3])
    moving_average_window = int(configuration.get("moving_average_window", 3))
    area_tolerance = float(configuration.get("area_monotonic_tolerance_ha", 1e-6))
    summary = build_event_summary(events, fronts, sensors, event_daily)
    summary["duration_bin"] = _duration_bin(summary["observed_span_days"])
    summary["cohort_multiday"] = summary["observed_days"] >= 2
    multiday_ids = set(summary.loc[summary["cohort_multiday"], "event_id"])
    multiday_summary = summary.loc[summary["cohort_multiday"]].copy()
    multiday_daily = event_daily.loc[event_daily["event_id"].isin(multiday_ids)].copy()
    _write_parquet(multiday_summary, report / "multiday_event_summary.parquet")
    _write_parquet(multiday_daily, report / "multiday_event_daily.parquet")

    target_rows = []
    for horizon in horizons:
        target = build_supervised(
            event_daily,
            coverage,
            int(horizon),
            moving_average_window=moving_average_window,
            area_monotonic_tolerance_ha=area_tolerance,
        )
        target["gap_before_reference_days"] = target["gap_days"]
        # Cohorts describe history at the reference, independently of whether
        # the future target is observable.
        target["history_target"] = target["has_previous_observation"]
        target["history2_target"] = target["history2_available"]
        target["consecutive_target"] = target["consecutive_history"]
        target["cohort_multiday_retrospective"] = target["event_id"].isin(multiday_ids)
        target = assign_evaluation(
            target,
            train_end=str(partition_config.get("train_end", "2025-09-30")),
            validation_end=str(partition_config.get("validation_end", "2025-12-31")),
            purge_scope=str(partition_config.get("purge_scope", "group")),
        )
        target_rows.append(target)
    targets = pd.concat(target_rows, ignore_index=True)
    _write_parquet(targets, report / "multiday_growth_targets.parquet")
    membership_columns = [
        "event_id",
        "reference_date",
        "horizon_days",
        "observed_days_at_reference",
        "partition",
        "prior_observation_count",
        "gap_before_reference_days",
        "future_observation_date",
        "target_end_expected",
        "target_observed",
        "target_increment_ha",
        "history_target",
        "history2_target",
        "consecutive_target",
        "cohort_multiday_retrospective",
        "eligible_history_at_reference",
        "history2_available",
        "consecutive_history",
        "eligible",
        "evaluable",
        "reference_coverage_state",
        "target_coverage_state",
        "group_crosses_partition",
        "target_crosses_partition",
        "primary_exclusion_reason",
        "eligibility_reason",
    ]
    _write_parquet(targets[membership_columns], report / "cohort_membership.parquet")

    _write_csv(
        multiday_summary.groupby(["type_code", "type_label"], dropna=False)
        .agg(
            events=("event_id", "nunique"),
            mean_duration_days=("observed_span_days", "mean"),
            median_duration_days=("observed_span_days", "median"),
            mean_fronts=("front_count", "mean"),
            median_fronts=("front_count", "median"),
            median_initial_area_ha=("initial_area_ha", "median"),
            median_final_area_ha=("final_area_ha", "median"),
            n_valid_growth=("n_valid_growth", "sum"),
        )
        .reset_index(),
        report / "multiday_type_statistics.csv",
    )
    _write_csv(
        multiday_summary.groupby("duration_bin", dropna=False)
        .agg(
            events=("event_id", "nunique"),
            mean_duration_days=("observed_span_days", "mean"),
            median_duration_days=("observed_span_days", "median"),
            mean_fronts=("front_count", "mean"),
            median_final_area_ha=("final_area_ha", "median"),
        )
        .reset_index(),
        report / "multiday_duration_statistics.csv",
    )
    _write_csv(
        multiday_summary.groupby(["type_label", "duration_bin"], dropna=False)
        .size()
        .rename("events")
        .reset_index(),
        report / "multiday_type_duration_statistics.csv",
    )
    _write_csv(
        targets.groupby(["horizon_days", "partition"])
        .agg(
            references=("event_id", "size"),
            events=("event_id", "nunique"),
            history_target=("history_target", "sum"),
            history2_target=("history2_target", "sum"),
            consecutive_target=("consecutive_target", "sum"),
        )
        .reset_index(),
        report / "multiday_partition_statistics.csv",
    )
    _write_csv(
        multiday_summary.groupby("max_gap_days", dropna=False)
        .size()
        .rename("events")
        .reset_index(),
        report / "multiday_gap_statistics.csv",
    )
    _plots(multiday_summary, targets, report)
    quality = {
        "dataset_revision": benchmark_manifest.get("dataset_revision"),
        "dataset_commit": benchmark_manifest.get("dataset_commit"),
        "benchmark_manifest_sha256": hashlib.sha256(
            (benchmark / "manifest.json").read_bytes()
        ).hexdigest(),
        "all_events": int(len(summary)),
        "multiday_events": int(len(multiday_summary)),
        "single_observation_events": int((summary["observed_days"] == 1).sum()),
        "multiday_fraction": float(len(multiday_summary) / len(summary)),
        "event_daily_rows_multiday": int(len(multiday_daily)),
        "meteorology_included": False,
        "selection_rule": "observed_days >= 2; derived from fronts, not final duration",
        "benchmark_configuration": configuration,
    }
    (report / "multiday_quality_report.json").write_text(
        json.dumps(quality, indent=2, default=str), encoding="utf-8"
    )
    (report / "README.md").write_text(
        "\n".join(
            [
                "# Análise da coorte multidiária",
                "",
                "Coorte retrospectiva com pelo menos duas datas observadas, derivada das frentes.",
                "",
                f"- Eventos totais: **{quality['all_events']:,}**",
                f"- Eventos multidiários: **{quality['multiday_events']:,}**",
                f"- Fração multidiária: **{quality['multiday_fraction']:.2%}**",
                f"- Eventos de uma observação: **{quality['single_observation_events']:,}**",
                "",
                "A análise não inclui meteorologia e não altera a revisão observacional v1.0.0.",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return quality


def _file_hashes(root: Path) -> dict[str, str]:
    return {
        str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.name != "review_manifest.json"
    }


def run_multiday_gt1_sensitivity(
    benchmark_root: str | Path,
    source_review_root: str | Path,
    report_root: str | Path,
    seed: int = 42,
    bootstrap_replicates: int = 1000,
) -> dict[str, object]:
    """Reproduce the >1 observed-day sensitivity without changing the benchmark.

    This is deliberately a derived report: the benchmark remains the source of
    truth, and the retrospective cohort is applied only to its supervised rows
    and predictions.  Keeping this operation in the package prevents the
    previous ad-hoc report from silently changing metric columns or joins.
    """
    benchmark = Path(benchmark_root)
    source_review = Path(source_review_root)
    report = Path(report_root)
    if report.exists() and any(report.iterdir()):
        raise FileExistsError("use a new empty sensitivity directory")
    report.mkdir(parents=True, exist_ok=True)

    benchmark_manifest = json.loads(
        (benchmark / "manifest.json").read_text(encoding="utf-8")
    )
    event_profiles = _read_parquet(source_review / "event_profiles.parquet")
    multiday_ids = set(
        event_profiles.loc[
            pd.to_numeric(event_profiles["observed_days"], errors="coerce").gt(1),
            "event_id",
        ].astype(str)
    )

    supervised_parts = [
        _read_parquet(path) for path in sorted(benchmark.glob("supervised_h*.parquet"))
    ]
    supervised = pd.concat(supervised_parts, ignore_index=True)
    supervised_gt1 = supervised.loc[
        supervised["event_id"].astype(str).isin(multiday_ids)
    ].copy()
    independent_parts: list[pd.DataFrame] = []
    funnel_parts: list[pd.DataFrame] = []
    retention_parts: list[pd.DataFrame] = []
    for _, horizon_frame in supervised_gt1.groupby("horizon_days", sort=True):
        independent, funnel, retention = _selection_outputs(horizon_frame)
        independent_parts.append(independent)
        funnel_parts.append(funnel)
        retention_parts.append(retention)

    independent = pd.concat(independent_parts, ignore_index=True)
    funnel = pd.concat(funnel_parts, ignore_index=True)
    retention = pd.concat(retention_parts, ignore_index=True)
    _write_csv(independent, report / "multiday_gt1_independent_counts.csv")
    _write_csv(funnel, report / "multiday_gt1_cumulative_funnel.csv")
    _write_csv(retention, report / "multiday_gt1_retention_by_stratum.csv")

    exclusions = (
        supervised_gt1.groupby(["horizon_days", "primary_exclusion_reason"], dropna=False)
        .agg(references=("event_id", "size"), events=("event_id", "nunique"))
        .reset_index()
    )
    _write_csv(exclusions, report / "multiday_gt1_exclusion_reasons.csv")

    predictions = _read_parquet(benchmark / "predictions.parquet")
    predictions_gt1 = predictions.loc[
        predictions["event_id"].astype(str).isin(multiday_ids)
    ].copy()
    for weighting, filename in (
        ("row", "multiday_gt1_baseline_metrics_row_weighted.csv"),
        ("event", "multiday_gt1_baseline_metrics_event_weighted.csv"),
    ):
        _write_csv(_prediction_metrics(predictions_gt1, weighting), report / filename)
    _write_csv(
        _paired_comparisons(predictions_gt1, seed, bootstrap_replicates),
        report / "multiday_gt1_baseline_paired_comparisons.csv",
    )
    _write_csv(
        _large_event_sensitivity(predictions_gt1),
        report / "multiday_gt1_baseline_large_event_sensitivity.csv",
    )

    full_metrics = _prediction_metrics(predictions, "row")
    gt1_metrics = _prediction_metrics(predictions_gt1, "row")
    comparison = full_metrics.merge(
        gt1_metrics,
        on=["horizon_days", "partition", "model", "weighting"],
        how="outer",
        suffixes=("_full", "_multiday_gt1"),
    )
    comparison["mae_difference_multiday_gt1_minus_full"] = (
        comparison["mae_multiday_gt1"] - comparison["mae_full"]
    )
    comparison["rmse_difference_multiday_gt1_minus_full"] = (
        comparison["rmse_multiday_gt1"] - comparison["rmse_full"]
    )
    _write_csv(comparison, report / "multiday_gt1_vs_full_comparison.csv")
    _write_csv(
        event_profiles.loc[event_profiles["event_id"].astype(str).isin(multiday_ids)],
        report / "multiday_gt1_event_profiles.csv",
    )

    final = funnel.loc[funnel["stage"].eq("evaluable")]
    report_lines = [
        "# Análise de sensibilidade — eventos com duração observada > 1 dia",
        "",
        "Execução corrigida e reproduzível. O benchmark F4 não foi alterado.",
        (
            "A coorte é retrospectiva: `observed_days > 1`; não representa duração "
            "física da combustão."
        ),
        "",
        f"- Eventos totais no perfil: **{event_profiles['event_id'].nunique():,}**",
        f"- Eventos multidiários: **{len(multiday_ids):,}**",
        f"- Referências multidiárias: **{len(supervised_gt1):,}**",
        f"- Predições multidiárias: **{len(predictions_gt1):,}**",
        "",
        "## Funil cumulativo",
        "",
    ]
    for row in final.itertuples(index=False):
        report_lines.append(
            f"- Horizonte {row.horizon_days}: **{row.references:,}** referências avaliáveis; "
            f"**{row.events:,}** eventos distintos."
        )
    report_lines += [
        "",
        "A exclusão de eventos com uma única data não altera a população avaliável "
        "quando o benchmark já exige histórico, mas altera o denominador de candidatas.",
        "",
        "## Métricas",
        "",
        "Os arquivos `multiday_gt1_baseline_metrics_*.csv` preservam MAE, RMSE e viés "
        "em colunas distintas. A comparação contra a população completa está em "
        "`multiday_gt1_vs_full_comparison.csv`.",
        "",
        "## Limitações",
        "",
        "- A coorte usa número de datas observadas, não duração física.",
        "- Ausência de redetecção não é crescimento zero.",
        "- O resultado não autoriza extrapolação para eventos sem histórico.",
    ]
    report_file = report / "multiday_gt1_REPORT.md"
    report_file.write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    manifest = {
        "analysis_protocol": "observational-review-v1-multiday-gt1-sensitivity-corrected",
        "source_review": str(source_review),
        "source_review_manifest_sha256": hashlib.sha256(
            (source_review / "review_manifest.json").read_bytes()
        ).hexdigest(),
        "benchmark_manifest_sha256": hashlib.sha256(
            (benchmark / "manifest.json").read_bytes()
        ).hexdigest(),
        "dataset_revision": benchmark_manifest.get("dataset_revision"),
        "dataset_commit": benchmark_manifest.get("dataset_commit"),
        "seed": seed,
        "bootstrap_replicates": bootstrap_replicates,
        "counts": {
            "events_total": int(event_profiles["event_id"].nunique()),
            "events_multiday_gt1": int(len(multiday_ids)),
            "references_multiday_gt1": int(len(supervised_gt1)),
            "predictions_multiday_gt1": int(len(predictions_gt1)),
        },
        "meteorology_included": False,
        "selection_rule": "event_profiles.observed_days > 1",
        "metric_columns_verified": ["mae", "rmse", "bias", "n"],
        "output_hashes": _file_hashes(report),
    }
    (report / "review_manifest.json").write_text(
        json.dumps(manifest, indent=2, default=str), encoding="utf-8"
    )
    return manifest
