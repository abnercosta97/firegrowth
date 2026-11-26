"""Avaliação controlada das execuções do benchmark observacional."""

from __future__ import annotations

import hashlib
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from .metrics import regression_metrics

KEY_COLUMNS = ["event_id", "reference_date", "horizon_days", "partition", "model"]
MEMBERSHIP_COLUMNS = [
    "event_id",
    "reference_date",
    "horizon_days",
    "partition",
    "eligible",
    "evaluable",
    "target_observed",
    "target_coverage_state",
    "primary_exclusion_reason",
]


def _read_parquet(path: Path) -> pd.DataFrame:
    import duckdb

    return (
        duckdb.connect(database=":memory:")
        .execute("SELECT * FROM read_parquet(?)", [str(path)])
        .fetchdf()
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _bootstrap_ci(values: np.ndarray, seed: int, replicates: int) -> tuple[float, float]:
    if values.size == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    samples = [rng.choice(values, values.size, replace=True).mean() for _ in range(replicates)]
    return tuple(float(value) for value in np.quantile(samples, [0.025, 0.975]))


def _prediction_metrics(predictions: pd.DataFrame, weighting: str) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    group_columns = ["horizon_days", "partition", "model"]
    if weighting == "row":
        grouped = predictions.groupby(group_columns, dropna=False)
        for keys, frame in grouped:
            values = regression_metrics(
                frame["observed_growth_ha_day"].to_numpy(float),
                frame["predicted_growth_ha_day"].to_numpy(float),
            )
            rows.append(dict(zip(group_columns, keys, strict=True), weighting=weighting, **values))
    else:
        work = predictions.copy()
        work["error"] = work["predicted_growth_ha_day"] - work["observed_growth_ha_day"]
        work["absolute_error"] = work["error"].abs()
        work["squared_error"] = work["error"] ** 2
        event_values = work.groupby([*group_columns, "event_id"], dropna=False).agg(
            error=("error", "mean"),
            absolute_error=("absolute_error", "mean"),
            squared_error=("squared_error", "mean"),
        )
        for keys, frame in event_values.groupby(group_columns, dropna=False):
            rows.append(
                dict(
                    zip(group_columns, keys, strict=True),
                    weighting=weighting,
                    mae=float(frame["absolute_error"].mean()),
                    rmse=float(np.sqrt(frame["squared_error"].mean())),
                    bias=float(frame["error"].mean()),
                    n=float(len(frame)),
                )
            )
    return pd.DataFrame(rows)


def _paired_comparisons(predictions: pd.DataFrame, seed: int, replicates: int) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    work = predictions.copy()
    work["absolute_error"] = (
        work["predicted_growth_ha_day"] - work["observed_growth_ha_day"]
    ).abs()
    event_mae = work.groupby(["horizon_days", "partition", "event_id", "model"], dropna=False)[
        "absolute_error"
    ].mean()
    for (horizon, partition), frame in event_mae.groupby(level=[0, 1]):
        wide = frame.droplevel([0, 1]).unstack("model").dropna(axis=0, how="any")
        for model_a, model_b in combinations(sorted(wide.columns), 2):
            differences = (wide[model_a] - wide[model_b]).to_numpy(float)
            lower, upper = _bootstrap_ci(differences, seed, replicates)
            rows.append(
                {
                    "horizon_days": horizon,
                    "partition": partition,
                    "model_a": model_a,
                    "model_b": model_b,
                    "hypothesis": "MAE(model_a) - MAE(model_b)",
                    "events": int(len(differences)),
                    "paired_mae_difference": float(differences.mean())
                    if len(differences)
                    else float("nan"),
                    "ci_low": lower,
                    "ci_high": upper,
                    "bootstrap_seed": seed,
                    "bootstrap_replicates": replicates,
                }
            )
    return pd.DataFrame(rows)


def _funnel(benchmark: Path, partitions: list[str], cohort: str) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for path in sorted(benchmark.glob("supervised_h*.parquet")):
        frame = _read_parquet(path)
        horizon = int(path.stem.removeprefix("supervised_h"))
        frame = frame.loc[frame["partition"].isin(partitions)]
        if cohort == "C2":
            history = frame["prior_observation_count"].ge(1)
        elif cohort == "C3":
            history = frame["prior_observation_count"].ge(2)
        elif cohort == "C4":
            history = frame["gap_days"].eq(1)
        else:
            raise ValueError(f"unsupported history cohort in manifest: {cohort}")
        target = frame["target_evaluable"].fillna(False)
        stages = [
            ("flow", "references_in_evaluated_partitions", frame.index == frame.index),
            ("flow", "history_cohort_eligible", history),
            ("flow", "exact_front_target", history & target),
            ("flow", "common_evaluable", frame["evaluable"].fillna(False)),
            (
                "diagnostic",
                "bundle_endpoint_flags_available",
                history
                & target
                & frame["reference_covered"].fillna(False)
                & frame["target_covered"].fillna(False),
            ),
        ]
        for kind, stage, mask in stages:
            selected = frame.loc[mask]
            rows.append(
                {
                    "horizon_days": horizon,
                    "kind": kind,
                    "stage": stage,
                    "rows": int(len(selected)),
                    "events": int(selected["event_id"].nunique()),
                }
            )
        for partition, selected in frame.groupby("partition", dropna=False):
            rows.append(
                {
                    "horizon_days": horizon,
                    "kind": "partition_count",
                    "stage": f"partition:{partition}",
                    "rows": int(len(selected)),
                    "events": int(selected["event_id"].nunique()),
                }
            )
    return pd.DataFrame(rows)


def _compare_predictions(current: pd.DataFrame, reference: pd.DataFrame) -> pd.DataFrame:
    current = current.copy()
    reference = reference.copy()
    for frame in (current, reference):
        frame["reference_date"] = pd.to_datetime(frame["reference_date"]).dt.date
    merged = current.merge(
        reference,
        on=KEY_COLUMNS,
        how="outer",
        suffixes=("_current", "_reference"),
        indicator=True,
        validate="one_to_one",
    )

    def metrics_for(frame: pd.DataFrame, side: str, label: str) -> dict[str, float]:
        if frame.empty:
            return {
                f"{label}_mae": float("nan"),
                f"{label}_rmse": float("nan"),
                f"{label}_bias": float("nan"),
                f"{label}_n": 0.0,
            }
        values = regression_metrics(
            frame[f"observed_growth_ha_day_{side}"].to_numpy(float),
            frame[f"predicted_growth_ha_day_{side}"].to_numpy(float),
        )
        return {f"{label}_{key}": value for key, value in values.items()}

    rows: list[dict[str, object]] = []
    for keys, frame in merged.groupby(["horizon_days", "partition", "model"], dropna=False):
        common = frame.loc[frame["_merge"].eq("both")]
        current_values = common["predicted_growth_ha_day_current"].to_numpy(float)
        reference_values = common["predicted_growth_ha_day_reference"].to_numpy(float)
        current_population = frame.loc[frame["_merge"].ne("right_only")]
        reference_population = frame.loc[frame["_merge"].ne("left_only")]
        row: dict[str, object] = {
            "horizon_days": keys[0],
            "partition": keys[1],
            "model": keys[2],
            "current_rows": int(len(current_population)),
            "reference_rows": int(len(reference_population)),
            "common_rows": int(len(common)),
            "current_only_rows": int(frame["_merge"].eq("left_only").sum()),
            "reference_only_rows": int(frame["_merge"].eq("right_only").sum()),
            "max_absolute_prediction_difference": float(
                np.max(np.abs(current_values - reference_values))
            )
            if len(common)
            else float("nan"),
        }
        row.update(metrics_for(current_population, "current", "current"))
        row.update(metrics_for(reference_population, "reference", "reference"))
        row.update(metrics_for(common, "current", "common_current"))
        row.update(metrics_for(common, "reference", "common_reference"))
        row["common_mae_difference_current_minus_reference"] = (
            row["common_current_mae"] - row["common_reference_mae"]
        )
        row["common_rmse_difference_current_minus_reference"] = (
            row["common_current_rmse"] - row["common_reference_rmse"]
        )
        row["common_bias_difference_current_minus_reference"] = (
            row["common_current_bias"] - row["common_reference_bias"]
        )
        rows.append(row)
    return pd.DataFrame(rows)


def _compare_membership(current_root: Path, reference_root: Path) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for current_path in sorted(current_root.glob("supervised_h*.parquet")):
        horizon = current_path.stem.removeprefix("supervised_h")
        reference_path = reference_root / current_path.name
        if not reference_path.exists():
            continue
        current = _read_parquet(current_path)[MEMBERSHIP_COLUMNS].copy()
        reference = _read_parquet(reference_path)[MEMBERSHIP_COLUMNS].copy()
        for frame in (current, reference):
            frame["reference_date"] = pd.to_datetime(frame["reference_date"]).dt.date
        merged = current.merge(
            reference,
            on=["event_id", "reference_date", "horizon_days"],
            how="outer",
            suffixes=("_current", "_reference"),
            indicator=True,
            validate="one_to_one",
        )
        flag_columns = [
            column
            for column in MEMBERSHIP_COLUMNS
            if column not in {"event_id", "reference_date", "horizon_days"}
        ]
        mismatch = merged["_merge"].ne("both")
        for column in flag_columns:
            mismatch |= (
                merged[f"{column}_current"]
                .fillna("<NA>")
                .ne(merged[f"{column}_reference"].fillna("<NA>"))
            )
        rows.append(
            {
                "horizon_days": int(horizon),
                "current_rows": int(len(current)),
                "reference_rows": int(len(reference)),
                "common_keys": int(merged["_merge"].eq("both").sum()),
                "membership_mismatches": int(mismatch.sum()),
            }
        )
    return pd.DataFrame(rows)


def _large_event_sensitivity(predictions: pd.DataFrame) -> pd.DataFrame:
    work = predictions.copy()
    work["target_magnitude"] = work["observed_growth_ha_day"].abs()
    event_size = work.groupby(["horizon_days", "partition", "event_id"])["target_magnitude"].mean()
    rows: list[dict[str, object]] = []
    for (horizon, partition), sizes in event_size.groupby(level=[0, 1]):
        threshold = float(sizes.quantile(0.99)) if len(sizes) else float("nan")
        selected_events = set(sizes[sizes.ge(threshold)].index.get_level_values("event_id"))
        subset = work.loc[
            work["horizon_days"].eq(horizon)
            & work["partition"].eq(partition)
            & work["event_id"].isin(selected_events)
        ]
        rest = work.loc[
            work["horizon_days"].eq(horizon)
            & work["partition"].eq(partition)
            & ~work["event_id"].isin(selected_events)
        ]
        for cohort, frame in (("top_1_percent", subset), ("remaining", rest)):
            for model, model_frame in frame.groupby("model"):
                metrics = regression_metrics(
                    model_frame["observed_growth_ha_day"].to_numpy(float),
                    model_frame["predicted_growth_ha_day"].to_numpy(float),
                )
                rows.append(
                    {
                        "horizon_days": horizon,
                        "partition": partition,
                        "cohort": cohort,
                        "model": model,
                        "threshold_target_magnitude": threshold,
                        "events": int(model_frame["event_id"].nunique()),
                        **metrics,
                    }
                )
    return pd.DataFrame(rows)


def run_controlled_evaluation(
    benchmark_root: str | Path,
    report_root: str | Path,
    reference_root: str | Path | None = None,
    seed: int = 42,
    replicates: int = 1000,
) -> dict[str, object]:
    """Write reproducible F4 metrics, funnels and population comparisons."""
    benchmark = Path(benchmark_root)
    report = Path(report_root)
    if report.exists() and any(report.iterdir()):
        raise FileExistsError("use a new empty evaluation directory")
    report.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((benchmark / "manifest.json").read_text(encoding="utf-8"))
    predictions = _read_parquet(benchmark / "predictions.parquet")
    evaluation_partitions = [
        str(value) for value in manifest["configuration"].get("evaluation_partitions", [])
    ]
    history_cohort = str(manifest["configuration"].get("history_cohort", "C2"))
    funnel = _funnel(benchmark, evaluation_partitions, history_cohort)
    row_metrics = _prediction_metrics(predictions, "row")
    event_metrics = _prediction_metrics(predictions, "event")
    paired = _paired_comparisons(predictions, seed, replicates)
    large = _large_event_sensitivity(predictions)
    funnel.to_csv(report / "funnel.csv", index=False)
    row_metrics.to_csv(report / "metrics_row_weighted.csv", index=False)
    event_metrics.to_csv(report / "metrics_event_weighted.csv", index=False)
    paired.to_csv(report / "paired_event_comparisons.csv", index=False)
    large.to_csv(report / "large_event_sensitivity.csv", index=False)

    comparison = pd.DataFrame()
    membership = pd.DataFrame()
    reference_manifest = None
    if reference_root is not None:
        reference = Path(reference_root)
        reference_predictions = _read_parquet(reference / "predictions.parquet")
        comparison = _compare_predictions(predictions, reference_predictions)
        membership = _compare_membership(benchmark, reference)
        comparison.to_csv(report / "population_comparison.csv", index=False)
        membership.to_csv(report / "membership_comparison.csv", index=False)
        reference_manifest = json.loads((reference / "manifest.json").read_text(encoding="utf-8"))

    quality = {
        "benchmark_manifest_sha256": _sha256(benchmark / "manifest.json"),
        "benchmark_protocol": manifest.get("protocol_version"),
        "benchmark_dataset_revision": manifest.get("dataset_revision"),
        "evaluation_partitions": evaluation_partitions,
        "history_cohort": history_cohort,
        "prediction_rows": int(len(predictions)),
        "prediction_events": int(predictions["event_id"].nunique()),
        "funnel_rows": int(len(funnel)),
        "paired_comparison_rows": int(len(paired)),
        "bootstrap_seed": seed,
        "bootstrap_replicates": replicates,
        "reference_manifest_sha256": (
            _sha256(Path(reference_root) / "manifest.json") if reference_root else None
        ),
        "reference_protocol": reference_manifest.get("protocol_version")
        if reference_manifest
        else None,
        "test_year_previously_examined": True,
        "meteorology_included": False,
    }
    (report / "evaluation_quality.json").write_text(
        json.dumps(quality, indent=2, default=str), encoding="utf-8"
    )
    (report / "README.md").write_text(
        "\n".join(
            [
                "# Avaliação controlada F4",
                "",
                "A avaliação usa a execução consolidada e compara modelos nas mesmas "
                "chaves. Métricas por linha e com peso igual por evento são publicadas "
                "separadamente. O funil contém apenas partições avaliadas; contagens "
                "de fluxo são cumulativas, enquanto flags do bundle são um diagnóstico "
                "lateral e não filtram v0.2.3.",
                "",
                f"- Previsões: **{len(predictions):,}**",
                f"- Eventos nas previsões: **{predictions['event_id'].nunique():,}**",
                f"- Bootstrap pareado: **{replicates:,}** réplicas, semente **{seed}**",
                f"- Comparação histórica: **{'sim' if reference_root else 'não'}**",
                "",
                "O bootstrap reamostra eventos e não elimina dependência residual "
                "entre IDs sem linhagem. 2026 foi previamente examinado e não é "
                "tratado como teste intocado. Nenhuma conclusão de superioridade "
                "é baseada apenas em erro pontual.",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return quality
