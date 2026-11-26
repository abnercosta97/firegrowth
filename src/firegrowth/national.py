"""Análise descritiva nacional, somente leitura e sem exportação de geometrias."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

NATIONAL_QUERY = """
WITH country AS (
    SELECT geom
    FROM descreve_regiao.regiao
    WHERE id_tipo_reg = 0 AND LOWER(nome_regiao) = 'brasil'
), eligible AS (
    SELECT DISTINCT ff.id_evento
    FROM evento_fogo.frente_fogo ff
    CROSS JOIN country c
    WHERE ff.data_frente >= %s::date
      AND ff.data_frente < %s::date
      AND ff.geom IS NOT NULL
      AND ST_Intersects(ff.geom, c.geom)
), fronts AS (
    SELECT ff.id_evento, ff.id_frente, ff.data_frente::date AS observation_date,
           ff.max_frp, ff.qtd_focos, ff.risco_medio,
           ff.max_dias_sem_chuva, ff.media_precipitacao, ff.delta_area
    FROM evento_fogo.frente_fogo ff
    JOIN eligible e ON e.id_evento = ff.id_evento
    WHERE ff.data_frente >= %s::date
      AND ff.data_frente < %s::date
      AND ff.geom IS NOT NULL
), dates AS (
    SELECT DISTINCT id_evento, observation_date
    FROM fronts
), dated AS (
    SELECT id_evento, observation_date,
           LAG(observation_date) OVER (
               PARTITION BY id_evento ORDER BY observation_date
           ) AS previous_date
    FROM dates
), gap_stats AS (
    SELECT id_evento,
           MAX(observation_date - previous_date) AS max_gap_days,
           SUM(CASE WHEN previous_date IS NOT NULL THEN 1 ELSE 0 END) AS intervals
    FROM dated
    GROUP BY id_evento
)
SELECT
    f.id_evento::varchar AS event_id,
    MIN(f.observation_date) AS observed_first_date,
    MAX(f.observation_date) AS observed_last_date,
    COUNT(DISTINCT f.observation_date)::integer AS observed_days,
    COUNT(*)::integer AS front_count_period,
    SUM(COALESCE(f.qtd_focos, 0))::double precision AS focus_count_sum,
    MAX(f.max_frp)::double precision AS front_max_frp,
    AVG(f.max_frp)::double precision AS front_mean_max_frp,
    AVG(f.risco_medio)::double precision AS front_mean_risk,
    MAX(f.max_dias_sem_chuva)::double precision AS front_max_dry_days,
    AVG(f.media_precipitacao)::double precision AS front_mean_precipitation,
    SUM(f.delta_area)::double precision AS original_delta_area_sum,
    g.max_gap_days::integer,
    g.intervals::integer
FROM fronts f
JOIN gap_stats g ON g.id_evento = f.id_evento
GROUP BY f.id_evento, g.max_gap_days, g.intervals
ORDER BY f.id_evento
"""

EVENT_QUERY = """
WITH country AS (
    SELECT geom
    FROM descreve_regiao.regiao
    WHERE id_tipo_reg = 0 AND LOWER(nome_regiao) = 'brasil'
), eligible AS (
    SELECT DISTINCT ff.id_evento
    FROM evento_fogo.frente_fogo ff
    CROSS JOIN country c
    WHERE ff.data_frente >= %s::date
      AND ff.data_frente < %s::date
      AND ff.geom IS NOT NULL
      AND ST_Intersects(ff.geom, c.geom)
)
SELECT
    ef.id_evento::varchar AS event_id,
    COALESCE(etf.id_tipo, ef.id_tipo) AS fire_type_code,
    COALESCE(tf.tipo_nome, 'Indefinido') AS fire_type_label,
    ef.id_status AS status_code,
    COALESCE(se.status_nome, 'Desconhecido') AS status_label,
    ef.data_min::date AS catalog_first_date,
    ef.data_max::date AS catalog_last_date,
    EXTRACT(EPOCH FROM ef.duracao) / 86400.0 AS catalog_duration_value,
    ef.qtd_frente::double precision AS catalog_front_count,
    ef.area_acm::double precision AS catalog_area_ha,
    ef.risco_medio::double precision AS catalog_mean_risk,
    ef.max_frp::double precision AS catalog_max_frp,
    ef.max_dias_sem_chuva::double precision AS catalog_max_dry_days
FROM evento_fogo.evento_fogo ef
JOIN eligible e ON e.id_evento = ef.id_evento
LEFT JOIN LATERAL (
    SELECT etf2.id_tipo
    FROM evento_fogo.evento_tipo_fogo etf2
    WHERE etf2.id_evento = ef.id_evento
    ORDER BY etf2.id_tipo
    LIMIT 1
) etf ON TRUE
LEFT JOIN evento_fogo.tipo_fogo tf
    ON tf.id_tipo = COALESCE(etf.id_tipo, ef.id_tipo)
LEFT JOIN evento_fogo.status_evento se ON se.id_status = ef.id_status
ORDER BY ef.id_evento
"""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _normalize_psycopg2_dsn(dsn: str) -> str:
    """Accept SQLAlchemy URLs from the repository config as psycopg2 DSNs."""
    return dsn.replace("postgresql+psycopg2://", "postgresql://", 1)


def _write_parquet(frame: pd.DataFrame, path: Path) -> None:
    import duckdb

    path.parent.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(database=":memory:") as connection:
        connection.register("frame_to_write", frame)
        connection.execute("COPY frame_to_write TO ? (FORMAT PARQUET)", [str(path)])


def _write_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)


def _numeric_summary(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for column in columns:
        values = (
            pd.to_numeric(frame[column], errors="coerce")
            .replace([np.inf, -np.inf], np.nan)
            .dropna()
        )
        rows.append(
            {
                "metric": column,
                "n_valid": int(values.size),
                "n_missing": int(frame[column].isna().sum()),
                "mean": float(values.mean()) if not values.empty else None,
                "median": float(values.median()) if not values.empty else None,
                "std": float(values.std()) if len(values) > 1 else None,
                "p01": float(values.quantile(0.01)) if not values.empty else None,
                "p05": float(values.quantile(0.05)) if not values.empty else None,
                "p25": float(values.quantile(0.25)) if not values.empty else None,
                "p75": float(values.quantile(0.75)) if not values.empty else None,
                "p90": float(values.quantile(0.90)) if not values.empty else None,
                "p95": float(values.quantile(0.95)) if not values.empty else None,
                "p99": float(values.quantile(0.99)) if not values.empty else None,
                "minimum": float(values.min()) if not values.empty else None,
                "maximum": float(values.max()) if not values.empty else None,
            }
        )
    return pd.DataFrame(rows)


def _duration_distribution(frame: pd.DataFrame) -> pd.DataFrame:
    bins = [0, 1, 2, 3, 7, 14, 30, 60, 90, np.inf]
    labels = ["1", "2", "3", "4–7", "8–14", "15–30", "31–60", "61–90", ">90"]
    outputs = []
    for variable, column in (
        ("observed_span_days", "observed_span_days"),
        ("observed_days", "observed_days"),
        ("catalog_span_days", "catalog_span_days"),
    ):
        categories = pd.cut(frame[column], bins=bins, labels=labels, include_lowest=True)
        counts = categories.value_counts(sort=False, dropna=False)
        table = pd.DataFrame(
            {
                "variable": variable,
                "bin": counts.index.astype(str),
                "events": counts.astype(int).to_numpy(),
            }
        )
        table["percent"] = 100 * table["events"] / len(frame)
        outputs.append(table)
    return pd.concat(outputs, ignore_index=True)


def _wilson_interval(
    successes: int, total: int, z: float = 1.959963984540054
) -> tuple[float, float]:
    if total == 0:
        return float("nan"), float("nan")
    proportion = successes / total
    denominator = 1 + z**2 / total
    centre = (proportion + z**2 / (2 * total)) / denominator
    margin = z * np.sqrt(proportion * (1 - proportion) / total + z**2 / (4 * total**2))
    return (centre - margin / denominator, centre + margin / denominator)


def _association_tests(frame: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    try:
        from scipy.stats import chi2_contingency
    except ImportError:
        return pd.DataFrame(
            columns=["factor", "test", "n", "chi2", "degrees_of_freedom", "p_value"]
        )
    frame = frame.copy()
    frame["multiday"] = frame["observed_days"].gt(1)
    for factor in ("status_label", "fire_type_label"):
        table = pd.crosstab(frame[factor].fillna("Indefinido"), frame["multiday"])
        if table.shape[0] > 1 and table.shape[1] > 1:
            chi2, p_value, dof, _ = chi2_contingency(table, correction=False)
            rows.append(
                {
                    "factor": factor,
                    "test": "chi_square_multiday_association",
                    "n": int(table.to_numpy().sum()),
                    "chi2": float(chi2),
                    "degrees_of_freedom": int(dof),
                    "p_value": float(p_value),
                }
            )
    return pd.DataFrame(rows)


def _git_info() -> dict[str, Any]:
    repository = Path(__file__).resolve().parents[2]
    try:
        commit = subprocess.run(
            ["git", "-C", str(repository), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        return {"available": True, "commit": commit}
    except (OSError, subprocess.CalledProcessError):
        return {"available": False}


def _plots(events: pd.DataFrame, output: Path, seed: int) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figures = output / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    monthly = events.groupby("first_observation_month").size()
    fig, ax = plt.subplots(figsize=(12, 4))
    monthly.plot(kind="bar", ax=ax)
    ax.set(
        title="Eventos selecionados por mês da primeira observação", xlabel="Mês", ylabel="Eventos"
    )
    fig.tight_layout()
    fig.savefig(figures / "events_by_first_observation_month.png", dpi=160)
    plt.close(fig)

    for column, title, filename in (
        ("observed_span_days", "Duração calendário observada", "observed_span_distribution.png"),
        ("observed_days", "Número de datas observadas", "observed_days_distribution.png"),
    ):
        values = events[column].dropna()
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.hist(values, bins=50)
        ax.set(title=title, xlabel="Dias", ylabel="Eventos")
        fig.tight_layout()
        fig.savefig(figures / filename, dpi=160)
        plt.close(fig)

    sample = events.sample(min(80_000, len(events)), random_state=seed)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.hexbin(sample["catalog_span_days"], sample["observed_span_days"], gridsize=45, mincnt=1)
    limit = max(sample["catalog_span_days"].max(), sample["observed_span_days"].max())
    ax.plot([0, limit], [0, limit], color="black", linewidth=1, linestyle="--")
    ax.set(
        title="Duração catalogada versus duração observada",
        xlabel="Catálogo (dias)",
        ylabel="Frentes observadas (dias)",
    )
    fig.tight_layout()
    fig.savefig(figures / "catalog_vs_observed_duration.png", dpi=160)
    plt.close(fig)

    for column, title, filename in (
        ("status_label", "Eventos por status", "events_by_status.png"),
        ("fire_type_label", "Eventos por tipo de fogo", "events_by_fire_type.png"),
    ):
        counts = events[column].fillna("Indefinido").value_counts().sort_values()
        fig, ax = plt.subplots(figsize=(9, max(4, 0.35 * len(counts))))
        counts.plot(kind="barh", ax=ax)
        ax.set(title=title, xlabel="Eventos", ylabel="")
        fig.tight_layout()
        fig.savefig(figures / filename, dpi=160)
        plt.close(fig)


def run_national_analysis(
    dsn: str,
    output_root: str | Path,
    period_start: str = "2025-01-01",
    period_end: str = "2026-11-09",
    seed: int = 42,
) -> dict[str, Any]:
    """Run the national descriptive analysis using read-only SQL queries."""
    import psycopg2

    output = Path(output_root)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("use a new empty national-analysis directory")
    output.mkdir(parents=True, exist_ok=True)
    end_exclusive = (pd.Timestamp(period_end) + pd.Timedelta(days=1)).date().isoformat()
    connection = psycopg2.connect(dsn=_normalize_psycopg2_dsn(dsn), connect_timeout=30)
    try:
        fronts = pd.read_sql_query(
            NATIONAL_QUERY,
            connection,
            params=[period_start, end_exclusive, period_start, end_exclusive],
        )
        events = pd.read_sql_query(
            EVENT_QUERY,
            connection,
            params=[period_start, end_exclusive],
        )
    finally:
        connection.close()

    fronts["observed_first_date"] = pd.to_datetime(fronts["observed_first_date"])
    fronts["observed_last_date"] = pd.to_datetime(fronts["observed_last_date"])
    events["catalog_first_date"] = pd.to_datetime(events["catalog_first_date"])
    events["catalog_last_date"] = pd.to_datetime(events["catalog_last_date"])
    # Preserve every event selected by fronts.  An inner merge would silently
    # discard orphan front references when event metadata is absent.
    events = fronts.merge(events, on="event_id", how="left", validate="one_to_one")
    events["metadata_missing"] = events["catalog_first_date"].isna()
    events["observed_span_days"] = (
        events["observed_last_date"] - events["observed_first_date"]
    ).dt.days + 1
    events["catalog_span_days"] = (
        events["catalog_last_date"] - events["catalog_first_date"]
    ).dt.days + 1
    events["duration_difference_days"] = events["catalog_span_days"] - events["observed_span_days"]
    events["multiday"] = events["observed_days"].gt(1)
    events["status_label"] = events["status_label"].fillna("Metadado ausente")
    events["fire_type_label"] = events["fire_type_label"].fillna("Metadado ausente")
    events["first_observation_month"] = events["observed_first_date"].dt.to_period("M").astype(str)
    events["first_observation_year"] = events["observed_first_date"].dt.year

    _write_parquet(events, output / "national_event_profiles.parquet")
    _write_csv(
        _numeric_summary(
            events,
            [
                "observed_span_days",
                "observed_days",
                "catalog_span_days",
                "duration_difference_days",
                "front_count_period",
                "catalog_front_count",
                "catalog_area_ha",
                "focus_count_sum",
                "front_max_frp",
                "front_mean_risk",
                "front_max_dry_days",
                "front_mean_precipitation",
                "max_gap_days",
            ],
        ),
        output / "summary_statistics.csv",
    )
    _write_csv(_duration_distribution(events), output / "duration_distribution.csv")

    status = (
        events.groupby("status_label", dropna=False)
        .agg(
            events=("event_id", "nunique"),
            multiday_events=("multiday", "sum"),
            median_observed_span_days=("observed_span_days", "median"),
            median_observed_days=("observed_days", "median"),
        )
        .reset_index()
    )
    status["multiday_percent"] = 100 * status["multiday_events"] / status["events"]
    _write_csv(status, output / "status_distribution.csv")
    fire_type = (
        events.groupby(["fire_type_code", "fire_type_label"], dropna=False)
        .agg(
            events=("event_id", "nunique"),
            multiday_events=("multiday", "sum"),
            median_observed_span_days=("observed_span_days", "median"),
            median_observed_days=("observed_days", "median"),
        )
        .reset_index()
    )
    fire_type["multiday_percent"] = 100 * fire_type["multiday_events"] / fire_type["events"]
    _write_csv(fire_type, output / "fire_type_distribution.csv")

    monthly = (
        events.groupby("first_observation_month")
        .agg(
            events=("event_id", "nunique"),
            multiday_events=("multiday", "sum"),
            median_observed_span_days=("observed_span_days", "median"),
            median_observed_days=("observed_days", "median"),
        )
        .reset_index()
    )
    monthly["multiday_percent"] = 100 * monthly["multiday_events"] / monthly["events"]
    _write_csv(monthly, output / "monthly_distribution.csv")
    _write_csv(
        events.groupby("first_observation_year")
        .agg(
            events=("event_id", "nunique"),
            multiday_events=("multiday", "sum"),
            median_observed_span_days=("observed_span_days", "median"),
        )
        .reset_index(),
        output / "annual_distribution.csv",
    )
    _write_csv(
        events.groupby(["observed_span_days", "observed_days"], dropna=False)
        .size()
        .rename("events")
        .reset_index(),
        output / "duration_crosstab.csv",
    )
    _write_csv(_association_tests(events), output / "association_tests.csv")

    multi = int(events["multiday"].sum())
    low, high = _wilson_interval(multi, len(events))
    quality = pd.DataFrame(
        [
            {"check": "event_profiles_nonempty", "passed": len(events) > 0, "value": len(events)},
            {
                "check": "event_ids_unique",
                "passed": not events["event_id"].duplicated().any(),
                "value": int(events["event_id"].nunique()),
            },
            {
                "check": "observed_days_positive",
                "passed": bool(events["observed_days"].gt(0).all()),
                "value": int(events["observed_days"].le(0).sum()),
            },
            {
                "check": "observed_span_positive",
                "passed": bool(events["observed_span_days"].gt(0).all()),
                "value": int(events["observed_span_days"].le(0).sum()),
            },
            {
                "check": "front_count_positive",
                "passed": bool(events["front_count_period"].gt(0).all()),
                "value": int(events["front_count_period"].le(0).sum()),
            },
            {
                "check": "event_metadata_complete",
                "passed": not bool(events["metadata_missing"].any()),
                "value": int(events["metadata_missing"].sum()),
            },
            {"check": "multiday_wilson_low", "passed": True, "value": low},
            {"check": "multiday_wilson_high", "passed": True, "value": high},
        ]
    )
    _write_csv(quality, output / "quality_checks.csv")
    _write_csv(
        events.nlargest(100, "catalog_area_ha")[
            [
                "event_id",
                "fire_type_label",
                "status_label",
                "observed_span_days",
                "observed_days",
                "front_count_period",
                "catalog_area_ha",
            ]
        ],
        output / "top_100_by_catalog_area.csv",
    )
    _plots(events, output, seed)

    sql_payload = {
        "execution_utc": datetime.now(UTC).isoformat(),
        "national_query_sha256": hashlib.sha256(NATIONAL_QUERY.encode()).hexdigest(),
        "event_query_sha256": hashlib.sha256(EVENT_QUERY.encode()).hexdigest(),
        "period_start_inclusive": period_start,
        "period_end_inclusive": period_end,
        "period_end_exclusive": end_exclusive,
        "territorial_rule": (
            "at least one front intersects regiao id_tipo_reg=0 and "
            "nome_regiao=BRASIL during the period"
        ),
        "connection": "descreve_bd via dsn supplied at runtime; credentials excluded",
    }
    (output / "queries.sql").write_text(
        "-- Credentials intentionally excluded. Parameters are recorded in query_provenance.json.\n"
        "-- NATIONAL_QUERY\n" + NATIONAL_QUERY + "\n-- EVENT_QUERY\n" + EVENT_QUERY,
        encoding="utf-8",
    )
    (output / "query_provenance.json").write_text(
        json.dumps(sql_payload, indent=2), encoding="utf-8"
    )
    report_lines = [
        "# Análise estatística observacional — Brasil inteiro",
        "",
        "Execução somente leitura. O universo é definido por pelo menos uma frente "
        "intersectando o polígono BRASIL no período; não é uma estimativa de área queimada física.",
        "",
        f"- Período: `{period_start}` a `{period_end}` (datas inclusivas)",
        f"- Eventos selecionados: **{len(events):,}**",
        f"- Frentes no período: **{int(events['front_count_period'].sum()):,}**",
        f"- Evento–dias: **{int(events['observed_days'].sum()):,}**",
        f"- Eventos multidiários: **{multi:,} ({100 * multi / len(events):.2f}%)**",
        (
            "- Eventos sem metadados na tabela de eventos: "
            f"**{int(events['metadata_missing'].sum()):,}**"
        ),
        f"- IC95% de Wilson da proporção multidiária: **{100 * low:.2f}%–{100 * high:.2f}%**",
        "",
        "## Definições",
        "",
        "`observed_span_days` é o intervalo calendário entre a primeira e a última "
        "frente observada, inclusive. `observed_days` é a quantidade de datas com "
        "frente. Nenhuma das duas medidas representa duração física da combustão.",
        "",
        "## Artefatos",
        "",
        "- `national_event_profiles.parquet`: uma linha por evento selecionado.",
        "- `summary_statistics.csv`: média, mediana, desvio-padrão e quantis.",
        "- `duration_distribution.csv`, `status_distribution.csv`, `fire_type_distribution.csv`.",
        (
            "- `association_tests.csv`: associação exploratória entre status/tipo "
            "e coorte multidiária."
        ),
        "- `quality_checks.csv`: testes de consistência do resultado.",
        "- `figures/`: gráficos completos e documentados.",
        "- `query_provenance.json`: período, regra territorial e hashes das consultas.",
        "",
        "## Limitações",
        "",
        "A análise descreve o catálogo de frentes observado. Não resolve ausência de "
        "detecção, linhagem de fusões, cobertura completa ou elegibilidade para o "
        "alvo futuro `t+h`. Para estimar crescimento nacional, ainda seria necessário "
        "um benchmark nacional com histórico, redetecção futura, cobertura e purga "
        "equivalentes ao MATOPIBA.",
    ]
    (output / "REPORT.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    manifest = {
        "analysis_protocol": "national-observational-descriptive-v1",
        "period_start": period_start,
        "period_end": period_end,
        "period_end_exclusive": end_exclusive,
        "territorial_rule": sql_payload["territorial_rule"],
        "counts": {
            "events": int(len(events)),
            "fronts": int(events["front_count_period"].sum()),
            "event_days": int(events["observed_days"].sum()),
            "multiday_events": multi,
            "events_missing_metadata": int(events["metadata_missing"].sum()),
        },
        "seed": seed,
        "python": sys.version,
        "platform": platform.platform(),
        "git": _git_info(),
        "query_provenance": sql_payload,
        "output_hashes": {
            str(path.relative_to(output)): _sha256(path)
            for path in sorted(output.rglob("*"))
            if path.is_file() and path.name != "analysis_manifest.json"
        },
    }
    (output / "analysis_manifest.json").write_text(
        json.dumps(manifest, indent=2, default=str), encoding="utf-8"
    )
    return manifest
