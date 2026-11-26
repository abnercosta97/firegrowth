"""Interface de linha de comando para validação do dataset."""

import argparse
import hashlib
import json
import os

from . import __version__
from .analysis import run_exploratory_analysis
from .audit import run_scientific_audit
from .data import validate_release
from .evaluation import run_controlled_evaluation
from .multiday import run_multiday_analysis, run_multiday_gt1_sensitivity
from .national import run_national_analysis
from .pipeline import load_config, prepare_event_daily, run_benchmark
from .review import run_observational_review
from .sensitivity import run_cohort_sensitivities


def main() -> None:
    parser = argparse.ArgumentParser(prog="firegrowth")
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command")
    check = sub.add_parser("validate", help="validate a local dataset release")
    check.add_argument("root")
    prepare = sub.add_parser("prepare", help="build event-day cumulative areas")
    prepare.add_argument("dataset")
    prepare.add_argument("output")
    run = sub.add_parser("run", help="run the baseline benchmark")
    run.add_argument("dataset")
    run.add_argument("output")
    run.add_argument("--config", help="effective benchmark YAML configuration")
    run.add_argument("--horizons", default=None)
    run.add_argument("--dataset-revision")
    run.add_argument("--dataset-commit")
    run.add_argument("--protocol-version")
    analyze = sub.add_parser("analyze", help="generate descriptive event statistics")
    analyze.add_argument("dataset")
    analyze.add_argument("benchmark")
    analyze.add_argument("report")
    multiday = sub.add_parser("multiday", help="analyze multi-day event cohort")
    multiday.add_argument("dataset")
    multiday.add_argument("benchmark")
    multiday.add_argument("report")
    sensitivity = sub.add_parser(
        "multiday-sensitivity",
        help="run the corrected observed-days > 1 sensitivity report",
    )
    sensitivity.add_argument("benchmark")
    sensitivity.add_argument("source_review")
    sensitivity.add_argument("report")
    sensitivity.add_argument("--seed", type=int, default=42)
    sensitivity.add_argument("--bootstrap-replicates", type=int, default=1000)
    national = sub.add_parser(
        "national-analysis",
        help="run descriptive national analysis from a read-only PostgreSQL DSN",
    )
    national.add_argument("output")
    national.add_argument("--dsn-env", default="FIREGROWTH_NATIONAL_DSN")
    national.add_argument("--period-start", default="2025-01-01")
    national.add_argument("--period-end", default="2026-11-09")
    national.add_argument("--seed", type=int, default=42)
    audit = sub.add_parser("audit", help="audit coverage, geometry and duration")
    audit.add_argument("dataset")
    audit.add_argument("benchmark")
    audit.add_argument("report")
    audit.add_argument("--dataset-revision")
    audit.add_argument("--dataset-commit")
    audit.add_argument("--audit-protocol-version", default="scientific-audit-v0.2.2")
    evaluate = sub.add_parser("evaluate", help="evaluate a consolidated benchmark")
    evaluate.add_argument("benchmark")
    evaluate.add_argument("report")
    evaluate.add_argument("--reference")
    evaluate.add_argument("--bootstrap-seed", type=int, default=42)
    evaluate.add_argument("--bootstrap-replicates", type=int, default=1000)
    cohort_sensitivity = sub.add_parser(
        "cohort-sensitivity",
        help="fit declared C3/C4 history-cohort sensitivity models from a benchmark",
    )
    cohort_sensitivity.add_argument("benchmark")
    cohort_sensitivity.add_argument("report")
    review = sub.add_parser("review", help="run the observational review before meteorology")
    review.add_argument("dataset")
    review.add_argument("benchmark")
    review.add_argument("report")
    review.add_argument("--seed", type=int, default=42)
    review.add_argument("--bootstrap-replicates", type=int, default=1000)
    args = parser.parse_args()
    if args.command == "validate":
        result = validate_release(args.root)
        print(json.dumps(result, indent=2, ensure_ascii=False))
        if not result["valid"]:
            raise SystemExit(1)
    elif args.command == "prepare":
        print(json.dumps(prepare_event_daily(args.dataset, args.output), indent=2))
    elif args.command == "run":
        config = load_config(args.config) if args.config else {}
        configured_horizons = config.get("horizons_days", [1, 3])
        horizons = [
            int(value)
            for value in (args.horizons.split(",") if args.horizons else configured_horizons)
        ]
        if args.horizons:
            config = {**config, "horizons_days": horizons}
        config_hash = (
            hashlib.sha256(
                json.dumps(config, sort_keys=True, default=str).encode("utf-8")
            ).hexdigest()
            if args.config
            else None
        )
        print(
            json.dumps(
                run_benchmark(
                    args.dataset,
                    args.output,
                    horizons,
                    dataset_revision=args.dataset_revision,
                    dataset_commit=args.dataset_commit,
                    protocol_version=args.protocol_version,
                    config=config,
                    config_sha256=config_hash,
                ),
                indent=2,
            )
        )
    elif args.command == "analyze":
        print(
            json.dumps(
                run_exploratory_analysis(args.dataset, args.benchmark, args.report),
                indent=2,
            )
        )
    elif args.command == "multiday":
        print(
            json.dumps(
                run_multiday_analysis(args.dataset, args.benchmark, args.report),
                indent=2,
            )
        )
    elif args.command == "multiday-sensitivity":
        print(
            json.dumps(
                run_multiday_gt1_sensitivity(
                    args.benchmark,
                    args.source_review,
                    args.report,
                    seed=args.seed,
                    bootstrap_replicates=args.bootstrap_replicates,
                ),
                indent=2,
                default=str,
            )
        )
    elif args.command == "national-analysis":
        dsn = os.environ.get(args.dsn_env)
        if not dsn:
            raise SystemExit(f"environment variable {args.dsn_env} is required")
        print(
            json.dumps(
                run_national_analysis(
                    dsn,
                    args.output,
                    period_start=args.period_start,
                    period_end=args.period_end,
                    seed=args.seed,
                ),
                indent=2,
                default=str,
            )
        )
    elif args.command == "audit":
        print(
            json.dumps(
                run_scientific_audit(
                    args.dataset,
                    args.benchmark,
                    args.report,
                    dataset_revision=args.dataset_revision,
                    dataset_commit=args.dataset_commit,
                    audit_protocol_version=args.audit_protocol_version,
                ),
                indent=2,
            )
        )
    elif args.command == "evaluate":
        print(
            json.dumps(
                run_controlled_evaluation(
                    args.benchmark,
                    args.report,
                    reference_root=args.reference,
                    seed=args.bootstrap_seed,
                    replicates=args.bootstrap_replicates,
                ),
                indent=2,
            )
        )
    elif args.command == "cohort-sensitivity":
        print(
            json.dumps(
                run_cohort_sensitivities(args.benchmark, args.report),
                indent=2,
                default=str,
            )
        )
    elif args.command == "review":
        print(
            json.dumps(
                run_observational_review(
                    args.dataset,
                    args.benchmark,
                    args.report,
                    seed=args.seed,
                    bootstrap_replicates=args.bootstrap_replicates,
                ),
                indent=2,
                default=str,
            )
        )
    else:
        parser.print_help()
