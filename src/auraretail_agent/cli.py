"""Command-line interface for the AuraRetail DQ, Anomaly & Hypothesis agent."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from auraretail_agent.pipeline import PipelineConfig, run_pipeline
from auraretail_agent.schemas import export_json_schema


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="auraretail-agent",
        description="Run AuraRetail Data Quality, Anomaly Detection & Hypothesis Testing.",
    )
    parser.add_argument(
        "--mode",
        choices=["local", "bigquery"],
        default="local",
        help="Execution backend mode (default: local)",
    )
    parser.add_argument(
        "--customers",
        type=int,
        default=5000,
        help="Number of synthetic customers if generating local CSVs (default: 5000)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic random seed (default: 42)",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Optional directory for generated CSV files",
    )
    parser.add_argument(
        "--campaigns-csv",
        type=Path,
        default=None,
        help="Optional path for marketing campaigns CSV",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts"),
        help="Directory to write pipeline_report.json and PNG charts (default: artifacts)",
    )
    parser.add_argument(
        "--log-path",
        type=Path,
        default=Path("logs/agent_trace.jsonl"),
        help="Path to append JSONL observability trace events (default: logs/agent_trace.jsonl)",
    )
    parser.add_argument(
        "--regenerate",
        action="store_true",
        help="Force regeneration of local synthetic CSVs before auditing",
    )
    parser.add_argument(
        "--project-id",
        default=None,
        help="GCP project ID (bigquery mode only)",
    )
    parser.add_argument(
        "--dataset-id",
        default=None,
        help="BigQuery dataset ID (bigquery mode only)",
    )
    parser.add_argument(
        "--location",
        default="US",
        help="BigQuery dataset location (default: US)",
    )
    parser.add_argument(
        "--export-schema",
        type=Path,
        default=None,
        help="Export PipelineInsightsReport JSON Schema to path and exit",
    )
    parser.add_argument(
        "--json-summary",
        action="store_true",
        help="Print compact machine-readable JSON summary to stdout",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning process exit code."""
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.export_schema is not None:
        schema = export_json_schema(args.export_schema)
        if args.json_summary:
            print(
                json.dumps(
                    {
                        "schema_exported": str(args.export_schema),
                        "title": schema.get("title"),
                        "properties": sorted(schema.get("properties", {}).keys()),
                    },
                    indent=2,
                )
            )
        else:
            print(f"Exported JSON schema to {args.export_schema}")
        return 0

    config = PipelineConfig(
        mode=args.mode,
        n_customers=args.customers,
        seed=args.seed,
        data_dir=args.data_dir,
        campaigns_csv=args.campaigns_csv,
        output_dir=args.output_dir,
        log_path=args.log_path,
        regenerate=args.regenerate,
        project_id=args.project_id,
        dataset_id=args.dataset_id,
        location=args.location,
    )
    report = run_pipeline(config=config, entry_point="cli")
    report_path = Path(args.output_dir) / "pipeline_report.json"

    if args.json_summary:
        summary = {
            "run_id": report.run_id,
            "execution_mode": report.execution_mode,
            "overall_dq_score": report.overall_dq_score,
            "dataset_summary": report.dataset_summary,
            "anomaly_findings": [
                {
                    "finding_id": a.finding_id,
                    "method": a.method,
                    "anomaly_count": a.anomaly_count,
                    "anomaly_rate_pct": a.anomaly_rate_pct,
                }
                for a in report.anomalies
            ],
            "hypothesis_tests": [
                {
                    "hypothesis_id": h.hypothesis_id,
                    "p_value": h.p_value,
                    "adjusted_p_value": h.adjusted_p_value,
                    "effect_size_name": h.effect_size_name,
                    "effect_size": h.effect_size,
                    "significant": h.significant,
                }
                for h in report.hypothesis_tests
            ],
            "sql_repairs_succeeded": report.execution_trace.sql_repairs_succeeded,
            "sql_repairs_failed": report.execution_trace.sql_repairs_failed,
            "report_path": str(report_path),
            "log_path": report.execution_trace.log_path,
            "chart_paths": report.chart_paths,
        }
        print(json.dumps(summary, indent=2))
    else:
        print(
            f"Run {report.run_id} complete | overall_dq_score={report.overall_dq_score} | "
            f"anomalies={sum(a.anomaly_count for a in report.anomalies)} | "
            f"repairs_ok={report.execution_trace.sql_repairs_succeeded} | report={report_path}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
