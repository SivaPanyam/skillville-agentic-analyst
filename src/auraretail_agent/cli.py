"""Command-line interface for the AuraRetail DQ, Anomaly & Hypothesis agent."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from auraretail_agent.pipeline import PipelineConfig, run_pipeline
from auraretail_agent.qa_engine import answer_question
from auraretail_agent.schemas import SemanticCatalog, export_json_schema
from auraretail_agent.snapshot_diff import load_report


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="auraretail-agent",
        description="Run AuraRetail Data Quality, Anomaly Detection & Hypothesis Testing.",
    )
    parser.add_argument(
        "--mode",
        choices=["auto", "local", "sqlite", "duckdb", "bigquery"],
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
        "--max-bytes-billed",
        type=int,
        default=100 * 1024 * 1024,
        help="Maximum estimated scan bytes allowed per SQL query (default: 104857600)",
    )
    parser.add_argument(
        "--docs-images-dir",
        type=Path,
        default=None,
        help="Optional directory to mirror generated PNG charts for documentation",
    )
    parser.add_argument(
        "--save-history",
        action="store_true",
        help="Persist snapshot JSON under output-dir/history/<run_id>.json",
    )
    parser.add_argument(
        "--compare-baseline",
        type=Path,
        default=None,
        help="Compare current run against a baseline pipeline_report.json and write comparison_report.json",
    )
    parser.add_argument(
        "--ask",
        type=str,
        default=None,
        help="Ask a grounded natural-language question about the report",
    )
    parser.add_argument(
        "--report-path",
        type=Path,
        default=None,
        help="Existing pipeline_report.json path to query with --ask without running the pipeline",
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


def _load_sibling_catalog(report_path: Path) -> SemanticCatalog | None:
    """Load semantic_catalog.json next to a report file if available."""
    catalog_path = report_path.parent / "semantic_catalog.json"
    if catalog_path.exists():
        return SemanticCatalog.model_validate_json(catalog_path.read_text(encoding="utf-8"))
    return None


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

    if args.ask is not None and args.report_path is not None:
        existing_report = load_report(args.report_path)
        catalog = _load_sibling_catalog(args.report_path)
        qa_resp = answer_question(args.ask, existing_report, semantic_catalog=catalog)
        if args.json_summary:
            print(qa_resp.model_dump_json(indent=2))
        else:
            print(f"[{qa_resp.mode}] ({qa_resp.run_id}) {qa_resp.answer}")
            if qa_resp.citations:
                print(f"Citations: {', '.join(qa_resp.citations)}")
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
        max_bytes_billed=args.max_bytes_billed,
        docs_images_dir=args.docs_images_dir,
        save_history=args.save_history,
        compare_baseline=args.compare_baseline,
    )
    report = run_pipeline(config=config, entry_point="cli")
    report_path = Path(args.output_dir) / "pipeline_report.json"

    qa_resp = None
    if args.ask is not None:
        catalog = _load_sibling_catalog(report_path)
        qa_resp = answer_question(args.ask, report, semantic_catalog=catalog)

    if args.json_summary:
        drifted_features = [d for d in report.drift_metrics if d.drifted]
        max_psi = max((d.psi for d in report.drift_metrics), default=0.0)
        summary = {
            "schema_version": report.schema_version,
            "run_id": report.run_id,
            "execution_mode": report.execution_mode,
            "dataset_fingerprint": report.dataset_fingerprint,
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
            "root_cause_slices": [
                {
                    "slice_id": s.slice_id,
                    "table_name": s.table_name,
                    "anomaly_scope": s.anomaly_scope,
                    "predicate": s.predicate,
                    "lift": s.lift,
                    "adjusted_p_value": s.adjusted_p_value,
                    "significant": s.significant,
                }
                for s in report.root_cause_slices
            ],
            "drift_metrics_summary": {
                "total_features_checked": len(report.drift_metrics),
                "drifted_features_count": len(drifted_features),
                "max_psi": max_psi,
                "top_features": [
                    {
                        "table_name": d.table_name,
                        "column_name": d.column_name,
                        "psi": d.psi,
                        "wasserstein_distance": d.wasserstein_distance,
                        "normalized_wasserstein": d.normalized_wasserstein,
                        "ks_statistic": d.ks_statistic,
                        "adjusted_p_value": d.adjusted_p_value,
                        "severity": d.severity,
                        "drifted": d.drifted,
                    }
                    for d in report.drift_metrics[:5]
                ],
            },
            "semantic_catalog_summary": (
                report.semantic_catalog_summary.model_dump()
                if report.semantic_catalog_summary is not None
                else None
            ),
            "sql_guardrail_summary": (
                {
                    "max_bytes_billed": report.sql_guardrail_summary.max_bytes_billed,
                    "total_queries_checked": report.sql_guardrail_summary.total_queries_checked,
                    "allowed_count": report.sql_guardrail_summary.allowed_count,
                    "blocked_count": report.sql_guardrail_summary.blocked_count,
                    "total_estimated_bytes": report.sql_guardrail_summary.total_estimated_bytes,
                }
                if report.sql_guardrail_summary is not None
                else None
            ),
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
            "total_revenue_at_risk_usd": report.total_revenue_at_risk_usd,
            "revenue_at_risk": [
                {
                    "slice_id": r.slice_id,
                    "affected_customers": r.affected_customers,
                    "expected_revenue_at_risk_usd": r.expected_revenue_at_risk_usd,
                    "ci_low_usd": r.ci_low_usd,
                    "ci_high_usd": r.ci_high_usd,
                }
                for r in report.revenue_at_risk
            ],
            "cohort_retention_cells": len(report.cohort_retention),
            "campaign_uplift": [
                {
                    "campaign_id": c.campaign_id,
                    "naive_ate_pp": c.naive_ate_pp,
                    "stratified_ate_pp": c.stratified_ate_pp,
                    "selection_bias_pp": c.selection_bias_pp,
                    "p_value": c.p_value,
                    "significant": c.significant,
                }
                for c in report.campaign_uplift
            ],
            "report_path": str(report_path),
            "log_path": report.execution_trace.log_path,
            "chart_paths": report.chart_paths,
        }
        if qa_resp is not None:
            summary["qa_response"] = qa_resp.model_dump()
        print(json.dumps(summary, indent=2))
    else:
        print(
            f"Run {report.run_id} complete | overall_dq_score={report.overall_dq_score} | "
            f"anomalies={sum(a.anomaly_count for a in report.anomalies)} | "
            f"revenue_at_risk=${report.total_revenue_at_risk_usd:,.2f} | "
            f"repairs_ok={report.execution_trace.sql_repairs_succeeded} | report={report_path}"
        )
        if qa_resp is not None:
            print(f"QA [{qa_resp.mode}]: {qa_resp.answer}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
