"""End-to-end orchestration pipeline for AuraRetail DQ, Anomaly & Hypothesis Testing."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
from typing import Literal
from uuid import uuid4

import pandas as pd

from auraretail_agent.auditor import audit_all_tables, detect_anomalies
from auraretail_agent.business_impact import (
    compute_causal_campaign_uplift,
    compute_cohort_retention,
    compute_revenue_at_risk,
)
from auraretail_agent.data_loader import (
    AuraRetailDataset,
    SQLExecutor,
    create_executor,
    load_local_dataset,
)
from auraretail_agent.drift_monitor import generate_semantic_catalog, run_temporal_drift_audit
from auraretail_agent.hypothesis_engine import SelfCorrectingSQLRunner, run_hypothesis_suite
from auraretail_agent.observability import TraceLogger
from auraretail_agent.root_cause import run_root_cause_attribution
from auraretail_agent.schemas import (
    ActionableRecommendation,
    AnomalyFinding,
    DriftMetric,
    ExecutionTrace,
    HypothesisTestResult,
    PipelineInsightsReport,
    RootCauseSlice,
    SemanticCatalogSummary,
    TableAuditReport,
    _atomic_write_text,
)
from auraretail_agent.snapshot_diff import compare_runs, load_report, save_snapshot
from auraretail_agent.sql_guardrails import SQLGuardrailValidator
from auraretail_agent.visualization import (
    render_anomaly_summary_chart,
    render_churn_drivers_chart,
    render_root_cause_and_drift_chart,
)


@dataclass
class PipelineConfig:
    """Configuration options for executing the AuraRetail audit pipeline."""

    mode: Literal["auto", "local", "sqlite", "duckdb", "bigquery"] = "local"
    n_customers: int = 5000
    seed: int = 42
    data_dir: Path | None = None
    campaigns_csv: Path | None = None
    output_dir: Path = Path("artifacts")
    log_path: Path = Path("logs/agent_trace.jsonl")
    regenerate: bool = False
    project_id: str | None = None
    dataset_id: str | None = None
    location: str = "US"
    max_bytes_billed: int = 100 * 1024 * 1024
    docs_images_dir: Path | None = None
    save_history: bool = False
    compare_baseline: Path | None = None


def compute_dataset_fingerprint(tables: dict[str, pd.DataFrame]) -> str:
    """Compute a deterministic SHA-256 fingerprint over sorted table names, schemas, and row counts."""
    manifest = [
        {
            "table": table_name,
            "row_count": int(len(df)),
            "columns": [
                {"name": str(col), "dtype": str(df[col].dtype)}
                for col in df.columns
            ],
        }
        for table_name, df in sorted(tables.items())
    ]
    payload = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _build_recommendations(
    table_audits: list[TableAuditReport],
    anomalies: list[AnomalyFinding],
    hypothesis_tests: list[HypothesisTestResult],
    root_cause_slices: list[RootCauseSlice] | None = None,
    drift_metrics: list[DriftMetric] | None = None,
) -> list[ActionableRecommendation]:
    """Derive prioritized recommendations strictly from audited evidence."""
    recs: list[ActionableRecommendation] = []

    neg_order_issue = next(
        (
            issue
            for r in table_audits
            if r.table_name == "orders"
            for issue in r.issues
            if issue.issue_type == "range_violation"
        ),
        None,
    )
    if neg_order_issue is not None:
        recs.append(
            ActionableRecommendation(
                priority="P0",
                category="data_hygiene",
                title="Quarantine negative POS order amounts before revenue aggregation",
                rationale=(
                    f"Detected {neg_order_issue.affected_rows} negative monetary rows in orders "
                    f"({neg_order_issue.affected_pct:.2f}%)."
                ),
                suggested_action=(
                    "Filter net_amount_usd > 0 AND rev_adj_flg = 'N' in downstream LTV/revenue views "
                    "and alert POS ingestion owners."
                ),
                related_ids=["orders.net_amount_usd", "orders.gross_amount_usd"],
            )
        )

    null_issues = [
        issue
        for r in table_audits
        for issue in r.issues
        if issue.issue_type == "null_rate" and issue.affected_pct >= 1.0
    ]
    if null_issues:
        cols = [f"{i.table_name}.{i.column_name}" for i in null_issues]
        recs.append(
            ActionableRecommendation(
                priority="P1",
                category="missing_data",
                title="Impute or model missing demographic and CSAT fields explicitly",
                rationale=f"Columns with >=1% NULL/empty values: {', '.join(cols)}.",
                suggested_action=(
                    "Map empty age_band to 'Unknown' in feature views and keep CSAT imputation "
                    "separate from hypothesis tests on observed responses."
                ),
                related_ids=cols,
            )
        )

    cryptic_cols = [f"{r.table_name}.{c}" for r in table_audits for c in r.cryptic_columns]
    if cryptic_cols:
        recs.append(
            ActionableRecommendation(
                priority="P1",
                category="semantic_governance",
                title="Document legacy coded columns in Knowledge Catalog",
                rationale=f"Undocumented coded columns detected: {', '.join(cryptic_cols)}.",
                suggested_action=(
                    "Attach business glossary definitions for cust_tier_cd (1/2/3), "
                    "rev_adj_flg ('Y'/'N'), and chnl_src_id (10/20/30/40)."
                ),
                related_ids=cryptic_cols,
            )
        )

    tukey = next((a for a in anomalies if a.finding_id == "ANOM-ORD-TUKEY"), None)
    if tukey and tukey.anomaly_count > 0:
        recs.append(
            ActionableRecommendation(
                priority="P1",
                category="anomaly_handling",
                title="Separate extreme bulk/B2B orders from retail AOV baselines",
                rationale=(
                    f"Tukey 3.0*IQR flagged {tukey.anomaly_count} extreme order amounts "
                    f"({tukey.anomaly_rate_pct:.2f}%)."
                ),
                suggested_action=(
                    "Cap or segment extreme orders (e.g., net_amount_usd >= 5000) when computing "
                    "retail average order value features."
                ),
                related_ids=[tukey.finding_id],
            )
        )

    sig_hyps = [h for h in hypothesis_tests if h.significant]
    if sig_hyps:
        sig_ids = [h.hypothesis_id for h in sig_hyps]
        recs.append(
            ActionableRecommendation(
                priority="P0",
                category="retention_strategy",
                title="Target high-recency, high-return, low-CSAT cohorts for proactive retention",
                rationale=(
                    f"{len(sig_hyps)} of {len(hypothesis_tests)} hypotheses passed Holm-Bonferroni "
                    f"significance (adj_p < 0.05): {', '.join(sig_ids)}."
                ),
                suggested_action=(
                    "Prioritize retention outreach for customers with elevated recency_days, "
                    "frequent rev_adj_flg='Y' returns, and recent low CSAT / escalated tickets."
                ),
                related_ids=sig_ids,
            )
        )

    imbalance_issue = next(
        (
            issue
            for r in table_audits
            for issue in r.issues
            if issue.issue_type == "class_imbalance"
        ),
        None,
    )
    if imbalance_issue:
        recs.append(
            ActionableRecommendation(
                priority="P2",
                category="ml_rigor",
                title="Enforce stratified validation and class weighting for churn modeling",
                rationale=imbalance_issue.description,
                suggested_action="Use stratified splits, AUTO_CLASS_WEIGHTS=TRUE, and PR-AUC + F1 alongside ROC-AUC.",
                related_ids=["customers.churned"],
            )
        )

    sig_slices = [s for s in (root_cause_slices or []) if s.significant]
    if sig_slices:
        top_slice = sig_slices[0]
        recs.append(
            ActionableRecommendation(
                priority="P1",
                category="root_cause_attribution",
                title=f"Investigate high-lift anomaly subgroup in {top_slice.table_name}",
                rationale=top_slice.summary,
                suggested_action=(
                    f"Add targeted validation and segment-level monitoring for '{top_slice.predicate}' "
                    f"({top_slice.lift:.2f}x anomaly lift)."
                ),
                related_ids=[s.slice_id for s in sig_slices[:3]],
            )
        )

    drifted = [d for d in (drift_metrics or []) if d.drifted]
    if drifted:
        top_drift = drifted[0]
        recs.append(
            ActionableRecommendation(
                priority="P1",
                category="drift_monitoring",
                title=f"Address temporal distribution drift in {top_drift.table_name}.{top_drift.column_name}",
                rationale=(
                    f"Detected {len(drifted)} drifted feature(s); top PSI={top_drift.psi:.4f} "
                    f"({top_drift.severity}) between {top_drift.baseline_period} and {top_drift.current_period}."
                ),
                suggested_action=(
                    "Recalibrate upstream feature thresholds and verify recent ingestion pipeline changes."
                ),
                related_ids=[f"{d.table_name}.{d.column_name}" for d in drifted[:5]],
            )
        )

    return recs


def _load_bigquery_tables(executor: SQLExecutor, project_id: str, dataset_id: str) -> dict[str, "pd.DataFrame"]:
    """Pull AuraRetail tables from BigQuery for local audit parity."""
    table_names = [
        "customers",
        "orders",
        "support_tickets",
        "web_events",
        "marketing_campaigns",
    ]
    tables: dict[str, "pd.DataFrame"] = {}
    for name in table_names:
        tables[name] = executor.execute_query(f"SELECT * FROM `{project_id}.{dataset_id}.{name}`")
    return tables


def run_pipeline(
    config: PipelineConfig | None = None,
    entry_point: str = "python_api",
) -> PipelineInsightsReport:
    """Execute the full 5-stage AuraRetail DQ, Anomaly, and Hypothesis pipeline."""
    cfg = config or PipelineConfig()
    run_id = f"run-{uuid4().hex[:12]}"
    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    logger = TraceLogger(run_id=run_id, entry_point=entry_point, log_path=Path(cfg.log_path))

    executor: SQLExecutor | None = None
    dataset: AuraRetailDataset | None = None

    try:
        with logger.span("load_data", mode=cfg.mode, n_customers=cfg.n_customers, seed=cfg.seed) as meta:
            use_bq = cfg.mode == "bigquery" or (
                cfg.mode == "auto" and bool(cfg.project_id) and bool(cfg.dataset_id) and cfg.data_dir is None
            )
            if use_bq:
                executor = create_executor(
                    "bigquery",
                    project_id=cfg.project_id,
                    dataset_id=cfg.dataset_id,
                    location=cfg.location,
                )
                assert cfg.project_id and cfg.dataset_id
                tables = _load_bigquery_tables(executor, cfg.project_id, cfg.dataset_id)
            else:
                dataset = load_local_dataset(
                    data_dir=cfg.data_dir,
                    campaigns_csv=cfg.campaigns_csv,
                    n_customers=cfg.n_customers,
                    seed=cfg.seed,
                    regenerate=cfg.regenerate,
                )
                tables = dataset.tables
                executor = create_executor(cfg.mode, dataset=dataset)
            meta["executor_type"] = type(executor).__name__
            meta["table_counts"] = {name: int(len(df)) for name, df in tables.items()}
            dataset_fingerprint = compute_dataset_fingerprint(tables)
            meta["dataset_fingerprint"] = dataset_fingerprint

        with logger.span("schema_introspection") as meta:
            schema = executor.introspect_schema()
            meta["objects_discovered"] = sorted(schema.keys())

        with logger.span("dq_audit") as meta:
            table_audits, overall_dq_score = audit_all_tables(tables)
            meta["overall_dq_score"] = overall_dq_score
            meta["issue_count"] = sum(len(r.issues) for r in table_audits)

        with logger.span("anomaly_detection") as meta:
            anomalies = detect_anomalies(tables, random_state=cfg.seed)
            meta["findings_count"] = len(anomalies)
            meta["total_flagged"] = sum(a.anomaly_count for a in anomalies)

        with logger.span("root_cause_attribution") as meta:
            root_cause_slices = run_root_cause_attribution(
                tables,
                top_k=6,
                random_state=cfg.seed,
            )
            meta["slices_count"] = len(root_cause_slices)
            meta["significant_slices"] = sum(1 for s in root_cause_slices if s.significant)

        with logger.span("drift_and_semantic_catalog") as meta:
            drift_metrics = run_temporal_drift_audit(tables)
            catalog_path = output_dir / "semantic_catalog.json"
            semantic_catalog = generate_semantic_catalog(tables, output_path=catalog_path)
            high_pii_cols = sorted(
                {
                    f"{e.table_name}.{e.column_name}"
                    for e in semantic_catalog.entries
                    if e.pii_classification == "HIGH"
                }
            )
            tag_counts: dict[str, int] = {}
            for entry in semantic_catalog.entries:
                tag_counts[entry.recommended_dataplex_tag] = (
                    tag_counts.get(entry.recommended_dataplex_tag, 0) + 1
                )
            semantic_catalog_summary = SemanticCatalogSummary(
                catalog_path=str(catalog_path),
                total_columns=semantic_catalog.total_columns,
                cryptic_columns_resolved=semantic_catalog.cryptic_columns_resolved,
                pii_breakdown=semantic_catalog.pii_counts,
                high_pii_columns=high_pii_cols,
                dataplex_tags_assigned=tag_counts,
            )
            meta["drift_metrics_count"] = len(drift_metrics)
            meta["drifted_features_count"] = sum(1 for d in drift_metrics if d.drifted)
            meta["cryptic_columns_resolved"] = semantic_catalog.cryptic_columns_resolved

        validator = SQLGuardrailValidator(max_bytes_billed=cfg.max_bytes_billed)
        runner = SelfCorrectingSQLRunner(
            executor=executor,
            max_retries=3,
            logger=logger,
            validator=validator,
        )
        with logger.span("hypothesis_testing") as meta:
            hypothesis_tests, sql_repairs, features_df, campaign_df = run_hypothesis_suite(runner)
            sql_guardrail_summary = validator.summarize()
            meta["tests_count"] = len(hypothesis_tests)
            meta["significant_count"] = sum(1 for h in hypothesis_tests if h.significant)
            meta["sql_repairs_count"] = len(sql_repairs)
            meta["sql_guardrail_allowed"] = sql_guardrail_summary.allowed_count
            meta["sql_guardrail_blocked"] = sql_guardrail_summary.blocked_count

        with logger.span("business_impact") as meta:
            revenue_at_risk, total_revenue_at_risk_usd = compute_revenue_at_risk(
                tables,
                root_cause_slices=root_cause_slices,
                random_state=cfg.seed,
            )
            cohort_retention = compute_cohort_retention(tables)
            campaign_uplift = compute_causal_campaign_uplift(tables)
            meta["total_revenue_at_risk_usd"] = total_revenue_at_risk_usd
            meta["revenue_at_risk_slices"] = len(revenue_at_risk)
            meta["cohort_cells"] = len(cohort_retention)
            meta["campaign_uplift_count"] = len(campaign_uplift)

        with logger.span("visualization_and_recommendations") as meta:
            anomaly_chart = render_anomaly_summary_chart(
                tables["orders"],
                tables["support_tickets"],
                anomalies,
                output_dir / "anomaly_summary.png",
            )
            churn_chart = render_churn_drivers_chart(
                features_df,
                campaign_df,
                hypothesis_tests,
                output_dir / "churn_drivers.png",
            )
            rc_drift_chart = render_root_cause_and_drift_chart(
                root_cause_slices,
                drift_metrics,
                semantic_catalog_summary,
                sql_guardrail_summary,
                output_dir / "root_cause_and_drift.png",
            )
            if cfg.docs_images_dir is not None:
                docs_dir = Path(cfg.docs_images_dir)
                docs_dir.mkdir(parents=True, exist_ok=True)
                for chart_src in (anomaly_chart, churn_chart, rc_drift_chart):
                    shutil.copy2(chart_src, docs_dir / chart_src.name)

            recommendations = _build_recommendations(
                table_audits,
                anomalies,
                hypothesis_tests,
                root_cause_slices=root_cause_slices,
                drift_metrics=drift_metrics,
            )
            chart_paths = {
                "anomaly_summary": str(anomaly_chart),
                "churn_drivers": str(churn_chart),
                "root_cause_and_drift": str(rc_drift_chart),
            }
            meta["recommendations_count"] = len(recommendations)

        trace_summary = logger.summarize()
        repairs_ok = sum(1 for r in sql_repairs if r.succeeded)
        repairs_fail = sum(1 for r in sql_repairs if not r.succeeded)
        execution_trace = ExecutionTrace(
            run_id=trace_summary["run_id"],
            entry_point=trace_summary["entry_point"],
            mode=cfg.mode,
            log_path=trace_summary["log_path"],
            total_events=trace_summary["total_events"],
            total_duration_ms=trace_summary["total_duration_ms"],
            sql_queries_executed=runner.queries_executed,
            sql_repairs_succeeded=repairs_ok,
            sql_repairs_failed=repairs_fail,
            errors=trace_summary["errors"],
            step_durations_ms=trace_summary["step_durations_ms"],
        )

        report = PipelineInsightsReport(
            run_id=run_id,
            generated_at_utc=datetime.now(timezone.utc).isoformat(),
            execution_mode=cfg.mode,
            dataset_fingerprint=dataset_fingerprint,
            dataset_summary={name: int(len(df)) for name, df in tables.items()},
            table_audits=table_audits,
            overall_dq_score=overall_dq_score,
            anomalies=anomalies,
            hypothesis_tests=hypothesis_tests,
            sql_repairs=sql_repairs,
            recommendations=recommendations,
            chart_paths=chart_paths,
            execution_trace=execution_trace,
            root_cause_slices=root_cause_slices,
            drift_metrics=drift_metrics,
            semantic_catalog_summary=semantic_catalog_summary,
            sql_guardrail_summary=sql_guardrail_summary,
            revenue_at_risk=revenue_at_risk,
            total_revenue_at_risk_usd=total_revenue_at_risk_usd,
            cohort_retention=cohort_retention,
            campaign_uplift=campaign_uplift,
        )

        report_path = output_dir / "pipeline_report.json"
        _atomic_write_text(report_path, report.model_dump_json(indent=2) + "\n")
        if cfg.save_history:
            snap_path = save_snapshot(report, output_dir)
            logger.log_event("snapshot.saved", status="ok", snapshot_path=str(snap_path))
        if cfg.compare_baseline is not None:
            baseline_report = load_report(Path(cfg.compare_baseline))
            comparison = compare_runs(baseline_report, report)
            comparison_path = output_dir / "comparison_report.json"
            _atomic_write_text(comparison_path, comparison.model_dump_json(indent=2) + "\n")
            logger.log_event(
                "snapshot.compared",
                status="ok",
                comparison_path=str(comparison_path),
                regressions_count=len(comparison.regressions),
                has_blocking_regression=comparison.has_blocking_regression,
            )
        logger.log_event("pipeline.complete", status="ok", report_path=str(report_path))
        return report
    finally:
        if executor is not None:
            executor.close()
