"""Strict Pydantic v2 schemas for AuraRetail DQ, Anomaly & Hypothesis outputs."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import tempfile
from typing import Annotated, Any, Literal

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field


def _atomic_write_text(path: Path, content: str) -> None:
    """Atomically write UTF-8 text via a sibling temp file, fsync, and os.replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            tmp_file.write(content)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _finite_float(value: Any) -> float:
    """Validate that a numeric value can be coerced to a finite float (no NaN/Inf)."""
    if isinstance(value, bool):
        raise ValueError("Boolean value is not valid for a finite float field")
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError(f"Non-finite float value is not permitted: {value!r}")
    return parsed


FiniteFloat = Annotated[float, BeforeValidator(_finite_float)]


class StrictModel(BaseModel):
    """Base schema model forbidding extra fields and non-finite floats."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class DataQualityIssue(StrictModel):
    """Single data-quality or semantic-gap finding on a table or column."""

    table_name: str = Field(min_length=1)
    column_name: str | None = None
    issue_type: str = Field(min_length=1)
    severity: Literal["INFO", "WARNING", "CRITICAL"]
    affected_rows: int = Field(ge=0)
    affected_pct: FiniteFloat = Field(ge=0.0, le=100.0)
    description: str = Field(min_length=1)
    sample_values: list[Any] = Field(default_factory=list)


class TableAuditReport(StrictModel):
    """Structured audit summary for a single warehouse or CSV table."""

    table_name: str = Field(min_length=1)
    row_count: int = Field(ge=0)
    column_count: int = Field(ge=0)
    duplicate_pk_count: int = Field(ge=0)
    null_rates: dict[str, FiniteFloat] = Field(default_factory=dict)
    cryptic_columns: list[str] = Field(default_factory=list)
    issues: list[DataQualityIssue] = Field(default_factory=list)
    dq_score: FiniteFloat = Field(ge=0.0, le=100.0)


class AnomalyFinding(StrictModel):
    """Univariate or multivariate anomaly detection result."""

    finding_id: str = Field(min_length=1)
    table_name: str = Field(min_length=1)
    metric_or_scope: str = Field(min_length=1)
    method: Literal["modified_z_score", "tukey_iqr", "isolation_forest"]
    anomaly_count: int = Field(ge=0)
    anomaly_rate_pct: FiniteFloat = Field(ge=0.0, le=100.0)
    threshold_summary: str = Field(min_length=1)
    severity: Literal["INFO", "WARNING", "CRITICAL"]
    sample_record_ids: list[str] = Field(default_factory=list)
    details: dict[str, Any] = Field(default_factory=dict)


class HypothesisTestResult(StrictModel):
    """Statistical hypothesis test result with effect size and Holm-Bonferroni correction."""

    hypothesis_id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    test_name: str = Field(min_length=1)
    metric: str = Field(min_length=1)
    group_a_label: str = Field(min_length=1)
    group_b_label: str = Field(min_length=1)
    group_a_n: int = Field(ge=0)
    group_b_n: int = Field(ge=0)
    group_a_summary: str = Field(min_length=1)
    group_b_summary: str = Field(min_length=1)
    statistic: FiniteFloat
    p_value: FiniteFloat = Field(ge=0.0, le=1.0)
    adjusted_p_value: FiniteFloat = Field(ge=0.0, le=1.0)
    effect_size_name: str = Field(min_length=1)
    effect_size: FiniteFloat
    significant: bool
    interpretation: str = Field(min_length=1)


class SQLRepairAttempt(StrictModel):
    """Audit record of an automated SQL self-correction attempt."""

    query_name: str = Field(min_length=1)
    attempt: int = Field(ge=1)
    original_sql: str = Field(min_length=1)
    error_message: str = Field(min_length=1)
    repaired_sql: str | None = None
    repair_strategy: str = Field(min_length=1)
    succeeded: bool


class ExecutionTrace(StrictModel):
    """Run-level observability metadata aggregated from JSONL trace logs."""

    run_id: str = Field(min_length=1)
    entry_point: str = Field(min_length=1)
    mode: str = Field(min_length=1)
    log_path: str = Field(min_length=1)
    total_events: int = Field(ge=0)
    total_duration_ms: FiniteFloat = Field(ge=0.0)
    sql_queries_executed: int = Field(ge=0)
    sql_repairs_succeeded: int = Field(ge=0)
    sql_repairs_failed: int = Field(ge=0)
    errors: list[str] = Field(default_factory=list)
    step_durations_ms: dict[str, FiniteFloat] = Field(default_factory=dict)


class ActionableRecommendation(StrictModel):
    """Prioritized engineering or retention action derived from verified evidence."""

    priority: Literal["P0", "P1", "P2"]
    category: str = Field(min_length=1)
    title: str = Field(min_length=1)
    rationale: str = Field(min_length=1)
    suggested_action: str = Field(min_length=1)
    related_ids: list[str] = Field(default_factory=list)


class RootCauseSlice(StrictModel):
    """Statistically validated subgroup explaining concentrated anomaly density."""

    slice_id: str = Field(min_length=1)
    table_name: str = Field(min_length=1)
    anomaly_scope: str = Field(min_length=1)
    predicate: str = Field(min_length=1)
    slice_size: int = Field(ge=1)
    anomaly_count: int = Field(ge=0)
    slice_anomaly_rate_pct: FiniteFloat = Field(ge=0.0, le=100.0)
    global_anomaly_rate_pct: FiniteFloat = Field(ge=0.0, le=100.0)
    lift: FiniteFloat = Field(ge=0.0)
    p_value: FiniteFloat = Field(ge=0.0, le=1.0)
    adjusted_p_value: FiniteFloat = Field(ge=0.0, le=1.0)
    significant: bool
    summary: str = Field(min_length=1)


class DriftMetric(StrictModel):
    """Distribution shift metric comparing baseline and current temporal windows."""

    table_name: str = Field(min_length=1)
    column_name: str = Field(min_length=1)
    feature_type: Literal["numeric", "categorical"]
    baseline_period: str = Field(min_length=1)
    current_period: str = Field(min_length=1)
    baseline_n: int = Field(ge=0)
    current_n: int = Field(ge=0)
    psi: FiniteFloat = Field(ge=0.0)
    wasserstein_distance: FiniteFloat = Field(ge=0.0)
    normalized_wasserstein: FiniteFloat = Field(default=0.0, ge=0.0)
    ks_statistic: FiniteFloat = Field(ge=0.0, le=1.0)
    p_value: FiniteFloat = Field(ge=0.0, le=1.0)
    adjusted_p_value: FiniteFloat = Field(default=1.0, ge=0.0, le=1.0)
    severity: Literal["INFO", "WARNING", "CRITICAL"]
    drifted: bool


class SemanticColumnEntry(StrictModel):
    """Catalog metadata, cryptic-code mapping, PII classification, and Dataplex tag."""

    table_name: str = Field(min_length=1)
    column_name: str = Field(min_length=1)
    inferred_dtype: str = Field(min_length=1)
    business_name: str = Field(min_length=1)
    business_description: str = Field(min_length=1)
    is_cryptic: bool = False
    code_mappings: dict[str, str] = Field(default_factory=dict)
    pii_classification: Literal["NONE", "LOW", "MODERATE", "HIGH"]
    pii_reason: str = Field(min_length=1)
    recommended_dataplex_tag: str = Field(min_length=1)
    null_rate: FiniteFloat = Field(ge=0.0, le=1.0)
    distinct_count: int = Field(ge=0)
    sample_values: list[str] = Field(default_factory=list)


class SemanticCatalog(StrictModel):
    """Complete column-level semantic catalog and governance classification artifact."""

    catalog_version: str = Field(default="1.0.0", min_length=1)
    generated_at_utc: str = Field(min_length=1)
    total_tables: int = Field(ge=0)
    total_columns: int = Field(ge=0)
    cryptic_columns_resolved: int = Field(ge=0)
    pii_counts: dict[str, int] = Field(default_factory=dict)
    entries: list[SemanticColumnEntry] = Field(default_factory=list)


class SemanticCatalogSummary(StrictModel):
    """Compact summary of the semantic catalog embedded in PipelineInsightsReport."""

    catalog_path: str | None = None
    total_columns: int = Field(ge=0)
    cryptic_columns_resolved: int = Field(ge=0)
    pii_breakdown: dict[str, int] = Field(default_factory=dict)
    high_pii_columns: list[str] = Field(default_factory=list)
    dataplex_tags_assigned: dict[str, int] = Field(default_factory=dict)


class SQLGuardrailEvent(StrictModel):
    """Individual SQL AST & byte-budget guardrail evaluation record."""

    query_name: str = Field(min_length=1)
    sql_preview: str = Field(min_length=1)
    executor_type: str = Field(min_length=1)
    ast_valid: bool
    estimated_bytes: int = Field(ge=0)
    max_bytes_billed: int = Field(ge=0)
    guardrail_status: Literal["allowed", "blocked", "warning"]
    reason: str = Field(min_length=1)


class SQLGuardrailSummary(StrictModel):
    """Aggregate SQL guardrail telemetry across a pipeline execution."""

    max_bytes_billed: int = Field(ge=0)
    total_queries_checked: int = Field(ge=0)
    allowed_count: int = Field(ge=0)
    blocked_count: int = Field(ge=0)
    total_estimated_bytes: int = Field(ge=0)
    events: list[SQLGuardrailEvent] = Field(default_factory=list)


class RevenueAtRiskItem(StrictModel):
    """Quantified churn revenue-at-risk estimate for a customer slice with Wilson CI."""

    slice_id: str = Field(min_length=1)
    table_name: str = Field(min_length=1)
    predicate: str = Field(min_length=1)
    affected_customers: int = Field(ge=0)
    mean_churn_prob: FiniteFloat = Field(ge=0.0, le=1.0)
    mean_ltv_usd: FiniteFloat = Field(ge=0.0)
    expected_revenue_at_risk_usd: FiniteFloat = Field(ge=0.0)
    ci_low_usd: FiniteFloat = Field(ge=0.0)
    ci_high_usd: FiniteFloat = Field(ge=0.0)
    confidence_level: FiniteFloat = Field(default=0.95, gt=0.0, lt=1.0)
    summary: str = Field(default="")


class CohortRetentionCell(StrictModel):
    """Monthly signup cohort retention and clean net revenue cell."""

    signup_month: str = Field(min_length=1)
    months_since_signup: int = Field(ge=0)
    cohort_size: int = Field(ge=0)
    active_customers: int = Field(ge=0)
    retention_rate: FiniteFloat = Field(ge=0.0, le=1.0)
    net_revenue_usd: FiniteFloat = Field(default=0.0, ge=0.0)


class CampaignUpliftEstimate(StrictModel):
    """Stratified causal average treatment effect estimate for a marketing campaign."""

    campaign_id: str = Field(min_length=1)
    campaign_name: str = Field(default="")
    treated_n: int = Field(ge=0)
    control_n: int = Field(ge=0)
    treated_churn_rate: FiniteFloat = Field(ge=0.0, le=1.0)
    control_churn_rate: FiniteFloat = Field(ge=0.0, le=1.0)
    naive_ate_pp: FiniteFloat
    stratified_ate_pp: FiniteFloat
    selection_bias_pp: FiniteFloat
    ci_low_pp: FiniteFloat
    ci_high_pp: FiniteFloat
    p_value: FiniteFloat = Field(ge=0.0, le=1.0)
    significant: bool
    strata_used: list[str] = Field(default_factory=lambda: ["cust_tier_cd", "region"])
    interpretation: str = Field(default="")


class SnapshotRegression(StrictModel):
    """Detected regression between a baseline run and current run."""

    regression_type: Literal[
        "dq_score_drop",
        "new_drifted_feature",
        "new_high_lift_slice",
        "revenue_at_risk_surge",
    ]
    severity: Literal["INFO", "WARNING", "CRITICAL"]
    metric_name: str = Field(min_length=1)
    baseline_value: str = Field(min_length=1)
    current_value: str = Field(min_length=1)
    delta_summary: str = Field(min_length=1)
    github_annotation: str = Field(min_length=1)


class RunComparisonReport(StrictModel):
    """Structured snapshot diff comparing baseline and current pipeline runs."""

    baseline_run_id: str = Field(min_length=1)
    current_run_id: str = Field(min_length=1)
    compared_at_utc: str = Field(min_length=1)
    dq_score_delta: FiniteFloat
    baseline_dq_score: FiniteFloat = Field(ge=0.0, le=100.0)
    current_dq_score: FiniteFloat = Field(ge=0.0, le=100.0)
    baseline_revenue_at_risk_usd: FiniteFloat = Field(default=0.0, ge=0.0)
    current_revenue_at_risk_usd: FiniteFloat = Field(default=0.0, ge=0.0)
    revenue_at_risk_delta_usd: FiniteFloat = Field(default=0.0)
    new_drifted_features: list[str] = Field(default_factory=list)
    resolved_drifted_features: list[str] = Field(default_factory=list)
    new_high_lift_slices: list[str] = Field(default_factory=list)
    regressions: list[SnapshotRegression] = Field(default_factory=list)
    has_blocking_regression: bool = False
    github_annotations: list[str] = Field(default_factory=list)


class QAResponse(StrictModel):
    """Grounded natural-language Q&A response backed by report evidence."""

    question: str = Field(min_length=1)
    answer: str = Field(min_length=1)
    mode: Literal["gemini_grounded", "deterministic_fallback"]
    run_id: str = Field(min_length=1)
    citations: list[str] = Field(default_factory=list)
    model_name: str | None = None


class EvalSuiteResult(StrictModel):
    """Result summary for a single offline benchmark evaluation suite."""

    suite_name: str = Field(min_length=1)
    passed: bool
    cases_total: int = Field(ge=0)
    cases_passed: int = Field(ge=0)
    metrics: dict[str, FiniteFloat] = Field(default_factory=dict)
    details: list[str] = Field(default_factory=list)


class EvalBenchmarkReport(StrictModel):
    """Aggregated evaluation benchmark report across all AuraRetail agent suites."""

    benchmark_version: str = Field(default="1.0.0", min_length=1)
    generated_at_utc: str = Field(min_length=1)
    overall_passed: bool
    suites: list[EvalSuiteResult] = Field(default_factory=list)
    summary_metrics: dict[str, FiniteFloat] = Field(default_factory=dict)

    @property
    def all_passed(self) -> bool:
        """Convenience alias for overall_passed."""
        return self.overall_passed


class PipelineInsightsReport(StrictModel):
    """Top-level validated output artifact emitted by the AuraRetail agent."""

    schema_version: str = Field(default="2.0.0", min_length=1)
    run_id: str = Field(min_length=1)
    generated_at_utc: str = Field(min_length=1)
    execution_mode: str = Field(min_length=1)
    dataset_fingerprint: str = Field(default="")
    dataset_summary: dict[str, int]
    table_audits: list[TableAuditReport]
    overall_dq_score: FiniteFloat = Field(ge=0.0, le=100.0)
    anomalies: list[AnomalyFinding]
    hypothesis_tests: list[HypothesisTestResult]
    sql_repairs: list[SQLRepairAttempt]
    recommendations: list[ActionableRecommendation]
    chart_paths: dict[str, str]
    execution_trace: ExecutionTrace
    root_cause_slices: list[RootCauseSlice] = Field(default_factory=list)
    drift_metrics: list[DriftMetric] = Field(default_factory=list)
    semantic_catalog_summary: SemanticCatalogSummary | None = None
    sql_guardrail_summary: SQLGuardrailSummary | None = None
    revenue_at_risk: list[RevenueAtRiskItem] = Field(default_factory=list)
    total_revenue_at_risk_usd: FiniteFloat = Field(default=0.0, ge=0.0)
    cohort_retention: list[CohortRetentionCell] = Field(default_factory=list)
    campaign_uplift: list[CampaignUpliftEstimate] = Field(default_factory=list)


def export_json_schema(output_path: Path) -> dict[str, Any]:
    """Generate and persist the JSON Schema for PipelineInsightsReport."""
    schema = PipelineInsightsReport.model_json_schema()
    _atomic_write_text(output_path, json.dumps(schema, indent=2) + "\n")
    return schema
