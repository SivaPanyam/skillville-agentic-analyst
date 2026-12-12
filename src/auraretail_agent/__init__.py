"""AuraRetail autonomous Data Quality, Anomaly Detection & Hypothesis Testing agent."""

from auraretail_agent.business_impact import (
    compute_causal_campaign_uplift,
    compute_cohort_retention,
    compute_revenue_at_risk,
    evaluate_slice_predicate,
)
from auraretail_agent.data_loader import DuckDBExecutor, is_duckdb_available
from auraretail_agent.pipeline import PipelineConfig, run_pipeline
from auraretail_agent.qa_engine import answer_question
from auraretail_agent.schemas import (
    CampaignUpliftEstimate,
    CohortRetentionCell,
    DriftMetric,
    EvalBenchmarkReport,
    EvalSuiteResult,
    PipelineInsightsReport,
    QAResponse,
    RevenueAtRiskItem,
    RootCauseSlice,
    RunComparisonReport,
    SQLGuardrailEvent,
    SQLGuardrailSummary,
    SemanticCatalog,
    SemanticCatalogSummary,
    SemanticColumnEntry,
    SnapshotRegression,
)
from auraretail_agent.snapshot_diff import compare_runs, list_snapshots, load_report, save_snapshot
from auraretail_agent.sql_guardrails import (
    SQLGuardrailError,
    SQLGuardrailValidator,
    extract_lineage,
    transpile_sql,
    uses_sqlglot,
)

__version__ = "2.1.0"

__all__ = [
    "CampaignUpliftEstimate",
    "CohortRetentionCell",
    "DriftMetric",
    "DuckDBExecutor",
    "EvalBenchmarkReport",
    "EvalSuiteResult",
    "PipelineConfig",
    "PipelineInsightsReport",
    "QAResponse",
    "RevenueAtRiskItem",
    "RootCauseSlice",
    "RunComparisonReport",
    "SQLGuardrailError",
    "SQLGuardrailEvent",
    "SQLGuardrailSummary",
    "SQLGuardrailValidator",
    "SemanticCatalog",
    "SemanticCatalogSummary",
    "SemanticColumnEntry",
    "SnapshotRegression",
    "__version__",
    "answer_question",
    "compare_runs",
    "compute_causal_campaign_uplift",
    "compute_cohort_retention",
    "compute_revenue_at_risk",
    "evaluate_slice_predicate",
    "extract_lineage",
    "is_duckdb_available",
    "list_snapshots",
    "load_report",
    "run_pipeline",
    "save_snapshot",
    "transpile_sql",
    "uses_sqlglot",
]
