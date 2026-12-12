"""FastMCP server exposing AuraRetail audit, root-cause, drift, SQL, and Q&A tools."""

from __future__ import annotations

import inspect
import json
from pathlib import Path
from typing import Any, Callable

from auraretail_agent.business_impact import (
    compute_causal_campaign_uplift,
    compute_cohort_retention,
    compute_revenue_at_risk,
)
from auraretail_agent.data_loader import create_executor, load_local_dataset
from auraretail_agent.drift_monitor import generate_semantic_catalog, run_temporal_drift_audit
from auraretail_agent.pipeline import PipelineConfig, run_pipeline
from auraretail_agent.qa_engine import answer_question
from auraretail_agent.root_cause import run_root_cause_attribution
from auraretail_agent.schemas import SemanticCatalog
from auraretail_agent.sql_guardrails import SQLGuardrailValidator, extract_lineage


def _opt_path(val: str | None) -> Path | None:
    return Path(val) if val else None


def _load_sibling_catalog(report_path: Path) -> SemanticCatalog | None:
    catalog_path = report_path.parent / "semantic_catalog.json"
    if catalog_path.exists():
        return SemanticCatalog.model_validate_json(catalog_path.read_text(encoding="utf-8"))
    return None


def audit_data(
    mode: str = "local",
    n_customers: int = 5000,
    seed: int = 42,
    data_dir: str | None = None,
    campaigns_csv: str | None = None,
    output_dir: str = "artifacts",
    save_history: bool = False,
) -> dict[str, Any]:
    """Run the full AuraRetail DQ, anomaly, root-cause, drift, SQL, and business-impact pipeline."""
    normalized_mode = mode.strip().lower()
    if normalized_mode not in {"auto", "local", "sqlite", "duckdb", "bigquery"}:
        raise ValueError(f"Unsupported execution mode: {mode!r}")

    cfg = PipelineConfig(
        mode=normalized_mode,  # type: ignore[arg-type]
        n_customers=int(n_customers),
        seed=int(seed),
        data_dir=_opt_path(data_dir),
        campaigns_csv=_opt_path(campaigns_csv),
        output_dir=Path(output_dir),
        save_history=bool(save_history),
    )
    report = run_pipeline(config=cfg, entry_point="mcp")
    return report.model_dump(mode="json")


def discover_root_causes(
    n_customers: int = 5000,
    seed: int = 42,
    top_k: int = 6,
    data_dir: str | None = None,
    campaigns_csv: str | None = None,
) -> dict[str, Any]:
    """Discover statistically enriched anomaly subgroups using decision-tree attribution."""
    dataset = load_local_dataset(
        data_dir=_opt_path(data_dir),
        campaigns_csv=_opt_path(campaigns_csv),
        n_customers=int(n_customers),
        seed=int(seed),
    )
    slices = run_root_cause_attribution(
        dataset.tables,
        top_k=int(top_k),
        random_state=int(seed),
    )
    return {
        "top_k": int(top_k),
        "count": len(slices),
        "slices": [s.model_dump(mode="json") for s in slices],
    }


def check_drift(
    n_customers: int = 5000,
    seed: int = 42,
    data_dir: str | None = None,
    campaigns_csv: str | None = None,
) -> dict[str, Any]:
    """Run dual-gated temporal distribution drift checks across AuraRetail tables."""
    dataset = load_local_dataset(
        data_dir=_opt_path(data_dir),
        campaigns_csv=_opt_path(campaigns_csv),
        n_customers=int(n_customers),
        seed=int(seed),
    )
    metrics = run_temporal_drift_audit(dataset.tables)
    return {
        "total_features_checked": len(metrics),
        "drifted_count": sum(1 for m in metrics if m.drifted),
        "metrics": [m.model_dump(mode="json") for m in metrics],
    }


def get_semantic_catalog(
    n_customers: int = 5000,
    seed: int = 42,
    table_name: str | None = None,
    search: str | None = None,
    data_dir: str | None = None,
    campaigns_csv: str | None = None,
) -> dict[str, Any]:
    """Generate and filter the governed semantic catalog with cryptic code & PII classifications."""
    dataset = load_local_dataset(
        data_dir=_opt_path(data_dir),
        campaigns_csv=_opt_path(campaigns_csv),
        n_customers=int(n_customers),
        seed=int(seed),
    )
    catalog = generate_semantic_catalog(dataset.tables)
    entries = list(catalog.entries)

    if table_name:
        tbl_norm = table_name.strip().lower()
        entries = [e for e in entries if e.table_name.lower() == tbl_norm]
    if search:
        q = search.strip().lower()
        entries = [
            e
            for e in entries
            if q in e.column_name.lower()
            or q in e.business_name.lower()
            or q in e.business_description.lower()
            or q in e.recommended_dataplex_tag.lower()
            or any(q in k.lower() or q in v.lower() for k, v in e.code_mappings.items())
        ]

    return {
        "catalog_version": catalog.catalog_version,
        "generated_at_utc": catalog.generated_at_utc,
        "total_tables": catalog.total_tables,
        "total_columns": catalog.total_columns,
        "cryptic_columns_resolved": catalog.cryptic_columns_resolved,
        "pii_counts": dict(catalog.pii_counts),
        "filtered_count": len(entries),
        "entries": [e.model_dump(mode="json") for e in entries],
    }


def run_safe_sql(
    sql: str,
    mode: str = "auto",
    n_customers: int = 5000,
    seed: int = 42,
    max_bytes_billed: int = 100 * 1024 * 1024,
    limit: int = 100,
    data_dir: str | None = None,
    campaigns_csv: str | None = None,
    project_id: str | None = None,
    dataset_id: str | None = None,
    location: str = "US",
) -> dict[str, Any]:
    """Validate read-only SQL via AST + byte-budget guardrails and execute safely."""
    cleaned = SQLGuardrailValidator.validate_readonly_ast(sql)
    normalized_mode = mode.strip().lower()

    dataset = None
    if normalized_mode != "bigquery":
        dataset = load_local_dataset(
            data_dir=_opt_path(data_dir),
            campaigns_csv=_opt_path(campaigns_csv),
            n_customers=int(n_customers),
            seed=int(seed),
        )

    executor = create_executor(
        normalized_mode,
        dataset=dataset,
        project_id=project_id,
        dataset_id=dataset_id,
        location=location,
    )
    try:
        validator = SQLGuardrailValidator(max_bytes_billed=int(max_bytes_billed))
        guardrail_event = validator.estimate_and_enforce(
            executor,
            cleaned,
            query_name="mcp_run_safe_sql",
        )
        df = executor.execute_query(cleaned)
        lineage = extract_lineage(cleaned)
        row_limit = max(1, int(limit))
        limited = df.head(row_limit)
        rows = json.loads(limited.to_json(orient="records", date_format="iso"))
        return {
            "executor_type": type(executor).__name__,
            "row_count_total": int(len(df)),
            "row_count_returned": int(len(limited)),
            "columns": [str(c) for c in df.columns],
            "rows": rows,
            "guardrail": guardrail_event.model_dump(mode="json"),
            "lineage": lineage,
        }
    finally:
        executor.close()


def compute_business_impact(
    n_customers: int = 5000,
    seed: int = 42,
    max_cohorts: int = 12,
    data_dir: str | None = None,
    campaigns_csv: str | None = None,
) -> dict[str, Any]:
    """Compute Revenue-at-Risk, monthly cohort retention, and stratified causal campaign uplift."""
    dataset = load_local_dataset(
        data_dir=_opt_path(data_dir),
        campaigns_csv=_opt_path(campaigns_csv),
        n_customers=int(n_customers),
        seed=int(seed),
    )
    slices = run_root_cause_attribution(
        dataset.tables,
        top_k=6,
        random_state=int(seed),
    )
    rar_items, total_rar = compute_revenue_at_risk(
        dataset.tables,
        root_cause_slices=slices,
        random_state=int(seed),
    )
    cohorts = compute_cohort_retention(dataset.tables, max_cohorts=int(max_cohorts))
    uplift = compute_causal_campaign_uplift(dataset.tables)
    return {
        "total_revenue_at_risk_usd": total_rar,
        "revenue_at_risk": [r.model_dump(mode="json") for r in rar_items],
        "cohort_retention": [c.model_dump(mode="json") for c in cohorts],
        "campaign_uplift": [u.model_dump(mode="json") for u in uplift],
    }


def ask_analyst(
    question: str,
    report_path: str | None = None,
    mode: str = "local",
    n_customers: int = 5000,
    seed: int = 42,
    output_dir: str = "artifacts",
) -> dict[str, Any]:
    """Answer a natural-language question strictly grounded in an AuraRetail pipeline report."""
    from auraretail_agent.snapshot_diff import load_report

    target_path = Path(report_path) if report_path else (Path(output_dir) / "pipeline_report.json")
    if report_path is not None:
        report = load_report(target_path)
        catalog = _load_sibling_catalog(target_path)
    elif target_path.exists():
        report = load_report(target_path)
        catalog = _load_sibling_catalog(target_path)
    else:
        cfg = PipelineConfig(
            mode=mode.strip().lower(),  # type: ignore[arg-type]
            n_customers=int(n_customers),
            seed=int(seed),
            output_dir=Path(output_dir),
        )
        report = run_pipeline(config=cfg, entry_point="mcp")
        catalog = _load_sibling_catalog(Path(output_dir) / "pipeline_report.json")

    response = answer_question(question, report, semantic_catalog=catalog)
    return response.model_dump(mode="json")


TOOL_REGISTRY: dict[str, Callable[..., dict[str, Any]]] = {
    "audit_data": audit_data,
    "discover_root_causes": discover_root_causes,
    "check_drift": check_drift,
    "get_semantic_catalog": get_semantic_catalog,
    "run_safe_sql": run_safe_sql,
    "compute_business_impact": compute_business_impact,
    "ask_analyst": ask_analyst,
}


def get_tool_definitions() -> list[dict[str, Any]]:
    """Return structured metadata definitions for all 7 AuraRetail MCP tools."""
    defs: list[dict[str, Any]] = []
    for name, fn in TOOL_REGISTRY.items():
        sig = inspect.signature(fn)
        params = [
            {
                "name": p_name,
                "type": str(p.annotation) if p.annotation is not inspect.Parameter.empty else "Any",
                "required": p.default is inspect.Parameter.empty,
                "default": None if p.default is inspect.Parameter.empty else p.default,
            }
            for p_name, p in sig.parameters.items()
        ]
        defs.append(
            {
                "name": name,
                "description": inspect.getdoc(fn) or "",
                "parameters": params,
            }
        )
    return defs


def call_tool(name: str, **kwargs: Any) -> dict[str, Any]:
    """Invoke a registered AuraRetail MCP tool by name with keyword arguments."""
    if name not in TOOL_REGISTRY:
        raise KeyError(
            f"Unknown MCP tool {name!r}. Registered tools: {sorted(TOOL_REGISTRY.keys())}"
        )
    return TOOL_REGISTRY[name](**kwargs)


def create_mcp_server(name: str = "auraretail-analyst") -> Any:
    """Create and configure an MCP server exposing all 7 AuraRetail tools.

    Supports both mcp 2.x (`MCPServer`) and mcp 1.x (`FastMCP`).
    """
    try:
        from mcp.server.mcpserver import MCPServer as _ServerCls  # type: ignore[import-not-found]
    except ImportError:
        from mcp.server.fastmcp import FastMCP as _ServerCls  # type: ignore[no-redef]

    server = _ServerCls(name)
    for fn in TOOL_REGISTRY.values():
        server.tool()(fn)
    return server


def main() -> None:
    """Run the AuraRetail FastMCP server over stdio transport."""
    server = create_mcp_server()
    server.run()


if __name__ == "__main__":
    main()
