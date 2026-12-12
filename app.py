"""Interactive Streamlit dashboard & pure analytical helpers for AuraRetail v2.1.0."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    import streamlit as st
except ImportError:
    st = None  # type: ignore[assignment]

from auraretail_agent.data_loader import create_executor, load_local_dataset
from auraretail_agent.pipeline import PipelineConfig, run_pipeline
from auraretail_agent.qa_engine import answer_question
from auraretail_agent.schemas import (
    PipelineInsightsReport,
    QAResponse,
    SQLGuardrailEvent,
    SemanticCatalog,
)
from auraretail_agent.snapshot_diff import compare_runs, list_snapshots, load_report
from auraretail_agent.sql_guardrails import SQLGuardrailError, SQLGuardrailValidator, extract_lineage

DEFAULT_SQL_PRESETS: dict[str, str] = {
    "Top Churn Risk by Region & Tier": (
        "SELECT region, cust_tier_cd, COUNT(*) AS customers, "
        "ROUND(AVG(churned) * 100.0, 2) AS churn_rate_pct, "
        "ROUND(SUM(net_lifetime_spend_usd), 2) AS clean_ltv_usd "
        "FROM v_customer_churn_features "
        "GROUP BY region, cust_tier_cd "
        "ORDER BY churn_rate_pct DESC"
    ),
    "Daily Regional Net Revenue (Clean)": (
        "SELECT order_date, region, daily_net_revenue, order_count "
        "FROM v_daily_region_revenue "
        "ORDER BY order_date DESC, daily_net_revenue DESC "
        "LIMIT 50"
    ),
    "Return Rate & Negative Order Audit": (
        "SELECT region, COUNT(*) AS orders, "
        "SUM(CASE WHEN rev_adj_flg = 'Y' THEN 1 ELSE 0 END) AS returned_orders, "
        "SUM(CASE WHEN net_amount_usd < 0 THEN 1 ELSE 0 END) AS negative_orders "
        "FROM orders "
        "GROUP BY region "
        "ORDER BY returned_orders DESC"
    ),
}


def load_dashboard_artifacts(
    output_dir: Path | str = "artifacts",
    report_path: Path | str | None = None,
) -> tuple[PipelineInsightsReport | None, SemanticCatalog | None, list[Path]]:
    """Load PipelineInsightsReport, optional SemanticCatalog, and snapshot history paths."""
    out_dir = Path(output_dir)
    snapshots = list_snapshots(out_dir)

    target_report = Path(report_path) if report_path is not None else (out_dir / "pipeline_report.json")
    report: PipelineInsightsReport | None = None
    if target_report.exists():
        report = load_report(target_report)

    catalog: SemanticCatalog | None = None
    candidate_catalogs = [
        target_report.parent / "semantic_catalog.json",
        out_dir / "semantic_catalog.json",
    ]
    for c_path in candidate_catalogs:
        if c_path.exists():
            catalog = SemanticCatalog.model_validate_json(c_path.read_text(encoding="utf-8"))
            break

    return report, catalog, snapshots


def compute_overview_kpis(report: PipelineInsightsReport) -> dict[str, Any]:
    """Compute top-line executive KPI metrics from a validated PipelineInsightsReport."""
    drifted_count = sum(1 for d in report.drift_metrics if d.drifted)
    blocked_count = (
        int(report.sql_guardrail_summary.blocked_count)
        if report.sql_guardrail_summary is not None
        else 0
    )
    return {
        "run_id": report.run_id,
        "execution_mode": report.execution_mode,
        "dq_score": round(float(report.overall_dq_score), 2),
        "total_revenue_at_risk_usd": round(float(report.total_revenue_at_risk_usd), 2),
        "drifted_features_count": int(drifted_count),
        "sql_guardrail_blocks": blocked_count,
        "total_anomalies": int(sum(a.anomaly_count for a in report.anomalies)),
        "significant_hypotheses": int(sum(1 for h in report.hypothesis_tests if h.significant)),
    }


def build_root_cause_df(
    report: PipelineInsightsReport,
    significant_only: bool = False,
) -> pd.DataFrame:
    """Build a tabular DataFrame of discovered root-cause slices."""
    cols = [
        "slice_id",
        "table_name",
        "anomaly_scope",
        "predicate",
        "slice_size",
        "anomaly_count",
        "slice_anomaly_rate_pct",
        "global_anomaly_rate_pct",
        "lift",
        "p_value",
        "adjusted_p_value",
        "significant",
        "summary",
    ]
    rows = [s.model_dump() for s in report.root_cause_slices if (not significant_only or s.significant)]
    if not rows:
        return pd.DataFrame(columns=cols)
    return pd.DataFrame(rows, columns=cols)


def build_drift_df(
    report: PipelineInsightsReport,
    drifted_only: bool = False,
) -> pd.DataFrame:
    """Build a tabular DataFrame of temporal drift metrics."""
    cols = [
        "table_name",
        "column_name",
        "feature_type",
        "baseline_period",
        "current_period",
        "baseline_n",
        "current_n",
        "psi",
        "wasserstein_distance",
        "normalized_wasserstein",
        "ks_statistic",
        "p_value",
        "adjusted_p_value",
        "severity",
        "drifted",
    ]
    rows = [d.model_dump() for d in report.drift_metrics if (not drifted_only or d.drifted)]
    if not rows:
        return pd.DataFrame(columns=cols)
    return pd.DataFrame(rows, columns=cols)


def build_cohort_retention_pivot(
    report: PipelineInsightsReport,
    metric: str = "retention_rate",
) -> pd.DataFrame:
    """Pivot monthly cohort retention cells into a signup_month x months_since_signup matrix."""
    if metric not in {"retention_rate", "net_revenue_usd"}:
        raise ValueError(f"Unsupported cohort pivot metric: {metric!r}")
    if not report.cohort_retention:
        return pd.DataFrame()
    raw = pd.DataFrame([c.model_dump() for c in report.cohort_retention])
    pivot = raw.pivot_table(
        index="signup_month",
        columns="months_since_signup",
        values=metric,
        aggfunc="mean",
    )
    pivot = pivot.sort_index(ascending=True)
    pivot = pivot.reindex(sorted(pivot.columns), axis=1)
    if metric == "retention_rate":
        pivot = pivot * 100.0
    return pivot


def filter_semantic_catalog_df(
    catalog: SemanticCatalog | None,
    query: str = "",
    table_filter: str = "ALL",
    pii_filter: str = "ALL",
    cryptic_only: bool = False,
) -> pd.DataFrame:
    """Convert and filter SemanticCatalog entries into a searchable DataFrame."""
    cols = [
        "table_name",
        "column_name",
        "inferred_dtype",
        "business_name",
        "business_description",
        "is_cryptic",
        "code_mappings",
        "pii_classification",
        "recommended_dataplex_tag",
        "null_rate",
        "distinct_count",
        "sample_values",
    ]
    if catalog is None or not catalog.entries:
        return pd.DataFrame(columns=cols)

    records: list[dict[str, Any]] = []
    q = query.strip().lower()
    for e in catalog.entries:
        if table_filter != "ALL" and e.table_name != table_filter:
            continue
        if pii_filter != "ALL" and e.pii_classification != pii_filter:
            continue
        if cryptic_only and not e.is_cryptic:
            continue

        code_str = ", ".join(f"{k}={v}" for k, v in e.code_mappings.items())
        if q:
            haystack = " ".join(
                [
                    e.table_name,
                    e.column_name,
                    e.business_name,
                    e.business_description,
                    e.recommended_dataplex_tag,
                    code_str,
                ]
            ).lower()
            if q not in haystack:
                continue

        records.append(
            {
                "table_name": e.table_name,
                "column_name": e.column_name,
                "inferred_dtype": e.inferred_dtype,
                "business_name": e.business_name,
                "business_description": e.business_description,
                "is_cryptic": e.is_cryptic,
                "code_mappings": code_str,
                "pii_classification": e.pii_classification,
                "recommended_dataplex_tag": e.recommended_dataplex_tag,
                "null_rate": e.null_rate,
                "distinct_count": e.distinct_count,
                "sample_values": ", ".join(e.sample_values),
            }
        )
    if not records:
        return pd.DataFrame(columns=cols)
    return pd.DataFrame(records, columns=cols)


def execute_dashboard_sql(
    sql: str,
    mode: str = "auto",
    n_customers: int = 5000,
    seed: int = 42,
    max_bytes_billed: int = 100 * 1024 * 1024,
    limit: int = 200,
    data_dir: Path | str | None = None,
    campaigns_csv: Path | str | None = None,
) -> tuple[pd.DataFrame, SQLGuardrailEvent, dict[str, list[str]]]:
    """Enforce read-only SQL AST & byte-budget guardrails and execute against local warehouse."""
    cleaned = SQLGuardrailValidator.validate_readonly_ast(sql)
    dataset = load_local_dataset(
        data_dir=Path(data_dir) if data_dir is not None else None,
        campaigns_csv=Path(campaigns_csv) if campaigns_csv is not None else None,
        n_customers=int(n_customers),
        seed=int(seed),
    )
    executor = create_executor(mode, dataset=dataset)
    try:
        validator = SQLGuardrailValidator(max_bytes_billed=int(max_bytes_billed))
        event = validator.estimate_and_enforce(
            executor,
            cleaned,
            query_name="dashboard_sql",
        )
        df = executor.execute_query(cleaned).head(max(1, int(limit)))
        lineage = extract_lineage(cleaned)
        return df, event, lineage
    finally:
        executor.close()


def ask_dashboard_question(
    question: str,
    report: PipelineInsightsReport,
    catalog: SemanticCatalog | None = None,
) -> QAResponse:
    """Answer a grounded natural-language question using the active report and catalog."""
    return answer_question(question, report, semantic_catalog=catalog)


def _render_cohort_heatmap_figure(pivot_df: pd.DataFrame) -> Any:
    """Create a Matplotlib cohort retention heatmap figure."""
    fig, ax = plt.subplots(figsize=(10, max(3.5, 0.45 * len(pivot_df) + 1.5)))
    vals = pivot_df.to_numpy(dtype=float)
    masked = pd.DataFrame(vals).isna().to_numpy()
    display_vals = pivot_df.fillna(0.0).to_numpy(dtype=float)

    im = ax.imshow(display_vals, aspect="auto", cmap="YlGnBu", vmin=0.0, vmax=100.0)
    ax.set_xticks(range(len(pivot_df.columns)))
    ax.set_xticklabels([f"M+{c}" for c in pivot_df.columns])
    ax.set_yticks(range(len(pivot_df.index)))
    ax.set_yticklabels(list(pivot_df.index))
    ax.set_xlabel("Months Since Signup")
    ax.set_ylabel("Signup Cohort")
    ax.set_title("Monthly Cohort Retention Heatmap (% Active)")

    for i in range(vals.shape[0]):
        for j in range(vals.shape[1]):
            if not masked[i, j]:
                val = vals[i, j]
                txt_color = "white" if val >= 55.0 else "#111827"
                ax.text(j, i, f"{val:.1f}%", ha="center", va="center", color=txt_color, fontsize=8)

    fig.colorbar(im, ax=ax, label="Retention (%)")
    fig.tight_layout()
    return fig


def render_dashboard() -> None:
    """Render the interactive AuraRetail Streamlit dashboard."""
    if st is None:
        raise RuntimeError("streamlit is not installed; install auraretail-agent[v21] to launch the UI")

    st.set_page_config(
        page_title="AuraRetail Autonomous DQ & Analyst",
        page_icon="📊",
        layout="wide",
    )
    st.title("AuraRetail Autonomous Data Quality, Attribution & Analyst")
    st.caption("v2.1.0 — sqlglot AST Guardrails | DuckDB / SQLite | Causal Impact | Grounded Q&A")

    output_dir = Path("artifacts")

    with st.sidebar:
        st.header("Pipeline Controls")
        exec_mode = st.selectbox("Execution Engine", options=["auto", "duckdb", "local", "sqlite"], index=0)
        n_customers = st.slider("Synthetic Customers", min_value=200, max_value=10000, value=5000, step=200)
        seed = st.number_input("Random Seed", min_value=1, max_value=999999, value=42, step=1)
        if st.button("Run Local Audit Pipeline", type="primary", use_container_width=True):
            with st.spinner("Running 6-stage AuraRetail audit pipeline..."):
                run_pipeline(
                    PipelineConfig(
                        mode=exec_mode,  # type: ignore[arg-type]
                        n_customers=int(n_customers),
                        seed=int(seed),
                        output_dir=output_dir,
                        save_history=True,
                    ),
                    entry_point="streamlit",
                )
            st.success("Audit pipeline completed and snapshot saved.")

        st.divider()
        st.subheader("Snapshot Selector")
        _, _, snapshots = load_dashboard_artifacts(output_dir=output_dir)
        latest_path = output_dir / "pipeline_report.json"
        options: list[tuple[str, Path]] = []
        if latest_path.exists():
            options.append(("Latest (pipeline_report.json)", latest_path))
        for snap in snapshots:
            options.append((f"History: {snap.name}", snap))

        selected_report_path: Path | None = None
        if options:
            labels = [lbl for lbl, _ in options]
            selected_lbl = st.selectbox("Active Report Snapshot", options=labels, index=0)
            selected_report_path = dict(options)[selected_lbl]

    report, catalog, _ = load_dashboard_artifacts(
        output_dir=output_dir,
        report_path=selected_report_path,
    )

    if report is None:
        st.info("No pipeline report found yet. Click **Run Local Audit Pipeline** in the sidebar to generate one.")
        return

    kpis = compute_overview_kpis(report)
    st.caption(
        f"Active Run: `{kpis['run_id']}` | Engine: `{kpis['execution_mode']}` | "
        f"Generated: `{report.generated_at_utc}`"
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("DQ Score", f"{kpis['dq_score']:.2f}/100")
    c2.metric("Revenue at Risk", f"${kpis['total_revenue_at_risk_usd']:,.2f}")
    c3.metric("Drifted Features", f"{kpis['drifted_features_count']}")
    c4.metric("SQL Guardrail Blocks", f"{kpis['sql_guardrail_blocks']}")

    if len(snapshots) >= 2:
        with st.expander("Snapshot Regression Diff (Latest vs Previous History)", expanded=False):
            prev_report = load_report(snapshots[1])
            diff = compare_runs(prev_report, report)
            st.write(
                f"Comparing `{diff.baseline_run_id}` -> `{diff.current_run_id}` | "
                f"DQ Delta: `{diff.dq_score_delta:+.2f}` | "
                f"RaR Delta: `${diff.revenue_at_risk_delta_usd:+,.2f}` | "
                f"Blocking: `{diff.has_blocking_regression}`"
            )
            if diff.regressions:
                st.dataframe(pd.DataFrame([r.model_dump() for r in diff.regressions]), use_container_width=True)
            else:
                st.success("Zero regressions detected against previous snapshot.")

    tab_overview, tab_rc_drift, tab_catalog, tab_sql, tab_qa = st.tabs(
        [
            "Overview & Business Impact",
            "Root-Cause & Drift",
            "Semantic Catalog",
            "Safe SQL Runner",
            "Grounded Q&A",
        ]
    )

    with tab_overview:
        st.subheader("Table Data Quality Audits")
        audit_rows = [
            {
                "table_name": t.table_name,
                "row_count": t.row_count,
                "column_count": t.column_count,
                "duplicate_pk_count": t.duplicate_pk_count,
                "cryptic_columns": ", ".join(t.cryptic_columns),
                "issue_count": len(t.issues),
                "dq_score": t.dq_score,
            }
            for t in report.table_audits
        ]
        st.dataframe(pd.DataFrame(audit_rows), use_container_width=True)

        col_l, col_r = st.columns(2)
        with col_l:
            st.subheader("Revenue-at-Risk (95% Wilson CI)")
            if report.revenue_at_risk:
                st.dataframe(
                    pd.DataFrame([r.model_dump() for r in report.revenue_at_risk]),
                    use_container_width=True,
                )
        with col_r:
            st.subheader("Stratified Causal Campaign Uplift")
            if report.campaign_uplift:
                st.dataframe(
                    pd.DataFrame([c.model_dump() for c in report.campaign_uplift]),
                    use_container_width=True,
                )

        st.subheader("Monthly Cohort Retention Heatmap")
        cohort_pivot = build_cohort_retention_pivot(report, metric="retention_rate")
        if not cohort_pivot.empty:
            fig = _render_cohort_heatmap_figure(cohort_pivot)
            st.pyplot(fig)
            plt.close(fig)
        else:
            st.info("No cohort retention cells available in this report.")

        st.subheader("Prioritized Recommendations")
        if report.recommendations:
            st.dataframe(pd.DataFrame([r.model_dump() for r in report.recommendations]), use_container_width=True)

    with tab_rc_drift:
        f_col1, f_col2 = st.columns(2)
        sig_only = f_col1.checkbox("Show significant root-cause slices only", value=False)
        drifted_only = f_col2.checkbox("Show drifted features only", value=False)

        st.subheader("Decision-Tree Root-Cause Slices")
        rc_df = build_root_cause_df(report, significant_only=sig_only)
        st.dataframe(rc_df, use_container_width=True)

        st.subheader("Temporal Feature Drift (PSI / Wasserstein / KS)")
        drift_df = build_drift_df(report, drifted_only=drifted_only)
        st.dataframe(drift_df, use_container_width=True)

        st.subheader("Holm-Bonferroni Hypothesis Tests")
        if report.hypothesis_tests:
            st.dataframe(pd.DataFrame([h.model_dump() for h in report.hypothesis_tests]), use_container_width=True)

    with tab_catalog:
        st.subheader("Governed Semantic Catalog Search")
        sc_c1, sc_c2, sc_c3, sc_c4 = st.columns([2, 1, 1, 1])
        search_q = sc_c1.text_input("Search column, business name, tag, or code mapping", value="")
        table_opts = ["ALL"] + sorted({e.table_name for e in catalog.entries}) if catalog else ["ALL"]
        tbl_sel = sc_c2.selectbox("Table", options=table_opts, index=0)
        pii_sel = sc_c3.selectbox("PII Level", options=["ALL", "NONE", "LOW", "MODERATE", "HIGH"], index=0)
        cryptic_flag = sc_c4.checkbox("Cryptic only", value=False)

        cat_df = filter_semantic_catalog_df(
            catalog,
            query=search_q,
            table_filter=tbl_sel,
            pii_filter=pii_sel,
            cryptic_only=cryptic_flag,
        )
        st.write(f"Matching catalog columns: **{len(cat_df)}**")
        st.dataframe(cat_df, use_container_width=True)

    with tab_sql:
        st.subheader("Read-Only Safe SQL Runner (AST + Byte-Budget Guarded)")
        preset_name = st.selectbox("Preset Queries", options=list(DEFAULT_SQL_PRESETS.keys()))
        sql_input = st.text_area("SQL Query (SELECT / WITH only)", value=DEFAULT_SQL_PRESETS[preset_name], height=140)
        row_limit = st.number_input("Row Limit", min_value=5, max_value=1000, value=100, step=25)
        if st.button("Execute Safe SQL", type="primary"):
            try:
                sql_df, sql_event, lineage = execute_dashboard_sql(
                    sql_input,
                    mode=exec_mode,
                    n_customers=int(n_customers),
                    seed=int(seed),
                    limit=int(row_limit),
                )
                st.success(
                    f"Query allowed ({sql_event.executor_type}) | "
                    f"estimated_bytes={sql_event.estimated_bytes:,} | rows={len(sql_df)}"
                )
                st.json({"guardrail": sql_event.model_dump(), "lineage": lineage})
                st.dataframe(sql_df, use_container_width=True)
            except SQLGuardrailError as exc:
                st.error(f"SQL Guardrail Blocked: {exc}")
            except Exception as exc:
                st.error(f"Execution Error: {exc}")

    with tab_qa:
        st.subheader("Grounded Analyst Q&A")
        question_input = st.text_input(
            "Ask a question grounded in the active audit report",
            value="What are the top root-cause slices and total revenue at risk?",
        )
        if st.button("Ask Analyst", type="primary"):
            qa_resp = ask_dashboard_question(question_input, report, catalog=catalog)
            st.markdown(f"**Mode:** `{qa_resp.mode}` | **Run ID:** `{qa_resp.run_id}`")
            st.info(qa_resp.answer)
            if qa_resp.citations:
                st.write("**Citations:** " + ", ".join(f"`{c}`" for c in qa_resp.citations))


def _is_streamlit_runtime() -> bool:
    if st is None or __name__ != "__main__":
        return False
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx

        return get_script_run_ctx() is not None
    except Exception:
        return False


if _is_streamlit_runtime():
    render_dashboard()
