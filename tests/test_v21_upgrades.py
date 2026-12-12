"""Comprehensive tests for AuraRetail v2.1.0 Wave 1 & Wave 2 upgrades."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import app as dashboard_app
from auraretail_agent import (
    DuckDBExecutor,
    EvalBenchmarkReport,
    PipelineConfig,
    PipelineInsightsReport,
    SQLGuardrailError,
    SQLGuardrailValidator,
    answer_question,
    compare_runs,
    compute_causal_campaign_uplift,
    compute_cohort_retention,
    compute_revenue_at_risk,
    extract_lineage,
    is_duckdb_available,
    list_snapshots,
    load_report,
    run_pipeline,
    save_snapshot,
    transpile_sql,
    uses_sqlglot,
)
from auraretail_agent.data_loader import AuraRetailDataset, load_local_dataset
from auraretail_agent.evals import run_all_evals
from auraretail_agent.hypothesis_engine import SelfCorrectingSQLRunner
from auraretail_agent.mcp_server import (
    TOOL_REGISTRY,
    call_tool,
    create_mcp_server,
    get_tool_definitions,
)


def _mini_dataset(tmp_path: Path, n_customers: int = 180) -> AuraRetailDataset:
    return load_local_dataset(
        data_dir=tmp_path / "generated",
        campaigns_csv=tmp_path / "campaigns.csv",
        n_customers=n_customers,
        seed=42,
        regenerate=True,
    )


def test_sqlglot_ast_guardrails_transpile_and_lineage() -> None:
    assert uses_sqlglot() is True

    adversarial = [
        "WITH x AS (DELETE FROM orders RETURNING *) SELECT * FROM x",
        "WITH a AS (SELECT 1), b AS (INSERT INTO customers VALUES ('1')) SELECT * FROM b",
        "SELECT * FROM (UPDATE customers SET churned = 1 RETURNING *) AS sub",
        "SELECT * FROM read_csv('secret.csv')",
        "SELECT * FROM read_csv_auto('/etc/passwd')",
        "SELECT * FROM read_parquet('secret.parquet')",
        "SELECT * INTO evil_tbl FROM customers",
        "PRAGMA table_info(customers)",
        "ATTACH DATABASE ':memory:' AS aux",
        "EXPORT DATA OPTIONS(uri='gs://b/*') AS SELECT 1",
    ]
    for bad_sql in adversarial:
        with pytest.raises(SQLGuardrailError):
            SQLGuardrailValidator.validate_readonly_ast(bad_sql)

    benign_lit = "SELECT 'DROP' AS label, COUNT(*) AS n FROM customers"
    assert SQLGuardrailValidator.validate_readonly_ast(benign_lit) == benign_lit

    bq_sql = (
        "SELECT region, SAFE_DIVIDE(COUNTIF(rev_adj_flg = 'Y'), COUNT(*)) AS return_rate "
        "FROM `my_proj.auraretail_ds.orders` GROUP BY region"
    )
    sqlite_sql = transpile_sql(bq_sql, read_dialect="bigquery", write_dialect="sqlite")
    duck_sql = transpile_sql(bq_sql, read_dialect="bigquery", write_dialect="duckdb")
    assert "COUNTIF" not in sqlite_sql.upper()
    assert "SAFE_DIVIDE" not in sqlite_sql.upper()
    assert "COUNTIF" not in duck_sql.upper()
    assert "SAFE_DIVIDE" not in duck_sql.upper()

    cte_sql = (
        "WITH base AS (SELECT customer_id, region FROM customers) "
        "SELECT b.region, COUNT(o.order_id) AS order_cnt "
        "FROM base AS b LEFT JOIN orders AS o ON b.customer_id = o.customer_id "
        "GROUP BY b.region"
    )
    lineage = extract_lineage(cte_sql)
    assert "base" in lineage["ctes"]
    assert set(lineage["tables"]) == {"customers", "orders"}
    assert "b.region" in lineage["columns"]
    assert "order_cnt" in lineage["output_columns"]


def test_duckdb_executor_introspection_explain_and_self_correction(tmp_path: Path) -> None:
    assert is_duckdb_available() is True
    ds = _mini_dataset(tmp_path, n_customers=160)
    executor = DuckDBExecutor(ds)
    try:
        schema = executor.introspect_schema()
        for expected in (
            "customers",
            "orders",
            "support_tickets",
            "web_events",
            "marketing_campaigns",
            "v_customer_churn_features",
            "v_daily_region_revenue",
        ):
            assert expected in schema

        df_view = executor.execute_query("SELECT COUNT(*) AS n FROM v_customer_churn_features")
        assert int(df_view["n"].iloc[0]) == 160

        plan = executor.explain_query_plan("SELECT customer_id, region FROM customers")
        assert "customers" in plan["referenced_tables"]
        assert plan["estimated_bytes"] > 0
        assert len(plan["plan_details"]) >= 1

        runner = SelfCorrectingSQLRunner(executor=executor, max_retries=3)
        df_bq, bq_repairs = runner.run(
            "duckdb_bq_repair",
            "SELECT SAFE_DIVIDE(COUNTIF(rev_adj_flg = 'Y'), COUNT(*)) AS rr FROM orders",
        )
        assert len(df_bq) == 1
        assert 0.0 <= float(df_bq["rr"].iloc[0]) <= 1.0
        assert len(bq_repairs) >= 1 and all(r.succeeded for r in bq_repairs)

        df_alias, alias_repairs = runner.run(
            "duckdb_alias_repair",
            "SELECT c.customer_id, mc.campaign_name FROM customers AS c "
            "LEFT JOIN campaigns AS mc ON c.campaign_id = mc.campaign_id",
        )
        assert len(df_alias) == 160
        assert len(alias_repairs) == 2
        assert all(r.succeeded for r in alias_repairs)
    finally:
        executor.close()


def test_business_impact_rar_cohorts_and_causal_ate(tmp_path: Path) -> None:
    # 1. Clean spend exclusion of rev_adj_flg == 'Y' + Wilson CI bounds
    customers = pd.DataFrame(
        [
            {
                "customer_id": f"C{i:03d}",
                "signup_date": "2026-01-15" if i < 20 else "2026-02-15",
                "tenure_days": 200,
                "region": "LATAM" if i < 15 else "Europe",
                "age_band": "25-34",
                "cust_tier_cd": 3 if i < 15 else 1,
                "primary_channel": "WEB",
                "chnl_src_id": 10,
                "email_opt_in": 1,
                "last_campaign_id": "CMP-1" if i % 2 == 0 else "",
                "churned": 1 if i < 15 else 0,
            }
            for i in range(40)
        ]
    )
    orders_rows = []
    for i in range(40):
        # First 5 customers ONLY have adjusted ('Y') orders -> clean LTV MUST be $0
        flg = "Y" if i < 5 else "N"
        orders_rows.append(
            {
                "order_id": f"O{i:04d}",
                "customer_id": f"C{i:03d}",
                "order_date": "2026-02-20",
                "region": "LATAM" if i < 15 else "Europe",
                "product_category": "Apparel",
                "quantity": 1,
                "gross_amount_usd": 1000.0 if i < 5 else 200.0,
                "discount_usd": 0.0,
                "net_amount_usd": 1000.0 if i < 5 else 200.0,
                "rev_adj_flg": flg,
                "order_channel": "WEB",
            }
        )
    orders = pd.DataFrame(orders_rows)
    tickets = pd.DataFrame(
        [
            {
                "ticket_id": "T1",
                "customer_id": "C000",
                "created_date": "2026-02-21",
                "issue_category": "Refund_Delay",
                "resolution_hours": 10.0,
                "is_escalated": 0,
                "csat_score": 4.0,
            }
        ]
    )
    events = pd.DataFrame(
        [
            {
                "event_id": "E1",
                "customer_id": "C000",
                "event_timestamp": "2026-02-21T10:00:00",
                "event_type": "page_view",
                "session_duration_sec": 60,
                "device_type": "desktop",
            }
        ]
    )
    campaigns = pd.DataFrame(
        [
            {
                "campaign_id": "CMP-1",
                "campaign_name": "Test_Camp",
                "channel": "Email",
                "start_date": "2026-01-01",
                "end_date": "2026-03-01",
                "discount_pct": 10.0,
                "spend_usd": 1000.0,
                "target_tier_cd": 1,
            }
        ]
    )
    tables = {
        "customers": customers,
        "orders": orders,
        "support_tickets": tickets,
        "web_events": events,
        "marketing_campaigns": campaigns,
    }

    # Verify customer slice with only rev_adj_flg == 'Y' produces $0 clean LTV and $0 RaR
    from auraretail_agent.schemas import RootCauseSlice

    adj_only_slice = RootCauseSlice(
        slice_id="RCS-TEST-001",
        table_name="customers",
        anomaly_scope="test",
        predicate="region == 'LATAM'",
        slice_size=15,
        anomaly_count=10,
        slice_anomaly_rate_pct=66.67,
        global_anomaly_rate_pct=25.0,
        lift=2.67,
        p_value=0.001,
        adjusted_p_value=0.001,
        significant=True,
        summary="test",
    )
    rar_items, total_rar = compute_revenue_at_risk(tables, root_cause_slices=[adj_only_slice], random_state=42)
    assert len(rar_items) >= 2
    latam_item = next(r for r in rar_items if r.slice_id == "RCS-TEST-001")
    # 5 customers had $1000 rev_adj_flg='Y' excluded; 10 customers had $200 rev_adj_flg='N' -> mean LTV = 2000/15 = 133.33
    assert latam_item.mean_ltv_usd == pytest.approx(2000.0 / 15.0, abs=0.05)
    for item in rar_items:
        assert 0.0 <= item.mean_churn_prob <= 1.0
        assert item.ci_low_usd <= item.expected_revenue_at_risk_usd <= item.ci_high_usd
    assert total_rar >= 0.0

    # Cohort retention triangle bounds & clean revenue exclusion
    cohorts = compute_cohort_retention(tables, max_cohorts=12)
    assert len(cohorts) >= 2
    for cell in cohorts:
        assert 0.0 <= cell.retention_rate <= 1.0
        assert cell.active_customers <= cell.cohort_size
        assert cell.months_since_signup >= 0
    jan_cell = next(c for c in cohorts if c.signup_month == "2026-01")
    # C000..C004 (5 customers) have rev_adj_flg=='Y' ($1000 each excluded); C005..C019 (15 customers) have $200 each = $3000
    assert jan_cell.net_revenue_usd == pytest.approx(3000.0, abs=0.01)

    # 2. Causal ATE separating selection bias:
    # Stratum 1 (VIP, NA): baseline churn 10%, treated churn 10% (true ATE = 0 pp), 90% treated!
    # Stratum 3 (Standard, LATAM): baseline churn 50%, treated churn 50% (true ATE = 0 pp), 10% treated!
    # Naive pooled ATE sees treated mostly VIP -> artificially looks like large positive retention uplift!
    bias_rows = []
    cid = 1
    for _ in range(180):  # VIP treated
        bias_rows.append(
            {
                "customer_id": f"B{cid}",
                "cust_tier_cd": 1,
                "region": "North America",
                "last_campaign_id": "CMP-BIAS",
                "churned": 1 if cid % 10 == 0 else 0,
            }
        )
        cid += 1
    for _ in range(20):  # VIP control
        bias_rows.append(
            {
                "customer_id": f"B{cid}",
                "cust_tier_cd": 1,
                "region": "North America",
                "last_campaign_id": "",
                "churned": 1 if cid % 10 == 0 else 0,
            }
        )
        cid += 1
    for _ in range(20):  # Standard treated
        bias_rows.append(
            {
                "customer_id": f"B{cid}",
                "cust_tier_cd": 3,
                "region": "LATAM",
                "last_campaign_id": "CMP-BIAS",
                "churned": cid % 2,
            }
        )
        cid += 1
    for _ in range(180):  # Standard control
        bias_rows.append(
            {
                "customer_id": f"B{cid}",
                "cust_tier_cd": 3,
                "region": "LATAM",
                "last_campaign_id": "",
                "churned": cid % 2,
            }
        )
        cid += 1

    bias_tables = {
        "customers": pd.DataFrame(bias_rows),
        "marketing_campaigns": pd.DataFrame(
            [{"campaign_id": "CMP-BIAS", "campaign_name": "VIP_Confused"}]
        ),
    }
    uplift = compute_causal_campaign_uplift(bias_tables)
    assert len(uplift) == 1
    est = uplift[0]
    assert est.naive_ate_pp > 20.0
    assert abs(est.stratified_ate_pp) < 2.0
    assert est.selection_bias_pp > 20.0
    assert est.significant is False


def test_snapshot_diff_atomic_save_and_regression_severities(tmp_path: Path) -> None:
    cfg = PipelineConfig(
        mode="local",
        n_customers=200,
        seed=42,
        data_dir=tmp_path / "generated",
        campaigns_csv=tmp_path / "campaigns.csv",
        output_dir=tmp_path / "artifacts",
        log_path=tmp_path / "logs" / "trace.jsonl",
        regenerate=True,
        save_history=True,
    )
    baseline = run_pipeline(config=cfg, entry_point="pytest_snap")
    snaps = list_snapshots(cfg.output_dir)
    assert len(snaps) == 1
    assert load_report(snaps[0]).run_id == baseline.run_id

    # 1. OK comparison (identical reports -> 0 regressions)
    ok_diff = compare_runs(baseline, baseline)
    assert ok_diff.regressions == []
    assert ok_diff.has_blocking_regression is False

    # 2. WARNING comparison (DQ drop 3.0 pts)
    warn_report = baseline.model_copy(
        update={
            "run_id": "run-warn",
            "overall_dq_score": max(0.0, round(baseline.overall_dq_score - 3.0, 2)),
        }
    )
    snap_warn = save_snapshot(warn_report, cfg.output_dir)
    assert snap_warn.exists()
    assert len(list_snapshots(cfg.output_dir)) == 2

    warn_diff = compare_runs(baseline, warn_report)
    assert warn_diff.has_blocking_regression is False
    assert any(r.regression_type == "dq_score_drop" and r.severity == "WARNING" for r in warn_diff.regressions)

    # 3. CRITICAL comparison (DQ drop 7.0 pts + RaR surge +60%)
    crit_report = baseline.model_copy(
        update={
            "run_id": "run-crit",
            "overall_dq_score": max(0.0, round(baseline.overall_dq_score - 7.0, 2)),
            "total_revenue_at_risk_usd": round(baseline.total_revenue_at_risk_usd * 1.65 + 100.0, 2),
        }
    )
    crit_diff = compare_runs(baseline, crit_report)
    assert crit_diff.has_blocking_regression is True
    assert any(r.severity == "CRITICAL" for r in crit_diff.regressions)
    assert any(ann.startswith("::error ") for ann in crit_diff.github_annotations)


def test_qa_engine_deterministic_mocked_gemini_and_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = PipelineConfig(
        mode="local",
        n_customers=220,
        seed=42,
        data_dir=tmp_path / "generated",
        campaigns_csv=tmp_path / "campaigns.csv",
        output_dir=tmp_path / "artifacts",
        log_path=tmp_path / "logs" / "trace.jsonl",
        regenerate=True,
    )
    report = run_pipeline(config=cfg, entry_point="pytest_qa")

    # 1. Deterministic fallback when GEMINI_API_KEY is absent
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    det_resp = answer_question(
        "What are the top root-cause slices and total revenue at risk?",
        report,
    )
    assert det_resp.mode == "deterministic_fallback"
    assert det_resp.run_id == report.run_id
    assert any(c.startswith("run_id=") for c in det_resp.citations)
    assert any(c.startswith("total_revenue_at_risk_usd=") for c in det_resp.citations)

    # 2. Mocked google-genai path when GEMINI_API_KEY is set
    class _FakeModels:
        def generate_content(self, model: str, contents: str) -> SimpleNamespace:
            assert model == "gemini-2.5-flash"
            assert report.run_id in contents
            return SimpleNamespace(text=f"Grounded Gemini summary for {report.run_id}.")

    class _FakeClient:
        def __init__(self, api_key: str) -> None:
            assert api_key == "fake-test-key"
            self.models = _FakeModels()

    fake_google = SimpleNamespace(genai=SimpleNamespace(Client=_FakeClient))
    monkeypatch.setitem(sys.modules, "google", fake_google)
    monkeypatch.setitem(sys.modules, "google.genai", fake_google.genai)
    monkeypatch.setenv("GEMINI_API_KEY", "fake-test-key")

    gem_resp = answer_question("Summarize DQ score and revenue at risk", report)
    assert gem_resp.mode == "gemini_grounded"
    assert gem_resp.model_name == "gemini-2.5-flash"
    assert report.run_id in gem_resp.answer
    assert len(gem_resp.citations) >= 1

    # 3. Graceful fallback if Gemini raises an exception
    class _BoomClient:
        def __init__(self, api_key: str) -> None:
            raise RuntimeError("simulated Gemini outage")

    monkeypatch.setattr(fake_google.genai, "Client", _BoomClient)
    fb_resp = answer_question("What is the DQ score?", report)
    assert fb_resp.mode == "deterministic_fallback"
    assert f"dq_score={report.overall_dq_score}" in fb_resp.citations


def test_evals_harness_and_cli(tmp_path: Path) -> None:
    bench = run_all_evals(seed=42)
    assert bench.all_passed is True
    assert bench.overall_passed is True
    assert len(bench.suites) == 4
    by_name = {s.suite_name: s for s in bench.suites}
    assert by_name["root_cause_planted_cohorts"].metrics["precision_at_k"] >= 0.75
    assert by_name["root_cause_planted_cohorts"].metrics["recall_at_k"] >= 0.75
    assert by_name["drift_null_and_shift"].metrics["false_positive_rate"] <= 0.0
    assert by_name["drift_null_and_shift"].metrics["detection_rate"] >= 1.0
    assert by_name["sql_self_correction_recovery"].metrics["recovery_rate"] >= 1.0
    assert by_name["sql_guardrail_adversarial"].metrics["guardrail_block_rate"] >= 1.0
    assert by_name["sql_guardrail_adversarial"].metrics["benign_allow_rate"] >= 1.0

    # Test CLI script directly via importlib
    import importlib.util

    cli_path = Path(__file__).resolve().parent.parent / "evals" / "run_evals.py"
    spec = importlib.util.spec_from_file_location("run_evals_cli", cli_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    out_json = tmp_path / "eval_out.json"
    rc = mod.main(["--seed", "42", "--json", "--output", str(out_json)])
    assert rc == 0
    assert out_json.exists()
    reloaded = EvalBenchmarkReport.model_validate_json(out_json.read_text(encoding="utf-8"))
    assert reloaded.all_passed is True


def test_mcp_server_tools_guardrails_and_fastmcp_instance(tmp_path: Path) -> None:
    defs = get_tool_definitions()
    assert len(defs) == 7
    expected_tools = {
        "audit_data",
        "discover_root_causes",
        "check_drift",
        "get_semantic_catalog",
        "run_safe_sql",
        "compute_business_impact",
        "ask_analyst",
    }
    assert {d["name"] for d in defs} == expected_tools
    assert set(TOOL_REGISTRY.keys()) == expected_tools

    data_dir = tmp_path / "generated"
    camp_csv = tmp_path / "campaigns.csv"
    out_dir = tmp_path / "artifacts"

    audit_res = call_tool(
        "audit_data",
        mode="duckdb",
        n_customers=150,
        seed=42,
        data_dir=str(data_dir),
        campaigns_csv=str(camp_csv),
        output_dir=str(out_dir),
    )
    assert audit_res["execution_mode"] == "duckdb"
    assert audit_res["dataset_summary"]["customers"] == 150

    sql_res = call_tool(
        "run_safe_sql",
        sql="SELECT region, COUNT(*) AS n FROM customers GROUP BY region ORDER BY n DESC",
        mode="duckdb",
        n_customers=150,
        seed=42,
        data_dir=str(data_dir),
        campaigns_csv=str(camp_csv),
    )
    assert sql_res["row_count_total"] >= 1
    assert sql_res["guardrail"]["guardrail_status"] == "allowed"
    assert "customers" in sql_res["lineage"]["tables"]

    with pytest.raises(SQLGuardrailError):
        call_tool("run_safe_sql", sql="DROP TABLE customers")
    with pytest.raises(SQLGuardrailError):
        call_tool("run_safe_sql", sql="SELECT * FROM read_csv('secret.csv')")

    rc_res = call_tool(
        "discover_root_causes",
        n_customers=150,
        seed=42,
        data_dir=str(data_dir),
        campaigns_csv=str(camp_csv),
    )
    assert "slices" in rc_res

    drift_res = call_tool(
        "check_drift",
        n_customers=150,
        seed=42,
        data_dir=str(data_dir),
        campaigns_csv=str(camp_csv),
    )
    assert drift_res["total_features_checked"] >= 1

    cat_res = call_tool(
        "get_semantic_catalog",
        n_customers=150,
        seed=42,
        table_name="customers",
        search="cust_tier_cd",
        data_dir=str(data_dir),
        campaigns_csv=str(camp_csv),
    )
    assert cat_res["filtered_count"] == 1
    assert cat_res["entries"][0]["column_name"] == "cust_tier_cd"

    bi_res = call_tool(
        "compute_business_impact",
        n_customers=150,
        seed=42,
        data_dir=str(data_dir),
        campaigns_csv=str(camp_csv),
    )
    assert bi_res["total_revenue_at_risk_usd"] >= 0.0

    qa_res = call_tool(
        "ask_analyst",
        question="What is the overall DQ score and revenue at risk?",
        report_path=str(out_dir / "pipeline_report.json"),
    )
    assert qa_res["run_id"] == audit_res["run_id"]

    server = create_mcp_server("auraretail-test")
    assert server.name == "auraretail-test"


def test_app_dashboard_pure_helpers(tmp_path: Path) -> None:
    cfg = PipelineConfig(
        mode="local",
        n_customers=200,
        seed=42,
        data_dir=tmp_path / "generated",
        campaigns_csv=tmp_path / "campaigns.csv",
        output_dir=tmp_path / "artifacts",
        log_path=tmp_path / "logs" / "trace.jsonl",
        regenerate=True,
        save_history=True,
    )
    report = run_pipeline(config=cfg, entry_point="pytest_app")

    loaded_report, loaded_cat, snaps = dashboard_app.load_dashboard_artifacts(output_dir=cfg.output_dir)
    assert loaded_report is not None and loaded_report.run_id == report.run_id
    assert loaded_cat is not None and loaded_cat.cryptic_columns_resolved == 4
    assert len(snaps) == 1

    kpis = dashboard_app.compute_overview_kpis(loaded_report)
    assert kpis["dq_score"] == round(report.overall_dq_score, 2)
    assert kpis["total_revenue_at_risk_usd"] == round(report.total_revenue_at_risk_usd, 2)
    assert kpis["sql_guardrail_blocks"] == 0

    rc_all = dashboard_app.build_root_cause_df(loaded_report, significant_only=False)
    rc_sig = dashboard_app.build_root_cause_df(loaded_report, significant_only=True)
    assert len(rc_all) == len(loaded_report.root_cause_slices)
    assert len(rc_sig) <= len(rc_all)

    drift_all = dashboard_app.build_drift_df(loaded_report, drifted_only=False)
    drift_only = dashboard_app.build_drift_df(loaded_report, drifted_only=True)
    assert len(drift_all) == len(loaded_report.drift_metrics)
    assert len(drift_only) <= len(drift_all)

    cohort_piv = dashboard_app.build_cohort_retention_pivot(loaded_report, metric="retention_rate")
    assert not cohort_piv.empty
    vals = cohort_piv.to_numpy(dtype=float)
    finite_vals = vals[~np.isnan(vals)]
    assert np.all((finite_vals >= 0.0) & (finite_vals <= 100.0))

    cryptic_df = dashboard_app.filter_semantic_catalog_df(loaded_cat, cryptic_only=True)
    assert len(cryptic_df) == 4
    tier_df = dashboard_app.filter_semantic_catalog_df(
        loaded_cat,
        query="cust_tier_cd",
        table_filter="customers",
    )
    assert len(tier_df) == 1
    assert tier_df.iloc[0]["column_name"] == "cust_tier_cd"

    sql_df, sql_evt, lineage = dashboard_app.execute_dashboard_sql(
        "SELECT region, COUNT(*) AS cnt FROM customers GROUP BY region",
        mode="duckdb",
        n_customers=200,
        seed=42,
        data_dir=cfg.data_dir,
        campaigns_csv=cfg.campaigns_csv,
    )
    assert len(sql_df) >= 1
    assert sql_evt.guardrail_status == "allowed"
    assert "customers" in lineage["tables"]

    with pytest.raises(SQLGuardrailError):
        dashboard_app.execute_dashboard_sql("DROP TABLE customers")

    qa = dashboard_app.ask_dashboard_question(
        "What are the top root-cause slices and total revenue at risk?",
        loaded_report,
        catalog=loaded_cat,
    )
    assert qa.run_id == loaded_report.run_id
    assert len(qa.citations) >= 1
