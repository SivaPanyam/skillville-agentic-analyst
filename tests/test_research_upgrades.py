"""Tests for research upgrades: root-cause attribution, drift, semantic catalog, and SQL guardrails."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from auraretail_agent import (
    PipelineConfig,
    PipelineInsightsReport,
    SQLGuardrailError,
    SQLGuardrailValidator,
    SemanticCatalog,
    run_pipeline,
)
from auraretail_agent.data_loader import AuraRetailDataset, BigQueryExecutor, SQLiteExecutor, load_local_dataset
from auraretail_agent.drift_monitor import (
    compare_dataframes,
    compute_categorical_drift,
    compute_numeric_drift,
    generate_semantic_catalog,
    run_temporal_drift_audit,
)
from auraretail_agent.hypothesis_engine import SelfCorrectingSQLRunner
from auraretail_agent.observability import TraceLogger
from auraretail_agent.pipeline import compute_dataset_fingerprint
from auraretail_agent.root_cause import (
    _simplify_path_conditions,
    discover_root_cause_slices,
    run_root_cause_attribution,
)
from auraretail_agent.schemas import _atomic_write_text


def _mini_dataset(tmp_path: Path, n_customers: int = 250) -> AuraRetailDataset:
    return load_local_dataset(
        data_dir=tmp_path / "generated",
        campaigns_csv=tmp_path / "campaigns.csv",
        n_customers=n_customers,
        seed=42,
        regenerate=True,
    )


def test_root_cause_slice_lift_and_edge_cases(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    n = 200
    regions = np.array(["LATAM"] * 40 + ["North America"] * 80 + ["Europe"] * 80)
    channels = np.array(["STORE_POS"] * 40 + ["WEB"] * 80 + ["MOBILE_APP"] * 80)
    # Concentrating anomalies heavily in LATAM / STORE_POS
    anom = np.zeros(n, dtype=bool)
    anom[:28] = True
    anom[40:44] = True
    df = pd.DataFrame(
        {
            "region": regions,
            "order_channel": channels,
            "quantity": rng.integers(1, 4, size=n),
        }
    )

    slices = discover_root_cause_slices(
        df=df,
        anomaly_mask=pd.Series(anom),
        feature_columns=["region", "order_channel", "quantity"],
        table_name="orders",
        anomaly_scope="test_outliers",
        max_depth=3,
        top_k=5,
        random_state=42,
    )
    assert len(slices) >= 1
    top = slices[0]
    assert top.lift > 3.0
    assert top.significant is True
    assert top.adjusted_p_value < 0.05
    assert top.slice_size >= top.anomaly_count > 0

    # Edge cases returning []
    assert discover_root_cause_slices(df.head(3), pd.Series([True, False, False]), ["region"], "t", "s") == []
    assert discover_root_cause_slices(df, pd.Series([False] * n), ["region"], "t", "s") == []
    assert discover_root_cause_slices(df, pd.Series([True] * n), ["region"], "t", "s") == []

    const_df = pd.DataFrame({"c1": ["A"] * 20, "c2": [1] * 20})
    const_mask = pd.Series([True] * 5 + [False] * 15)
    assert discover_root_cause_slices(const_df, const_mask, ["c1", "c2"], "t", "s") == []

    # End-to-end attribution on AuraRetail tables without tautology or leakage
    ds = _mini_dataset(tmp_path, n_customers=250)
    attributed = run_root_cause_attribution(ds.tables, top_k=6, random_state=42)
    assert len(attributed) >= 1
    for sl in attributed:
        if sl.table_name == "orders":
            for forbidden in ("net_amount_usd", "gross_amount_usd", "discount_usd"):
                assert forbidden not in sl.predicate
        if sl.table_name == "customers":
            assert "churned" not in sl.predicate
            assert "customer_id" not in sl.predicate


def test_drift_monitoring_numeric_categorical_and_constant_baseline(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    base_num = pd.Series(rng.normal(100.0, 10.0, size=500))
    same_num = pd.Series(rng.normal(100.0, 10.0, size=500))
    shifted_num = pd.Series(rng.normal(160.0, 15.0, size=500))

    stable_metric = compute_numeric_drift(base_num, same_num, "orders", "net_amount_usd")
    assert stable_metric.psi < 0.10
    assert stable_metric.drifted is False
    assert stable_metric.severity == "INFO"

    shifted_metric = compute_numeric_drift(base_num, shifted_num, "orders", "net_amount_usd")
    assert shifted_metric.psi >= 0.25
    assert shifted_metric.wasserstein_distance > 40.0
    assert shifted_metric.ks_statistic > 0.5
    assert shifted_metric.p_value < 0.001
    assert shifted_metric.drifted is True
    assert shifted_metric.severity == "CRITICAL"

    # Constant baseline guard
    const_base = pd.Series([10.0] * 100)
    const_curr = pd.Series([25.0] * 100)
    const_metric = compute_numeric_drift(const_base, const_curr, "orders", "const_col")
    assert const_metric.psi > 0.25
    assert const_metric.wasserstein_distance == pytest.approx(15.0)
    assert const_metric.ks_statistic == pytest.approx(1.0)

    # Categorical drift (TVD in wasserstein_distance, max delta in ks_statistic)
    cat_base = pd.Series(["WEB"] * 70 + ["MOBILE_APP"] * 20 + ["STORE_POS"] * 10)
    cat_shift = pd.Series(["WEB"] * 10 + ["MOBILE_APP"] * 20 + ["STORE_POS"] * 70)
    cat_metric = compute_categorical_drift(cat_base, cat_shift, "orders", "order_channel")
    assert cat_metric.feature_type == "categorical"
    assert cat_metric.psi >= 0.25
    assert cat_metric.wasserstein_distance == pytest.approx(0.60, abs=1e-4)  # TVD
    assert cat_metric.ks_statistic == pytest.approx(0.60, abs=1e-4)  # max delta
    assert cat_metric.p_value < 0.001
    assert cat_metric.drifted is True

    # compare_dataframes & run_temporal_drift_audit
    df_a = pd.DataFrame({"x": base_num, "cat": ["A"] * 250 + ["B"] * 250})
    df_b = pd.DataFrame({"x": shifted_num, "cat": ["A"] * 50 + ["B"] * 450})
    compared = compare_dataframes(df_a, df_b, table_name="synthetic")
    assert len(compared) == 2
    assert all(m.drifted for m in compared)

    ds = _mini_dataset(tmp_path, n_customers=250)
    temporal = run_temporal_drift_audit(ds.tables)
    assert len(temporal) > 0


def test_semantic_catalog_cryptic_resolution_and_pii_masking(tmp_path: Path) -> None:
    ds = _mini_dataset(tmp_path, n_customers=120)
    out_path = tmp_path / "semantic_catalog.json"
    catalog = generate_semantic_catalog(ds.tables, output_path=out_path)

    assert out_path.exists()
    reloaded = SemanticCatalog.model_validate_json(out_path.read_text(encoding="utf-8"))
    assert reloaded.cryptic_columns_resolved == 4

    by_key = {(e.table_name, e.column_name): e for e in reloaded.entries}
    for tbl, col in (
        ("customers", "cust_tier_cd"),
        ("customers", "chnl_src_id"),
        ("orders", "rev_adj_flg"),
        ("marketing_campaigns", "target_tier_cd"),
    ):
        entry = by_key[(tbl, col)]
        assert entry.is_cryptic is True
        assert len(entry.code_mappings) >= 2
        assert entry.recommended_dataplex_tag == "semantic.legacy_coded_dimension"

    # email_opt_in must remain NONE PII
    opt_in = by_key[("customers", "email_opt_in")]
    assert opt_in.pii_classification == "NONE"

    # HIGH PII columns must have masked sample values
    cust_pk = by_key[("customers", "customer_id")]
    assert cust_pk.pii_classification == "HIGH"
    assert cust_pk.recommended_dataplex_tag == "governance.pii_direct_identifier"
    assert cust_pk.sample_values == ["[MASKED_PII]", "[MASKED_PII]", "[MASKED_PII]"]


def test_sql_guardrails_ast_budget_dry_run_and_self_correction(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. AST blocking across forbidden keywords and multi-statement queries
    forbidden_queries = [
        "DROP TABLE customers",
        "DELETE FROM orders",
        "UPDATE customers SET churned = 0",
        "INSERT INTO customers VALUES ('1')",
        "ALTER TABLE customers ADD COLUMN foo TEXT",
        "MERGE INTO customers USING orders ON customers.customer_id = orders.customer_id WHEN MATCHED THEN DELETE",
        "TRUNCATE TABLE orders",
        "CREATE TABLE evil (id INT)",
        "REPLACE INTO customers VALUES ('1')",
        "GRANT SELECT ON customers TO public",
        "REVOKE SELECT ON customers FROM public",
        "EXEC sp_help",
        "EXECUTE immediate 'SELECT 1'",
        "ATTACH DATABASE ':memory:' AS aux",
        "DETACH DATABASE aux",
        "PRAGMA table_info(customers)",
        "VACUUM",
        "CALL my_proc()",
        "EXPORT DATA OPTIONS(uri='gs://b/*') AS SELECT 1",
        "LOAD DATA INFILE 'x.csv' INTO TABLE customers",
        "SELECT 1; DROP TABLE customers",
        "WITH x AS (DELETE FROM orders) SELECT * FROM x",
    ]
    for q in forbidden_queries:
        with pytest.raises(SQLGuardrailError):
            SQLGuardrailValidator.validate_readonly_ast(q)

    # 2. String literal containing 'DROP' is allowed
    literal_sql = "SELECT 'DROP' AS label, COUNT(*) AS n FROM customers"
    assert SQLGuardrailValidator.validate_readonly_ast(literal_sql) == literal_sql

    ds = _mini_dataset(tmp_path, n_customers=150)
    executor = SQLiteExecutor(ds)
    try:
        df_lit = executor.execute_query(literal_sql)
        assert df_lit.loc[0, "label"] == "DROP"
        assert int(df_lit.loc[0, "n"]) == 150

        # 3. SQLite EXPLAIN QUERY PLAN + tight byte budget blocks execution
        plan = executor.explain_query_plan("SELECT * FROM customers")
        assert plan["estimated_bytes"] > 100
        assert "customers" in plan["referenced_tables"]

        tight_validator = SQLGuardrailValidator(max_bytes_billed=100)
        trace_log = TraceLogger(run_id="run-guard", entry_point="pytest", log_path=tmp_path / "guard.jsonl")
        tight_runner = SelfCorrectingSQLRunner(
            executor=executor,
            max_retries=3,
            logger=trace_log,
            validator=tight_validator,
        )
        with pytest.raises(SQLGuardrailError):
            tight_runner.run("budget_exceeded_query", "SELECT * FROM customers")
        assert tight_validator.summarize().blocked_count == 1

        # DDL/DML blocked immediately without entering retry loop
        with pytest.raises(SQLGuardrailError):
            tight_runner.run("ddl_blocked", "DROP TABLE customers")
        assert tight_validator.summarize().blocked_count == 2

        # 4. Self-correction still repairs missing table/column with normal budget
        ok_validator = SQLGuardrailValidator(max_bytes_billed=100 * 1024 * 1024)
        ok_runner = SelfCorrectingSQLRunner(
            executor=executor,
            max_retries=3,
            logger=trace_log,
            validator=ok_validator,
        )
        df_repaired, repairs = ok_runner.run(
            "repair_with_guardrails",
            """
            SELECT c.customer_id, mc.campaign_name
            FROM customers AS c
            LEFT JOIN campaigns AS mc ON c.campaign_id = mc.campaign_id
            """,
        )
        assert len(df_repaired) == 150
        assert len(repairs) == 2
        assert all(r.succeeded for r in repairs)
        assert ok_validator.summarize().allowed_count == 1
    finally:
        executor.close()

    # 5. Mocked BigQuery dry-run byte budget enforcement
    bq = BigQueryExecutor(project_id="demo-proj", dataset_id="auraretail_ds")
    mock_client = MagicMock()
    mock_dry_job = MagicMock()
    mock_dry_job.total_bytes_processed = 50_000_000
    mock_client.query.return_value = mock_dry_job
    monkeypatch.setattr(bq, "_get_client", lambda: mock_client)

    assert bq.dry_run_query("SELECT customer_id FROM `demo-proj.auraretail_ds.customers`") == 50_000_000
    bq_validator = SQLGuardrailValidator(max_bytes_billed=10_000_000)
    with pytest.raises(SQLGuardrailError):
        bq_validator.estimate_and_enforce(
            bq,
            "SELECT customer_id FROM `demo-proj.auraretail_ds.customers`",
            query_name="bq_too_big",
        )
    bq.close()


def test_upgraded_pipeline_e2e_and_backward_compat(tmp_path: Path) -> None:
    docs_img_dir = tmp_path / "docs_images"
    cfg = PipelineConfig(
        mode="local",
        n_customers=500,
        seed=42,
        data_dir=tmp_path / "generated",
        campaigns_csv=tmp_path / "campaigns.csv",
        output_dir=tmp_path / "artifacts",
        log_path=tmp_path / "logs" / "trace.jsonl",
        regenerate=True,
        docs_images_dir=docs_img_dir,
    )
    report = run_pipeline(config=cfg, entry_point="pytest_upgrades")

    assert report.schema_version == "2.0.0"
    assert len(report.root_cause_slices) >= 1
    assert len(report.drift_metrics) >= 1
    assert report.semantic_catalog_summary is not None
    assert report.semantic_catalog_summary.cryptic_columns_resolved == 4
    assert report.sql_guardrail_summary is not None
    assert report.sql_guardrail_summary.allowed_count >= 3
    assert report.sql_guardrail_summary.blocked_count == 0

    assert (cfg.output_dir / "semantic_catalog.json").exists()
    assert "root_cause_and_drift" in report.chart_paths
    for chart_name in ("anomaly_summary.png", "churn_drivers.png", "root_cause_and_drift.png"):
        assert (cfg.output_dir / chart_name).exists()
        assert (docs_img_dir / chart_name).exists()

    # Verify v1-style payload without v2/v2.0.1 fields remains backward-compatible
    raw_dict = json.loads(report.model_dump_json())
    raw_v2_0_0 = json.loads(report.model_dump_json())
    raw_v2_0_0.pop("dataset_fingerprint", None)
    for dm in raw_v2_0_0["drift_metrics"]:
        dm.pop("adjusted_p_value", None)
        dm.pop("normalized_wasserstein", None)
    compat_v2_0_0 = PipelineInsightsReport.model_validate(raw_v2_0_0)
    assert compat_v2_0_0.dataset_fingerprint == ""
    assert all(d.adjusted_p_value == 1.0 and d.normalized_wasserstein == 0.0 for d in compat_v2_0_0.drift_metrics)

    assert len(report.dataset_fingerprint) == 64
    assert all(c in "0123456789abcdef" for c in report.dataset_fingerprint)
    assert all(0.0 <= d.adjusted_p_value <= 1.0 and d.normalized_wasserstein >= 0.0 for d in report.drift_metrics)

    for v2_key in (
        "dataset_fingerprint",
        "root_cause_slices",
        "drift_metrics",
        "semantic_catalog_summary",
        "sql_guardrail_summary",
    ):
        raw_dict.pop(v2_key, None)
    raw_dict["schema_version"] = "1.0.0"
    compat_report = PipelineInsightsReport.model_validate(raw_dict)
    assert compat_report.dataset_fingerprint == ""
    assert compat_report.root_cause_slices == []
    assert compat_report.drift_metrics == []
    assert compat_report.semantic_catalog_summary is None
    assert compat_report.sql_guardrail_summary is None


def _eval_simplified_predicate(df: pd.DataFrame, predicate: str) -> pd.Series:
    """Evaluate a simplified AND-joined root-cause predicate on a DataFrame."""
    mask = pd.Series(True, index=df.index)
    for clause in predicate.split(" AND "):
        m_cat = re.fullmatch(r"([A-Za-z0-9_]+)\s+(==|!=)\s+'([^']*)'", clause.strip())
        if m_cat:
            col, op, val = m_cat.groups()
            s = df[col].where(~df[col].isna(), "__MISSING__").astype(str).str.strip().replace("", "__MISSING__")
            mask &= (s == val) if op == "==" else (s != val)
            continue
        m_num = re.fullmatch(r"([A-Za-z0-9_]+)\s+(<=|>)\s+([-+0-9.eE]+)", clause.strip())
        assert m_num is not None, f"Unparseable predicate clause: {clause}"
        col, op, val_str = m_num.groups()
        num_s = pd.to_numeric(df[col], errors="coerce")
        num_s = num_s.fillna(float(num_s.median()))
        bound = float(val_str)
        mask &= (num_s <= bound) if op == "<=" else (num_s > bound)
    return mask


def test_predicate_simplification_and_mask_equivalence(tmp_path: Path) -> None:
    # 1. Direct _simplify_path_conditions unit checks
    simplified_num = _simplify_path_conditions(
        [
            ("quantity", "numeric", ">", 1.5),
            ("product_category", "onehot", "==", "Electronics"),
            ("quantity", "numeric", ">", 2.5),
            ("discount_usd", "numeric", "<=", 50.0),
            ("discount_usd", "numeric", "<=", 20.0),
        ]
    )
    assert simplified_num == [
        "quantity > 2.5",
        "product_category == 'Electronics'",
        "discount_usd <= 20",
    ]

    simplified_oh = _simplify_path_conditions(
        [
            ("region", "onehot", "!=", "LATAM"),
            ("region", "onehot", "!=", "LATAM"),
            ("region", "onehot", "==", "Europe"),
            ("channel", "onehot", "!=", "WEB"),
            ("channel", "onehot", "!=", "WEB"),
        ]
    )
    assert simplified_oh == ["region == 'Europe'", "channel != 'WEB'"]

    # 2. Controlled tree split verifying simplified predicate mask equivalence
    rng = np.random.default_rng(123)
    n = 300
    quantities = np.array([1] * 100 + [2] * 100 + [4] * 100)
    cats = np.array(["Clothing"] * 100 + ["Home"] * 100 + ["Electronics"] * 100)
    anom = np.zeros(n, dtype=bool)
    anom[205:295] = True  # Concentrated in quantity >= 3 & Electronics
    anom[10:15] = True
    df = pd.DataFrame(
        {
            "quantity": quantities,
            "product_category": cats,
            "region": rng.choice(["North America", "Europe"], size=n),
        }
    )

    slices = discover_root_cause_slices(
        df=df,
        anomaly_mask=pd.Series(anom),
        feature_columns=["quantity", "product_category", "region"],
        table_name="orders",
        anomaly_scope="test_mask_equiv",
        max_depth=3,
        top_k=5,
        random_state=42,
    )
    assert len(slices) >= 1
    top = slices[0]
    eval_mask = _eval_simplified_predicate(df, top.predicate)
    assert int(eval_mask.sum()) == top.slice_size
    assert int(anom[eval_mask.to_numpy()].sum()) == top.anomaly_count

    # 3. End-to-end AuraRetail slices must have no redundant bounds or redundant != with ==
    ds = _mini_dataset(tmp_path, n_customers=250)
    attributed = run_root_cause_attribution(ds.tables, top_k=6, random_state=42)
    assert len(attributed) >= 1
    for sl in attributed:
        clauses = [c.strip() for c in sl.predicate.split(" AND ")]
        assert len(clauses) == len(set(clauses))
        gt_cols: list[str] = []
        le_cols: list[str] = []
        eq_cols: set[str] = set()
        ne_cols: set[str] = set()
        for cl in clauses:
            if " > " in cl:
                gt_cols.append(cl.split(" > ", 1)[0])
            elif " <= " in cl:
                le_cols.append(cl.split(" <= ", 1)[0])
            elif " == " in cl:
                eq_cols.add(cl.split(" == ", 1)[0])
            elif " != " in cl:
                ne_cols.add(cl.split(" != ", 1)[0])
        assert len(gt_cols) == len(set(gt_cols)), f"Redundant '>' in {sl.predicate}"
        assert len(le_cols) == len(set(le_cols)), f"Redundant '<=' in {sl.predicate}"
        assert eq_cols.isdisjoint(ne_cols), f"Redundant '!=' with '==' in {sl.predicate}"


def test_drift_low_cardinality_routing_and_dual_gating(tmp_path: Path) -> None:
    # 1. Low-cardinality numeric routing (combined_nunique <= 10) + discrete normalization
    base_df = pd.DataFrame(
        {
            "rating": [1, 2, 3, 4, 5] * 40,
            "continuous": np.linspace(0.0, 100.0, 200),
        }
    )
    curr_df = pd.DataFrame(
        {
            "rating": [1.0] * 120 + [2.0] * 40 + [5.0] * 30 + [np.nan] * 10,
            "continuous": np.linspace(0.0, 100.0, 200),
        }
    )
    metrics = compare_dataframes(base_df, curr_df, table_name="reviews")
    by_col = {m.column_name: m for m in metrics}
    assert by_col["rating"].feature_type == "categorical"
    assert by_col["rating"].normalized_wasserstein == pytest.approx(by_col["rating"].wasserstein_distance)
    assert by_col["rating"].drifted is True
    assert by_col["rating"].adjusted_p_value < 0.05
    assert by_col["continuous"].feature_type == "numeric"
    assert by_col["continuous"].drifted is False

    # 2. Dual-gating: tiny practical shift with huge N (p < 0.05, effect size tiny) -> NOT drifted
    rng = np.random.default_rng(99)
    huge_base = pd.Series(rng.normal(100.0, 10.0, size=20000))
    huge_tiny_shift = pd.Series(rng.normal(100.4, 10.0, size=20000))
    tiny_metric = compute_numeric_drift(huge_base, huge_tiny_shift, "orders", "tiny_shift")
    assert tiny_metric.p_value < 0.05
    assert tiny_metric.psi < 0.10
    assert tiny_metric.normalized_wasserstein < 0.15
    assert tiny_metric.drifted is False
    assert tiny_metric.severity == "INFO"

    # 3. Dual-gating: small sample nominal shift where p >= 0.05 -> NOT drifted
    small_cat_base = pd.Series(["A"] * 5 + ["B"] * 5)
    small_cat_curr = pd.Series(["A"] * 2 + ["B"] * 8)
    small_cat = compute_categorical_drift(small_cat_base, small_cat_curr, "orders", "small_cat")
    assert small_cat.psi >= 0.10
    assert small_cat.p_value >= 0.05
    assert small_cat.drifted is False
    assert small_cat.severity == "INFO"

    # 4. Global Holm-Bonferroni correction in run_temporal_drift_audit
    ds = _mini_dataset(tmp_path, n_customers=250)
    temporal = run_temporal_drift_audit(ds.tables)
    assert len(temporal) > 0
    assert all(m.adjusted_p_value >= m.p_value for m in temporal)
    assert all(m.normalized_wasserstein >= 0.0 for m in temporal)


def test_dataset_fingerprint_and_atomic_writes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    df_a = pd.DataFrame({"id": [1, 2, 3], "amt": [10.0, 20.0, 30.0]})
    df_b = pd.DataFrame({"code": ["X", "Y"]})

    fp1 = compute_dataset_fingerprint({"t1": df_a, "t2": df_b})
    fp2 = compute_dataset_fingerprint({"t2": df_b.copy(), "t1": df_a.copy()})
    assert len(fp1) == 64
    assert fp1 == fp2

    # Mutate row count, column name, or dtype -> fingerprint changes
    assert compute_dataset_fingerprint({"t1": df_a.iloc[:2], "t2": df_b}) != fp1
    assert compute_dataset_fingerprint({"t1": df_a.rename(columns={"amt": "usd"}), "t2": df_b}) != fp1
    df_a_int = df_a.assign(amt=df_a["amt"].astype(int))
    assert compute_dataset_fingerprint({"t1": df_a_int, "t2": df_b}) != fp1

    # Atomic write success + zero stray temp files
    target = tmp_path / "out.json"
    _atomic_write_text(target, '{"status": "initial"}\n')
    assert target.read_text(encoding="utf-8") == '{"status": "initial"}\n'
    assert [p.name for p in tmp_path.iterdir()] == ["out.json"]

    # Simulated crash during os.replace preserves original content and cleans up temp file
    def _boom(_src: Path | str, _dst: Path | str) -> None:
        raise OSError("simulated replace failure")

    monkeypatch.setattr(os, "replace", _boom)
    with pytest.raises(OSError, match="simulated replace failure"):
        _atomic_write_text(target, '{"status": "corrupted"}\n')
    assert target.read_text(encoding="utf-8") == '{"status": "initial"}\n'
    assert [p.name for p in tmp_path.iterdir()] == ["out.json"]
