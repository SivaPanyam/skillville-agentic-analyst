"""Unit tests for schemas, observability, SQL executors, auditor, and SQL self-correction."""

from __future__ import annotations

import json
import math
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd
import pytest
from pydantic import ValidationError

from auraretail_agent.auditor import (
    TABLE_CONTRACTS,
    _modified_z_mask,
    audit_all_tables,
    audit_table,
    detect_anomalies,
)
from auraretail_agent.data_loader import (
    AuraRetailDataset,
    BigQueryExecutor,
    SQLExecutor,
    SQLiteExecutor,
    load_local_dataset,
)
from auraretail_agent.hypothesis_engine import (
    SQLSelfCorrectionError,
    SelfCorrectingSQLRunner,
    _holm_bonferroni,
    normalize_bq_to_sqlite,
)
from auraretail_agent.observability import TraceLogger
from auraretail_agent.schemas import (
    DataQualityIssue,
    TableAuditReport,
    export_json_schema,
)


def _mini_dataset(tmp_path: Path, n_customers: int = 120) -> AuraRetailDataset:
    return load_local_dataset(
        data_dir=tmp_path / "generated",
        campaigns_csv=tmp_path / "campaigns.csv",
        n_customers=n_customers,
        seed=42,
        regenerate=True,
    )


def test_schema_forbids_extra_and_non_finite_floats(tmp_path: Path) -> None:
    with pytest.raises(ValidationError):
        DataQualityIssue(
            table_name="customers",
            issue_type="null_rate",
            severity="WARNING",
            affected_rows=5,
            affected_pct=4.0,
            description="test",
            unexpected_extra="nope",  # type: ignore[call-arg]
        )

    for bad_val in (math.nan, math.inf, -math.inf):
        with pytest.raises(ValidationError):
            TableAuditReport(
                table_name="customers",
                row_count=10,
                column_count=2,
                duplicate_pk_count=0,
                dq_score=bad_val,
            )

    schema_path = tmp_path / "schema.json"
    schema = export_json_schema(schema_path)
    assert schema_path.exists()
    assert schema["title"] == "PipelineInsightsReport"
    assert "table_audits" in schema["properties"]


def test_trace_logger_redacts_secrets_and_records_spans(tmp_path: Path) -> None:
    log_path = tmp_path / "trace.jsonl"
    logger = TraceLogger(run_id="run-test1", entry_point="pytest", log_path=log_path)

    with logger.span(
        "auth_check",
        api_key="AIzaFakeKey123",
        user_email="user@example.com",
        nested={"password": "pw", "token": "tok", "secret": "sec", "credential": "cred", "safe": 42},
    ) as meta:
        meta["rows"] = 10

    with pytest.raises(RuntimeError):
        with logger.span("failing_step"):
            raise RuntimeError("boom")

    lines = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 4
    start_fields = lines[0]["fields"]
    assert start_fields["api_key"] == "[REDACTED]"
    assert start_fields["user_email"] == "[REDACTED]"
    assert start_fields["nested"]["password"] == "[REDACTED]"
    assert start_fields["nested"]["token"] == "[REDACTED]"
    assert start_fields["nested"]["secret"] == "[REDACTED]"
    assert start_fields["nested"]["credential"] == "[REDACTED]"
    assert start_fields["nested"]["safe"] == 42

    summary = logger.summarize()
    assert summary["total_events"] == 4
    assert "boom" in summary["errors"][0]
    assert "auth_check" in summary["step_durations_ms"]


def test_readonly_sql_validation_and_sqlite_executor(tmp_path: Path) -> None:
    assert SQLExecutor._validate_readonly_sql("SELECT 1;") == "SELECT 1"
    assert SQLExecutor._validate_readonly_sql("WITH x AS (SELECT 1) SELECT * FROM x")

    for bad_sql in (
        "",
        "DROP TABLE customers",
        "INSERT INTO customers VALUES ('1')",
        "UPDATE customers SET churned = 0",
        "DELETE FROM orders",
        "PRAGMA table_info(customers)",
        "SELECT 1; SELECT 2",
    ):
        with pytest.raises(ValueError):
            SQLExecutor._validate_readonly_sql(bad_sql)

    ds = _mini_dataset(tmp_path)
    executor = SQLiteExecutor(ds)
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
        df = executor.execute_query("SELECT COUNT(*) AS n FROM v_customer_churn_features")
        assert int(df["n"].iloc[0]) == 120
    finally:
        executor.close()


def test_bigquery_executor_validation_and_mocked_introspection(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValueError):
        BigQueryExecutor(project_id="bad project!", dataset_id="auraretail_ds")
    with pytest.raises(ValueError):
        BigQueryExecutor(project_id="demo-proj", dataset_id="bad-dataset")

    bq = BigQueryExecutor(project_id="demo-proj", dataset_id="auraretail_ds")
    mock_client = MagicMock()
    mock_job = MagicMock()
    mock_job.to_dataframe.return_value = pd.DataFrame(
        [
            {"table_name": "customers", "column_name": "customer_id", "data_type": "STRING"},
            {"table_name": "customers", "column_name": "churned", "data_type": "INT64"},
        ]
    )
    mock_client.query.return_value = mock_job
    monkeypatch.setattr(bq, "_get_client", lambda: mock_client)

    schema = bq.introspect_schema()
    assert schema == {"customers": [{"column_name": "customer_id", "data_type": "STRING"}, {"column_name": "churned", "data_type": "INT64"}]}
    bq.close()


def test_auditor_catches_traps_and_mad_zero_guard(tmp_path: Path) -> None:
    ds = _mini_dataset(tmp_path, n_customers=300)
    tables = ds.tables

    # Inject duplicate PK, orphan FK, and negative amount to guarantee detection even at small N
    customers_dirty = tables["customers"].copy()
    customers_dirty.loc[0, "customer_id"] = customers_dirty.loc[1, "customer_id"]
    orders_dirty = tables["orders"].copy()
    orders_dirty.loc[0, "customer_id"] = "CUST-ORPHAN-999"
    orders_dirty.loc[1, "net_amount_usd"] = -42.5

    dirty_tables = dict(tables)
    dirty_tables["customers"] = customers_dirty
    dirty_tables["orders"] = orders_dirty

    cust_report = audit_table(customers_dirty, TABLE_CONTRACTS["customers"], reference_tables=dirty_tables)
    cust_issue_types = {i.issue_type for i in cust_report.issues}
    assert "duplicate_pk" in cust_issue_types
    assert "cryptic_column" in cust_issue_types
    assert cust_report.dq_score < 100.0

    ord_report = audit_table(orders_dirty, TABLE_CONTRACTS["orders"], reference_tables=dirty_tables)
    ord_issue_types = {i.issue_type for i in ord_report.issues}
    assert "orphan_fk" in ord_issue_types
    assert "range_violation" in ord_issue_types

    # MAD == 0 guard must not divide by zero or return NaN
    constant_series = pd.Series([10.0] * 50)
    mask, med, mad, max_z = _modified_z_mask(constant_series)
    assert not mask.any()
    assert med == 10.0 and mad == 0.0 and max_z == 0.0

    # Multivariate IsolationForest must exclude churned and customer_id
    findings = detect_anomalies(tables, random_state=42)
    iso = next(f for f in findings if f.method == "isolation_forest")
    assert iso.details["target_excluded"] is True
    assert "churned" not in iso.details["features_used"]
    assert "customer_id" not in iso.details["features_used"]

    reports, overall = audit_all_tables(tables)
    assert len(reports) == 5
    assert 0.0 <= overall <= 100.0


def test_sql_self_correction_and_holm_bonferroni(tmp_path: Path) -> None:
    ds = _mini_dataset(tmp_path, n_customers=150)
    executor = SQLiteExecutor(ds)
    try:
        runner = SelfCorrectingSQLRunner(executor=executor, max_retries=3)

        # 1. Dialect normalization (COUNTIF + SAFE_DIVIDE)
        norm_sql, changed = normalize_bq_to_sqlite(
            "SELECT SAFE_DIVIDE(COUNTIF(rev_adj_flg = 'Y'), COUNT(*)) AS rr FROM orders"
        )
        assert changed
        df_norm = executor.execute_query(norm_sql)
        assert len(df_norm) == 1

        # 2. Multi-step repair: missing table ('campaigns') + missing column ('c.campaign_id')
        df_camp, repairs = runner.run(
            "test_repair",
            """
            SELECT c.customer_id, mc.campaign_name
            FROM customers AS c
            LEFT JOIN campaigns AS mc ON c.campaign_id = mc.campaign_id
            """,
        )
        assert len(df_camp) == 150
        assert len(repairs) == 2
        assert all(r.succeeded for r in repairs)

        # 3. Ambiguous column repair ('customer_id' present in both customers and orders)
        df_amb, amb_repairs = runner.run(
            "test_ambiguous",
            """
            SELECT customer_id, COUNT(o.order_id) AS n_orders
            FROM customers AS c
            INNER JOIN orders AS o ON c.customer_id = o.customer_id
            GROUP BY customer_id
            LIMIT 5
            """,
        )
        assert len(df_amb) == 5
        assert len(amb_repairs) >= 1
        assert amb_repairs[0].repair_strategy.startswith("ambiguous_column_qualification")

        # 4. Unrepairable query raises SQLSelfCorrectionError
        with pytest.raises(SQLSelfCorrectionError):
            runner.run("bad_query", "SELECT totally_nonexistent_xyz_col_123 FROM customers")
    finally:
        executor.close()

    # Holm-Bonferroni monotonicity check
    adj = _holm_bonferroni([0.001, 0.04, 0.02, 0.25])
    assert adj[0] == pytest.approx(0.004)
    assert adj[2] == pytest.approx(0.06)
    assert adj[1] == pytest.approx(0.08)
    assert adj[3] == pytest.approx(0.25)
