"""Data loading, read-only SQL validation, and SQLite/BigQuery executors."""

from __future__ import annotations

import contextlib
import importlib.util
import os
import re
import sqlite3
import sys
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from auraretail_agent.sql_guardrails import SQLGuardrailValidator, build_dry_run_job_config

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SAFE_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_SAFE_PROJECT_RE = re.compile(r"^[A-Za-z0-9._:-]+$")
_FROM_JOIN_TABLE_RE = re.compile(
    r"\b(?:FROM|JOIN)\s+`?(?:[A-Za-z0-9_.-]+\.)?([A-Za-z_][A-Za-z0-9_]*)`?",
    re.IGNORECASE,
)
_VIEW_BASE_TABLES: dict[str, tuple[str, ...]] = {
    "v_customer_churn_features": ("customers", "orders", "support_tickets", "web_events"),
    "v_daily_region_revenue": ("orders",),
}

_SQLITE_VIEWS_SQL = (
    """
    CREATE VIEW IF NOT EXISTS v_customer_churn_features AS
    WITH order_agg AS (
      SELECT
        customer_id,
        COUNT(DISTINCT order_id) AS total_orders,
        SUM(CASE WHEN rev_adj_flg = 'Y' THEN 1 ELSE 0 END) AS adjusted_orders,
        CASE
          WHEN COUNT(DISTINCT order_id) = 0 THEN NULL
          ELSE CAST(SUM(CASE WHEN rev_adj_flg = 'Y' THEN 1 ELSE 0 END) AS REAL) / COUNT(DISTINCT order_id)
        END AS return_rate,
        ROUND(SUM(CASE WHEN rev_adj_flg = 'N' AND net_amount_usd > 0 THEN net_amount_usd ELSE 0 END), 2) AS net_lifetime_spend_usd,
        ROUND(AVG(CASE WHEN net_amount_usd > 0 AND net_amount_usd < 5000 THEN net_amount_usd END), 2) AS avg_order_value_usd,
        CAST(julianday('2026-10-31') - julianday(MAX(order_date)) AS INTEGER) AS recency_days,
        COUNT(DISTINCT product_category) AS distinct_categories
      FROM orders
      GROUP BY customer_id
    ),
    ticket_agg AS (
      SELECT
        customer_id,
        COUNT(DISTINCT ticket_id) AS total_tickets,
        SUM(is_escalated) AS escalated_tickets,
        ROUND(AVG(resolution_hours), 2) AS avg_resolution_hours,
        ROUND(AVG(csat_score), 2) AS avg_csat_score
      FROM support_tickets
      GROUP BY customer_id
    ),
    event_agg AS (
      SELECT
        customer_id,
        COUNT(DISTINCT event_id) AS web_events_90d,
        SUM(CASE WHEN event_type = 'add_to_cart' THEN 1 ELSE 0 END) AS add_to_cart_90d,
        SUM(CASE WHEN event_type = 'checkout_start' THEN 1 ELSE 0 END) AS checkout_starts_90d,
        ROUND(AVG(session_duration_sec), 1) AS avg_session_sec_90d
      FROM web_events
      GROUP BY customer_id
    )
    SELECT
      c.customer_id,
      c.region,
      COALESCE(NULLIF(TRIM(c.age_band), ''), 'Unknown') AS age_band,
      CAST(c.cust_tier_cd AS TEXT) AS cust_tier_cd,
      c.primary_channel,
      CAST(c.chnl_src_id AS TEXT) AS chnl_src_id,
      c.tenure_days,
      c.email_opt_in,
      COALESCE(NULLIF(TRIM(c.last_campaign_id), ''), 'NONE') AS last_campaign_id,
      COALESCE(o.total_orders, 0) AS total_orders,
      COALESCE(o.adjusted_orders, 0) AS adjusted_orders,
      ROUND(COALESCE(o.return_rate, 0.0), 4) AS return_rate,
      COALESCE(o.net_lifetime_spend_usd, 0.0) AS net_lifetime_spend_usd,
      COALESCE(o.avg_order_value_usd, 0.0) AS avg_order_value_usd,
      COALESCE(o.recency_days, 365) AS recency_days,
      COALESCE(o.distinct_categories, 0) AS distinct_categories,
      COALESCE(t.total_tickets, 0) AS total_tickets,
      COALESCE(t.escalated_tickets, 0) AS escalated_tickets,
      COALESCE(t.avg_resolution_hours, 0.0) AS avg_resolution_hours,
      COALESCE(t.avg_csat_score, 3.5) AS avg_csat_score,
      COALESCE(e.web_events_90d, 0) AS web_events_90d,
      COALESCE(e.add_to_cart_90d, 0) AS add_to_cart_90d,
      COALESCE(e.checkout_starts_90d, 0) AS checkout_starts_90d,
      COALESCE(e.avg_session_sec_90d, 0.0) AS avg_session_sec_90d,
      c.churned
    FROM customers AS c
    LEFT JOIN order_agg AS o ON c.customer_id = o.customer_id
    LEFT JOIN ticket_agg AS t ON c.customer_id = t.customer_id
    LEFT JOIN event_agg AS e ON c.customer_id = e.customer_id
    """,
    """
    CREATE VIEW IF NOT EXISTS v_daily_region_revenue AS
    SELECT
      order_date,
      region,
      ROUND(SUM(CASE WHEN rev_adj_flg = 'N' AND net_amount_usd > 0 THEN net_amount_usd ELSE 0 END), 2) AS daily_net_revenue,
      COUNT(DISTINCT order_id) AS order_count
    FROM orders
    GROUP BY order_date, region
    """,
)


_DUCKDB_VIEWS_SQL = (
    """
    CREATE OR REPLACE VIEW v_customer_churn_features AS
    WITH order_agg AS (
      SELECT
        customer_id,
        COUNT(DISTINCT order_id) AS total_orders,
        SUM(CASE WHEN rev_adj_flg = 'Y' THEN 1 ELSE 0 END) AS adjusted_orders,
        CASE
          WHEN COUNT(DISTINCT order_id) = 0 THEN NULL
          ELSE CAST(SUM(CASE WHEN rev_adj_flg = 'Y' THEN 1 ELSE 0 END) AS DOUBLE) / COUNT(DISTINCT order_id)
        END AS return_rate,
        ROUND(SUM(CASE WHEN rev_adj_flg = 'N' AND net_amount_usd > 0 THEN net_amount_usd ELSE 0 END), 2) AS net_lifetime_spend_usd,
        ROUND(AVG(CASE WHEN net_amount_usd > 0 AND net_amount_usd < 5000 THEN net_amount_usd END), 2) AS avg_order_value_usd,
        CAST(DATEDIFF('day', TRY_CAST(MAX(order_date) AS DATE), DATE '2026-10-31') AS INTEGER) AS recency_days,
        COUNT(DISTINCT product_category) AS distinct_categories
      FROM orders
      GROUP BY customer_id
    ),
    ticket_agg AS (
      SELECT
        customer_id,
        COUNT(DISTINCT ticket_id) AS total_tickets,
        SUM(is_escalated) AS escalated_tickets,
        ROUND(AVG(resolution_hours), 2) AS avg_resolution_hours,
        ROUND(AVG(csat_score), 2) AS avg_csat_score
      FROM support_tickets
      GROUP BY customer_id
    ),
    event_agg AS (
      SELECT
        customer_id,
        COUNT(DISTINCT event_id) AS web_events_90d,
        SUM(CASE WHEN event_type = 'add_to_cart' THEN 1 ELSE 0 END) AS add_to_cart_90d,
        SUM(CASE WHEN event_type = 'checkout_start' THEN 1 ELSE 0 END) AS checkout_starts_90d,
        ROUND(AVG(session_duration_sec), 1) AS avg_session_sec_90d
      FROM web_events
      GROUP BY customer_id
    )
    SELECT
      c.customer_id,
      c.region,
      COALESCE(NULLIF(TRIM(CAST(c.age_band AS VARCHAR)), ''), 'Unknown') AS age_band,
      CAST(c.cust_tier_cd AS VARCHAR) AS cust_tier_cd,
      c.primary_channel,
      CAST(c.chnl_src_id AS VARCHAR) AS chnl_src_id,
      c.tenure_days,
      c.email_opt_in,
      COALESCE(NULLIF(TRIM(CAST(c.last_campaign_id AS VARCHAR)), ''), 'NONE') AS last_campaign_id,
      COALESCE(o.total_orders, 0) AS total_orders,
      COALESCE(o.adjusted_orders, 0) AS adjusted_orders,
      ROUND(COALESCE(o.return_rate, 0.0), 4) AS return_rate,
      COALESCE(o.net_lifetime_spend_usd, 0.0) AS net_lifetime_spend_usd,
      COALESCE(o.avg_order_value_usd, 0.0) AS avg_order_value_usd,
      COALESCE(o.recency_days, 365) AS recency_days,
      COALESCE(o.distinct_categories, 0) AS distinct_categories,
      COALESCE(t.total_tickets, 0) AS total_tickets,
      COALESCE(t.escalated_tickets, 0) AS escalated_tickets,
      COALESCE(t.avg_resolution_hours, 0.0) AS avg_resolution_hours,
      COALESCE(t.avg_csat_score, 3.5) AS avg_csat_score,
      COALESCE(e.web_events_90d, 0) AS web_events_90d,
      COALESCE(e.add_to_cart_90d, 0) AS add_to_cart_90d,
      COALESCE(e.checkout_starts_90d, 0) AS checkout_starts_90d,
      COALESCE(e.avg_session_sec_90d, 0.0) AS avg_session_sec_90d,
      c.churned
    FROM customers AS c
    LEFT JOIN order_agg AS o ON c.customer_id = o.customer_id
    LEFT JOIN ticket_agg AS t ON c.customer_id = t.customer_id
    LEFT JOIN event_agg AS e ON c.customer_id = e.customer_id
    """,
    """
    CREATE OR REPLACE VIEW v_daily_region_revenue AS
    SELECT
      order_date,
      region,
      ROUND(SUM(CASE WHEN rev_adj_flg = 'N' AND net_amount_usd > 0 THEN net_amount_usd ELSE 0 END), 2) AS daily_net_revenue,
      COUNT(DISTINCT order_id) AS order_count
    FROM orders
    GROUP BY order_date, region
    """,
)


def is_duckdb_available() -> bool:
    """Return True if the optional duckdb package is available."""
    if "duckdb" in sys.modules:
        return sys.modules["duckdb"] is not None
    return importlib.util.find_spec("duckdb") is not None


@dataclass
class AuraRetailDataset:
    """In-memory bundle of the 5 AuraRetail tables and source paths."""

    customers: pd.DataFrame
    orders: pd.DataFrame
    support_tickets: pd.DataFrame
    web_events: pd.DataFrame
    marketing_campaigns: pd.DataFrame
    data_dir: Path
    campaigns_csv: Path

    @property
    def tables(self) -> dict[str, pd.DataFrame]:
        """Return ordered mapping of canonical table names to DataFrames."""
        return {
            "customers": self.customers,
            "orders": self.orders,
            "support_tickets": self.support_tickets,
            "web_events": self.web_events,
            "marketing_campaigns": self.marketing_campaigns,
        }


def _import_generate_dataset() -> Any:
    """Load generate_dataset from data/generate_auraretail_data.py without altering sys.path."""
    generator_path = _REPO_ROOT / "data" / "generate_auraretail_data.py"
    if not generator_path.exists():
        raise FileNotFoundError(f"Synthetic data generator not found: {generator_path}")
    spec = importlib.util.spec_from_file_location("auraretail_data_generator", generator_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not create module spec for {generator_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.generate_dataset


def load_local_dataset(
    data_dir: Path | None = None,
    campaigns_csv: Path | None = None,
    n_customers: int = 5000,
    seed: int = 42,
    regenerate: bool = False,
) -> AuraRetailDataset:
    """Load AuraRetail CSVs locally, generating deterministic synthetic data if missing."""
    resolved_dir = Path(data_dir) if data_dir is not None else (_REPO_ROOT / "data" / "generated")
    resolved_campaigns = (
        Path(campaigns_csv)
        if campaigns_csv is not None
        else (_REPO_ROOT / "data" / "sample_marketing_campaigns.csv")
    )

    required_csvs = [
        resolved_dir / "customers.csv",
        resolved_dir / "orders.csv",
        resolved_dir / "support_tickets.csv",
        resolved_dir / "web_events.csv",
        resolved_campaigns,
    ]
    if regenerate or any(not p.exists() for p in required_csvs):
        generate_dataset = _import_generate_dataset()
        # Keep stdout clean for CLI --json-summary consumers
        with contextlib.redirect_stdout(sys.stderr):
            generate_dataset(resolved_dir, n_customers, seed, resolved_campaigns)

    return AuraRetailDataset(
        customers=pd.read_csv(resolved_dir / "customers.csv"),
        orders=pd.read_csv(resolved_dir / "orders.csv"),
        support_tickets=pd.read_csv(resolved_dir / "support_tickets.csv"),
        web_events=pd.read_csv(resolved_dir / "web_events.csv"),
        marketing_campaigns=pd.read_csv(resolved_campaigns),
        data_dir=resolved_dir,
        campaigns_csv=resolved_campaigns,
    )


class SQLExecutor(ABC):
    """Abstract read-only SQL execution engine with schema introspection."""

    @staticmethod
    def _validate_readonly_sql(sql: str, dialect: str | None = None) -> str:
        """Enforce single-statement SELECT/WITH queries and reject DDL/DML keywords."""
        return SQLGuardrailValidator.validate_readonly_ast(sql, dialect=dialect)

    @abstractmethod
    def execute_query(self, sql: str) -> pd.DataFrame:
        """Execute a validated read-only SQL query and return results as a DataFrame."""

    @abstractmethod
    def introspect_schema(self) -> dict[str, list[dict[str, str]]]:
        """Return `{table_name: [{'column_name': ..., 'data_type': ...}, ...]}`."""

    def close(self) -> None:
        """Release underlying database connections if open."""
        return None


class SQLiteExecutor(SQLExecutor):
    """In-memory or file-backed SQLite executor mirroring BigQuery tables and views."""

    def __init__(self, dataset: AuraRetailDataset, db_path: str | Path = ":memory:") -> None:
        self._conn = sqlite3.connect(str(db_path))
        self._table_bytes: dict[str, int] = {}
        for table_name, df in dataset.tables.items():
            if not _SAFE_IDENT_RE.match(table_name):
                raise ValueError(f"Unsafe table identifier: {table_name}")
            self._table_bytes[table_name] = int(df.memory_usage(deep=True).sum())
            df.to_sql(table_name, self._conn, if_exists="replace", index=False)
        for view_sql in _SQLITE_VIEWS_SQL:
            self._conn.execute(view_sql)
        self._conn.commit()

    def explain_query_plan(self, sql: str) -> dict[str, Any]:
        """Run EXPLAIN QUERY PLAN and estimate referenced table memory bytes."""
        cleaned = self._validate_readonly_sql(sql)
        rows = self._conn.execute(f"EXPLAIN QUERY PLAN {cleaned}").fetchall()
        plan_details = [str(row[3]) for row in rows if len(row) >= 4]

        referenced: set[str] = set()
        for match in _FROM_JOIN_TABLE_RE.finditer(cleaned):
            tbl = match.group(1)
            if tbl in _VIEW_BASE_TABLES:
                referenced.update(_VIEW_BASE_TABLES[tbl])
            elif tbl in self._table_bytes:
                referenced.add(tbl)

        for detail in plan_details:
            for tbl in self._table_bytes:
                if re.search(rf"\b{re.escape(tbl)}\b", detail):
                    referenced.add(tbl)

        estimated_bytes = sum(self._table_bytes.get(tbl, 0) for tbl in referenced)
        return {
            "referenced_tables": sorted(referenced),
            "estimated_bytes": int(estimated_bytes),
            "plan_details": plan_details,
        }

    def execute_query(self, sql: str) -> pd.DataFrame:
        cleaned = self._validate_readonly_sql(sql)
        return pd.read_sql_query(cleaned, self._conn)

    def introspect_schema(self) -> dict[str, list[dict[str, str]]]:
        cursor = self._conn.execute(
            "SELECT name FROM sqlite_master "
            "WHERE type IN ('table', 'view') AND name NOT LIKE 'sqlite_%' "
            "ORDER BY name"
        )
        names = [row[0] for row in cursor.fetchall()]
        schema: dict[str, list[dict[str, str]]] = {}
        for name in names:
            if not _SAFE_IDENT_RE.match(name):
                raise ValueError(f"Unsafe table identifier encountered in sqlite_master: {name}")
            pragma_rows = self._conn.execute(f'PRAGMA table_info("{name}")').fetchall()
            schema[name] = [
                {"column_name": str(row[1]), "data_type": str(row[2] or "TEXT")}
                for row in pragma_rows
            ]
        return schema

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None  # type: ignore[assignment]


class DuckDBExecutor(SQLExecutor):
    """In-memory or file-backed DuckDB analytical executor mirroring AuraRetail tables and views."""

    def __init__(self, dataset: AuraRetailDataset, db_path: str | Path = ":memory:") -> None:
        import duckdb  # lazy import so core local SQLite mode needs no DuckDB dependency

        self._conn = duckdb.connect(str(db_path))
        self._table_bytes: dict[str, int] = {}
        for table_name, df in dataset.tables.items():
            if not _SAFE_IDENT_RE.match(table_name):
                raise ValueError(f"Unsafe table identifier: {table_name}")
            self._table_bytes[table_name] = int(df.memory_usage(deep=True).sum())
            tmp_view = f"_tmp_reg_{table_name}"
            self._conn.register(tmp_view, df)
            self._conn.execute(f'CREATE OR REPLACE TABLE "{table_name}" AS SELECT * FROM "{tmp_view}"')
            self._conn.unregister(tmp_view)
        for view_sql in _DUCKDB_VIEWS_SQL:
            self._conn.execute(view_sql)

    def explain_query_plan(self, sql: str) -> dict[str, Any]:
        """Run DuckDB EXPLAIN and estimate referenced table memory bytes."""
        cleaned = self._validate_readonly_sql(sql, dialect="duckdb")
        rows = self._conn.execute(f"EXPLAIN {cleaned}").fetchall()
        plan_details = [str(row[-1]) for row in rows if row]

        referenced: set[str] = set()
        for match in _FROM_JOIN_TABLE_RE.finditer(cleaned):
            tbl = match.group(1)
            if tbl in _VIEW_BASE_TABLES:
                referenced.update(_VIEW_BASE_TABLES[tbl])
            elif tbl in self._table_bytes:
                referenced.add(tbl)

        for detail in plan_details:
            for tbl in self._table_bytes:
                if re.search(rf"\b{re.escape(tbl)}\b", detail):
                    referenced.add(tbl)

        estimated_bytes = sum(self._table_bytes.get(tbl, 0) for tbl in referenced)
        return {
            "referenced_tables": sorted(referenced),
            "estimated_bytes": int(estimated_bytes),
            "plan_details": plan_details,
        }

    def execute_query(self, sql: str) -> pd.DataFrame:
        cleaned = self._validate_readonly_sql(sql, dialect="duckdb")
        return self._conn.execute(cleaned).fetchdf()

    def introspect_schema(self) -> dict[str, list[dict[str, str]]]:
        rows = self._conn.execute(
            "SELECT table_name, column_name, data_type "
            "FROM information_schema.columns "
            "WHERE table_schema = 'main' "
            "ORDER BY table_name, ordinal_position"
        ).fetchall()
        schema: dict[str, list[dict[str, str]]] = {}
        for table_name, column_name, data_type in rows:
            tbl = str(table_name)
            if not _SAFE_IDENT_RE.match(tbl):
                continue
            schema.setdefault(tbl, []).append(
                {"column_name": str(column_name), "data_type": str(data_type or "VARCHAR")}
            )
        return schema

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None  # type: ignore[assignment]


class BigQueryExecutor(SQLExecutor):
    """Read-only Google Cloud BigQuery executor with lazy client import."""

    def __init__(self, project_id: str, dataset_id: str, location: str = "US") -> None:
        if not project_id or not _SAFE_PROJECT_RE.match(project_id):
            raise ValueError(f"Invalid BigQuery project_id: {project_id!r}")
        if not dataset_id or not _SAFE_IDENT_RE.match(dataset_id):
            raise ValueError(f"Invalid BigQuery dataset_id: {dataset_id!r}")
        self.project_id = project_id
        self.dataset_id = dataset_id
        self.location = location
        self._client: Any = None

    def _get_client(self) -> Any:
        if self._client is None:
            from google.cloud import bigquery  # lazy import so local mode needs no GCP SDK

            self._client = bigquery.Client(project=self.project_id, location=self.location)
        return self._client

    def dry_run_query(self, sql: str) -> int:
        """Estimate bytes processed via BigQuery dry-run without executing the query."""
        cleaned = self._validate_readonly_sql(sql)
        client = self._get_client()
        job_config = build_dry_run_job_config()
        job = client.query(cleaned, job_config=job_config)
        return int(getattr(job, "total_bytes_processed", 0) or 0)

    def execute_query(self, sql: str) -> pd.DataFrame:
        cleaned = self._validate_readonly_sql(sql)
        client = self._get_client()
        return client.query(cleaned).to_dataframe()

    def introspect_schema(self) -> dict[str, list[dict[str, str]]]:
        info_sql = (
            f"SELECT table_name, column_name, data_type "
            f"FROM `{self.project_id}.{self.dataset_id}.INFORMATION_SCHEMA.COLUMNS` "
            f"ORDER BY table_name, ordinal_position"
        )
        df = self.execute_query(info_sql)
        schema: dict[str, list[dict[str, str]]] = {}
        for _, row in df.iterrows():
            tbl = str(row["table_name"])
            schema.setdefault(tbl, []).append(
                {
                    "column_name": str(row["column_name"]),
                    "data_type": str(row["data_type"]),
                }
            )
        return schema

    def close(self) -> None:
        if self._client is not None and hasattr(self._client, "close"):
            self._client.close()
        self._client = None


def create_executor(
    mode: str,
    dataset: AuraRetailDataset | None = None,
    project_id: str | None = None,
    dataset_id: str | None = None,
    location: str = "US",
) -> SQLExecutor:
    """Create the appropriate SQLExecutor for 'auto', 'local', 'sqlite', 'duckdb', or 'bigquery'."""
    normalized = mode.strip().lower()
    if normalized == "auto":
        if dataset is not None:
            return DuckDBExecutor(dataset) if is_duckdb_available() else SQLiteExecutor(dataset)
        if project_id or os.environ.get("PROJECT_ID"):
            normalized = "bigquery"
        else:
            raise ValueError("dataset must be provided for local/auto execution mode")
    if normalized in {"local", "sqlite"}:
        if dataset is None:
            raise ValueError("dataset must be provided for local/sqlite execution mode")
        return SQLiteExecutor(dataset)
    if normalized == "duckdb":
        if dataset is None:
            raise ValueError("dataset must be provided for duckdb execution mode")
        return DuckDBExecutor(dataset)
    if normalized == "bigquery":
        resolved_project = project_id or os.environ.get("PROJECT_ID", "")
        resolved_dataset = dataset_id or os.environ.get("BQ_DATASET", "auraretail_ds")
        resolved_location = location or os.environ.get("BQ_LOCATION", "US")
        return BigQueryExecutor(
            project_id=resolved_project,
            dataset_id=resolved_dataset,
            location=resolved_location,
        )
    raise ValueError(
        f"Unsupported execution mode: {mode!r}. Expected 'auto', 'local', 'sqlite', 'duckdb', or 'bigquery'."
    )
