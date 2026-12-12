"""Self-correcting SQL runner and statistical hypothesis testing engine."""

from __future__ import annotations

import difflib
import math
import re
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from auraretail_agent.data_loader import DuckDBExecutor, SQLExecutor, SQLiteExecutor
from auraretail_agent.observability import TraceLogger
from auraretail_agent.schemas import HypothesisTestResult, SQLRepairAttempt
from auraretail_agent.sql_guardrails import SQLGuardrailError, SQLGuardrailValidator

_TABLE_ALIAS_MAP: dict[str, str] = {
    "campaign": "marketing_campaigns",
    "campaigns": "marketing_campaigns",
    "marketing_campaign": "marketing_campaigns",
    "ticket": "support_tickets",
    "tickets": "support_tickets",
    "support_ticket": "support_tickets",
    "event": "web_events",
    "events": "web_events",
    "web_event": "web_events",
    "customer": "customers",
    "order": "orders",
    "customer_churn_features": "v_customer_churn_features",
    "daily_region_revenue": "v_daily_region_revenue",
}

_COLUMN_ALIAS_MAP: dict[str, str] = {
    "campaign_id": "last_campaign_id",
    "net_amount": "net_amount_usd",
    "gross_amount": "gross_amount_usd",
    "discount": "discount_usd",
    "csat": "csat_score",
    "tier": "cust_tier_cd",
    "customer_tier": "cust_tier_cd",
    "channel": "primary_channel",
    "is_churned": "churned",
    "return_flag": "rev_adj_flg",
    "escalated": "is_escalated",
}

_SQL_KEYWORDS = {
    "ON",
    "WHERE",
    "GROUP",
    "ORDER",
    "HAVING",
    "LIMIT",
    "LEFT",
    "RIGHT",
    "INNER",
    "OUTER",
    "FULL",
    "CROSS",
    "JOIN",
    "UNION",
    "USING",
    "SET",
    "AS",
    "AND",
    "OR",
}

_FROM_JOIN_RE = re.compile(
    r"\b(?:FROM|JOIN)\s+`?(?:[A-Za-z0-9_.-]+\.)?([A-Za-z_][A-Za-z0-9_]*)`?"
    r"(?:\s+(?:AS\s+)?([A-Za-z_][A-Za-z0-9_]*))?",
    re.IGNORECASE,
)


class SQLSelfCorrectionError(RuntimeError):
    """Raised when SQL self-correction exhausts retries without succeeding."""


def _find_matching_paren(text: str, open_idx: int) -> int:
    """Return index of matching ')' for '(' at open_idx, respecting single quotes."""
    depth = 0
    in_quote = False
    i = open_idx
    while i < len(text):
        ch = text[i]
        if ch == "'":
            if in_quote and i + 1 < len(text) and text[i + 1] == "'":
                i += 2
                continue
            in_quote = not in_quote
        elif not in_quote:
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    return i
        i += 1
    return -1


def _split_top_level_args(arg_str: str) -> list[str]:
    """Split function arguments on top-level commas outside parentheses and quotes."""
    args: list[str] = []
    depth = 0
    in_quote = False
    start = 0
    i = 0
    while i < len(arg_str):
        ch = arg_str[i]
        if ch == "'":
            if in_quote and i + 1 < len(arg_str) and arg_str[i + 1] == "'":
                i += 2
                continue
            in_quote = not in_quote
        elif not in_quote:
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
            elif ch == "," and depth == 0:
                args.append(arg_str[start:i].strip())
                start = i + 1
        i += 1
    tail = arg_str[start:].strip()
    if tail:
        args.append(tail)
    return args


def _rewrite_bq_func(sql: str, func_name: str, builder: Any) -> tuple[str, bool]:
    """Rewrite balanced calls to a BigQuery function using a custom SQL builder."""
    pattern = re.compile(rf"\b{func_name}\s*\(", re.IGNORECASE)
    changed = False
    pos = 0
    out: list[str] = []
    while True:
        match = pattern.search(sql, pos)
        if not match:
            out.append(sql[pos:])
            break
        open_idx = sql.find("(", match.start())
        close_idx = _find_matching_paren(sql, open_idx)
        if close_idx == -1:
            out.append(sql[pos:])
            break
        inner = sql[open_idx + 1 : close_idx]
        replacement = builder(inner)
        out.append(sql[pos : match.start()])
        out.append(replacement)
        pos = close_idx + 1
        changed = True
    return "".join(out), changed


def normalize_bq_to_sqlite(sql: str) -> tuple[str, bool]:
    """Translate BigQuery COUNTIF and SAFE_DIVIDE functions to SQLite-compatible SQL."""
    repaired, c1 = _rewrite_bq_func(
        sql,
        "COUNTIF",
        lambda expr: f"SUM(CASE WHEN ({expr.strip()}) THEN 1 ELSE 0 END)",
    )

    def _safe_divide_builder(inner: str) -> str:
        parts = _split_top_level_args(inner)
        if len(parts) != 2:
            return f"SAFE_DIVIDE({inner})"
        num, den = parts
        return f"CASE WHEN ({den}) = 0 OR ({den}) IS NULL THEN NULL ELSE CAST(({num}) AS REAL) / ({den}) END"

    repaired, c2 = _rewrite_bq_func(repaired, "SAFE_DIVIDE", _safe_divide_builder)
    return repaired, (c1 or c2)


def _extract_table_aliases(sql: str) -> dict[str, str]:
    """Map SQL table aliases (and unaliased table names) -> canonical table names."""
    aliases: dict[str, str] = {}
    for match in _FROM_JOIN_RE.finditer(sql):
        table_name = match.group(1)
        alias = match.group(2)
        aliases[table_name] = table_name
        if alias and alias.upper() not in _SQL_KEYWORDS:
            aliases[alias] = table_name
    return aliases


class SelfCorrectingSQLRunner:
    """Executes read-only SQL with deterministic schema-aware self-correction."""

    def __init__(
        self,
        executor: SQLExecutor,
        max_retries: int = 3,
        logger: TraceLogger | None = None,
        validator: SQLGuardrailValidator | None = None,
    ) -> None:
        self.executor = executor
        self.max_retries = max_retries
        self.logger = logger
        self.validator = validator or SQLGuardrailValidator()
        self.queries_executed = 0

    def repair_sql(
        self,
        sql: str,
        error_msg: str,
        schema: dict[str, list[dict[str, str]]],
    ) -> tuple[str, str]:
        """Deterministically repair SQL using dialect normalization, alias maps, and schema matching."""
        # 1. BigQuery -> SQLite/DuckDB dialect normalization
        if isinstance(self.executor, (SQLiteExecutor, DuckDBExecutor)) or re.search(
            r"(?:no such function:\s*|Scalar Function with name\s+)(COUNTIF|SAFE_DIVIDE)",
            error_msg,
            re.IGNORECASE,
        ):
            normalized, changed = normalize_bq_to_sqlite(sql)
            if changed and normalized != sql:
                return normalized, "dialect_normalization_bq_to_sqlite"

        # 2. Missing table repair (SQLite, BigQuery, DuckDB)
        tbl_match = re.search(
            r"(?:no such table:\s*|Table\s+`?[^`\s]*\.|Table with name\s+\"?)([A-Za-z_][A-Za-z0-9_]*)",
            error_msg,
            re.IGNORECASE,
        )
        if tbl_match:
            bad_table = tbl_match.group(1)
            known_tables = list(schema.keys())
            target_table = _TABLE_ALIAS_MAP.get(bad_table.lower())
            if target_table not in schema:
                close = difflib.get_close_matches(bad_table, known_tables, n=1, cutoff=0.5)
                target_table = close[0] if close else None
            if target_table:
                repaired = re.sub(rf"\b{re.escape(bad_table)}\b", target_table, sql)
                if repaired != sql:
                    return repaired, f"missing_table_repair:{bad_table}->{target_table}"

        aliases = _extract_table_aliases(sql)

        # 3. Ambiguous column qualification (SQLite, DuckDB)
        amb_match = re.search(
            r"(?:ambiguous column name:\s*|Ambiguous reference to column name\s+\"?)([A-Za-z_][A-Za-z0-9_]*)",
            error_msg,
            re.IGNORECASE,
        )
        if amb_match:
            col = amb_match.group(1)
            candidate_aliases: list[str] = []
            for alias_or_tbl, tbl in aliases.items():
                if tbl in schema and any(c["column_name"] == col for c in schema[tbl]):
                    candidate_aliases.append(alias_or_tbl)
            # Prefer explicit short aliases over raw table names, and 'customers' first if present
            preferred_alias = None
            for a in candidate_aliases:
                if aliases.get(a) == "customers" and a != "customers":
                    preferred_alias = a
                    break
            if preferred_alias is None and candidate_aliases:
                short_aliases = [a for a in candidate_aliases if a != aliases.get(a)]
                preferred_alias = short_aliases[0] if short_aliases else candidate_aliases[0]

            if preferred_alias:
                # Qualify unqualified occurrences of col (not preceded by '.' or 'AS ')
                repaired = re.sub(
                    rf"(?<!\.)(?<!\bAS\s)\b{re.escape(col)}\b(?!\s*\()",
                    f"{preferred_alias}.{col}",
                    sql,
                )
                if repaired != sql:
                    return repaired, f"ambiguous_column_qualification:{col}->{preferred_alias}.{col}"

        # 4. Missing column repair (qualified or unqualified; SQLite, BigQuery, DuckDB)
        col_match = re.search(
            r"(?:no such column:\s*|Unrecognized name:\s*)(?:([A-Za-z_][A-Za-z0-9_]*)\.)?([A-Za-z_][A-Za-z0-9_]*)",
            error_msg,
            re.IGNORECASE,
        )
        if not col_match:
            col_match = re.search(
                r'Table\s+"?([A-Za-z_][A-Za-z0-9_]*)"?\s+does not have a column (?:with )?named?\s+"?([A-Za-z_][A-Za-z0-9_]*)"?',
                error_msg,
                re.IGNORECASE,
            )
        if not col_match:
            col_match = re.search(
                r'Referenced column\s+"?()([A-Za-z_][A-Za-z0-9_]*)"?\s+not found',
                error_msg,
                re.IGNORECASE,
            )
        if col_match:
            qualifier = col_match.group(1)
            bad_col = col_match.group(2)

            candidate_cols: list[str] = []
            if qualifier and qualifier in aliases and aliases[qualifier] in schema:
                candidate_cols = [c["column_name"] for c in schema[aliases[qualifier]]]
            else:
                seen: set[str] = set()
                for tbl in aliases.values():
                    for c in schema.get(tbl, []):
                        cname = c["column_name"]
                        if cname not in seen:
                            seen.add(cname)
                            candidate_cols.append(cname)
                if not candidate_cols:
                    for cols in schema.values():
                        for c in cols:
                            cname = c["column_name"]
                            if cname not in seen:
                                seen.add(cname)
                                candidate_cols.append(cname)

            mapped = _COLUMN_ALIAS_MAP.get(bad_col.lower())
            if mapped not in candidate_cols:
                close = difflib.get_close_matches(bad_col, candidate_cols, n=1, cutoff=0.55)
                mapped = close[0] if close else None

            if mapped:
                if qualifier:
                    repaired = re.sub(
                        rf"\b{re.escape(qualifier)}\.{re.escape(bad_col)}\b",
                        f"{qualifier}.{mapped}",
                        sql,
                    )
                else:
                    repaired = re.sub(rf"\b{re.escape(bad_col)}\b", mapped, sql)
                if repaired != sql:
                    return repaired, f"missing_column_repair:{bad_col}->{mapped}"

        return sql, "no_applicable_repair"

    def run(self, query_name: str, sql: str) -> tuple[pd.DataFrame, list[SQLRepairAttempt]]:
        """Execute SQL query with pre-flight guardrails and up to `max_retries` repairs."""
        try:
            current_sql = self.validator.validate_readonly_ast(sql)
        except SQLGuardrailError as exc:
            self.validator.record_blocked_event(
                query_name=query_name,
                sql=sql,
                executor_type=type(self.executor).__name__,
                reason=str(exc),
                ast_valid=False,
                estimated_bytes=0,
            )
            if self.logger is not None:
                self.logger.log_event(
                    "sql.guardrail",
                    status="error",
                    query_name=query_name,
                    guardrail_status="blocked",
                    ast_valid=False,
                    reason=str(exc),
                )
            raise

        attempts: list[SQLRepairAttempt] = []
        pending_attempts: list[SQLRepairAttempt] = []

        for retry_idx in range(self.max_retries + 1):
            self.queries_executed += 1
            try:
                guard_event = self.validator.estimate_and_enforce(
                    self.executor,
                    current_sql,
                    query_name=query_name,
                )
                if self.logger is not None:
                    self.logger.log_event(
                        "sql.guardrail",
                        status="ok",
                        query_name=query_name,
                        guardrail_status=guard_event.guardrail_status,
                        estimated_bytes=guard_event.estimated_bytes,
                        max_bytes_billed=guard_event.max_bytes_billed,
                    )
                df = self.executor.execute_query(current_sql)
                for p in pending_attempts:
                    p.succeeded = True
                    attempts.append(p)
                if self.logger is not None:
                    self.logger.log_event(
                        "sql.execute",
                        status="ok",
                        query_name=query_name,
                        rows=int(len(df)),
                        repairs_applied=len(attempts),
                    )
                return df, attempts
            except SQLGuardrailError as exc:
                if self.logger is not None:
                    self.logger.log_event(
                        "sql.guardrail",
                        status="error",
                        query_name=query_name,
                        guardrail_status="blocked",
                        reason=str(exc),
                    )
                raise
            except Exception as exc:
                err_msg = str(exc)
                if retry_idx >= self.max_retries:
                    failed = SQLRepairAttempt(
                        query_name=query_name,
                        attempt=max(1, retry_idx),
                        original_sql=current_sql,
                        error_message=err_msg,
                        repaired_sql=None,
                        repair_strategy="max_retries_exhausted",
                        succeeded=False,
                    )
                    attempts.extend(pending_attempts)
                    attempts.append(failed)
                    if self.logger is not None:
                        self.logger.log_event(
                            "sql.repair_failed",
                            status="error",
                            query_name=query_name,
                            attempt=failed.attempt,
                            error_message=err_msg,
                        )
                    raise SQLSelfCorrectionError(
                        f"Query '{query_name}' failed after {self.max_retries} repair attempts: {err_msg}"
                    ) from exc

                schema = self.executor.introspect_schema()
                repaired_sql, strategy = self.repair_sql(current_sql, err_msg, schema)
                attempt_record = SQLRepairAttempt(
                    query_name=query_name,
                    attempt=retry_idx + 1,
                    original_sql=current_sql,
                    error_message=err_msg,
                    repaired_sql=repaired_sql if repaired_sql != current_sql else None,
                    repair_strategy=strategy,
                    succeeded=False,
                )
                if self.logger is not None:
                    self.logger.log_event(
                        "sql.repair_attempt",
                        status="warning",
                        query_name=query_name,
                        attempt=attempt_record.attempt,
                        repair_strategy=strategy,
                        error_message=err_msg,
                    )
                if repaired_sql == current_sql:
                    attempts.extend(pending_attempts)
                    attempts.append(attempt_record)
                    raise SQLSelfCorrectionError(
                        f"Query '{query_name}' could not be repaired ({strategy}): {err_msg}"
                    ) from exc
                pending_attempts.append(attempt_record)
                current_sql = repaired_sql

        raise SQLSelfCorrectionError(f"Query '{query_name}' terminated unexpectedly")


def _rank_biserial(u_stat: float, n_a: int, n_b: int) -> float:
    """Compute rank-biserial correlation in [-1, 1] from Mann-Whitney U."""
    if n_a <= 0 or n_b <= 0:
        return 0.0
    return float((2.0 * u_stat) / (n_a * n_b) - 1.0)


def _cohens_d(group_a: np.ndarray, group_b: np.ndarray) -> float:
    """Compute pooled-SD Cohen's d between group_a and group_b."""
    n_a, n_b = len(group_a), len(group_b)
    if n_a < 2 or n_b < 2:
        return 0.0
    var_a = float(np.var(group_a, ddof=1))
    var_b = float(np.var(group_b, ddof=1))
    pooled_var = ((n_a - 1) * var_a + (n_b - 1) * var_b) / (n_a + n_b - 2)
    if pooled_var <= 0.0:
        return 0.0
    return float((np.mean(group_a) - np.mean(group_b)) / math.sqrt(pooled_var))


def _holm_bonferroni(p_values: list[float]) -> list[float]:
    """Apply step-down Holm-Bonferroni correction preserving original order."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda pair: pair[1])
    adjusted = [1.0] * m
    running_max = 0.0
    for rank, (orig_idx, p_val) in enumerate(indexed):
        scaled = min(1.0, (m - rank) * p_val)
        running_max = max(running_max, scaled)
        adjusted[orig_idx] = round(running_max, 8)
    return adjusted


def run_hypothesis_suite(
    runner: SelfCorrectingSQLRunner,
) -> tuple[list[HypothesisTestResult], list[SQLRepairAttempt], pd.DataFrame, pd.DataFrame]:
    """Run SQL pulls (with self-correction probe) and 4 Holm-Bonferroni hypothesis tests."""
    all_repairs: list[SQLRepairAttempt] = []

    features_df, rep1 = runner.run(
        "customer_churn_features_pull",
        "SELECT * FROM v_customer_churn_features",
    )
    all_repairs.extend(rep1)

    csat_df, rep2 = runner.run(
        "observed_csat_pull",
        """
        SELECT
          t.ticket_id,
          t.customer_id,
          t.csat_score,
          c.churned
        FROM support_tickets AS t
        INNER JOIN customers AS c ON t.customer_id = c.customer_id
        WHERE t.csat_score IS NOT NULL
        """,
    )
    all_repairs.extend(rep2)

    # Intentional semantic-gap SQL probe: references 'campaigns' & 'c.campaign_id'
    # to exercise deterministic schema-aware self-correction.
    campaign_df, rep3 = runner.run(
        "campaign_tier_churn_probe",
        """
        SELECT
          c.customer_id,
          c.cust_tier_cd,
          c.churned,
          COALESCE(mc.campaign_id, 'NONE') AS campaign_id,
          COALESCE(mc.campaign_name, 'No Campaign') AS campaign_name,
          COALESCE(mc.channel, 'None') AS campaign_channel
        FROM customers AS c
        LEFT JOIN campaigns AS mc ON c.campaign_id = mc.campaign_id
        """,
    )
    all_repairs.extend(rep3)

    churn_mask = features_df["churned"] == 1
    retained_mask = features_df["churned"] == 0

    raw_results: list[dict[str, Any]] = []

    # H1: Recency days vs Churn (Mann-Whitney U)
    rec_churn = features_df.loc[churn_mask, "recency_days"].dropna().to_numpy(dtype=float)
    rec_ret = features_df.loc[retained_mask, "recency_days"].dropna().to_numpy(dtype=float)
    u_rec, p_rec = stats.mannwhitneyu(rec_churn, rec_ret, alternative="two-sided")
    r_rec = _rank_biserial(float(u_rec), len(rec_churn), len(rec_ret))
    raw_results.append(
        {
            "hypothesis_id": "H1_RECENCY_CHURN",
            "title": "Purchase recency differs between churned and retained customers",
            "test_name": "Mann-Whitney U test",
            "metric": "recency_days",
            "group_a_label": "Churned (1)",
            "group_b_label": "Retained (0)",
            "group_a_n": len(rec_churn),
            "group_b_n": len(rec_ret),
            "group_a_summary": f"median={np.median(rec_churn):.1f}d, mean={np.mean(rec_churn):.1f}d",
            "group_b_summary": f"median={np.median(rec_ret):.1f}d, mean={np.mean(rec_ret):.1f}d",
            "statistic": round(float(u_rec), 4),
            "p_value": float(p_rec),
            "effect_size_name": "rank_biserial_r",
            "effect_size": round(r_rec, 4),
            "interpretation": (
                "Churned customers exhibit longer time since last purchase than retained customers."
                if np.median(rec_churn) >= np.median(rec_ret)
                else "Retained customers exhibit longer recency than churned customers."
            ),
        }
    )

    # H2: Observed CSAT score vs Churn (Welch's t-test on non-null csat_score)
    csat_churn = pd.to_numeric(
        csat_df.loc[csat_df["churned"] == 1, "csat_score"], errors="coerce"
    ).dropna().to_numpy(dtype=float)
    csat_ret = pd.to_numeric(
        csat_df.loc[csat_df["churned"] == 0, "csat_score"], errors="coerce"
    ).dropna().to_numpy(dtype=float)
    t_csat, p_csat = stats.ttest_ind(csat_churn, csat_ret, equal_var=False)
    d_csat = _cohens_d(csat_churn, csat_ret)
    raw_results.append(
        {
            "hypothesis_id": "H2_CSAT_CHURN",
            "title": "Observed support CSAT differs between churned and retained customers",
            "test_name": "Welch's t-test",
            "metric": "observed_csat_score",
            "group_a_label": "Churned tickets (1)",
            "group_b_label": "Retained tickets (0)",
            "group_a_n": len(csat_churn),
            "group_b_n": len(csat_ret),
            "group_a_summary": f"mean={np.mean(csat_churn):.2f}, sd={np.std(csat_churn, ddof=1):.2f}",
            "group_b_summary": f"mean={np.mean(csat_ret):.2f}, sd={np.std(csat_ret, ddof=1):.2f}",
            "statistic": round(float(t_csat), 4),
            "p_value": float(p_csat),
            "effect_size_name": "cohens_d",
            "effect_size": round(d_csat, 4),
            "interpretation": (
                "Churned customers report lower observed support CSAT scores than retained customers."
                if np.mean(csat_churn) < np.mean(csat_ret)
                else "Observed CSAT scores are higher or similar among churned customers."
            ),
        }
    )

    # H3: Return rate vs Churn (Mann-Whitney U)
    ret_churn = features_df.loc[churn_mask, "return_rate"].dropna().to_numpy(dtype=float)
    ret_ret = features_df.loc[retained_mask, "return_rate"].dropna().to_numpy(dtype=float)
    u_ret, p_ret = stats.mannwhitneyu(ret_churn, ret_ret, alternative="two-sided")
    r_ret = _rank_biserial(float(u_ret), len(ret_churn), len(ret_ret))
    raw_results.append(
        {
            "hypothesis_id": "H3_RETURN_RATE_CHURN",
            "title": "Order return/adjustment rate differs between churned and retained customers",
            "test_name": "Mann-Whitney U test",
            "metric": "return_rate",
            "group_a_label": "Churned (1)",
            "group_b_label": "Retained (0)",
            "group_a_n": len(ret_churn),
            "group_b_n": len(ret_ret),
            "group_a_summary": f"mean={np.mean(ret_churn):.3f}, median={np.median(ret_churn):.3f}",
            "group_b_summary": f"mean={np.mean(ret_ret):.3f}, median={np.median(ret_ret):.3f}",
            "statistic": round(float(u_ret), 4),
            "p_value": float(p_ret),
            "effect_size_name": "rank_biserial_r",
            "effect_size": round(r_ret, 4),
            "interpretation": (
                "Churned customers exhibit higher adjusted/returned order rates (rev_adj_flg='Y')."
                if np.mean(ret_churn) >= np.mean(ret_ret)
                else "Retained customers exhibit higher adjusted/returned order rates."
            ),
        }
    )

    # H4: Campaign exposure vs Churn (Chi-square + Cramer's V)
    contingency = pd.crosstab(campaign_df["campaign_id"], campaign_df["churned"])
    chi2_val, p_chi2, _, _ = stats.chi2_contingency(contingency)
    n_total = int(contingency.to_numpy().sum())
    min_dim = max(1, min(contingency.shape) - 1)
    cramers_v = math.sqrt(float(chi2_val) / (n_total * min_dim)) if n_total > 0 else 0.0
    churn_by_camp = campaign_df.groupby("campaign_id")["churned"].mean()
    highest_camp = str(churn_by_camp.idxmax())
    lowest_camp = str(churn_by_camp.idxmin())
    raw_results.append(
        {
            "hypothesis_id": "H4_CAMPAIGN_CHURN_ASSOCIATION",
            "title": "Churn rate varies across last marketing campaign exposure",
            "test_name": "Chi-square test of independence",
            "metric": "campaign_id_vs_churned",
            "group_a_label": f"Highest churn ({highest_camp})",
            "group_b_label": f"Lowest churn ({lowest_camp})",
            "group_a_n": int((campaign_df["campaign_id"] == highest_camp).sum()),
            "group_b_n": int((campaign_df["campaign_id"] == lowest_camp).sum()),
            "group_a_summary": f"churn_rate={float(churn_by_camp.loc[highest_camp]):.2%}",
            "group_b_summary": f"churn_rate={float(churn_by_camp.loc[lowest_camp]):.2%}",
            "statistic": round(float(chi2_val), 4),
            "p_value": float(p_chi2),
            "effect_size_name": "cramers_v",
            "effect_size": round(cramers_v, 4),
            "interpretation": (
                f"Campaign churn rates span {float(churn_by_camp.min()):.2%} ({lowest_camp}) "
                f"to {float(churn_by_camp.max()):.2%} ({highest_camp}); association evaluated via Cramer's V."
            ),
        }
    )

    adjusted_ps = _holm_bonferroni([r["p_value"] for r in raw_results])
    results: list[HypothesisTestResult] = []
    for raw, adj_p in zip(raw_results, adjusted_ps):
        sig = adj_p < 0.05
        results.append(
            HypothesisTestResult(
                hypothesis_id=raw["hypothesis_id"],
                title=raw["title"],
                test_name=raw["test_name"],
                metric=raw["metric"],
                group_a_label=raw["group_a_label"],
                group_b_label=raw["group_b_label"],
                group_a_n=raw["group_a_n"],
                group_b_n=raw["group_b_n"],
                group_a_summary=raw["group_a_summary"],
                group_b_summary=raw["group_b_summary"],
                statistic=raw["statistic"],
                p_value=round(raw["p_value"], 8),
                adjusted_p_value=adj_p,
                effect_size_name=raw["effect_size_name"],
                effect_size=raw["effect_size"],
                significant=sig,
                interpretation=raw["interpretation"],
            )
        )

    return results, all_repairs, features_df, campaign_df
