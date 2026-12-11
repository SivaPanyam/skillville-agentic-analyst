"""State-machine SQL AST validator and byte-budget cost guardrail."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from auraretail_agent.schemas import SQLGuardrailEvent, SQLGuardrailSummary

FORBIDDEN_KEYWORDS: frozenset[str] = frozenset(
    {
        "DROP",
        "DELETE",
        "UPDATE",
        "INSERT",
        "ALTER",
        "MERGE",
        "TRUNCATE",
        "CREATE",
        "REPLACE",
        "GRANT",
        "REVOKE",
        "EXEC",
        "EXECUTE",
        "ATTACH",
        "DETACH",
        "PRAGMA",
        "VACUUM",
        "CALL",
        "EXPORT",
        "LOAD",
    }
)


class SQLGuardrailError(ValueError):
    """Raised when a SQL query violates read-only AST or byte-budget guardrails."""


def _tokenize_sql(sql: str) -> list[tuple[str, str]]:
    """Tokenize SQL using a character state machine that strips comments and isolates literals."""
    tokens: list[tuple[str, str]] = []
    n = len(sql)
    i = 0

    while i < n:
        ch = sql[i]

        # Whitespace
        if ch.isspace():
            i += 1
            continue

        # Line comment: -- ... \n
        if ch == "-" and i + 1 < n and sql[i + 1] == "-":
            newline_idx = sql.find("\n", i + 2)
            i = n if newline_idx == -1 else newline_idx + 1
            continue

        # Block comment: /* ... */
        if ch == "/" and i + 1 < n and sql[i + 1] == "*":
            end_idx = sql.find("*/", i + 2)
            if end_idx == -1:
                raise SQLGuardrailError("Unterminated block comment in SQL query")
            i = end_idx + 2
            continue

        # Single-quoted string literal ('...' with '' escape)
        if ch == "'":
            start = i
            i += 1
            closed = False
            while i < n:
                if sql[i] == "'":
                    if i + 1 < n and sql[i + 1] == "'":
                        i += 2
                        continue
                    i += 1
                    closed = True
                    break
                i += 1
            if not closed:
                raise SQLGuardrailError("Unterminated string literal in SQL query")
            tokens.append(("STRING", sql[start:i]))
            continue

        # Double-quoted identifier ("..." with "" escape)
        if ch == '"':
            start = i
            i += 1
            closed = False
            while i < n:
                if sql[i] == '"':
                    if i + 1 < n and sql[i + 1] == '"':
                        i += 2
                        continue
                    i += 1
                    closed = True
                    break
                i += 1
            if not closed:
                raise SQLGuardrailError("Unterminated double-quoted identifier in SQL query")
            tokens.append(("IDENT", sql[start:i]))
            continue

        # Backtick-quoted identifier (`...`)
        if ch == "`":
            start = i
            i += 1
            end_idx = sql.find("`", i)
            if end_idx == -1:
                raise SQLGuardrailError("Unterminated backtick-quoted identifier in SQL query")
            i = end_idx + 1
            tokens.append(("IDENT", sql[start:i]))
            continue

        # Semicolon statement separator
        if ch == ";":
            tokens.append(("SEMI", ";"))
            i += 1
            continue

        # Identifier / Keyword
        if ch.isalpha() or ch == "_":
            start = i
            i += 1
            while i < n and (sql[i].isalnum() or sql[i] == "_"):
                i += 1
            tokens.append(("WORD", sql[start:i]))
            continue

        # Numeric literal
        if ch.isdigit():
            start = i
            i += 1
            while i < n and (sql[i].isdigit() or sql[i] == "."):
                i += 1
            tokens.append(("NUMBER", sql[start:i]))
            continue

        # Punctuation / Operators
        tokens.append(("PUNCT", ch))
        i += 1

    return tokens


def _sql_preview(sql: str, max_len: int = 120) -> str:
    collapsed = " ".join(sql.split())
    if len(collapsed) <= max_len:
        return collapsed
    return collapsed[: max_len - 3] + "..."


class SQLGuardrailValidator:
    """Enforces read-only SQL AST rules and pre-execution byte-budget limits."""

    def __init__(self, max_bytes_billed: int = 100 * 1024 * 1024) -> None:
        if max_bytes_billed < 0:
            raise ValueError("max_bytes_billed must be non-negative")
        self.max_bytes_billed = int(max_bytes_billed)
        self.events: list[SQLGuardrailEvent] = []

    @staticmethod
    def validate_readonly_ast(sql: str) -> str:
        """Validate single-statement SELECT/WITH read-only SQL via token stream."""
        cleaned = sql.strip()
        if not cleaned:
            raise SQLGuardrailError("SQL query must not be empty")

        tokens = _tokenize_sql(cleaned)
        if not tokens:
            raise SQLGuardrailError("SQL query contains no executable tokens")

        # Allow a single trailing semicolon, reject any intermediate semicolons
        if tokens[-1][0] == "SEMI":
            tokens = tokens[:-1]
            if cleaned.endswith(";"):
                cleaned = cleaned[:-1].strip()
        if not tokens:
            raise SQLGuardrailError("SQL query contains no executable tokens")

        if any(kind == "SEMI" for kind, _ in tokens):
            raise SQLGuardrailError("Multiple SQL statements are not allowed in read-only mode")

        first_kind, first_val = tokens[0]
        if first_kind != "WORD" or first_val.upper() not in {"SELECT", "WITH"}:
            raise SQLGuardrailError(
                f"Only SELECT or WITH read-only queries are permitted (got {first_val})"
            )

        for kind, val in tokens:
            if kind == "WORD":
                upper_kw = val.upper()
                if upper_kw in FORBIDDEN_KEYWORDS:
                    raise SQLGuardrailError(
                        f"Forbidden SQL keyword in read-only query: {upper_kw}"
                    )

        return cleaned

    def record_blocked_event(
        self,
        query_name: str,
        sql: str,
        executor_type: str,
        reason: str,
        ast_valid: bool = False,
        estimated_bytes: int = 0,
    ) -> SQLGuardrailEvent:
        """Record a blocked SQL guardrail event."""
        event = SQLGuardrailEvent(
            query_name=query_name,
            sql_preview=_sql_preview(sql),
            executor_type=executor_type,
            ast_valid=ast_valid,
            estimated_bytes=max(0, int(estimated_bytes)),
            max_bytes_billed=self.max_bytes_billed,
            guardrail_status="blocked",
            reason=reason,
        )
        self.events.append(event)
        return event

    def estimate_and_enforce(
        self,
        executor: Any,
        sql: str,
        query_name: str = "query",
    ) -> SQLGuardrailEvent:
        """Validate AST and enforce estimated scan byte-budget prior to execution."""
        executor_type = type(executor).__name__
        try:
            cleaned = self.validate_readonly_ast(sql)
        except SQLGuardrailError as exc:
            self.record_blocked_event(
                query_name=query_name,
                sql=sql,
                executor_type=executor_type,
                reason=str(exc),
                ast_valid=False,
                estimated_bytes=0,
            )
            raise

        estimated_bytes = 0
        if hasattr(executor, "dry_run_query"):
            estimated_bytes = int(executor.dry_run_query(cleaned) or 0)
        elif hasattr(executor, "explain_query_plan"):
            plan_info = executor.explain_query_plan(cleaned)
            if isinstance(plan_info, dict):
                estimated_bytes = int(plan_info.get("estimated_bytes", 0) or 0)
            else:
                estimated_bytes = int(plan_info or 0)

        if self.max_bytes_billed > 0 and estimated_bytes > self.max_bytes_billed:
            reason = (
                f"Estimated scan {estimated_bytes:,} bytes exceeds max_bytes_billed "
                f"budget ({self.max_bytes_billed:,} bytes)"
            )
            self.record_blocked_event(
                query_name=query_name,
                sql=cleaned,
                executor_type=executor_type,
                reason=reason,
                ast_valid=True,
                estimated_bytes=estimated_bytes,
            )
            raise SQLGuardrailError(reason)

        event = SQLGuardrailEvent(
            query_name=query_name,
            sql_preview=_sql_preview(cleaned),
            executor_type=executor_type,
            ast_valid=True,
            estimated_bytes=max(0, estimated_bytes),
            max_bytes_billed=self.max_bytes_billed,
            guardrail_status="allowed",
            reason="Passed AST validation and byte-budget check",
        )
        self.events.append(event)
        return event

    def summarize(self) -> SQLGuardrailSummary:
        """Aggregate guardrail events into a validated SQLGuardrailSummary."""
        allowed = sum(1 for e in self.events if e.guardrail_status == "allowed")
        blocked = sum(1 for e in self.events if e.guardrail_status == "blocked")
        total_bytes = sum(e.estimated_bytes for e in self.events if e.guardrail_status == "allowed")
        return SQLGuardrailSummary(
            max_bytes_billed=self.max_bytes_billed,
            total_queries_checked=len(self.events),
            allowed_count=allowed,
            blocked_count=blocked,
            total_estimated_bytes=total_bytes,
            events=list(self.events),
        )


def build_dry_run_job_config() -> Any:
    """Create a BigQuery QueryJobConfig(dry_run=True, use_query_cache=False) lazily."""
    try:
        from google.cloud import bigquery

        return bigquery.QueryJobConfig(dry_run=True, use_query_cache=False)
    except ImportError:
        return SimpleNamespace(dry_run=True, use_query_cache=False)
