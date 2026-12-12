"""State-machine SQL AST validator and byte-budget cost guardrail."""

from __future__ import annotations

import importlib.util
import re
import sys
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


_FORBIDDEN_FUNCTIONS: frozenset[str] = frozenset(
    {
        "read_csv",
        "read_csv_auto",
        "read_parquet",
        "read_json",
        "read_json_auto",
        "read_text",
        "read_blob",
        "glob",
        "http_get",
        "http_post",
        "load_extension",
        "install_extension",
        "parquet_scan",
        "csv_scan",
        "sqlite_attach",
        "duckdb_secrets",
    }
)

_FORBIDDEN_AST_NODE_NAMES: tuple[str, ...] = (
    "Insert",
    "Update",
    "Delete",
    "Drop",
    "Create",
    "Alter",
    "Merge",
    "Command",
    "Pragma",
    "Attach",
    "Detach",
    "Copy",
    "Export",
    "Into",
    "LoadData",
    "TruncateTable",
    "Grant",
    "Revoke",
    "Commit",
    "Rollback",
    "Transaction",
    "Set",
    "Use",
    "Analyze",
    "Refresh",
)


def uses_sqlglot() -> bool:
    """Return True if optional sqlglot AST parser is available."""
    if "sqlglot" in sys.modules:
        return sys.modules["sqlglot"] is not None
    return importlib.util.find_spec("sqlglot") is not None


def _parse_sqlglot(sql: str, dialect: str | None = None) -> list[Any]:
    """Parse SQL with sqlglot, retrying with bigquery dialect for backticked identifiers."""
    import sqlglot
    from sqlglot import errors as sg_errors

    try:
        return sqlglot.parse(sql, read=dialect)
    except sg_errors.ParseError as exc:
        if dialect is None and "`" in sql:
            try:
                return sqlglot.parse(sql, read="bigquery")
            except sg_errors.ParseError:
                pass
        raise SQLGuardrailError(f"SQL syntax error: {exc}") from exc


def _validate_sqlglot_ast(cleaned: str, dialect: str | None = None) -> None:
    """Layer 2 AST validation using sqlglot when installed."""
    from sqlglot import exp

    expressions = _parse_sqlglot(cleaned, dialect=dialect)
    non_null = [e for e in expressions if e is not None]
    if len(non_null) != 1:
        raise SQLGuardrailError("Multiple or empty SQL statements are not allowed in read-only mode")

    root = non_null[0]
    allowed_roots = tuple(
        cls for cls in (exp.Select, exp.Union, exp.Intersect, exp.Except) if cls is not None
    )
    if not isinstance(root, allowed_roots):
        raise SQLGuardrailError(
            f"Only SELECT/UNION/INTERSECT/EXCEPT queries are permitted (got {type(root).__name__})"
        )

    forbidden_types = tuple(
        cls
        for name in _FORBIDDEN_AST_NODE_NAMES
        if (cls := getattr(exp, name, None)) is not None
    )

    for node in root.walk():
        if forbidden_types and isinstance(node, forbidden_types):
            raise SQLGuardrailError(
                f"Forbidden SQL AST node in read-only query: {type(node).__name__}"
            )
        if isinstance(node, exp.Select) and node.args.get("into") is not None:
            raise SQLGuardrailError("SELECT ... INTO statements are not allowed in read-only mode")
        if isinstance(node, (exp.Anonymous, exp.Func)):
            candidates: list[str] = []
            if hasattr(node, "sql_name"):
                sn = node.sql_name()
                if sn:
                    candidates.append(str(sn))
            node_name = getattr(node, "name", None)
            if node_name:
                candidates.append(str(node_name))
            node_this = getattr(node, "this", None)
            if isinstance(node_this, str) and node_this:
                candidates.append(node_this)
            for cand in candidates:
                if cand.lower() in _FORBIDDEN_FUNCTIONS:
                    raise SQLGuardrailError(
                        f"Forbidden file/network/extension function in read-only query: {cand}"
                    )


class SQLGuardrailValidator:
    """Enforces read-only SQL AST rules and pre-execution byte-budget limits."""

    def __init__(self, max_bytes_billed: int = 100 * 1024 * 1024) -> None:
        if max_bytes_billed < 0:
            raise ValueError("max_bytes_billed must be non-negative")
        self.max_bytes_billed = int(max_bytes_billed)
        self.events: list[SQLGuardrailEvent] = []

    @staticmethod
    def validate_readonly_ast(sql: str, dialect: str | None = None) -> str:
        """Validate single-statement SELECT/WITH read-only SQL via token stream and optional sqlglot AST."""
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

        for idx, (kind, val) in enumerate(tokens):
            if kind == "WORD":
                upper_kw = val.upper()
                if upper_kw in FORBIDDEN_KEYWORDS:
                    raise SQLGuardrailError(
                        f"Forbidden SQL keyword in read-only query: {upper_kw}"
                    )
                if (
                    val.lower() in _FORBIDDEN_FUNCTIONS
                    and idx + 1 < len(tokens)
                    and tokens[idx + 1] == ("PUNCT", "(")
                ):
                    raise SQLGuardrailError(
                        f"Forbidden file/network/extension function in read-only query: {val}"
                    )

        if uses_sqlglot():
            _validate_sqlglot_ast(cleaned, dialect=dialect)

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


def _find_matching_paren(text: str, open_idx: int) -> int:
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


def _split_top_level(text: str, sep: str = ",") -> list[str]:
    parts: list[str] = []
    depth = 0
    in_quote = False
    start = 0
    i = 0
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
            elif ch == sep and depth == 0:
                parts.append(text[start:i].strip())
                start = i + 1
        i += 1
    tail = text[start:].strip()
    if tail:
        parts.append(tail)
    return parts


def _fallback_transpile_bq(sql: str, write_dialect: str) -> str:
    """Lightweight BigQuery-to-SQLite/DuckDB transpilation fallback without sqlglot."""
    out = sql.strip()
    if write_dialect.lower() in {"sqlite", "duckdb"}:
        out = re.sub(r"`([^`]+)`", lambda m: '"' + m.group(1).split(".")[-1] + '"', out)

        def _rewrite(src: str, name: str, builder: Any) -> str:
            pat = re.compile(rf"\b{name}\s*\(", re.IGNORECASE)
            pos = 0
            chunks: list[str] = []
            while True:
                m = pat.search(src, pos)
                if not m:
                    chunks.append(src[pos:])
                    break
                open_idx = src.find("(", m.start())
                close_idx = _find_matching_paren(src, open_idx)
                if close_idx == -1:
                    chunks.append(src[pos:])
                    break
                chunks.append(src[pos : m.start()])
                chunks.append(builder(src[open_idx + 1 : close_idx]))
                pos = close_idx + 1
            return "".join(chunks)

        out = _rewrite(out, "COUNTIF", lambda e: f"SUM(CASE WHEN ({e.strip()}) THEN 1 ELSE 0 END)")

        def _safe_div(inner: str) -> str:
            args = _split_top_level(inner)
            if len(args) != 2:
                return f"SAFE_DIVIDE({inner})"
            num, den = args
            cast_type = "DOUBLE" if write_dialect.lower() == "duckdb" else "REAL"
            return (
                f"CASE WHEN ({den}) = 0 OR ({den}) IS NULL THEN NULL "
                f"ELSE CAST(({num}) AS {cast_type}) / ({den}) END"
            )

        out = _rewrite(out, "SAFE_DIVIDE", _safe_div)
    return out


def transpile_sql(
    sql: str,
    read_dialect: str = "bigquery",
    write_dialect: str = "sqlite",
) -> str:
    """Transpile SQL across dialects using sqlglot when available, with deterministic fallback."""
    cleaned = sql.strip()
    if not cleaned:
        raise SQLGuardrailError("SQL query must not be empty")
    if uses_sqlglot():
        import sqlglot

        transpiled = sqlglot.transpile(cleaned, read=read_dialect, write=write_dialect)
        if transpiled:
            return transpiled[0]
    if read_dialect.lower() == "bigquery":
        return _fallback_transpile_bq(cleaned, write_dialect)
    return cleaned


def extract_lineage(sql: str, dialect: str | None = None) -> dict[str, list[str]]:
    """Extract referenced tables, columns, CTEs, and output projections from SQL."""
    cleaned = SQLGuardrailValidator.validate_readonly_ast(sql, dialect=dialect)

    if uses_sqlglot():
        from sqlglot import exp

        exprs = _parse_sqlglot(cleaned, dialect=dialect)
        root = exprs[0]
        ctes: list[str] = []
        cte_set: set[str] = set()
        for cte in root.find_all(exp.CTE):
            alias = cte.alias_or_name
            if alias and alias not in cte_set:
                cte_set.add(alias)
                ctes.append(alias)

        tables: list[str] = []
        seen_tables: set[str] = set()
        for tbl in root.find_all(exp.Table):
            name = tbl.name
            if not name or name in cte_set:
                continue
            full_name = ".".join(part for part in (tbl.catalog, tbl.db, tbl.name) if part)
            if full_name not in seen_tables:
                seen_tables.add(full_name)
                tables.append(full_name)

        columns: list[str] = []
        seen_cols: set[str] = set()
        for col in root.find_all(exp.Column):
            col_ref = f"{col.table}.{col.name}" if col.table else col.name
            if col_ref and col_ref not in seen_cols:
                seen_cols.add(col_ref)
                columns.append(col_ref)

        output_columns: list[str] = []
        seen_out: set[str] = set()
        select_node = root if isinstance(root, exp.Select) else root.find(exp.Select)
        if select_node is not None:
            for proj in select_node.expressions:
                out_name = proj.alias_or_name or proj.sql(dialect=dialect)
                if out_name and out_name not in seen_out:
                    seen_out.add(out_name)
                    output_columns.append(out_name)

        return {
            "tables": tables,
            "columns": columns,
            "ctes": ctes,
            "output_columns": output_columns,
        }

    # Deterministic token/regex fallback when sqlglot is not installed
    ctes = []
    cte_set = set()
    for m in re.finditer(r"(?:\bWITH\b|,)\s*([A-Za-z_][A-Za-z0-9_]*)\s+AS\s*\(", cleaned, re.IGNORECASE):
        name = m.group(1)
        if name not in cte_set:
            cte_set.add(name)
            ctes.append(name)

    tables = []
    seen_tables = set()
    for m in re.finditer(
        r"\b(?:FROM|JOIN)\s+`?([A-Za-z0-9_.-]+)`?", cleaned, re.IGNORECASE
    ):
        tbl_name = m.group(1)
        base = tbl_name.split(".")[-1]
        if base in cte_set or tbl_name in seen_tables:
            continue
        seen_tables.add(tbl_name)
        tables.append(tbl_name)

    columns = []
    seen_cols = set()
    for m in re.finditer(r"\b([A-Za-z_][A-Za-z0-9_]*\.[A-Za-z_][A-Za-z0-9_]*)\b", cleaned):
        ref = m.group(1)
        if ref not in seen_cols:
            seen_cols.add(ref)
            columns.append(ref)

    output_columns = []
    sel_match = re.search(r"\bSELECT\b(.*?)\bFROM\b", cleaned, re.IGNORECASE | re.DOTALL)
    if sel_match:
        for item in _split_top_level(sel_match.group(1)):
            alias_m = re.search(r"\bAS\s+([A-Za-z_][A-Za-z0-9_]*)\s*$", item, re.IGNORECASE)
            if alias_m:
                out_name = alias_m.group(1)
            else:
                out_name = item.strip().split(".")[-1]
            if out_name and out_name not in output_columns:
                output_columns.append(out_name)
                if "." not in item and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", item.strip()):
                    col_id = item.strip()
                    if col_id not in seen_cols:
                        seen_cols.add(col_id)
                        columns.append(col_id)

    return {
        "tables": tables,
        "columns": columns,
        "ctes": ctes,
        "output_columns": output_columns,
    }


def build_dry_run_job_config() -> Any:
    """Create a BigQuery QueryJobConfig(dry_run=True, use_query_cache=False) lazily."""
    try:
        from google.cloud import bigquery

        return bigquery.QueryJobConfig(dry_run=True, use_query_cache=False)
    except ImportError:
        return SimpleNamespace(dry_run=True, use_query_cache=False)
