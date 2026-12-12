# From Broken SQL and Silent Data Traps to Autonomous Auditing: Building an Agentic Data Science Pipeline on Google Cloud

**Code Vipassana Season 17: Skill-Ville — Agentic Data Science on Google Cloud**

> *Most data science demos assume clean tables, obvious column names, and SQL queries that work on the first try. Production analytics never looks like that. Here is how we built **`auraretail-dq-anomaly-auditor` (`v2.1.0`, `auraretail_agent.__version__`)** — a schema-aware, self-correcting Data Quality, Anomaly Detection, Root-Cause Attribution, Business Impact & Causal Uplift, Temporal Drift, Semantic Catalog, `sqlglot` AST/Lineage Guardrail, Rolling Snapshot Diff, Grounded Q&A, Fault-Injection Eval, FastMCP Server, and Streamlit Dashboard agent bridging local SQLite/DuckDB sandboxes and Google Cloud BigQuery with strict Pydantic v2 contracts, CI quality gates, and full JSONL observability.*

---

## The Problem: Real-World Data Hygiene Traps & the 5:00 PM Semantic Gap

In **Project 1 (AuraRetail)** of the 5-part Enterprise Agentic Data Science Series on Google Cloud, a retail data scientist must turn five raw datasets (`customers`, `orders`, `support_tickets`, `web_events`, and a local `sample_marketing_campaigns.csv`) into a production churn and revenue forecasting workflow across **BigQuery Studio & Data Canvas**, **Colab Enterprise (Gemini 3.0 Flash)**, **BigQuery DataFrames 2.0 (`bigframes`)**, **BigQuery ML**, and **Managed Service for Apache Spark 4.0**.

On paper, the schema looks simple. In reality, [`data/generate_auraretail_data.py`](data/generate_auraretail_data.py) bakes in the exact failure modes that silently corrupt dashboards and ML models in production:

1. **Silent Completeness Traps (`NULL` / Empty Strings):**
   - `customers.age_band` contains **194 empty values (`3.88%`)** that standard numeric `isna()` checks miss if CSV empty strings are not normalized.
   - `support_tickets.csat_score` is missing in **154 tickets (`6.18%`)**. If downstream feature views impute `3.5` globally before hypothesis testing, statistical tests on support satisfaction get artificially compressed toward the neutral midpoint.
   - `customers.last_campaign_id` is empty for **2,132 customers (`42.64%`)** with no campaign attribution.
2. **POS Glitches & Heavy-Tailed Bulk Outliers:**
   - `orders.gross_amount_usd` and `orders.net_amount_usd` contain **78 negative monetary rows (`0.27%`)** from POS data-entry glitches. Naive `SUM(net_amount_usd)` aggregations silently undercount LTV.
   - Approximately **`0.5%` of orders** are multiplied `8x–14x` to simulate extreme B2B/bulk purchases that skew retail Average Order Value (AOV) unless separated via robust statistics.
3. **Class Imbalance (`19.30%` Churn):**
   - `customers.churned` has **965 positive rows out of 5,000 (`19.30%`)**, requiring stratified splits and `AUTO_CLASS_WEIGHTS=TRUE` in BigQuery ML.
4. **The 5:00 PM Semantic Gap:**
   - Legacy tables expose cryptic, undocumented columns: `customers.cust_tier_cd` (`1`, `2`, `3`), `customers.chnl_src_id` (`10`, `20`, `30`, `40`), `orders.rev_adj_flg` (`'Y'`/`'N'`), and `marketing_campaigns.target_tier_cd` (`1`, `2`, `3`). Without business catalog metadata (covered in Part 2 via **Dataplex / Knowledge Catalog**), both humans and LLM agents frequently hallucinate table aliases like `campaigns` or column names like `c.campaign_id`.

---

## Agentic Architecture: Skill + Deterministic Guardrails + Multi-Backend Execution (`v2.1.0`)

To turn ad-hoc notebook exploration into a repeatable, auditable engineering workflow, we packaged the autonomous agent as an Antigravity Skill ([`.agents/skills/auraretail-dq-anomaly-auditor/SKILL.md`](../.agents/skills/auraretail-dq-anomaly-auditor/SKILL.md)) backed by the strongly-typed Python package [`src/auraretail_agent/`](../src/auraretail_agent/) (`v2.1.0` in [`pyproject.toml`](../pyproject.toml) and `auraretail_agent.__version__`).

```mermaid
flowchart LR
    subgraph Data["AuraRetail Data Sources"]
        D1["customers (5,000)"]
        D2["orders (29,300)"]
        D3["support_tickets (2,493)"]
        D4["web_events (43,614)"]
        D5["sample_marketing_campaigns.csv (6)"]
    end

    subgraph Exec["Multi-Backend Read-Only SQL (--mode auto|local|sqlite|duckdb|bigquery)"]
        E1["SQLiteExecutor (Local Sandbox + EXPLAIN QUERY PLAN)"]
        E2["DuckDBExecutor (Optional duckdb 2.0.1)"]
        E3["BigQueryExecutor (Google Cloud + dry_run=True)"]
    end

    subgraph Agent["auraretail-dq-anomaly-auditor v2.1.0 Engine"]
        A0["sql_guardrails.py (sqlglot 30.40.0 AST + Transpilation + Lineage + Byte Budget)"]
        A1["auditor.py (TableContract DQ + Mod-Z, Tukey IQR, IsolationForest)"]
        A2["root_cause.py (DecisionTree Entropy Slices + Fisher Exact / Holm-Bonferroni)"]
        A3["drift_monitor.py (PSI / Wasserstein / KS / TVD + Semantic Catalog)"]
        A4["hypothesis_engine.py (SelfCorrectingSQLRunner + Holm-Bonferroni)"]
        A5["business_impact.py (Revenue-at-Risk Wilson CI, Cohort Retention, Causal Uplift)"]
        A6["snapshot_diff.py & qa_engine.py (History Diff + Grounded Q&A)"]
        A7["observability.py (TraceLogger + Secret/PII Redaction)"]
        A8["visualization.py (Headless PNG Charts)"]
    end

    subgraph Surfaces["Interactive, MCP & Eval Surfaces"]
        S1["mcp_server.py (FastMCP auraretail-mcp: 7 Typed Tools)"]
        S2["app.py (Streamlit Dashboard: 4 KPIs, 5 Tabs)"]
        S3["evals.py / evals/run_evals.py (4 Fault-Injection Suites)"]
    end

    subgraph CI["CI/CD & Quality Gates"]
        C1[".github/workflows/ci.yml (pytest -v + run_evals.py --json + validate_project.py)"]
    end

    subgraph Out["Validated Artifacts"]
        O1["artifacts/pipeline_report.json (Pydantic v2)"]
        O2["artifacts/semantic_catalog.json (Dataplex Tags + PII)"]
        O3["artifacts/eval_report.json (4/4 Suites Passed)"]
        O4["docs/images/root_cause_and_drift.png"]
        O5["docs/images/anomaly_summary.png"]
        O6["docs/images/churn_drivers.png"]
        O7["logs/agent_trace.jsonl"]
    end

    D1 & D2 & D3 & D4 & D5 --> E1 & E2 & E3
    E1 & E2 & E3 --> A0
    A0 --> A1 & A4
    A1 --> A2
    A2 --> A5
    E1 & E2 & E3 --> A3
    A1 & A2 & A3 & A4 & A5 --> A6 & A7 & O1
    A1 & A2 & A3 & A4 --> A8
    A3 --> O2
    A8 --> O4 & O5 & O6
    A7 --> O7
    O1 & O2 --> S1 & S2
    S3 --> O3
    C1 -.-> Agent & S3
```

### Core Design Principles & `v2.1.0` Architectural Upgrades
- **Multi-Backend Execution (`SQLiteExecutor` / `DuckDBExecutor` / `BigQueryExecutor`):** All three inherit from `SQLExecutor` in [`src/auraretail_agent/data_loader.py`](../src/auraretail_agent/data_loader.py), selectable via `--mode auto|local|sqlite|duckdb|bigquery`, with optional **`DuckDBExecutor` (`duckdb 2.0.1`)** providing fast local analytical SQL alongside `SQLiteExecutor` and `BigQueryExecutor`.
- **`sqlglot 30.40.0` AST Safety, Dialect Transpilation & Lineage (`src/auraretail_agent/sql_guardrails.py`):** Combines token-stream state-machine validation with **`sqlglot 30.40.0`** AST read-only validation, cross-dialect transpilation (`bigquery` <-> `sqlite`/`duckdb`), column/table/CTE lineage extraction (`extract_lineage`), and `max_bytes_billed` budget governance (`QueryJobConfig(dry_run=True)` or `EXPLAIN QUERY PLAN` scan estimation).
- **Zero Target Leakage:** The multivariate `IsolationForest` pipeline builds Customer-360 features while explicitly asserting that `customer_id` and `churned` are excluded from the feature matrix; similarly, `run_root_cause_attribution` excludes order monetary columns (`net_amount_usd`, `gross_amount_usd`, `discount_usd`) and customer `churned`/`customer_id` to prevent tautological splits.
- **Autonomous Root-Cause Attribution (`src/auraretail_agent/root_cause.py`):** Rather than stopping at row-level anomaly counts, `discover_root_cause_slices` trains a shallow entropy `DecisionTreeClassifier(criterion="entropy", class_weight="balanced", max_depth=3)` over non-tautological covariates, walks leaf paths to extract human-readable predicates, and validates anomaly lift via one-sided Fisher's exact test followed by step-down Holm-Bonferroni correction.
- **Business Impact & Causal Analytics (`src/auraretail_agent/business_impact.py`):** Translates statistical slices into executive impact: deduplicated **revenue-at-risk** with **95% Wilson confidence intervals**, monthly **cohort retention** matrices, and **stratified causal campaign uplift** (`naive_ate_pp` vs. `stratified_ate_pp` with p-values).
- **Rolling Snapshot History & Regression Alerts (`src/auraretail_agent/snapshot_diff.py`):** `--save-history` persists historical run snapshots while `--compare-baseline` detects DQ score drops, new drifted features, new high-lift slices, and revenue-at-risk surges.
- **Grounded Q&A (`src/auraretail_agent/qa_engine.py`):** `--ask` answers natural-language questions over `PipelineInsightsReport` via optional `google.genai` with a deterministic citation-grounded fallback.
- **Fault-Injection Eval Harness (`src/auraretail_agent/evals.py`, `evals/run_evals.py`):** Quantifies agent reliability under planted cohorts, null/shifted drift distributions, broken SQL queries across SQLite and DuckDB, and adversarial SQL payloads.
- **FastMCP Server & Interactive Streamlit Dashboard:** [`src/auraretail_agent/mcp_server.py`](../src/auraretail_agent/mcp_server.py) exposes console script `auraretail-mcp` with **7 typed tools** (`audit_data`, `discover_root_causes`, `check_drift`, `get_semantic_catalog`, `run_safe_sql`, `compute_business_impact`, `ask_analyst`), and [`app.py`](../app.py) (`streamlit run app.py`) delivers **4 KPIs** and **5 tabs** including a Matplotlib cohort retention heatmap, semantic catalog search, safe SQL runner, and grounded Q&A.
- **Automated GitHub Actions CI (`.github/workflows/ci.yml`):** Every push and pull request on `main`/`master` provisions Python 3.12, installs `pip install -e ".[dev]"`, and enforces `python -m pytest -v`, `python evals/run_evals.py --json`, and `python tests/validate_project.py`.
- **Structured Observability:** Every step, duration, SQL repair attempt, and error is appended to [`logs/agent_trace.jsonl`](../logs/agent_trace.jsonl) through `TraceLogger`, which recursively redacts sensitive keys (`password|token|secret|api_key|email|credential`).

---

## Key Implementation Snippets

### 1. Strict Pydantic v2 Output Contracts (`src/auraretail_agent/schemas.py`)

To guarantee that downstream automation never receives `NaN`, `Inf`, or unvalidated schema drift, all outputs pass through `StrictModel` and `FiniteFloat`:

```python
def _finite_float(value: Any) -> float:
    """Validate that a numeric value can be coerced to a finite float (no NaN/Inf)."""
    if isinstance(value, bool):
        raise ValueError("Boolean value is not valid for a finite float field")
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError(f"Non-finite float value is not permitted: {value!r}")
    return parsed


FiniteFloat = Annotated[float, BeforeValidator(_finite_float)]


class StrictModel(BaseModel):
    """Base schema model forbidding extra fields and non-finite floats."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
```

### 2. Robust Univariate Anomaly Detection with `MAD == 0` Guard (`src/auraretail_agent/auditor.py`)

Standard Z-scores collapse in the presence of extreme B2B bulk orders. We use Modified Z-scores (`|M| > 3.5`) with explicit zero-MAD protection alongside Tukey `3.0 * IQR` fences and `IsolationForest`:

```python
def _modified_z_mask(series: pd.Series, threshold: float = 3.5) -> tuple[pd.Series, float, float, float]:
    """Compute Modified Z-score mask with explicit MAD == 0 protection."""
    numeric = pd.to_numeric(series, errors="coerce")
    valid = numeric.dropna()
    if valid.empty:
        return pd.Series(False, index=series.index), 0.0, 0.0, 0.0

    median = float(valid.median())
    mad = float(np.median(np.abs(valid.to_numpy(dtype=float) - median)))
    if mad == 0.0:
        return pd.Series(False, index=series.index), median, 0.0, 0.0

    mod_z = 0.6745 * (numeric - median) / mad
    abs_z = mod_z.abs()
    mask = abs_z.fillna(0.0) > threshold
    max_abs = float(abs_z.dropna().max()) if not abs_z.dropna().empty else 0.0
    return mask, median, mad, max_abs
```

### 3. Deterministic Schema-Aware SQL Self-Correction (`src/auraretail_agent/hypothesis_engine.py`)

When an agentic query hits a broken table reference or column name, `SelfCorrectingSQLRunner` introspects the live warehouse schema and repairs dialect differences, missing tables, ambiguous columns, or missing column names before retrying:

```python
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
```

### 4. Entropy Subgroup Discovery & Fisher's Exact Attribution (`src/auraretail_agent/root_cause.py`)

To pinpoint *why* anomalies cluster in specific operational cohorts without leaking target or tautological amount columns, `discover_root_cause_slices` fits a balanced entropy decision tree (`max_depth=3`) and validates every enriched leaf predicate with Fisher's exact test and Holm-Bonferroni adjustment:

```python
    clf = DecisionTreeClassifier(
        criterion="entropy",
        class_weight="balanced",
        max_depth=max_depth,
        min_samples_leaf=min_leaf,
        random_state=random_state,
    )
    clf.fit(x_encoded, y_bool.astype(int))
```

```python
        _, p_val = stats.fisher_exact(contingency, alternative="greater")
```

### 5. Temporal Drift Monitoring & Semantic Catalog (`src/auraretail_agent/drift_monitor.py`)

`compute_numeric_drift` and `compute_categorical_drift` evaluate distribution stability across time windows using quantile-binned PSI with Laplace smoothing (`eps=1e-6`), Wasserstein distance (or TVD for categoricals), and `scipy.stats.ks_2samp`:

```python
    psi = _compute_psi(base_counts, curr_counts, eps=eps)
    wass = round(max(0.0, float(stats.wasserstein_distance(base_arr, curr_arr))), 6)
    ks_res = stats.ks_2samp(base_arr, curr_arr)
    ks_stat = round(max(0.0, min(1.0, float(ks_res.statistic))), 6)
    p_val = round(max(0.0, min(1.0, float(ks_res.pvalue))), 8)
```

### 6. Pre-Execution SQL AST & Byte-Budget Guardrails (`src/auraretail_agent/sql_guardrails.py`)

`SQLGuardrailValidator.estimate_and_enforce` validates single-statement `SELECT`/`WITH` token streams and enforces scan byte limits before any query touches SQLite or BigQuery:

```python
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
            raise SQLGuardrailError(reason)
```

---

## Verified `v2.1.0` Results from Live Execution (`run-717d46a06908`)

Running the **`v2.1.0`** pipeline (`pyproject.toml`, `auraretail_agent.__version__`) on the 5,000-customer AuraRetail dataset using **`DuckDBExecutor` (`duckdb 2.0.1`, `--mode duckdb --customers 5000 --seed 42`)** produced the following verified outputs:

- **Run ID:** `run_id = "run-717d46a06908"`
- **Data Quality Audit:** `overall_dq_score = 87.94`
- **SQL Self-Correction & Guardrails:** `sql_repairs_succeeded = 2`, `total_estimated_bytes = 33157927` (`sqlglot 30.40.0` AST read-only validation, `bigquery` <-> `sqlite`/`duckdb` dialect transpilation, and column/table/CTE lineage extraction in [`src/auraretail_agent/sql_guardrails.py`](../src/auraretail_agent/sql_guardrails.py))
- **Deduplicated Revenue-at-Risk:** `total_revenue_at_risk_usd = 243252.01` (**`$243,252.01`**)

### Business Impact & Causal Analytics (`src/auraretail_agent/business_impact.py`)

| Metric / Cohort | Verified `v2.1.0` Output |
|---|---|
| **Deduplicated Total Revenue at Risk** | **`$243,252.01`** (`total_revenue_at_risk_usd = 243252.01`) |
| **Root-Cause Slice `RCS-001` Risk** | **`$33,209.63`** (95% Wilson CI **`[$29,269.89, $35,843.75]`**, `n=75`) |
| **Root-Cause Slice `RCS-002` Risk** | **`$65,119.04`** (`n=741`) |
| **Cohort Retention Matrix** | **`89` cohort retention cells** |
| **Stratified Causal Uplift (`CMP-004`)** | `naive_ate_pp=4.9599`, `stratified_ate_pp=5.0391`, `p_value=0.00752416` |

### Fault-Injection Eval Harness (`src/auraretail_agent/evals.py`, `evals/run_evals.py`)

Running `python evals/run_evals.py --json --output artifacts/eval_report.json` passed **`4/4` suites (`100%`)** across planted fault-injection and adversarial scenarios:

| Eval Suite | Cases Passed | Verified Metrics |
|---|---|---|
| `root_cause_planted_cohorts` | **`4/4`** | `precision_at_k = 1.0`, `recall_at_k = 1.0`, `mean_jaccard = 1.0` |
| `drift_null_and_shift` | **`12/12`** | `false_positive_rate = 0.0`, `detection_rate = 1.0` |
| `sql_self_correction_recovery` | **`12/12`** | `recovery_rate = 1.0` (`sqlite_recovery_rate = 1.0`, `duckdb_recovery_rate = 1.0`) |
| `sql_guardrail_adversarial` | **`38/38` blocked, `4/4` allowed** | `guardrail_block_rate = 1.0`, `benign_allow_rate = 1.0` |

### Interactive Dashboard, Grounded Q&A, Snapshot History & FastMCP Server

- **Rolling Snapshot History & Regression Alerts ([`src/auraretail_agent/snapshot_diff.py`](../src/auraretail_agent/snapshot_diff.py)):** Persists run history via `--save-history` and computes structured baseline diffs via `--compare-baseline`.
- **Grounded Q&A ([`src/auraretail_agent/qa_engine.py`](../src/auraretail_agent/qa_engine.py)):** Answers `--ask` prompts using optional `google.genai` with a deterministic citation-grounded fallback.
- **FastMCP Server ([`src/auraretail_agent/mcp_server.py`](../src/auraretail_agent/mcp_server.py)):** Installed via console script `auraretail-mcp` exposing **7 typed tools** (`audit_data`, `discover_root_causes`, `check_drift`, `get_semantic_catalog`, `run_safe_sql`, `compute_business_impact`, `ask_analyst`).
- **Interactive Streamlit Dashboard ([`app.py`](../app.py)):** Launch via `streamlit run app.py` with **4 KPIs** and **5 tabs** including a Matplotlib cohort retention heatmap, semantic catalog search, safe SQL runner, and grounded Q&A.

### Diagnostic Visuals

![Root Cause Attribution, Drift, Semantic Catalog & SQL Guardrails](images/root_cause_and_drift.png)

![AuraRetail Anomaly Summary](images/anomaly_summary.png)

![AuraRetail Churn Drivers](images/churn_drivers.png)

### Automated Test, Eval & CI Verification

- **`python -m pytest -v`:** **`24 passed, 2 warnings in 100.30s`**
- **`python evals/run_evals.py --json --output artifacts/eval_report.json`:** **`4/4` suites passed (`100%`)**
- **`python tests/validate_project.py`:** **`ALL PROJECT 1 VALIDATION CHECKS PASSED!`** (`47` tracked files scanned prior to the v2.1.0 doc update)
- **GitHub Actions CI ([`.github/workflows/ci.yml`](../.github/workflows/ci.yml)):** Runs `pytest -v`, `evals/run_evals.py --json`, and `tests/validate_project.py` on every push and pull request.

---

## Try It Yourself

```bash
# 1. Run the autonomous v2.1.0 pipeline on DuckDB with snapshot history & grounded Q&A
PYTHONPATH=src python -m auraretail_agent.cli --mode duckdb --customers 5000 --seed 42 --save-history --json-summary

# 2. Launch the Streamlit dashboard or FastMCP server
streamlit run app.py
auraretail-mcp

# 3. Run the full test, fault-injection eval & validation suites
python -m pytest -v
python evals/run_evals.py --json --output artifacts/eval_report.json
python tests/validate_project.py
```

Next in the series (**Part 2: Knowledge Catalog & Context Sets**), we eliminate the semantic gap permanently by attaching Dataplex / Knowledge Catalog business glossaries to `cust_tier_cd`, `rev_adj_flg`, and `chnl_src_id` so the agent resolves domain meaning before a single query is generated.
