# From Broken SQL and Silent Data Traps to Autonomous Auditing: Building an Agentic Data Science Pipeline on Google Cloud

**Code Vipassana Season 17: Skill-Ville — Agentic Data Science on Google Cloud**

> *Most data science demos assume clean tables, obvious column names, and SQL queries that work on the first try. Production analytics never looks like that. Here is how we built **`auraretail-dq-anomaly-auditor` (v2 Autonomous Data Reliability, Drift & Root-Cause Attribution Engine)** — a schema-aware, self-correcting Data Quality, Anomaly Detection, Root-Cause Attribution, Temporal Drift, Semantic Catalog, SQL Cost-Guardrail, and Statistical Hypothesis Testing agent that bridges local SQLite sandboxes and Google Cloud BigQuery with strict Pydantic v2 contracts, CI quality gates, and full JSONL observability.*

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

## Agentic Architecture: Skill + Deterministic Guardrails + Dual Execution

To turn ad-hoc notebook exploration into a repeatable, auditable engineering workflow, we packaged the autonomous agent as an Antigravity Skill ([`.agents/skills/auraretail-dq-anomaly-auditor/SKILL.md`](.agents/skills/auraretail-dq-anomaly-auditor/SKILL.md)) backed by the strongly-typed Python package [`src/auraretail_agent/`](src/auraretail_agent/).

```mermaid
flowchart LR
    subgraph Data["AuraRetail Data Sources"]
        D1["customers (5,000)"]
        D2["orders (29,300)"]
        D3["support_tickets (2,493)"]
        D4["web_events (43,614)"]
        D5["sample_marketing_campaigns.csv (6)"]
    end

    subgraph Exec["Dual Read-Only SQL Backends"]
        E1["SQLiteExecutor (Local Sandbox + EXPLAIN QUERY PLAN)"]
        E2["BigQueryExecutor (Google Cloud + dry_run=True)"]
    end

    subgraph Agent["auraretail-dq-anomaly-auditor v2 Engine"]
        A0["sql_guardrails.py (AST Read-Only + Byte-Budget Governance)"]
        A1["auditor.py (TableContract DQ + Mod-Z, Tukey IQR, IsolationForest)"]
        A2["root_cause.py (DecisionTree Entropy Slices + Fisher Exact / Holm-Bonferroni)"]
        A3["drift_monitor.py (PSI / Wasserstein / KS / TVD + Semantic Catalog)"]
        A4["hypothesis_engine.py (SelfCorrectingSQLRunner + Holm-Bonferroni)"]
        A5["observability.py (TraceLogger + Secret/PII Redaction)"]
        A6["visualization.py (Headless PNG Charts)"]
    end

    subgraph CI["CI/CD & Quality Gates"]
        C1[".github/workflows/ci.yml (pytest -v + validate_project.py)"]
    end

    subgraph Out["Validated Artifacts"]
        O1["artifacts/pipeline_report.json (Pydantic v2 v2.0.0)"]
        O2["artifacts/semantic_catalog.json (Dataplex Tags + PII)"]
        O3["docs/images/root_cause_and_drift.png"]
        O4["docs/images/anomaly_summary.png"]
        O5["docs/images/churn_drivers.png"]
        O6["logs/agent_trace.jsonl"]
    end

    D1 & D2 & D3 & D4 & D5 --> E1
    D1 & D2 & D3 & D4 & D5 --> E2
    E1 & E2 --> A0
    A0 --> A1 & A4
    A1 --> A2
    E1 & E2 --> A3
    A1 & A2 & A3 & A4 --> A5
    A1 & A2 & A3 & A4 --> A6
    A1 & A2 & A3 & A4 --> O1
    A3 --> O2
    A6 --> O3 & O4 & O5
    A5 --> O6
    C1 -.-> Agent
```

### Core Design Principles & v2 Architectural Upgrades
- **Dual Execution Backends (`SQLiteExecutor` / `BigQueryExecutor`):** Both inherit from `SQLExecutor` in [`src/auraretail_agent/data_loader.py`](../src/auraretail_agent/data_loader.py), enforcing single-statement read-only `SELECT`/`WITH` validation and identical schema introspection (`sqlite_master` / `PRAGMA table_info` locally, `INFORMATION_SCHEMA.COLUMNS` in BigQuery).
- **SQL AST Safety & Cost Governance (`src/auraretail_agent/sql_guardrails.py`):** Before any query executes, `SQLGuardrailValidator` tokenizes the SQL with a character state machine (`_tokenize_sql`) that strips `--` and `/* ... */` comments, isolates string/identifier literals, rejects multi-statement semicolons and 20 forbidden DDL/DML/admin keywords (`FORBIDDEN_KEYWORDS`), and enforces a `max_bytes_billed` budget (`104,857,600` bytes / 100 MiB default) via BigQuery `QueryJobConfig(dry_run=True, use_query_cache=False)` or SQLite `EXPLAIN QUERY PLAN` referenced-table byte estimation.
- **Zero Target Leakage:** The multivariate `IsolationForest` pipeline builds Customer-360 features while explicitly asserting that `customer_id` and `churned` are excluded from the feature matrix; similarly, `run_root_cause_attribution` excludes order monetary columns (`net_amount_usd`, `gross_amount_usd`, `discount_usd`) and customer `churned`/`customer_id` to prevent tautological splits.
- **Autonomous Root-Cause Attribution (`src/auraretail_agent/root_cause.py`):** Rather than stopping at row-level anomaly counts, `discover_root_cause_slices` trains a shallow entropy `DecisionTreeClassifier(criterion="entropy", class_weight="balanced", max_depth=3)` over non-tautological covariates, walks leaf paths to extract human-readable predicates, and validates anomaly lift via one-sided Fisher's exact test (`scipy.stats.fisher_exact(..., alternative="greater")`) followed by step-down Holm-Bonferroni correction.
- **Distribution Drift Monitoring & Automated Semantic Catalog (`src/auraretail_agent/drift_monitor.py`):** Compares temporal baseline vs. current windows using **PSI** (quantile bins with Laplace smoothing), **Wasserstein distance**, **two-sample Kolmogorov-Smirnov (`ks_2samp`)** for numeric features, and **Total Variation Distance (TVD)**, max category delta, and Chi-square tests for categoricals—with an explicit constant-baseline guard. Simultaneously, `generate_semantic_catalog` inventories all columns into `artifacts/semantic_catalog.json`, resolving cryptic codes, classifying PII (`NONE`/`LOW`/`MODERATE`/`HIGH` with `[MASKED_PII]` samples), and assigning Dataplex governance tags.
- **Observed-Only Statistical Rigor:** CSAT hypothesis testing filters `t.csat_score IS NOT NULL` in SQL rather than testing imputed defaults, and all four hypotheses are adjusted via step-down **Holm-Bonferroni** correction alongside effect sizes (`rank_biserial_r`, `cohens_d`, `cramers_v`).
- **Automated GitHub Actions CI (`.github/workflows/ci.yml`):** Every push and pull request on `main`/`master` provisions Python 3.12, installs `pip install -e ".[dev]"`, and enforces `python -m pytest -v` alongside `python tests/validate_project.py`.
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
        # 1. BigQuery -> SQLite dialect normalization
        if isinstance(self.executor, SQLiteExecutor) or re.search(
            r"no such function:\s*(COUNTIF|SAFE_DIVIDE)", error_msg, re.IGNORECASE
        ):
            normalized, changed = normalize_bq_to_sqlite(sql)
            if changed and normalized != sql:
                return normalized, "dialect_normalization_bq_to_sqlite"

        # 2. Missing table repair
        tbl_match = re.search(
            r"(?:no such table:\s*|Table\s+`?[^`\s]*\.)([A-Za-z_][A-Za-z0-9_]*)",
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

## Verified Results from Live Execution (`run-9e67b55d8178`)

Running the full v2 pipeline on the 5,000-customer AuraRetail dataset (`--mode local --customers 5000 --seed 42 --json-summary`) produced [`artifacts/pipeline_report.json`](../artifacts/pipeline_report.json) (`schema_version: "2.0.0"`), [`artifacts/semantic_catalog.json`](../artifacts/semantic_catalog.json), three diagnostic charts in `docs/images/`, and [`logs/agent_trace.jsonl`](../logs/agent_trace.jsonl) (`24` trace events) in **13.60 seconds** (`13598.16 ms`).

### Dataset & Data Quality Audit (`overall_dq_score: 87.94`)

| Table | Rows | DQ Score | Key Audited Findings |
|---|---|---|---|
| `customers` | 5,000 | **65.06** | `age_band` `3.88%` empty (`194` rows), `last_campaign_id` `42.64%` empty (`2,132` rows), `churned` `19.30%` positive class imbalance (`965` rows), cryptic `cust_tier_cd` & `chnl_src_id` |
| `orders` | 29,300 | **82.23** | `gross_amount_usd` & `net_amount_usd` each have `78` negative glitch rows (`0.27%`), cryptic `rev_adj_flg` |
| `support_tickets` | 2,493 | **93.91** | `csat_score` `6.18%` NULL (`154` rows) |
| `web_events` | 43,614 | **100.00** | Zero contract violations |
| `marketing_campaigns` | 6 | **98.50** | Cryptic `target_tier_cd` semantic gap |

### Anomaly Detection Summary

- **`ANOM-ORD-MODZ` (`orders.net_amount_usd`, Modified Z-score):** `2,021` anomalies (`6.898%`, `median=133.74`, `MAD=70.78`, `max_abs_z=120.9722`)
- **`ANOM-ORD-TUKEY` (`orders.net_amount_usd`, Tukey `3.0*IQR`):** `755` extreme anomalies (`2.577%`, fences `[-424.87, 740.88]`)
- **`ANOM-TKT-MODZ` (`support_tickets.resolution_hours`, Modified Z-score):** `1` anomaly (`0.04%`, `TKT-0000367`)
- **`ANOM-C360-ISO` (`v_customer_churn_features`, IsolationForest):** `100` multivariate behavioral anomalies (`2.0%`, `target_excluded: true`)

### Autonomous Root-Cause Attribution (`root_cause_slices`)

All **6** discovered slices passed Holm-Bonferroni significance (`adjusted_p_value < 0.05`):

| Slice ID | Table / Scope | Predicate | Slice Rate vs. Baseline | Lift | Adjusted `p` |
|---|---|---|---|---|---|
| **`RCS-001`** | `customers` (`customer_360_isolation_forest`) | `avg_resolution_hours > 10.8 AND escalated_tickets > 1.5 AND escalated_tickets > 2.5` | `68.00%` (`51/75`) vs `2.00%` | **`34.0x`** (`34.00x`) | `0.0` |
| **`RCS-002`** | `orders` (`net_amount_usd_outliers`) | `quantity > 1.5 AND product_category == 'Electronics' AND quantity > 2.5` | `90.49%` (`790/873`) vs `6.90%` | **`13.12x`** | `0.0` |
| **`RCS-003`** | `customers` (`customer_360_isolation_forest`) | `avg_resolution_hours > 10.8 AND escalated_tickets > 1.5 AND escalated_tickets <= 2.5` | `16.24%` (`19/117`) vs `2.00%` | **`8.12x`** | `0.0` |
| **`RCS-004`** | `customers` (`customer_360_isolation_forest`) | `avg_resolution_hours <= 10.8 AND adjusted_orders > 3.5 AND avg_session_sec_90d > 253` | `15.00%` (`3/20`) vs `2.00%` | **`7.50x`** | `0.00691158` |
| **`RCS-005`** | `orders` (`net_amount_usd_outliers`) | `quantity > 1.5 AND product_category == 'Electronics' AND quantity <= 2.5` | `44.81%` (`591/1319`) vs `6.90%` | **`6.50x`** | `0.0` |
| **`RCS-006`** | `customers` (`customer_360_isolation_forest`) | `avg_resolution_hours > 10.8 AND escalated_tickets <= 1.5 AND return_rate > 0.0742` | `7.84%` (`25/319`) vs `2.00%` | **`3.92x`** | `0.0` |

### Temporal Drift Monitoring & Automated Semantic Catalog

- **Drift Audit (`20` features checked across `orders`, `support_tickets`, `web_events`, `customers`):** Zero drifted features (`PSI >= 0.10`); maximum observed PSI was **`0.015076`** on `support_tickets.resolution_hours` (`wasserstein_distance = 0.707773`, `ks_statistic = 0.038215`, `p_value = 0.3458662`), followed by `customers.primary_channel` (`psi = 0.011346`, `TVD = 0.050918`).
- **Semantic Catalog ([`artifacts/semantic_catalog.json`](../artifacts/semantic_catalog.json)):** Inventoried **`43` columns** across **`5` tables**, resolved **`4` cryptic columns** (`cust_tier_cd`, `chnl_src_id`, `rev_adj_flg`, `target_tier_cd`), classified PII sensitivity (`NONE: 28`, `LOW: 9`, `MODERATE: 2`, `HIGH: 4` with `customer_id` sample values masked as `[MASKED_PII]`), and assigned Dataplex tags (`analytics.standard_attribute: 19`, `governance.internal_operational_key: 9`, `governance.pii_direct_identifier: 4`, `semantic.legacy_coded_dimension: 4`, `finance.monetary_metric: 4`, `governance.pii_quasi_identifier: 2`, `ml.target_label_sensitive: 1`).

### SQL AST & Cost Guardrail Enforcement (`sql_guardrail_summary`)

Under a `max_bytes_billed = 104,857,600` (100 MiB) scan budget, **`3` SQL guardrail checks** ran prior to execution with **`0` blocked** and **`33,157,927` total estimated bytes**:
- `customer_churn_features_pull`: `28,783,994` bytes (`allowed`)
- `observed_csat_pull`: `2,516,818` bytes (`allowed`)
- `campaign_tier_churn_probe`: `1,857,115` bytes (`allowed`)

### Holm-Bonferroni Hypothesis Tests

| Hypothesis ID | Test | Group Summaries | Statistic | Adjusted `p` | Effect Size | Significant |
|---|---|---|---|---|---|---|
| `H1_RECENCY_CHURN` | Mann-Whitney U | Churned `median=198.0d` vs Retained `median=51.0d` | `3282419.0` | `0.0` | `rank_biserial_r = 0.686` | **Yes** |
| `H2_CSAT_CHURN` | Welch's t-test | Churned `mean=2.50` vs Retained `mean=3.41` | `-20.3233` | `0.0` | `cohens_d = -0.8415` | **Yes** |
| `H3_RETURN_RATE_CHURN` | Mann-Whitney U | Churned `mean=0.184` vs Retained `mean=0.090` | `2011675.5` | `0.13006222` | `rank_biserial_r = 0.0333` | No |
| `H4_CAMPAIGN_CHURN_ASSOCIATION` | Chi-square | `CMP-006` `21.40%` vs `CMP-004` `15.68%` | `11.4215` | `0.13006222` | `cramers_v = 0.0478` | No |

### Live 2-Step SQL Self-Correction Trace (`campaign_tier_churn_probe`)

In [`logs/agent_trace.jsonl`](../logs/agent_trace.jsonl), the `campaign_tier_churn_probe` query deliberately referenced `campaigns` and `c.campaign_id`. The runner executed two deterministic repairs automatically:

1. **Attempt 1 (`sql.repair_attempt`):** Caught `no such table: campaigns` -> applied `missing_table_repair:campaigns->marketing_campaigns`.
2. **Attempt 2 (`sql.repair_attempt`):** Caught `no such column: c.campaign_id` -> applied `missing_column_repair:campaign_id->last_campaign_id`.
3. **Final Execution (`sql.execute`):** Succeeded with `status: "ok"`, `rows: 5000`, `repairs_applied: 2` (`sql_repairs_succeeded: 2`, `sql_repairs_failed: 0`).

### Diagnostic Visuals

![Root Cause Attribution, Drift, Semantic Catalog & SQL Guardrails](images/root_cause_and_drift.png)

![AuraRetail Anomaly Summary](images/anomaly_summary.png)

![AuraRetail Churn Drivers](images/churn_drivers.png)

### Automated Test & CI Verification

Running the unit, end-to-end, and research-upgrade test suite (`tests/test_dq_anomaly_skill.py`, `tests/test_pipeline_e2e.py`, and `tests/test_research_upgrades.py`) confirms all **13 tests pass** (`13 passed`), and GitHub Actions CI ([`.github/workflows/ci.yml`](../.github/workflows/ci.yml)) runs `pytest -v` alongside `tests/validate_project.py` on every push and pull request.

---

## Try It Yourself

```bash
# 1. Run the autonomous pipeline locally (no cloud spend required)
PYTHONPATH=src python -m auraretail_agent.cli --mode local --customers 5000 --seed 42 --json-summary

# 2. Run the full test & repository validation suites
PYTHONPATH=src python -m pytest -v
python tests/validate_project.py
```

Next in the series (**Part 2: Knowledge Catalog & Context Sets**), we eliminate the semantic gap permanently by attaching Dataplex / Knowledge Catalog business glossaries to `cust_tier_cd`, `rev_adj_flg`, and `chnl_src_id` so the agent resolves domain meaning before a single query is generated.
