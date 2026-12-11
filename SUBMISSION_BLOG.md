# From Broken SQL and Silent Data Traps to Autonomous Auditing: Building an Agentic Data Science Pipeline on Google Cloud

**Code Vipassana Season 17: Skill-Ville — Agentic Data Science on Google Cloud**

> *Most data science demos assume clean tables, obvious column names, and SQL queries that work on the first try. Production analytics never looks like that. Here is how we built **`auraretail-dq-anomaly-auditor`** — a schema-aware, self-correcting Data Quality, Anomaly Detection, and Statistical Hypothesis Testing agent that bridges local SQLite sandboxes and Google Cloud BigQuery with strict Pydantic v2 contracts and full JSONL observability.*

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
        E1["SQLiteExecutor (Local Sandbox)"]
        E2["BigQueryExecutor (Google Cloud)"]
    end

    subgraph Agent["auraretail-dq-anomaly-auditor Pipeline"]
        A1["auditor.py (TableContract DQ + Mod-Z, Tukey IQR, IsolationForest)"]
        A2["hypothesis_engine.py (SelfCorrectingSQLRunner + Holm-Bonferroni)"]
        A3["observability.py (TraceLogger + Secret/PII Redaction)"]
        A4["visualization.py (Headless PNG Charts)"]
    end

    subgraph Out["Validated Artifacts"]
        O1["artifacts/pipeline_report.json (Pydantic v2)"]
        O2["artifacts/anomaly_summary.png"]
        O3["artifacts/churn_drivers.png"]
        O4["logs/agent_trace.jsonl"]
    end

    D1 & D2 & D3 & D4 & D5 --> E1
    D1 & D2 & D3 & D4 & D5 --> E2
    E1 & E2 --> A1
    E1 & E2 --> A2
    A1 & A2 --> A3
    A1 & A2 --> A4
    A1 & A2 --> O1
    A4 --> O2 & O3
    A3 --> O4
```

### Core Design Principles
- **Dual Execution Backends (`SQLiteExecutor` / `BigQueryExecutor`):** Both inherit from `SQLExecutor` in [`src/auraretail_agent/data_loader.py`](src/auraretail_agent/data_loader.py), enforcing single-statement read-only `SELECT`/`WITH` validation and identical schema introspection (`sqlite_master` / `PRAGMA table_info` locally, `INFORMATION_SCHEMA.COLUMNS` in BigQuery).
- **Zero Target Leakage:** The multivariate `IsolationForest` pipeline builds Customer-360 features while explicitly asserting that `customer_id` and `churned` are excluded from the feature matrix.
- **Observed-Only Statistical Rigor:** CSAT hypothesis testing filters `t.csat_score IS NOT NULL` in SQL rather than testing imputed defaults, and all four hypotheses are adjusted via step-down **Holm-Bonferroni** correction alongside effect sizes (`rank_biserial_r`, `cohens_d`, `cramers_v`).
- **Structured Observability:** Every step, duration, SQL repair attempt, and error is appended to [`logs/agent_trace.jsonl`](logs/agent_trace.jsonl) through `TraceLogger`, which recursively redacts sensitive keys (`password|token|secret|api_key|email|credential`).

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

---

## Verified Results from Live Execution (`run-fbc452714393`)

Running the full pipeline on the 5,000-customer AuraRetail dataset (`--mode local --customers 5000 --seed 42 --json-summary`) produced [`artifacts/pipeline_report.json`](artifacts/pipeline_report.json) and [`logs/agent_trace.jsonl`](logs/agent_trace.jsonl) in **14.22 seconds** (`14216.707 ms`).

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

### Holm-Bonferroni Hypothesis Tests

| Hypothesis ID | Test | Group Summaries | Statistic | Adjusted `p` | Effect Size | Significant |
|---|---|---|---|---|---|---|
| `H1_RECENCY_CHURN` | Mann-Whitney U | Churned `median=198.0d` vs Retained `median=51.0d` | `3282419.0` | `0.0` | `rank_biserial_r = 0.686` | **Yes** |
| `H2_CSAT_CHURN` | Welch's t-test | Churned `mean=2.50` vs Retained `mean=3.41` | `-20.3233` | `0.0` | `cohens_d = -0.8415` | **Yes** |
| `H3_RETURN_RATE_CHURN` | Mann-Whitney U | Churned `mean=0.184` vs Retained `mean=0.090` | `2011675.5` | `0.13006222` | `rank_biserial_r = 0.0333` | No |
| `H4_CAMPAIGN_CHURN_ASSOCIATION` | Chi-square | `CMP-006` `21.40%` vs `CMP-004` `15.68%` | `11.4215` | `0.13006222` | `cramers_v = 0.0478` | No |

### Live 2-Step SQL Self-Correction Trace (`campaign_tier_churn_probe`)

In [`logs/agent_trace.jsonl`](logs/agent_trace.jsonl), the `campaign_tier_churn_probe` query deliberately referenced `campaigns` and `c.campaign_id`. The runner executed two deterministic repairs automatically:

1. **Attempt 1 (`sql.repair_attempt`):** Caught `no such table: campaigns` -> applied `missing_table_repair:campaigns->marketing_campaigns`.
2. **Attempt 2 (`sql.repair_attempt`):** Caught `no such column: c.campaign_id` -> applied `missing_column_repair:campaign_id->last_campaign_id`.
3. **Final Execution (`sql.execute`):** Succeeded with `status: "ok"`, `rows: 5000`, `repairs_applied: 2` (`sql_repairs_succeeded: 2`, `sql_repairs_failed: 0`).

### Automated Test Verification

Running the unit and end-to-end integration test suite (`tests/test_dq_anomaly_skill.py` and `tests/test_pipeline_e2e.py`) confirms all **8 tests pass** (`8 passed`), validating data-quality trap detection, `MAD == 0` edge cases, read-only SQL guardrails, BigQuery-to-SQLite dialect normalization, schema-aware SQL self-correction, Holm-Bonferroni correction, Pydantic schema export, and end-to-end artifact generation.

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
