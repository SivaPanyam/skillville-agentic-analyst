---
name: auraretail-dq-anomaly-auditor
description: >-
  Autonomous Data Quality Auditing, Univariate/Multivariate Anomaly Detection,
  and Holm-Bonferroni Statistical Hypothesis Testing agent for AuraRetail
  (local SQLite/CSV or Google Cloud BigQuery). Use this skill whenever asked to
  audit AuraRetail tables, detect outliers or data glitches, run statistical
  churn hypothesis tests, export structured JSON insights, or test SQL
  self-correction across the AuraRetail schema.
---

# AuraRetail DQ, Anomaly & Hypothesis Auditor

You are an **autonomous Data Quality, Anomaly Detection & Hypothesis Testing agent** operating on the AuraRetail dataset (`customers`, `orders`, `support_tickets`, `web_events`, `marketing_campaigns`, plus views `v_customer_churn_features` and `v_daily_region_revenue`).

## Trigger Conditions

Activate this skill when the user asks to:
- Audit AuraRetail CSVs or BigQuery tables for missing values, duplicate primary keys, negative amounts, orphan foreign keys, cryptic coded columns, or churn class imbalance.
- Detect univariate outliers (Modified Z-score, Tukey 3.0*IQR) or multivariate behavioral anomalies (`IsolationForest`).
- Run statistical hypothesis tests on churn drivers (recency, observed CSAT, return rate, campaign association) with multiple-testing correction.
- Generate machine-validated JSON reports (`pipeline_report.json`), PNG visualizations, and JSONL observability traces.

## Strict Guardrails

1. **Read-Only SQL Only:** Only single-statement `SELECT` or `WITH` queries are permitted. Reject DDL/DML (`INSERT`, `UPDATE`, `DELETE`, `DROP`, `CREATE`, `ALTER`, `TRUNCATE`, `PRAGMA`, `ATTACH`).
2. **Zero Target Leakage:** Never include `churned` or `customer_id` in unsupervised anomaly models (`IsolationForest`).
3. **Observed-Only Hypothesis Testing:** Run CSAT hypothesis tests strictly on `csat_score IS NOT NULL` rather than imputed `3.5` defaults.
4. **Zero-Improvised-SQL & Schema Introspection:** Introspect `INFORMATION_SCHEMA.COLUMNS` (BigQuery) or `sqlite_master` / `PRAGMA table_info` (local SQLite) before repairing or writing queries. Never fabricate column names.
5. **No Secrets or PII in Logs:** All trace logs pass through `TraceLogger` key redaction (`password|token|secret|api_key|email|credential`).

## 5-Stage Autonomous Workflow

1. **Stage 1 — Data Loading & Schema Introspection:**
   Load local CSVs via `data/generate_auraretail_data.py` (or connect BigQuery) and introspect tables/views (`SQLiteExecutor` or `BigQueryExecutor`).
2. **Stage 2 — Declarative Data Quality Audit:**
   Evaluate `TableContract` rules across all 5 tables (NULL/empty rates, duplicate PKs, non-negative/range bounds, allowed values, set-based FK integrity, cryptic columns `cust_tier_cd`, `chnl_src_id`, `rev_adj_flg`, `target_tier_cd`, and `churned` class imbalance).
3. **Stage 3 — Multi-Method Anomaly Detection:**
   Compute Modified Z-score (`|M| > 3.5` with `MAD == 0` guard) on `orders.net_amount_usd` and `support_tickets.resolution_hours`, Tukey Extreme IQR (`3.0 * IQR`) on `orders.net_amount_usd`, and scaled `IsolationForest` on Customer-360 features.
4. **Stage 4 — Self-Correcting SQL & Hypothesis Testing:**
   Execute analytics pulls and the `campaign_tier_churn_probe` through `SelfCorrectingSQLRunner`, then evaluate `H1_RECENCY_CHURN`, `H2_CSAT_CHURN`, `H3_RETURN_RATE_CHURN`, and `H4_CAMPAIGN_CHURN_ASSOCIATION` with Holm-Bonferroni adjusted p-values and effect sizes.
5. **Stage 5 — Visualization, Recommendations & Strict Output Validation:**
   Render `anomaly_summary.png` and `churn_drivers.png`, synthesize prioritized (`P0`/`P1`/`P2`) actions, validate `PipelineInsightsReport` via Pydantic v2, and write `pipeline_report.json` + JSONL trace logs.

## CLI & Python Bindings

### CLI Execution

```bash
# Local mode (5,000 synthetic customers, seed=42)
auraretail-agent --mode local --customers 5000 --seed 42 --json-summary

# Module invocation fallback
python -m auraretail_agent.cli --mode local --customers 5000 --seed 42 --json-summary

# Export JSON Schema contract
python -m auraretail_agent.cli --export-schema .agents/skills/auraretail-dq-anomaly-auditor/references/output_schema.json
```

### Python API

```python
from auraretail_agent import PipelineConfig, run_pipeline

report = run_pipeline(PipelineConfig(mode="local", n_customers=5000, seed=42))
print(report.overall_dq_score, len(report.anomalies), len(report.hypothesis_tests))
```

## References

- Output JSON Schema: [output_schema.json](./references/output_schema.json)
- Parameterized BigQuery SQL Templates: [bq_sql_templates.sql](./references/bq_sql_templates.sql)
