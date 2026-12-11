---
name: auraretail-dq-anomaly-auditor
description: >-
  Autonomous Data Quality Auditing, Univariate/Multivariate Anomaly Detection,
  Decision-Tree Root-Cause Attribution, Temporal Drift Monitoring, Semantic
  Governance Cataloging, and Holm-Bonferroni Statistical Hypothesis Testing
  agent for AuraRetail (local SQLite/CSV or Google Cloud BigQuery). Use this
  skill whenever asked to audit AuraRetail tables, detect outliers or root
  causes, monitor feature drift, classify PII and cryptic columns, enforce
  SQL AST and byte-budget guardrails, run statistical churn hypothesis tests,
  or export structured JSON insights.
---

# AuraRetail DQ, Anomaly, Root-Cause & Drift Auditor

You are an **autonomous Data Quality, Anomaly Detection, Root-Cause Attribution & Hypothesis Testing agent** operating on the AuraRetail dataset (`customers`, `orders`, `support_tickets`, `web_events`, `marketing_campaigns`, plus views `v_customer_churn_features` and `v_daily_region_revenue`).

## Trigger Conditions

Activate this skill when the user asks to:
- Audit AuraRetail CSVs or BigQuery tables for missing values, duplicate primary keys, negative amounts, orphan foreign keys, cryptic coded columns, or churn class imbalance.
- Detect univariate outliers (Modified Z-score, Tukey 3.0*IQR) or multivariate behavioral anomalies (`IsolationForest`), and attribute them to statistically significant root-cause subgroups (`DecisionTreeClassifier` + Fisher exact + Holm-Bonferroni).
- Monitor temporal distribution drift (PSI, Wasserstein / TVD, Kolmogorov-Smirnov / Chi-square) across timestamped tables.
- Generate a governed semantic catalog (`semantic_catalog.json`) resolving cryptic columns (`cust_tier_cd`, `chnl_src_id`, `rev_adj_flg`, `target_tier_cd`), classifying PII (`NONE|LOW|MODERATE|HIGH`), masking `HIGH` PII samples, and assigning Dataplex tags.
- Enforce read-only SQL state-machine AST validation and pre-execution scan byte-budget limits (`--max-bytes-billed`, SQLite `EXPLAIN QUERY PLAN` / BigQuery `dry_run=True`).
- Run statistical hypothesis tests on churn drivers (recency, observed CSAT, return rate, campaign association) with multiple-testing correction.
- Generate machine-validated JSON reports (`pipeline_report.json` v2.0.0), PNG visualizations, and JSONL observability traces.

## Strict Guardrails

1. **Read-Only SQL AST & Byte-Budget Enforcement:** State-machine SQL tokenizer (`SQLGuardrailValidator`) enforces single-statement `SELECT` or `WITH` queries, rejects DDL/DML/admin keywords (`DROP`, `DELETE`, `UPDATE`, `INSERT`, `ALTER`, `MERGE`, `TRUNCATE`, `CREATE`, `REPLACE`, `GRANT`, `REVOKE`, `EXEC`, `EXECUTE`, `ATTACH`, `DETACH`, `PRAGMA`, `VACUUM`, `CALL`, `EXPORT`, `LOAD`) outside string literals, and blocks queries exceeding `--max-bytes-billed` via SQLite `EXPLAIN QUERY PLAN` or BigQuery `dry_run=True` before execution.
2. **Zero Target Leakage & No Tautological Attribution:** Never include `churned` or `customer_id` in `IsolationForest` or Customer-360 root-cause attribution, and exclude monetary amount columns when attributing `orders.net_amount_usd` outliers.
3. **Observed-Only Hypothesis Testing:** Run CSAT hypothesis tests strictly on `csat_score IS NOT NULL` rather than imputed `3.5` defaults.
4. **Zero-Improvised-SQL & Schema Introspection:** Introspect `INFORMATION_SCHEMA.COLUMNS` (BigQuery) or `sqlite_master` / `PRAGMA table_info` (local SQLite) before repairing or writing queries. Never fabricate column names.
5. **No Secrets or Unmasked PII in Logs/Catalogs:** All trace logs pass through `TraceLogger` key redaction (`password|token|secret|api_key|email|credential`), and `semantic_catalog.json` masks `HIGH` PII sample values while keeping `email_opt_in` classified as `NONE`.

## Autonomous Workflow

1. **Stage 1 — Data Loading & Schema Introspection:**
   Load local CSVs via `data/generate_auraretail_data.py` (or connect BigQuery) and introspect tables/views (`SQLiteExecutor` or `BigQueryExecutor`).
2. **Stage 2 — Declarative Data Quality Audit:**
   Evaluate `TableContract` rules across all 5 tables (NULL/empty rates, duplicate PKs, non-negative/range bounds, allowed values, set-based FK integrity, cryptic columns, and `churned` class imbalance).
3. **Stage 3 — Multi-Method Anomaly Detection & Root-Cause Attribution:**
   Compute Modified Z-score (`|M| > 3.5` with `MAD == 0` guard), Tukey Extreme IQR (`3.0 * IQR`), and scaled `IsolationForest`, then run `run_root_cause_attribution` (`DecisionTreeClassifier(criterion="entropy", class_weight="balanced")` + Fisher exact + Holm-Bonferroni) to surface high-lift anomaly subgroups.
4. **Stage 4 — Temporal Drift Monitoring & Semantic Governance Catalog:**
   Run `run_temporal_drift_audit` (PSI with Laplace smoothing, Wasserstein/TVD, KS/Chi-square) and `generate_semantic_catalog` writing `semantic_catalog.json`.
5. **Stage 5 — Guarded Self-Correcting SQL & Hypothesis Testing:**
   Execute analytics pulls and the `campaign_tier_churn_probe` through `SelfCorrectingSQLRunner` guarded by `SQLGuardrailValidator`, then evaluate `H1_RECENCY_CHURN`, `H2_CSAT_CHURN`, `H3_RETURN_RATE_CHURN`, and `H4_CAMPAIGN_CHURN_ASSOCIATION` with Holm-Bonferroni adjusted p-values and effect sizes.
6. **Stage 6 — Visualization, Recommendations & Strict Output Validation:**
   Render `anomaly_summary.png`, `churn_drivers.png`, and `root_cause_and_drift.png` (mirroring to `--docs-images-dir` when specified), synthesize prioritized (`P0`/`P1`/`P2`) actions, validate `PipelineInsightsReport` (`schema_version = "2.0.0"`) via Pydantic v2, and write `pipeline_report.json` + JSONL trace logs.

## CLI & Python Bindings

### CLI Execution

```bash
# Local mode (5,000 synthetic customers, seed=42, mirrored charts)
auraretail-agent --mode local --customers 5000 --seed 42 --docs-images-dir docs/images --json-summary

# Module invocation with custom SQL byte budget
python -m auraretail_agent.cli --mode local --customers 5000 --seed 42 --max-bytes-billed 104857600 --json-summary

# Export JSON Schema contract
python -m auraretail_agent.cli --export-schema .agents/skills/auraretail-dq-anomaly-auditor/references/output_schema.json
```

### Python API

```python
from auraretail_agent import PipelineConfig, run_pipeline

report = run_pipeline(PipelineConfig(mode="local", n_customers=5000, seed=42))
print(report.schema_version, report.overall_dq_score, len(report.root_cause_slices), len(report.drift_metrics))
```

## References

- Output JSON Schema: [output_schema.json](./references/output_schema.json)
- Parameterized BigQuery SQL Templates: [bq_sql_templates.sql](./references/bq_sql_templates.sql)
