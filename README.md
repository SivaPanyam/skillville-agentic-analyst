# Project 1: Agents for Data Scientists on Gemini (BigQuery & Colab Enterprise)

[![CI](https://github.com/SivaPanyam/skillville-agentic-analyst/actions/workflows/ci.yml/badge.svg)](https://github.com/SivaPanyam/skillville-agentic-analyst/actions/workflows/ci.yml)

> **Part 1 of the 5-Part Enterprise Agentic Data Science Series on Google Cloud**
>
> **Series Arc:**
> **Part 1: Gemini Data Science Agent (This Repo)** → Part 2: Knowledge Catalog & Context Sets → Part 3: Borderless Lakehouse (Iceberg) → Part 4: AlloyDB Lakehouse Federation & Sync → Part 5: ADK + MCP Toolbox (Java) Multi-Agent Research Graph

![Gemini Data Science Agent Architecture](docs/images/architecture_diagram.jpg)

## Overview

This repository provides a **complete, reproducible, end-to-end implementation** demonstrating a *day in the life* of a Data Scientist using Google Cloud’s **Gemini Data Science Agent** inside **BigQuery Studio** and **Colab Enterprise** (default model: **Gemini 3.0 Flash**).

Using a realistic omnichannel retail domain (**AuraRetail** — 5,000 customers, orders, support tickets, web events, and a local marketing campaigns CSV with deliberate real-world data hygiene and semantic traps), you will drive **all four documented execution backends** from natural language prompts and executable code:

| Time of Day | Stage | Surface / Engine | DSA Prompt Keyword |
|---|---|---|---|
| **9:00 AM** | Visual Discovery & Join Prototyping | BigQuery Data Canvas (DAG) | Natural Language SQL |
| **10:30 AM** | EDA, Null/Outlier Audit & CSV Merge | Python Runtime (`pandas`, `seaborn`) | *(Default)* |
| **12:30 PM** | Zero-Copy Feature Engineering & ML | BigQuery DataFrames 2.0 (`bigframes`) | `"BigFrames"` / `"BigQuery DataFrames"` |
| **2:30 PM** | Persistent ML, Shapley XAI & Forecasting | BigQuery ML (`BOOSTED_TREE`, `ARIMA_PLUS`) | `"SQL"` / `"BigQuery ML"` |
| **4:00 PM** | Distributed Behavioral Segmentation | Managed Service for Apache Spark 4.0 | `"PySpark"` / `"Apache Spark"` |
| **5:00 PM** | The Semantic Gap Audit | `INFORMATION_SCHEMA` Diagnostic | *Sets up Part 2 (Knowledge Catalog)* |

![Day in the Life Workflow](docs/images/day_in_the_life_workflow.jpg)

---

## Agentic Data Science Architecture (`auraretail_agent`)

```mermaid
flowchart LR
    subgraph Sources["AuraRetail Data Sources"]
        S1["customers (5,000 rows)"]
        S2["orders (29,300 rows)"]
        S3["support_tickets (2,493 rows)"]
        S4["web_events (43,614 rows)"]
        S5["sample_marketing_campaigns.csv (6 rows)"]
    end

    subgraph Backends["Multi-Backend Execution (--mode auto|local|sqlite|duckdb|bigquery)"]
        B1["SQLiteExecutor (Local Sandbox + EXPLAIN QUERY PLAN)"]
        B2["DuckDBExecutor (Optional duckdb 2.0.1 In-Memory OLAP)"]
        B3["BigQueryExecutor (Google Cloud + dry_run=True)"]
    end

    subgraph Pipeline["auraretail-dq-anomaly-auditor Skill & auraretail_agent v2.1.0 Engine"]
        P0["sql_guardrails.py (sqlglot 30.40.0 AST + Transpilation + Lineage + Byte Budget)"]
        P1["auditor.py (TableContract DQ + Mod-Z, Tukey IQR, IsolationForest)"]
        P2["root_cause.py (Subgroup Discovery & Lift + Fisher Exact / Holm-Bonferroni)"]
        P3["drift_monitor.py (PSI / Wasserstein / KS Drift + Semantic Catalog)"]
        P4["hypothesis_engine.py (SelfCorrectingSQLRunner + Holm-Bonferroni)"]
        P5["business_impact.py (Revenue-at-Risk Wilson CI, Cohort Retention, Causal Uplift)"]
        P6["snapshot_diff.py & qa_engine.py (History Diff + Grounded Q&A)"]
        P7["observability.py (TraceLogger + Secret/PII Redaction)"]
        P8["visualization.py (Headless Matplotlib Charts)"]
    end

    subgraph Interfaces["Surfaces & Evaluators"]
        I1["mcp_server.py (FastMCP auraretail-mcp: 7 Typed Tools)"]
        I2["app.py (Streamlit Dashboard: 4 KPIs, 5 Tabs)"]
        I3["evals.py / evals/run_evals.py (4 Fault-Injection Suites)"]
    end

    subgraph CI["CI/CD & Quality Gates"]
        C1[".github/workflows/ci.yml (pytest + run_evals.py + validate_project.py)"]
    end

    subgraph Outputs["Validated Outputs"]
        O1["artifacts/pipeline_report.json (Pydantic v2)"]
        O2["artifacts/semantic_catalog.json (Dataplex Tags + PII)"]
        O3["artifacts/eval_report.json (4/4 Fault-Injection Suites)"]
        O4["docs/images/root_cause_and_drift.png"]
        O5["docs/images/anomaly_summary.png"]
        O6["docs/images/churn_drivers.png"]
        O7["logs/agent_trace.jsonl"]
    end

    S1 & S2 & S3 & S4 & S5 --> B1 & B2 & B3
    B1 & B2 & B3 --> P0
    P0 --> P1 & P4
    P1 --> P2
    P2 --> P5
    B1 & B2 & B3 --> P3
    P1 & P2 & P3 & P4 & P5 --> P6 & P7 & O1
    P1 & P2 & P3 & P4 --> P8
    P3 --> O2
    P8 --> O4 & O5 & O6
    P7 --> O7
    O1 & O2 --> I1 & I2
    I3 --> O3
    C1 -.-> Pipeline & I3
```

---

## Repository Structure

```text
project-01-data-science-agent/
├── .agents/
│   └── skills/
│       ├── auraretail-dsa-lab/                # Interactive guided lab skill
│       └── auraretail-dq-anomaly-auditor/     # Autonomous DQ, anomaly & hypothesis testing skill
│           ├── SKILL.md
│           └── references/
│               ├── bq_sql_templates.sql
│               └── output_schema.json
├── .github/
│   └── workflows/
│       └── ci.yml                             # Automated CI: pytest -v + run_evals.py --json + validate_project.py
├── app.py                                     # Interactive Streamlit dashboard (4 KPIs, 5 tabs)
├── config/
│   └── custom_instructions.md                 # Enterprise Gemini Custom Instructions for Colab Enterprise
├── data/
│   ├── generate_auraretail_data.py            # Zero-dependency Python synthetic dataset generator
│   └── sample_marketing_campaigns.csv         # Local CSV for DSA "+" / Upload workflow
├── evals/
│   └── run_evals.py                           # CLI runner for the 4-suite fault-injection eval harness
├── infra/
│   ├── 01_enable_apis_and_iam.sh              # Enables required GCP APIs & least-privilege IAM roles
│   ├── 02_load_bigquery_dataset.sh            # Generates data, loads BigQuery tables & analytics views
│   └── 99_cleanup.sh                          # Clean dataset teardown script
├── sql/
│   ├── 01_create_analytics_views.sql          # Customer-360 feature view + daily regional revenue view
│   ├── 02_bqml_churn_model.sql                # BOOSTED_TREE_CLASSIFIER + ML.EVALUATE + ML.EXPLAIN_PREDICT
│   └── 03_bqml_revenue_forecast.sql           # Multi-region ARIMA_PLUS forecasting + ML.EXPLAIN_FORECAST
├── src/
│   └── auraretail_agent/                      # Production v2.1.0 Autonomous Data Reliability, Impact & Attribution Engine
│       ├── __init__.py                        # Package exports & __version__ = "2.1.0"
│       ├── auditor.py                         # Declarative TableContract DQ & multi-method anomaly detection
│       ├── business_impact.py                 # Deduplicated revenue-at-risk (Wilson CI), cohort retention & causal uplift
│       ├── cli.py                             # CLI entry point (--mode, --save-history, --compare-baseline, --ask)
│       ├── data_loader.py                     # Read-only SQLiteExecutor, DuckDBExecutor & BigQueryExecutor
│       ├── drift_monitor.py                   # PSI, Wasserstein, KS-2samp, TVD drift + Semantic Catalog
│       ├── evals.py                           # Fault-injection eval benchmark suites
│       ├── hypothesis_engine.py               # Self-correcting SQL loop & Holm-Bonferroni tests
│       ├── mcp_server.py                      # FastMCP server (auraretail-mcp, 7 typed tools)
│       ├── observability.py                   # Structured JSONL TraceLogger with secret/PII redaction
│       ├── pipeline.py                        # End-to-end PipelineInsightsReport orchestration
│       ├── qa_engine.py                       # Grounded Q&A (optional google.genai + deterministic citation fallback)
│       ├── root_cause.py                      # Decision-tree entropy subgroup discovery, lift & Fisher exact
│       ├── schemas.py                         # Strict Pydantic v2 output schemas
│       ├── snapshot_diff.py                   # Rolling snapshot history & regression alerts
│       ├── sql_guardrails.py                  # sqlglot AST validator, dialect transpiler, lineage & byte-budget guardrail
│       └── visualization.py                   # Headless Matplotlib charts (anomaly, churn, root-cause & drift)
├── notebooks/
│   ├── 01_day_in_the_life_dsa_walkthrough.ipynb  # Complete runnable Colab Enterprise notebook
│   └── dsa_prompt_playbook.md                 # Copy-paste prompts & keyword triggers for DSA & Data Canvas
├── docs/
│   ├── IMPLEMENTATION_GUIDE.md                # Step-by-step hands-on execution & screenshot checklist
│   ├── BLOG_POST.md                           # Full publication-ready technical blog post
│   └── images/                                # Architecture, workflow, semantic-gap & diagnostic visuals
│       ├── anomaly_summary.png
│       ├── churn_drivers.png
│       └── root_cause_and_drift.png
├── tests/
│   ├── test_dq_anomaly_skill.py               # Unit tests for DQ, anomalies, SQL repair, Holm-Bonferroni
│   ├── test_pipeline_e2e.py                   # End-to-end pipeline & CLI integration tests
│   ├── test_research_upgrades.py              # Unit & integration tests for root-cause, drift, catalog & guardrails
│   ├── test_v21_upgrades.py                   # Unit & integration tests for v2.1.0 capabilities
│   └── validate_project.py                    # Local syntax, data integrity, notebook & zero-secret checks
├── .env.example                               # Configuration template (copy to .env; never commit secrets)
├── pyproject.toml                             # Package metadata (version = "2.1.0"), scripts & pytest config
├── requirements.txt                           # Python dependencies (bigframes>=2.0.0, Spark Connect, etc.)
└── SUBMISSION_BLOG.md                         # Submission-ready technical blog post
```

---

## Setup & Local Execution Instructions

### Install Dependencies (Editable Package or Local `src/` Path)
```bash
python -m pip install -r requirements.txt
python -m pip install -e ".[dev]"
# Optional v2.1.0 extras (sqlglot, duckdb, mcp, streamlit, google-genai) or full stack:
python -m pip install -e ".[v21,dev]"
```

### Run the Autonomous DQ, Anomaly & Business Impact Pipeline (`v2.1.0`)
Supports `--mode auto|local|sqlite|duckdb|bigquery`, rolling snapshot persistence (`--save-history`), baseline regression diffs (`--compare-baseline`), and grounded Q&A (`--ask`).

Bash / Linux / macOS:
```bash
PYTHONPATH=src python -m auraretail_agent.cli --mode duckdb --customers 5000 --seed 42 --save-history --json-summary
PYTHONPATH=src python -m auraretail_agent.cli --mode local --customers 5000 --seed 42 --compare-baseline artifacts/pipeline_report.json --ask "What is total revenue at risk?"
```

Windows PowerShell:
```powershell
$env:PYTHONPATH = "src"
python -m auraretail_agent.cli --mode duckdb --customers 5000 --seed 42 --save-history --json-summary
```

### Launch the Streamlit Dashboard & FastMCP Server
```bash
# Interactive Streamlit Dashboard (4 KPIs, 5 tabs)
streamlit run app.py

# FastMCP Server (7 typed tools via auraretail-mcp console script)
auraretail-mcp
```

### Run Automated Tests, Fault-Injection Evals & Repository Validation
```bash
python -m pytest -v
python evals/run_evals.py --json --output artifacts/eval_report.json
python tests/validate_project.py
```

---

## Google Cloud Services Utilized

| Google Cloud Service | Role in AuraRetail Architecture | Key Capability / Artifact |
|---|---|---|
| **BigQuery Studio & Data Canvas** | Visual DAG exploration & natural-language SQL prototyping | Joins `customers`, `orders`, `support_tickets`, `web_events` into Customer-360 views |
| **Colab Enterprise (Gemini 3.0 Flash)** | Unified agentic notebook runtime | Multi-step planning, EDA, CSV merging, and code generation via [`config/custom_instructions.md`](config/custom_instructions.md) |
| **BigQuery DataFrames 2.0 (`bigframes`)** | Zero-copy Python-to-BigQuery execution | Pushdown feature engineering & ML without moving warehouse data |
| **BigQuery ML** | In-warehouse predictive modeling & forecasting | `BOOSTED_TREE_CLASSIFIER` (`ML.EXPLAIN_PREDICT`) and `ARIMA_PLUS` (`ML.EXPLAIN_FORECAST`) |
| **Managed Service for Apache Spark 4.0** | Distributed behavioral segmentation | PySpark session-level web event & funnel aggregation |
| **Gemini for Google Cloud** | Embedded AI assistant across BigQuery & Colab | Drives Data Science Agent planning, SQL generation, and explanation |
| **Dataplex / Knowledge Catalog** | Enterprise semantic governance (Part 2 bridge) | Resolves cryptic columns (`cust_tier_cd`, `rev_adj_flg`, `chnl_src_id`) via business metadata |

---

## Quickstart (5 Minutes to Live Data in BigQuery)

### 1. Configure Environment
```bash
cp .env.example .env
# Edit .env with your PROJECT_ID, REGION (e.g., us-central1), and PRINCIPAL_EMAIL
```

### 2. Enable APIs & Least-Privilege IAM Roles
```bash
./infra/01_enable_apis_and_iam.sh
```

### 3. Generate Synthetic Data & Load into BigQuery
```bash
./infra/02_load_bigquery_dataset.sh
```

### 4. Launch the Data Science Agent Walkthrough
Follow the full step-by-step guide in **[`docs/IMPLEMENTATION_GUIDE.md`](docs/IMPLEMENTATION_GUIDE.md)** to:
1. Open **BigQuery Studio → Data Canvas** for visual DAG discovery.
2. Import [`notebooks/01_day_in_the_life_dsa_walkthrough.ipynb`](notebooks/01_day_in_the_life_dsa_walkthrough.ipynb) into **BigQuery Studio → Notebooks**.
3. Apply [`config/custom_instructions.md`](config/custom_instructions.md) and test live agentic planning with [`notebooks/dsa_prompt_playbook.md`](notebooks/dsa_prompt_playbook.md).

### 5. Local Validation (No Cloud Spend Required)
```bash
python -m pytest -v
python evals/run_evals.py --json --output artifacts/eval_report.json
python tests/validate_project.py
```

### 6. Teardown
```bash
./infra/99_cleanup.sh
```

---

## Agent Skill: `auraretail-dq-anomaly-auditor` (`v2.1.0` Autonomous Data Reliability, Business Impact & Attribution Engine)

In addition to the guided lab, this repository includes a production-ready autonomous auditing skill at [`.agents/skills/auraretail-dq-anomaly-auditor/SKILL.md`](.agents/skills/auraretail-dq-anomaly-auditor/SKILL.md) backed by the `auraretail_agent` **`v2.1.0`** package (`pyproject.toml`, `auraretail_agent.__version__`).

### What's New in `v2.1.0`

- **`sqlglot 30.40.0` AST Validation, Dialect Transpilation & Lineage ([`src/auraretail_agent/sql_guardrails.py`](src/auraretail_agent/sql_guardrails.py)):** Full AST read-only validation, cross-dialect transpilation (`bigquery` <-> `sqlite`/`duckdb`), and column/table/CTE lineage extraction.
- **Multi-Backend Execution with Optional `DuckDBExecutor` (`duckdb 2.0.1`):** Runs seamlessly across `SQLiteExecutor`, `DuckDBExecutor`, and `BigQueryExecutor` via `--mode auto|local|sqlite|duckdb|bigquery` ([`src/auraretail_agent/data_loader.py`](src/auraretail_agent/data_loader.py)).
- **Business Impact & Causal Analytics ([`src/auraretail_agent/business_impact.py`](src/auraretail_agent/business_impact.py)):** Computes deduplicated revenue-at-risk with 95% Wilson confidence intervals, monthly cohort retention cells, and stratified causal campaign uplift.
- **Rolling Snapshot History & Regression Alerts ([`src/auraretail_agent/snapshot_diff.py`](src/auraretail_agent/snapshot_diff.py)):** Persists timestamped run snapshots (`--save-history`) and emits structured regression diffs against baselines (`--compare-baseline`).
- **Grounded Q&A ([`src/auraretail_agent/qa_engine.py`](src/auraretail_agent/qa_engine.py)):** Answers natural-language analytical questions (`--ask`) via optional `google.genai` with a deterministic citation-grounded fallback.
- **Fault-Injection Eval Harness ([`src/auraretail_agent/evals.py`](src/auraretail_agent/evals.py), [`evals/run_evals.py`](evals/run_evals.py)):** 4 automated adversarial & planted-fault benchmark suites executed in [`.github/workflows/ci.yml`](.github/workflows/ci.yml).
- **FastMCP Server ([`src/auraretail_agent/mcp_server.py`](src/auraretail_agent/mcp_server.py)):** Exposes console script `auraretail-mcp` with 7 typed tools: `audit_data`, `discover_root_causes`, `check_drift`, `get_semantic_catalog`, `run_safe_sql`, `compute_business_impact`, and `ask_analyst`.
- **Interactive Streamlit Dashboard ([`app.py`](app.py)):** Launch via `streamlit run app.py` featuring 4 top-level KPIs and 5 tabs including a Matplotlib cohort retention heatmap, semantic catalog search, safe SQL runner, and grounded Q&A.

### Verified `v2.1.0` Benchmark & Live Execution Outputs

| Capability / Gate | Verified Output (`v2.1.0`) |
|---|---|
| **Package Version** | **`v2.1.0`** (`pyproject.toml`, `auraretail_agent.__version__`) |
| **Pytest Automated Suite** | **`24 passed, 2 warnings in 100.30s`** (`python -m pytest -v`) |
| **Fault-Injection Eval Harness** | **`4/4` suites passed (`100%`)** via `python evals/run_evals.py --json --output artifacts/eval_report.json` |
| **Project Validation Gate** | **`ALL PROJECT 1 VALIDATION CHECKS PASSED!`** (`47` tracked files scanned before doc edit via `python tests/validate_project.py`) |
| **DuckDB 5,000-Customer Run** | `run_id = "run-717d46a06908"`, `overall_dq_score = 87.94`, `total_revenue_at_risk_usd = 243252.01`, `sql_repairs_succeeded = 2`, `total_estimated_bytes = 33157927` |
| **Business Impact: Revenue at Risk** | Deduplicated **`total_revenue_at_risk_usd = $243,252.01`**; `RCS-001` **`$33,209.63`** (95% Wilson CI `[$29,269.89, $35,843.75]`, `n=75`); `RCS-002` **`$65,119.04`** (`n=741`) |
| **Cohort Retention & Causal Uplift** | **`89` cohort retention cells**; stratified uplift for **`CMP-004`**: `naive_ate_pp=4.9599`, `stratified_ate_pp=5.0391`, `p_value=0.00752416` |
| **Eval: `root_cause_planted_cohorts`** | `precision_at_k = 1.0`, `recall_at_k = 1.0`, `mean_jaccard = 1.0` (**`4/4`**) |
| **Eval: `drift_null_and_shift`** | `false_positive_rate = 0.0`, `detection_rate = 1.0` (**`12/12`**) |
| **Eval: `sql_self_correction_recovery`** | `recovery_rate = 1.0` (`sqlite_recovery_rate = 1.0`, `duckdb_recovery_rate = 1.0`, **`12/12`**) |
| **Eval: `sql_guardrail_adversarial`** | `guardrail_block_rate = 1.0` (**`38/38` blocked**), `benign_allow_rate = 1.0` (**`4/4` allowed**) |
| **CI Quality Gate** | Automated GitHub Actions workflow at [`.github/workflows/ci.yml`](.github/workflows/ci.yml) running `pytest -v`, `evals/run_evals.py --json`, and `tests/validate_project.py` |

### Generated Diagnostic Visuals

![Root Cause Attribution, Drift, Semantic Catalog & SQL Guardrails](docs/images/root_cause_and_drift.png)

![AuraRetail Anomaly Summary](docs/images/anomaly_summary.png)

![AuraRetail Churn Drivers](docs/images/churn_drivers.png)

### Example Prompts
- **Schema-Aware Data Quality Audit:**
  > *"Use `auraretail-dq-anomaly-auditor` to audit all 5 AuraRetail tables for missing values, negative POS glitches, duplicate primary keys, orphan foreign keys, and cryptic legacy columns (`cust_tier_cd`, `rev_adj_flg`, `chnl_src_id`), and output the Pydantic-validated DQ score."*
- **Multi-Method Anomaly Detection & Root-Cause Attribution:**
  > *"Run Modified Z-score (`MAD == 0` safe), Tukey `3.0 * IQR`, and leak-free `IsolationForest` across AuraRetail orders, support tickets, and Customer-360 features, discover high-lift root-cause slices via `root_cause.py`, and export `docs/images/anomaly_summary.png` + `docs/images/root_cause_and_drift.png`."*
- **Drift, Semantic Catalog & Guardrailed Self-Correcting SQL:**
  > *"Run `drift_monitor.py` for temporal PSI/Wasserstein/KS checks and Dataplex semantic catalog generation, enforce `SQLGuardrailValidator` byte budgets, execute `campaign_tier_churn_probe` via `SelfCorrectingSQLRunner`, and test `H1_RECENCY_CHURN` through `H4_CAMPAIGN_CHURN_ASSOCIATION` with Holm-Bonferroni correction."*

---

## Interactive Guided Lab (Antigravity / Agent Skill)

Instead of reading a static codelab, this repository ships with an **interactive Agent Skill** at [`.agents/skills/auraretail-dsa-lab/SKILL.md`](.agents/skills/auraretail-dsa-lab/SKILL.md).

1. Clone this repository and open it in **Antigravity** (or Claude Code / Cursor / Codex).
2. Type:
   > **`Start the lab`** *(or: "Walk me through Project 1 interactively")*
3. The agent will brief you on what you'll learn and build, ask your preferences (Co-pilot vs. Self-Paced), and guide you stage-by-stage with Yes/No confirmations, live verification checks, and built-in troubleshooting.

> **Ready to use this on your own GCP project?** Install the decoupled **Tier 2 utility skill** [`gcp-bq-ds-workflow`](https://github.com/AbiramiSukumaran/gcp-agentic-data-skills/tree/main/skills/gcp-bq-ds-workflow) in any repository (`npx skills add AbiramiSukumaran/gcp-agentic-data-skills --skill gcp-bq-ds-workflow`).

## Read the Full Technical Blog
See **[`SUBMISSION_BLOG.md`](SUBMISSION_BLOG.md)** (and **[`docs/BLOG_POST.md`](docs/BLOG_POST.md)**) for the complete Code Vipassana Season 17 technical deep dive, verified outputs, and Google Cloud architecture.

## Security Note
This repository intentionally contains **zero credentials, project IDs, or PII**. All cloud identifiers are parameterized via `.env` (gitignored).
