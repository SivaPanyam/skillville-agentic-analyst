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

    subgraph Backends["Dual Execution Backends"]
        B1["SQLiteExecutor (Local Sandbox + EXPLAIN QUERY PLAN)"]
        B2["BigQueryExecutor (Google Cloud + dry_run=True)"]
    end

    subgraph Pipeline["auraretail-dq-anomaly-auditor Skill & auraretail_agent v2 Engine"]
        P0["sql_guardrails.py (AST Read-Only + BQ Dry-Run / SQLite EXPLAIN Cost Governance)"]
        P1["auditor.py (TableContract DQ + Mod-Z, Tukey IQR, IsolationForest)"]
        P2["root_cause.py (Subgroup Discovery & Lift + Fisher Exact / Holm-Bonferroni)"]
        P3["drift_monitor.py (PSI / Wasserstein / KS Drift + Semantic Catalog)"]
        P4["hypothesis_engine.py (SelfCorrectingSQLRunner + Holm-Bonferroni)"]
        P5["observability.py (TraceLogger + Secret/PII Redaction)"]
        P6["visualization.py (Headless Matplotlib Charts)"]
    end

    subgraph CI["CI/CD & Quality Gates"]
        C1[".github/workflows/ci.yml (pytest + validate_project.py)"]
    end

    subgraph Outputs["Validated Outputs"]
        O1["artifacts/pipeline_report.json (Pydantic v2 v2.0.0)"]
        O2["artifacts/semantic_catalog.json (Dataplex Tags + PII)"]
        O3["docs/images/root_cause_and_drift.png"]
        O4["docs/images/anomaly_summary.png"]
        O5["docs/images/churn_drivers.png"]
        O6["logs/agent_trace.jsonl"]
    end

    S1 & S2 & S3 & S4 & S5 --> B1
    S1 & S2 & S3 & S4 & S5 --> B2
    B1 & B2 --> P0
    P0 --> P1 & P4
    P1 --> P2
    B1 & B2 --> P3
    P1 & P2 & P3 & P4 --> P5
    P1 & P2 & P3 & P4 --> P6
    P1 & P2 & P3 & P4 --> O1
    P3 --> O2
    P6 --> O3 & O4 & O5
    P5 --> O6
    C1 -.-> Pipeline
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
│       └── ci.yml                             # Automated CI: pytest -v + validate_project.py
├── config/
│   └── custom_instructions.md                 # Enterprise Gemini Custom Instructions for Colab Enterprise
├── data/
│   ├── generate_auraretail_data.py            # Zero-dependency Python synthetic dataset generator
│   └── sample_marketing_campaigns.csv         # Local CSV for DSA "+" / Upload workflow
├── infra/
│   ├── 01_enable_apis_and_iam.sh              # Enables required GCP APIs & least-privilege IAM roles
│   ├── 02_load_bigquery_dataset.sh            # Generates data, loads BigQuery tables & analytics views
│   └── 99_cleanup.sh                          # Clean dataset teardown script
├── sql/
│   ├── 01_create_analytics_views.sql          # Customer-360 feature view + daily regional revenue view
│   ├── 02_bqml_churn_model.sql                # BOOSTED_TREE_CLASSIFIER + ML.EVALUATE + ML.EXPLAIN_PREDICT
│   └── 03_bqml_revenue_forecast.sql           # Multi-region ARIMA_PLUS forecasting + ML.EXPLAIN_FORECAST
├── src/
│   └── auraretail_agent/                      # Production v2 Autonomous Data Reliability & Attribution Engine
│       ├── __init__.py
│       ├── auditor.py                         # Declarative TableContract DQ & multi-method anomaly detection
│       ├── cli.py                             # CLI entry point & JSON schema exporter
│       ├── data_loader.py                     # Read-only SQLiteExecutor (EXPLAIN) & BigQueryExecutor (dry_run)
│       ├── drift_monitor.py                   # PSI, Wasserstein, KS-2samp, TVD drift + Semantic Catalog
│       ├── hypothesis_engine.py               # Self-correcting SQL loop & Holm-Bonferroni tests
│       ├── observability.py                   # Structured JSONL TraceLogger with secret/PII redaction
│       ├── pipeline.py                        # End-to-end PipelineInsightsReport (v2.0.0) orchestration
│       ├── root_cause.py                      # Decision-tree entropy subgroup discovery, lift & Fisher exact
│       ├── schemas.py                         # Strict Pydantic v2 output schemas
│       ├── sql_guardrails.py                  # State-machine SQL AST validator & byte-budget cost guardrail
│       └── visualization.py                   # Headless Matplotlib charts (anomaly, churn, root-cause & drift)
├── notebooks/
│   ├── 01_day_in_the_life_dsa_walkthrough.ipynb  # Complete runnable Colab Enterprise notebook
│   └── dsa_prompt_playbook.md                 # Copy-paste prompts & keyword triggers for DSA & Data Canvas
├── docs/
│   ├── IMPLEMENTATION_GUIDE.md                # Step-by-step hands-on execution & screenshot checklist
│   ├── BLOG_POST.md                           # Full publication-ready technical blog post
│   └── images/                                # Architecture, workflow, semantic-gap & v2 engine visuals
│       ├── anomaly_summary.png
│       ├── churn_drivers.png
│       └── root_cause_and_drift.png
├── tests/
│   ├── test_dq_anomaly_skill.py               # Unit tests for DQ, anomalies, SQL repair, Holm-Bonferroni
│   ├── test_pipeline_e2e.py                   # End-to-end pipeline & CLI integration tests
│   ├── test_research_upgrades.py              # Unit & integration tests for root-cause, drift, catalog & guardrails
│   └── validate_project.py                    # Local syntax, data integrity, notebook & zero-secret checks
├── .env.example                               # Configuration template (copy to .env; never commit secrets)
├── pyproject.toml                             # Package metadata & pytest configuration
├── requirements.txt                           # Python dependencies (bigframes>=2.0.0, Spark Connect, etc.)
└── SUBMISSION_BLOG.md                         # Submission-ready technical blog post
```

---

## Setup & Local Execution Instructions

### Install Dependencies (Editable Package or Local `src/` Path)
```bash
python -m pip install -r requirements.txt
python -m pip install -e ".[dev]"
```

### Run the Autonomous DQ, Anomaly & Hypothesis Pipeline (Local Mode)
Bash / Linux / macOS:
```bash
PYTHONPATH=src python -m auraretail_agent.cli --mode local --customers 5000 --seed 42 --json-summary
```

Windows PowerShell:
```powershell
$env:PYTHONPATH = "src"
python -m auraretail_agent.cli --mode local --customers 5000 --seed 42 --json-summary
```

### Run Automated Tests & Repository Validation
```bash
PYTHONPATH=src python -m pytest -v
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
PYTHONPATH=src python -m pytest -v
python tests/validate_project.py
```

### 6. Teardown
```bash
./infra/99_cleanup.sh
```

---

## New Agent Skill: `auraretail-dq-anomaly-auditor` (v2 Autonomous Data Reliability, Drift & Root-Cause Attribution Engine)

In addition to the guided lab, this repository includes a production-ready autonomous auditing skill at [`.agents/skills/auraretail-dq-anomaly-auditor/SKILL.md`](.agents/skills/auraretail-dq-anomaly-auditor/SKILL.md) backed by the `auraretail_agent` v2 package (`schemas.py`, `auditor.py`, `root_cause.py`, `drift_monitor.py`, `sql_guardrails.py`, `hypothesis_engine.py`, `data_loader.py`, `observability.py`, `visualization.py`).

### Verified Benchmark & Diagnostics (`run-1a9e2132cd54`)

Running the full v2 pipeline locally (`--mode local --customers 5000 --seed 42 --docs-images-dir docs/images --json-summary`) and executing the test/validation suite produces the following verified outputs:

| Capability / Gate | Verified Output (`run-1a9e2132cd54`) |
|---|---|
| **Pytest Automated Suite** | **`16 passed`** (`pytest -v` across [`tests/test_dq_anomaly_skill.py`](tests/test_dq_anomaly_skill.py), [`tests/test_pipeline_e2e.py`](tests/test_pipeline_e2e.py), [`tests/test_research_upgrades.py`](tests/test_research_upgrades.py)) |
| **Dataset Fingerprint (SHA-256)** | **`f88de0b85392fa159915c10fcbeaf514830da3818cfd0515535467e74bb70354`** across `5` AuraRetail tables (`80,413` total rows) |
| **Data Quality Audit** | **`overall_dq_score = 87.94`** across `5` AuraRetail tables (`80,413` total rows) |
| **Root-Cause Slice `RCS-001`** | **`34.0x` lift** (`68.00%` vs `2.00%` baseline, `51/75` anomalies, `adj_p = 0.0`) on `avg_resolution_hours > 10.8 AND escalated_tickets > 2.5` |
| **Root-Cause Slice `RCS-002`** | **`13.12x` lift** (`90.49%` vs `6.90%` baseline, `790/873` anomalies, `adj_p = 0.0`) on `quantity > 2.5 AND product_category == 'Electronics'` |
| **Temporal Drift Monitor** | **`20` drift features checked** across `orders`, `support_tickets`, `web_events`, and `customers`; **`max_psi = 0.015076`** (`support_tickets.resolution_hours`, `normalized_wasserstein = 0.045172`, `adjusted_p_value = 1.0`), `0` drifted features (dual-gated: `adjusted_p_value < 0.05` AND `PSI >= 0.10` or `normalized_wasserstein >= 0.15`) |
| **Automated Semantic Catalog** | **`43` cataloged columns** in `artifacts/semantic_catalog.json`, **`4` cryptic columns resolved** (`cust_tier_cd`, `chnl_src_id`, `rev_adj_flg`, `target_tier_cd`), Dataplex tags assigned (`7` tag classes across PII, finance, semantic, and ML target governance) |
| **SQL AST & Cost Guardrails** | **`3` SQL guardrail checks** (`SQLGuardrailValidator`, `max_bytes_billed = 104,857,600`), **`33,157,927` bytes estimated**, **`0` blocked** (`3` allowed) |
| **Self-Correcting SQL Runner** | **`2` SQL self-corrections succeeded** (`0` failed) on `campaign_tier_churn_probe` (`campaigns -> marketing_campaigns`, `campaign_id -> last_campaign_id`) |
| **CI Quality Gate** | Automated GitHub Actions workflow at [`.github/workflows/ci.yml`](.github/workflows/ci.yml) running `pytest -v` and `tests/validate_project.py` |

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
