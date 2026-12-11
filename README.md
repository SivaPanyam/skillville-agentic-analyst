# Project 1: Agents for Data Scientists on Gemini (BigQuery & Colab Enterprise)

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
        B1["SQLiteExecutor (Local Sandbox)"]
        B2["BigQueryExecutor (Google Cloud)"]
    end

    subgraph Pipeline["auraretail-dq-anomaly-auditor Skill & auraretail_agent Pipeline"]
        P1["auditor.py (TableContract DQ + Mod-Z, Tukey IQR, IsolationForest)"]
        P2["hypothesis_engine.py (SelfCorrectingSQLRunner + Holm-Bonferroni)"]
        P3["observability.py (TraceLogger + Secret/PII Redaction)"]
        P4["visualization.py (Matplotlib Headless Charts)"]
    end

    subgraph Outputs["Validated Outputs"]
        O1["artifacts/pipeline_report.json (Pydantic v2 Validated)"]
        O2["artifacts/anomaly_summary.png"]
        O3["artifacts/churn_drivers.png"]
        O4["logs/agent_trace.jsonl"]
    end

    S1 & S2 & S3 & S4 & S5 --> B1
    S1 & S2 & S3 & S4 & S5 --> B2
    B1 & B2 --> P1
    B1 & B2 --> P2
    P1 --> P3
    P2 --> P3
    P1 & P2 --> P4
    P1 & P2 --> O1
    P4 --> O2 & O3
    P3 --> O4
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
│   └── auraretail_agent/                      # Production agentic pipeline package
│       ├── __init__.py
│       ├── auditor.py                         # Declarative TableContract DQ & multi-method anomaly detection
│       ├── cli.py                             # CLI entry point & JSON schema exporter
│       ├── data_loader.py                     # Read-only SQLiteExecutor & BigQueryExecutor
│       ├── hypothesis_engine.py               # Self-correcting SQL loop & Holm-Bonferroni tests
│       ├── observability.py                   # Structured JSONL TraceLogger with secret/PII redaction
│       ├── pipeline.py                        # End-to-end PipelineInsightsReport orchestration
│       ├── schemas.py                         # Strict Pydantic v2 output schemas
│       └── visualization.py                   # Headless Matplotlib charts (anomaly_summary & churn_drivers)
├── notebooks/
│   ├── 01_day_in_the_life_dsa_walkthrough.ipynb  # Complete runnable Colab Enterprise notebook
│   └── dsa_prompt_playbook.md                 # Copy-paste prompts & keyword triggers for DSA & Data Canvas
├── docs/
│   ├── IMPLEMENTATION_GUIDE.md                # Step-by-step hands-on execution & screenshot checklist
│   ├── BLOG_POST.md                           # Full publication-ready technical blog post
│   └── images/                                # Architecture, workflow, and semantic-gap diagrams
├── tests/
│   ├── test_dq_anomaly_skill.py               # Unit tests for DQ, anomalies, SQL repair, Holm-Bonferroni
│   ├── test_pipeline_e2e.py                   # End-to-end pipeline & CLI integration tests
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

## New Agent Skill: `auraretail-dq-anomaly-auditor`

In addition to the guided lab, this repository includes a production-ready autonomous auditing skill at [`.agents/skills/auraretail-dq-anomaly-auditor/SKILL.md`](.agents/skills/auraretail-dq-anomaly-auditor/SKILL.md) backed by the `auraretail_agent` package (`schemas.py`, `auditor.py`, `hypothesis_engine.py`, `data_loader.py`, `observability.py`, `visualization.py`).

### Example Prompts
- **Schema-Aware Data Quality Audit:**
  > *"Use `auraretail-dq-anomaly-auditor` to audit all 5 AuraRetail tables for missing values, negative POS glitches, duplicate primary keys, orphan foreign keys, and cryptic legacy columns (`cust_tier_cd`, `rev_adj_flg`, `chnl_src_id`), and output the Pydantic-validated DQ score."*
- **Multi-Method Anomaly Detection:**
  > *"Run Modified Z-score (`MAD == 0` safe), Tukey `3.0 * IQR`, and leak-free `IsolationForest` across AuraRetail orders, support tickets, and Customer-360 features, and export `artifacts/anomaly_summary.png`."*
- **Self-Correcting SQL & Hypothesis Testing:**
  > *"Execute `campaign_tier_churn_probe` via `SelfCorrectingSQLRunner` to verify schema-aware SQL repair, then test `H1_RECENCY_CHURN` through `H4_CAMPAIGN_CHURN_ASSOCIATION` with Holm-Bonferroni correction and write `artifacts/pipeline_report.json` + `logs/agent_trace.jsonl`."*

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
