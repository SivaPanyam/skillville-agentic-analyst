-- =============================================================================
-- AuraRetail DQ, Anomaly & Hypothesis Auditor — Parameterized BigQuery SQL
-- Placeholders: {{PROJECT_ID}}, {{BQ_DATASET}}
-- All queries are strictly read-only (SELECT / WITH).
-- =============================================================================

-- 1. Schema Introspection via INFORMATION_SCHEMA.COLUMNS
SELECT
  table_name,
  ordinal_position,
  column_name,
  data_type,
  is_nullable
FROM `{{PROJECT_ID}}.{{BQ_DATASET}}.INFORMATION_SCHEMA.COLUMNS`
ORDER BY table_name, ordinal_position;

-- 2. Data Quality Profiling (NULL rates, negative order amounts, cryptic flags)
WITH customer_dq AS (
  SELECT
    'customers' AS table_name,
    COUNT(*) AS total_rows,
    COUNT(DISTINCT customer_id) AS distinct_pks,
    COUNTIF(age_band IS NULL OR TRIM(age_band) = '') AS null_age_band_rows,
    COUNTIF(last_campaign_id IS NULL OR TRIM(last_campaign_id) = '') AS null_campaign_rows,
    COUNTIF(churned = 1) AS churned_rows
  FROM `{{PROJECT_ID}}.{{BQ_DATASET}}.customers`
),
order_dq AS (
  SELECT
    'orders' AS table_name,
    COUNT(*) AS total_rows,
    COUNT(DISTINCT order_id) AS distinct_pks,
    COUNTIF(net_amount_usd < 0 OR gross_amount_usd < 0) AS negative_amount_rows,
    COUNTIF(rev_adj_flg = 'Y') AS adjusted_order_rows
  FROM `{{PROJECT_ID}}.{{BQ_DATASET}}.orders`
),
ticket_dq AS (
  SELECT
    'support_tickets' AS table_name,
    COUNT(*) AS total_rows,
    COUNT(DISTINCT ticket_id) AS distinct_pks,
    COUNTIF(csat_score IS NULL) AS null_csat_rows,
    COUNTIF(is_escalated = 1) AS escalated_rows
  FROM `{{PROJECT_ID}}.{{BQ_DATASET}}.support_tickets`
)
SELECT
  table_name,
  total_rows,
  distinct_pks,
  total_rows - distinct_pks AS duplicate_pks,
  null_age_band_rows AS issue_count_primary,
  churned_rows AS issue_count_secondary
FROM customer_dq
UNION ALL
SELECT
  table_name,
  total_rows,
  distinct_pks,
  total_rows - distinct_pks AS duplicate_pks,
  negative_amount_rows AS issue_count_primary,
  adjusted_order_rows AS issue_count_secondary
FROM order_dq
UNION ALL
SELECT
  table_name,
  total_rows,
  distinct_pks,
  total_rows - distinct_pks AS duplicate_pks,
  null_csat_rows AS issue_count_primary,
  escalated_rows AS issue_count_secondary
FROM ticket_dq;

-- 3. Quantile & Modified Z-Score (MAD) Anomaly Extraction on Orders & Tickets
WITH order_stats AS (
  SELECT
    APPROX_QUANTILES(net_amount_usd, 100)[OFFSET(25)] AS q1,
    APPROX_QUANTILES(net_amount_usd, 100)[OFFSET(50)] AS med,
    APPROX_QUANTILES(net_amount_usd, 100)[OFFSET(75)] AS q3
  FROM `{{PROJECT_ID}}.{{BQ_DATASET}}.orders`
),
order_mad AS (
  SELECT
    ANY_VALUE(s.q1) AS q1,
    ANY_VALUE(s.med) AS med,
    ANY_VALUE(s.q3) AS q3,
    APPROX_QUANTILES(ABS(o.net_amount_usd - s.med), 100)[OFFSET(50)] AS mad
  FROM `{{PROJECT_ID}}.{{BQ_DATASET}}.orders` AS o
  CROSS JOIN order_stats AS s
)
SELECT
  o.order_id,
  o.customer_id,
  o.order_date,
  o.net_amount_usd,
  o.rev_adj_flg,
  SAFE_DIVIDE(0.6745 * (o.net_amount_usd - m.med), NULLIF(m.mad, 0)) AS modified_z_score,
  (o.net_amount_usd < m.q1 - 3.0 * (m.q3 - m.q1) OR o.net_amount_usd > m.q3 + 3.0 * (m.q3 - m.q1)) AS is_tukey_extreme
FROM `{{PROJECT_ID}}.{{BQ_DATASET}}.orders` AS o
CROSS JOIN order_mad AS m
WHERE ABS(SAFE_DIVIDE(0.6745 * (o.net_amount_usd - m.med), NULLIF(m.mad, 0))) > 3.5
   OR o.net_amount_usd < m.q1 - 3.0 * (m.q3 - m.q1)
   OR o.net_amount_usd > m.q3 + 3.0 * (m.q3 - m.q1)
ORDER BY ABS(o.net_amount_usd) DESC
LIMIT 200;

-- 4. Campaign-Joined Churn Feature Pull (for Hypothesis Testing)
SELECT
  f.customer_id,
  f.region,
  f.cust_tier_cd,
  f.recency_days,
  f.return_rate,
  f.net_lifetime_spend_usd,
  f.total_tickets,
  f.escalated_tickets,
  f.avg_csat_score,
  f.last_campaign_id,
  COALESCE(mc.campaign_name, 'No Campaign') AS campaign_name,
  COALESCE(mc.channel, 'None') AS campaign_channel,
  f.churned
FROM `{{PROJECT_ID}}.{{BQ_DATASET}}.v_customer_churn_features` AS f
LEFT JOIN `{{PROJECT_ID}}.{{BQ_DATASET}}.marketing_campaigns` AS mc
  ON f.last_campaign_id = mc.campaign_id;
