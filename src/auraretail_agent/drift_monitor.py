"""Temporal distribution drift monitoring and automated semantic catalog generation."""

from __future__ import annotations

import math
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy import stats

from auraretail_agent.hypothesis_engine import _holm_bonferroni
from auraretail_agent.schemas import (
    DriftMetric,
    SemanticCatalog,
    SemanticColumnEntry,
    _atomic_write_text,
)

_CRYPTIC_CATALOG_METADATA: dict[str, dict[str, Any]] = {
    "cust_tier_cd": {
        "business_name": "Customer Loyalty Tier Code",
        "business_description": (
            "Legacy numeric customer tier classification mapping account value and SLA tier."
        ),
        "code_mappings": {
            "1": "Enterprise VIP",
            "2": "Gold",
            "3": "Standard",
        },
    },
    "chnl_src_id": {
        "business_name": "Acquisition Channel Source ID",
        "business_description": (
            "Legacy integer marketing attribution code identifying customer acquisition source."
        ),
        "code_mappings": {
            "10": "Organic",
            "20": "Paid",
            "30": "Referral",
            "40": "Partner",
        },
    },
    "rev_adj_flg": {
        "business_name": "Revenue Adjustment / Return Flag",
        "business_description": (
            "Indicates whether an order was returned, refunded, or chargeback-adjusted "
            "('Y' must be excluded from recognized net LTV)."
        ),
        "code_mappings": {
            "Y": "Adjusted / Returned / Chargeback",
            "N": "Valid Recognized Revenue",
        },
    },
    "target_tier_cd": {
        "business_name": "Campaign Target Tier Code",
        "business_description": (
            "Numeric customer tier code targeted by marketing campaign; joins to customers.cust_tier_cd."
        ),
        "code_mappings": {
            "1": "Enterprise VIP",
            "2": "Gold",
            "3": "Standard",
        },
    },
}

_BUSINESS_GLOSSARY: dict[str, tuple[str, str]] = {
    "customer_id": ("Customer Identifier", "Unique customer primary key across AuraRetail tables."),
    "signup_date": ("Customer Signup Date", "ISO date when customer account was created."),
    "tenure_days": ("Customer Tenure (Days)", "Elapsed days from signup_date to anchor snapshot date."),
    "region": ("Geographic Region", "Macro commercial region (North America, Europe, APAC, LATAM)."),
    "age_band": ("Customer Age Band", "Demographic age bracket (nullable ~4% in legacy CRM)."),
    "primary_channel": ("Primary Engagement Channel", "Dominant channel used by the customer."),
    "email_opt_in": ("Email Marketing Consent Flag", "Binary opt-in consent flag (1=opted in, 0=opted out)."),
    "last_campaign_id": ("Last Attributed Campaign ID", "Foreign key to marketing_campaigns.campaign_id."),
    "churned": ("Churn Target Label", "Binary churn outcome (1=churned, 0=retained)."),
    "order_id": ("Order Identifier", "Unique transaction primary key."),
    "order_date": ("Order Date", "ISO date when order was placed."),
    "product_category": ("Product Category", "Merchandise category for the order."),
    "quantity": ("Order Quantity", "Number of units in the order."),
    "gross_amount_usd": ("Gross Order Amount (USD)", "Pre-discount order total in USD."),
    "discount_usd": ("Discount Amount (USD)", "Promotional discount applied in USD."),
    "net_amount_usd": ("Net Order Amount (USD)", "Post-discount order total in USD."),
    "order_channel": ("Order Channel", "Fulfillment/checkout channel for the order."),
    "ticket_id": ("Support Ticket Identifier", "Unique support ticket primary key."),
    "created_date": ("Ticket Created Date", "ISO date when support ticket was opened."),
    "issue_category": ("Support Issue Category", "Operational reason code for support ticket."),
    "resolution_hours": ("Ticket Resolution Hours", "Elapsed hours until ticket resolution."),
    "is_escalated": ("Ticket Escalation Flag", "Binary indicator of tier-2 escalation (1=escalated)."),
    "csat_score": ("Customer Satisfaction Score", "Post-ticket survey score on 1-5 scale (nullable)."),
    "event_id": ("Web Event Identifier", "Unique clickstream event primary key."),
    "event_timestamp": ("Event Timestamp", "ISO-8601 timestamp of web/app session event."),
    "event_type": ("Web Event Type", "Funnel interaction type (page_view, add_to_cart, checkout_start, etc.)."),
    "session_duration_sec": ("Session Duration (Seconds)", "Active web/app session length in seconds."),
    "device_type": ("Device Type", "Client form factor (mobile, desktop, tablet)."),
    "campaign_id": ("Campaign Identifier", "Unique marketing campaign primary key."),
    "campaign_name": ("Campaign Name", "Human-readable marketing campaign label."),
    "channel": ("Campaign Channel", "Outreach medium for the marketing campaign."),
    "start_date": ("Campaign Start Date", "ISO start date for campaign flight."),
    "end_date": ("Campaign End Date", "ISO end date for campaign flight."),
    "discount_pct": ("Campaign Discount (%)", "Promotional discount percentage offered."),
    "spend_usd": ("Campaign Spend (USD)", "Total marketing spend allocated in USD."),
}

_HIGH_PII_RE = re.compile(
    r"(^customer_id$|^ssn$|^tax_id$|^passport|^phone|^mobile_num|^email$|^email_address$|"
    r"^street_address$|^home_address$|^full_name$|^first_name$|^last_name$|^ip_address$)",
    re.IGNORECASE,
)
_MODERATE_PII_RE = re.compile(
    r"(^age_band$|^birth|^dob$|^signup_date$|^zip|^postal)",
    re.IGNORECASE,
)
_LOW_PII_RE = re.compile(
    r"(^order_id$|^ticket_id$|^event_id$|^region$|^primary_channel$|^order_channel$|"
    r"^device_type$|^last_campaign_id$)",
    re.IGNORECASE,
)
_CATEGORICAL_CODE_COLS = {"cust_tier_cd", "chnl_src_id", "target_tier_cd"}


def _compute_drift_flag_and_severity(
    psi: float,
    normalized_wasserstein: float,
    adjusted_p_value: float,
) -> tuple[bool, Literal["INFO", "WARNING", "CRITICAL"]]:
    """Require both adjusted statistical significance and practical shift to flag drift."""
    practical_shift = (psi >= 0.10) or (normalized_wasserstein >= 0.15)
    drifted = (adjusted_p_value < 0.05) and practical_shift
    if not drifted:
        return False, "INFO"
    if (psi >= 0.25) or (normalized_wasserstein >= 0.35):
        return True, "CRITICAL"
    return True, "WARNING"


def _apply_holm_and_gate(metrics: list[DriftMetric]) -> list[DriftMetric]:
    """Apply Holm-Bonferroni p-value correction across metrics and recompute dual-gated flags."""
    if not metrics:
        return []
    adj_ps = _holm_bonferroni([m.p_value for m in metrics])
    updated: list[DriftMetric] = []
    for metric, adj_p in zip(metrics, adj_ps):
        drifted, severity = _compute_drift_flag_and_severity(
            psi=metric.psi,
            normalized_wasserstein=metric.normalized_wasserstein,
            adjusted_p_value=adj_p,
        )
        updated.append(
            metric.model_copy(
                update={
                    "adjusted_p_value": adj_p,
                    "drifted": drifted,
                    "severity": severity,
                }
            )
        )
    return updated


def _compute_psi(base_counts: np.ndarray, curr_counts: np.ndarray, eps: float = 1e-6) -> float:
    """Compute Population Stability Index with Laplace smoothing."""
    k = len(base_counts)
    if k == 0:
        return 0.0
    p = (base_counts.astype(float) + eps) / (float(base_counts.sum()) + eps * k)
    q = (curr_counts.astype(float) + eps) / (float(curr_counts.sum()) + eps * k)
    psi_val = float(np.sum((q - p) * np.log(q / p)))
    return round(max(0.0, psi_val), 6)


def compute_numeric_drift(
    baseline: pd.Series,
    current: pd.Series,
    table_name: str,
    column_name: str,
    baseline_period: str = "baseline",
    current_period: str = "current",
    n_bins: int = 10,
    eps: float = 1e-6,
) -> DriftMetric:
    """Compute PSI (quantile bins + Laplace smoothing), Wasserstein distance, and KS test."""
    base_arr = pd.to_numeric(baseline, errors="coerce").dropna().to_numpy(dtype=float)
    curr_arr = pd.to_numeric(current, errors="coerce").dropna().to_numpy(dtype=float)

    base_n = int(len(base_arr))
    curr_n = int(len(curr_arr))
    if base_n == 0 or curr_n == 0:
        return DriftMetric(
            table_name=table_name,
            column_name=column_name,
            feature_type="numeric",
            baseline_period=baseline_period,
            current_period=current_period,
            baseline_n=base_n,
            current_n=curr_n,
            psi=0.0,
            wasserstein_distance=0.0,
            normalized_wasserstein=0.0,
            ks_statistic=0.0,
            p_value=1.0,
            adjusted_p_value=1.0,
            severity="INFO",
            drifted=False,
        )

    base_min = float(np.min(base_arr))
    base_max = float(np.max(base_arr))
    if math.isclose(base_min, base_max, rel_tol=0.0, abs_tol=1e-12):
        # Constant baseline guard: partition into exact constant value vs outside values
        const_val = base_min
        base_counts = np.array(
            [
                int(np.sum(base_arr < const_val)),
                int(np.sum(np.isclose(base_arr, const_val))),
                int(np.sum(base_arr > const_val)),
            ],
            dtype=float,
        )
        curr_counts = np.array(
            [
                int(np.sum(curr_arr < const_val)),
                int(np.sum(np.isclose(curr_arr, const_val))),
                int(np.sum(curr_arr > const_val)),
            ],
            dtype=float,
        )
    else:
        quantiles = np.linspace(0.0, 1.0, max(2, n_bins) + 1)
        raw_edges = np.quantile(base_arr, quantiles)
        inner_edges = np.unique(raw_edges[1:-1])
        edges = np.concatenate(([-np.inf], inner_edges, [np.inf]))
        base_counts, _ = np.histogram(base_arr, bins=edges)
        curr_counts, _ = np.histogram(curr_arr, bins=edges)

    psi = _compute_psi(base_counts, curr_counts, eps=eps)
    wass_raw = max(0.0, float(stats.wasserstein_distance(base_arr, curr_arr)))
    wass = round(wass_raw, 6)
    base_std = float(np.std(base_arr))
    if base_std > 1e-12:
        scale = base_std
    else:
        combined_std = float(np.std(np.concatenate([base_arr, curr_arr])))
        scale = combined_std if combined_std > 1e-12 else 1.0
    norm_wass = round(max(0.0, wass_raw / scale), 6)
    ks_res = stats.ks_2samp(base_arr, curr_arr)
    ks_stat = round(max(0.0, min(1.0, float(ks_res.statistic))), 6)
    p_val = round(max(0.0, min(1.0, float(ks_res.pvalue))), 8)
    drifted, severity = _compute_drift_flag_and_severity(psi, norm_wass, p_val)

    return DriftMetric(
        table_name=table_name,
        column_name=column_name,
        feature_type="numeric",
        baseline_period=baseline_period,
        current_period=current_period,
        baseline_n=base_n,
        current_n=curr_n,
        psi=psi,
        wasserstein_distance=wass,
        normalized_wasserstein=norm_wass,
        ks_statistic=ks_stat,
        p_value=p_val,
        adjusted_p_value=p_val,
        severity=severity,
        drifted=drifted,
    )


def _normalize_cat_series(series: pd.Series) -> pd.Series:
    cleaned = series.where(~series.isna(), "__MISSING__").astype(str).str.strip()
    return cleaned.replace("", "__MISSING__")


def _normalize_discrete_numeric_series(series: pd.Series) -> pd.Series:
    """Normalize discrete/low-cardinality numeric values into canonical string categories."""
    num = pd.to_numeric(series, errors="coerce")

    def _fmt(val: float) -> str:
        if pd.isna(val) or not math.isfinite(float(val)):
            return "__MISSING__"
        fval = float(val)
        if math.isclose(fval, round(fval), rel_tol=0.0, abs_tol=1e-9):
            return str(int(round(fval)))
        return f"{fval:g}"

    return num.map(_fmt)


def compute_categorical_drift(
    baseline: pd.Series,
    current: pd.Series,
    table_name: str,
    column_name: str,
    baseline_period: str = "baseline",
    current_period: str = "current",
    eps: float = 1e-6,
) -> DriftMetric:
    """Compute categorical PSI, TVD (stored in wasserstein_distance), max delta, and Chi-square p."""
    base_clean = _normalize_cat_series(baseline)
    curr_clean = _normalize_cat_series(current)
    base_n = int(len(base_clean))
    curr_n = int(len(curr_clean))

    if base_n == 0 or curr_n == 0:
        return DriftMetric(
            table_name=table_name,
            column_name=column_name,
            feature_type="categorical",
            baseline_period=baseline_period,
            current_period=current_period,
            baseline_n=base_n,
            current_n=curr_n,
            psi=0.0,
            wasserstein_distance=0.0,
            normalized_wasserstein=0.0,
            ks_statistic=0.0,
            p_value=1.0,
            adjusted_p_value=1.0,
            severity="INFO",
            drifted=False,
        )

    base_vc = base_clean.value_counts()
    curr_vc = curr_clean.value_counts()
    categories = sorted(set(base_vc.index).union(set(curr_vc.index)))

    base_counts = np.array([int(base_vc.get(cat, 0)) for cat in categories], dtype=float)
    curr_counts = np.array([int(curr_vc.get(cat, 0)) for cat in categories], dtype=float)

    p_raw = base_counts / base_n
    q_raw = curr_counts / curr_n
    abs_diffs = np.abs(p_raw - q_raw)

    tvd = round(max(0.0, float(0.5 * np.sum(abs_diffs))), 6)
    max_delta = round(max(0.0, min(1.0, float(np.max(abs_diffs)))), 6)
    psi = _compute_psi(base_counts, curr_counts, eps=eps)

    if len(categories) >= 2:
        contingency = np.vstack([base_counts, curr_counts])
        _, p_val_raw, _, _ = stats.chi2_contingency(contingency)
        p_val = round(max(0.0, min(1.0, float(p_val_raw))), 8)
    else:
        p_val = 1.0

    drifted, severity = _compute_drift_flag_and_severity(psi, tvd, p_val)
    return DriftMetric(
        table_name=table_name,
        column_name=column_name,
        feature_type="categorical",
        baseline_period=baseline_period,
        current_period=current_period,
        baseline_n=base_n,
        current_n=curr_n,
        psi=psi,
        wasserstein_distance=tvd,
        normalized_wasserstein=tvd,
        ks_statistic=max_delta,
        p_value=p_val,
        adjusted_p_value=p_val,
        severity=severity,
        drifted=drifted,
    )


def compare_dataframes(
    baseline_df: pd.DataFrame,
    current_df: pd.DataFrame,
    table_name: str,
    columns: list[str] | None = None,
    baseline_period: str = "baseline",
    current_period: str = "current",
    n_bins: int = 10,
) -> list[DriftMetric]:
    """Compare baseline and current DataFrames column-by-column for distribution drift."""
    target_cols = (
        [c for c in columns if c in baseline_df.columns and c in current_df.columns]
        if columns is not None
        else [c for c in baseline_df.columns if c in current_df.columns]
    )
    metrics: list[DriftMetric] = []
    for col in target_cols:
        base_series = baseline_df[col]
        curr_series = current_df[col]
        is_num = (
            pd.api.types.is_numeric_dtype(base_series)
            and pd.api.types.is_numeric_dtype(curr_series)
            and not pd.api.types.is_bool_dtype(base_series)
            and not pd.api.types.is_bool_dtype(curr_series)
            and col not in _CATEGORICAL_CODE_COLS
        )
        if is_num:
            base_valid = pd.to_numeric(base_series, errors="coerce").dropna()
            curr_valid = pd.to_numeric(curr_series, errors="coerce").dropna()
            combined_nunique = int(pd.concat([base_valid, curr_valid], ignore_index=True).nunique())
            if combined_nunique <= 10:
                metrics.append(
                    compute_categorical_drift(
                        _normalize_discrete_numeric_series(base_series),
                        _normalize_discrete_numeric_series(curr_series),
                        table_name=table_name,
                        column_name=col,
                        baseline_period=baseline_period,
                        current_period=current_period,
                    )
                )
            else:
                metrics.append(
                    compute_numeric_drift(
                        base_series,
                        curr_series,
                        table_name=table_name,
                        column_name=col,
                        baseline_period=baseline_period,
                        current_period=current_period,
                        n_bins=n_bins,
                    )
                )
        else:
            metrics.append(
                compute_categorical_drift(
                    base_series,
                    curr_series,
                    table_name=table_name,
                    column_name=col,
                    baseline_period=baseline_period,
                    current_period=current_period,
                )
            )
    return _apply_holm_and_gate(metrics)


def _split_temporal_window(
    df: pd.DataFrame,
    date_col: str,
    lookback_days: int,
) -> tuple[pd.DataFrame, pd.DataFrame, str, str] | None:
    """Split a DataFrame into baseline (earlier) and current (recent) windows."""
    if df.empty or date_col not in df.columns:
        return None
    ts = pd.to_datetime(df[date_col], errors="coerce")
    valid_mask = ts.notna()
    if int(valid_mask.sum()) < 20:
        return None

    max_ts = ts[valid_mask].max()
    cutoff = max_ts - pd.Timedelta(days=lookback_days)
    base_df = df.loc[valid_mask & (ts < cutoff)]
    curr_df = df.loc[valid_mask & (ts >= cutoff)]

    if len(base_df) < 10 or len(curr_df) < 10:
        cutoff = ts[valid_mask].median()
        base_df = df.loc[valid_mask & (ts < cutoff)]
        curr_df = df.loc[valid_mask & (ts >= cutoff)]
        if len(base_df) < 5 or len(curr_df) < 5:
            return None

    base_label = f"<{cutoff.date().isoformat()}"
    curr_label = f">={cutoff.date().isoformat()}"
    return base_df, curr_df, base_label, curr_label


def run_temporal_drift_audit(tables: dict[str, pd.DataFrame]) -> list[DriftMetric]:
    """Run temporal distribution drift checks across AuraRetail timestamped tables."""
    specs: list[tuple[str, str, int, list[str]]] = [
        (
            "orders",
            "order_date",
            90,
            [
                "net_amount_usd",
                "quantity",
                "discount_usd",
                "product_category",
                "region",
                "rev_adj_flg",
                "order_channel",
            ],
        ),
        (
            "support_tickets",
            "created_date",
            90,
            ["resolution_hours", "csat_score", "is_escalated", "issue_category"],
        ),
        (
            "web_events",
            "event_timestamp",
            30,
            ["session_duration_sec", "event_type", "device_type"],
        ),
        (
            "customers",
            "signup_date",
            365,
            ["region", "age_band", "cust_tier_cd", "primary_channel", "chnl_src_id", "email_opt_in"],
        ),
    ]

    all_metrics: list[DriftMetric] = []
    for table_name, date_col, lookback_days, cols in specs:
        df = tables.get(table_name)
        if df is None:
            continue
        split = _split_temporal_window(df, date_col=date_col, lookback_days=lookback_days)
        if split is None:
            continue
        base_df, curr_df, base_lbl, curr_lbl = split
        all_metrics.extend(
            compare_dataframes(
                baseline_df=base_df,
                current_df=curr_df,
                table_name=table_name,
                columns=cols,
                baseline_period=base_lbl,
                current_period=curr_lbl,
            )
        )

    all_metrics = _apply_holm_and_gate(all_metrics)
    all_metrics.sort(key=lambda m: (m.psi, m.wasserstein_distance), reverse=True)
    return all_metrics


def _classify_pii(column_name: str) -> tuple[Literal["NONE", "LOW", "MODERATE", "HIGH"], str]:
    """Classify column PII sensitivity while explicitly treating email_opt_in as NONE."""
    col = column_name.strip()
    if col.lower() == "email_opt_in":
        return "NONE", "Boolean marketing consent flag (non-PII preference attribute)."
    if _HIGH_PII_RE.search(col):
        return "HIGH", f"Direct identifier or sensitive PII column '{col}' requires masking."
    if _MODERATE_PII_RE.search(col):
        return "MODERATE", f"Demographic/temporal quasi-identifier '{col}'."
    if _LOW_PII_RE.search(col):
        return "LOW", f"Pseudonymous operational key or coarse segment '{col}'."
    return "NONE", "Non-identifying analytical metric or attribute."


def _assign_dataplex_tag(
    column_name: str,
    pii_level: Literal["NONE", "LOW", "MODERATE", "HIGH"],
    is_cryptic: bool,
) -> str:
    """Assign a standardized Google Cloud Dataplex governance tag."""
    if pii_level == "HIGH":
        return "governance.pii_direct_identifier"
    if pii_level == "MODERATE":
        return "governance.pii_quasi_identifier"
    if is_cryptic:
        return "semantic.legacy_coded_dimension"
    if column_name == "churned":
        return "ml.target_label_sensitive"
    if column_name.endswith("_usd"):
        return "finance.monetary_metric"
    if pii_level == "LOW":
        return "governance.internal_operational_key"
    return "analytics.standard_attribute"


def generate_semantic_catalog(
    tables: dict[str, pd.DataFrame],
    output_path: Path | None = None,
) -> SemanticCatalog:
    """Build a column-level semantic catalog with cryptic code resolution and PII masking."""
    entries: list[SemanticColumnEntry] = []
    pii_counts: dict[str, int] = {"NONE": 0, "LOW": 0, "MODERATE": 0, "HIGH": 0}
    cryptic_resolved = 0

    for table_name, df in tables.items():
        n_rows = len(df)
        for col in df.columns:
            col_name = str(col)
            series = df[col]
            if pd.api.types.is_string_dtype(series) or series.dtype == object:
                null_mask = series.isna() | (series.astype(str).str.strip() == "")
            else:
                null_mask = series.isna()
            null_rate = round(float(null_mask.sum()) / n_rows, 6) if n_rows > 0 else 0.0
            non_null = series.loc[~null_mask]
            distinct_count = int(non_null.nunique())

            cryptic_meta = _CRYPTIC_CATALOG_METADATA.get(col_name)
            is_cryptic = cryptic_meta is not None
            if is_cryptic:
                cryptic_resolved += 1
                business_name = cryptic_meta["business_name"]
                business_desc = cryptic_meta["business_description"]
                code_mappings = dict(cryptic_meta["code_mappings"])
            else:
                default_title = col_name.replace("_", " ").title()
                business_name, business_desc = _BUSINESS_GLOSSARY.get(
                    col_name,
                    (default_title, f"Attribute '{col_name}' in table '{table_name}'."),
                )
                code_mappings = {}

            pii_level, pii_reason = _classify_pii(col_name)
            pii_counts[pii_level] += 1
            dataplex_tag = _assign_dataplex_tag(col_name, pii_level, is_cryptic)

            raw_samples = [str(v) for v in non_null.drop_duplicates().head(3).tolist()]
            if pii_level == "HIGH":
                samples = ["[MASKED_PII]" for _ in raw_samples]
            else:
                samples = raw_samples

            entries.append(
                SemanticColumnEntry(
                    table_name=table_name,
                    column_name=col_name,
                    inferred_dtype=str(series.dtype),
                    business_name=business_name,
                    business_description=business_desc,
                    is_cryptic=is_cryptic,
                    code_mappings=code_mappings,
                    pii_classification=pii_level,
                    pii_reason=pii_reason,
                    recommended_dataplex_tag=dataplex_tag,
                    null_rate=null_rate,
                    distinct_count=distinct_count,
                    sample_values=samples,
                )
            )

    catalog = SemanticCatalog(
        catalog_version="1.0.0",
        generated_at_utc=datetime.now(timezone.utc).isoformat(),
        total_tables=len(tables),
        total_columns=len(entries),
        cryptic_columns_resolved=cryptic_resolved,
        pii_counts=pii_counts,
        entries=entries,
    )

    if output_path is not None:
        _atomic_write_text(Path(output_path), catalog.model_dump_json(indent=2) + "\n")

    return catalog
