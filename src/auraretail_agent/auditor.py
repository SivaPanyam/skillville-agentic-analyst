"""Declarative data quality auditing and multi-method anomaly detection."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from auraretail_agent.schemas import AnomalyFinding, DataQualityIssue, TableAuditReport


@dataclass(frozen=True)
class TableContract:
    """Declarative data quality expectations for an AuraRetail table."""

    table_name: str
    primary_key: str
    required_columns: tuple[str, ...]
    non_negative_columns: tuple[str, ...] = ()
    range_rules: dict[str, tuple[float, float]] = field(default_factory=dict)
    allowed_values: dict[str, tuple[Any, ...]] = field(default_factory=dict)
    foreign_keys: dict[str, tuple[str, str]] = field(default_factory=dict)
    cryptic_columns: dict[str, str] = field(default_factory=dict)
    binary_target_column: str | None = None


TABLE_CONTRACTS: dict[str, TableContract] = {
    "customers": TableContract(
        table_name="customers",
        primary_key="customer_id",
        required_columns=(
            "customer_id",
            "signup_date",
            "tenure_days",
            "region",
            "age_band",
            "cust_tier_cd",
            "primary_channel",
            "chnl_src_id",
            "email_opt_in",
            "last_campaign_id",
            "churned",
        ),
        non_negative_columns=("tenure_days",),
        range_rules={"email_opt_in": (0.0, 1.0), "churned": (0.0, 1.0)},
        allowed_values={
            "region": ("North America", "Europe", "APAC", "LATAM"),
            "cust_tier_cd": (1, 2, 3),
            "chnl_src_id": (10, 20, 30, 40),
            "primary_channel": ("WEB", "MOBILE_APP", "STORE_POS", "PARTNER_MKT"),
        },
        foreign_keys={"last_campaign_id": ("marketing_campaigns", "campaign_id")},
        cryptic_columns={
            "cust_tier_cd": "Numeric legacy tier code (1/2/3) lacking catalog metadata.",
            "chnl_src_id": "Legacy integer acquisition source code (10/20/30/40) without lookup table.",
        },
        binary_target_column="churned",
    ),
    "orders": TableContract(
        table_name="orders",
        primary_key="order_id",
        required_columns=(
            "order_id",
            "customer_id",
            "order_date",
            "region",
            "product_category",
            "quantity",
            "gross_amount_usd",
            "discount_usd",
            "net_amount_usd",
            "rev_adj_flg",
            "order_channel",
        ),
        non_negative_columns=("quantity", "gross_amount_usd", "discount_usd", "net_amount_usd"),
        allowed_values={"rev_adj_flg": ("Y", "N")},
        foreign_keys={"customer_id": ("customers", "customer_id")},
        cryptic_columns={
            "rev_adj_flg": "Undocumented adjustment/return flag ('Y'/'N') impacting net spend calculation."
        },
    ),
    "support_tickets": TableContract(
        table_name="support_tickets",
        primary_key="ticket_id",
        required_columns=(
            "ticket_id",
            "customer_id",
            "created_date",
            "issue_category",
            "resolution_hours",
            "is_escalated",
            "csat_score",
        ),
        non_negative_columns=("resolution_hours",),
        range_rules={"csat_score": (1.0, 5.0), "is_escalated": (0.0, 1.0)},
        allowed_values={"is_escalated": (0, 1)},
        foreign_keys={"customer_id": ("customers", "customer_id")},
    ),
    "web_events": TableContract(
        table_name="web_events",
        primary_key="event_id",
        required_columns=(
            "event_id",
            "customer_id",
            "event_timestamp",
            "event_type",
            "session_duration_sec",
            "device_type",
        ),
        non_negative_columns=("session_duration_sec",),
        allowed_values={"device_type": ("mobile", "desktop", "tablet")},
        foreign_keys={"customer_id": ("customers", "customer_id")},
    ),
    "marketing_campaigns": TableContract(
        table_name="marketing_campaigns",
        primary_key="campaign_id",
        required_columns=(
            "campaign_id",
            "campaign_name",
            "channel",
            "start_date",
            "end_date",
            "discount_pct",
            "spend_usd",
            "target_tier_cd",
        ),
        non_negative_columns=("spend_usd",),
        range_rules={"discount_pct": (0.0, 100.0)},
        allowed_values={"target_tier_cd": (1, 2, 3)},
        cryptic_columns={
            "target_tier_cd": "Numeric campaign tier code (1/2/3) matching customers.cust_tier_cd."
        },
    ),
}


def _null_mask(series: pd.Series) -> pd.Series:
    """Identify both NaN/None and empty/whitespace-only string values."""
    if pd.api.types.is_string_dtype(series) or series.dtype == object:
        return series.isna() | (series.astype(str).str.strip() == "")
    return series.isna()


def _compute_dq_score(issues: list[DataQualityIssue]) -> float:
    """Compute bounded [0, 100] table quality score from severity-weighted penalties."""
    severity_base = {"CRITICAL": 8.0, "WARNING": 3.0, "INFO": 1.0}
    penalty = 0.0
    for issue in issues:
        base = severity_base[issue.severity]
        if issue.issue_type == "cryptic_column":
            penalty += 1.5
        elif issue.issue_type == "class_imbalance":
            penalty += 2.0
        else:
            penalty += min(25.0, base + issue.affected_pct * 0.5)
    return round(max(0.0, min(100.0, 100.0 - penalty)), 2)


def audit_table(
    df: pd.DataFrame,
    contract: TableContract,
    reference_tables: dict[str, pd.DataFrame] | None = None,
) -> TableAuditReport:
    """Audit a single DataFrame against its declarative TableContract."""
    row_count = int(len(df))
    col_count = int(len(df.columns))
    issues: list[DataQualityIssue] = []
    null_rates: dict[str, float] = {}

    missing_cols = [c for c in contract.required_columns if c not in df.columns]
    for col in missing_cols:
        issues.append(
            DataQualityIssue(
                table_name=contract.table_name,
                column_name=col,
                issue_type="missing_column",
                severity="CRITICAL",
                affected_rows=row_count,
                affected_pct=100.0 if row_count > 0 else 0.0,
                description=f"Required column '{col}' is missing from {contract.table_name}.",
            )
        )

    for col in df.columns:
        mask = _null_mask(df[col])
        n_null = int(mask.sum())
        rate = round((n_null / row_count), 6) if row_count > 0 else 0.0
        null_rates[str(col)] = rate
        if n_null > 0:
            pct = round((n_null / row_count) * 100.0, 3) if row_count > 0 else 0.0
            if col == contract.primary_key or pct >= 25.0:
                sev = "CRITICAL"
            elif pct >= 1.0:
                sev = "WARNING"
            else:
                sev = "INFO"
            issues.append(
                DataQualityIssue(
                    table_name=contract.table_name,
                    column_name=str(col),
                    issue_type="null_rate",
                    severity=sev,
                    affected_rows=n_null,
                    affected_pct=pct,
                    description=f"Column '{col}' has {n_null:,} NULL/empty values ({pct:.2f}%).",
                )
            )

    dup_pk_count = 0
    if contract.primary_key in df.columns and row_count > 0:
        pk_non_null = df.loc[~_null_mask(df[contract.primary_key]), contract.primary_key]
        dup_pk_count = int(pk_non_null.duplicated().sum())
        if dup_pk_count > 0:
            pct = round((dup_pk_count / row_count) * 100.0, 3)
            dup_samples = pk_non_null[pk_non_null.duplicated()].head(5).tolist()
            issues.append(
                DataQualityIssue(
                    table_name=contract.table_name,
                    column_name=contract.primary_key,
                    issue_type="duplicate_pk",
                    severity="CRITICAL",
                    affected_rows=dup_pk_count,
                    affected_pct=pct,
                    description=f"Primary key '{contract.primary_key}' contains {dup_pk_count} duplicate values.",
                    sample_values=dup_samples,
                )
            )

    for col in contract.non_negative_columns:
        if col not in df.columns or row_count == 0:
            continue
        numeric = pd.to_numeric(df[col], errors="coerce")
        neg_mask = numeric < 0
        n_neg = int(neg_mask.sum())
        if n_neg > 0:
            pct = round((n_neg / row_count) * 100.0, 3)
            samples = numeric[neg_mask].head(5).round(2).tolist()
            issues.append(
                DataQualityIssue(
                    table_name=contract.table_name,
                    column_name=col,
                    issue_type="range_violation",
                    severity="CRITICAL",
                    affected_rows=n_neg,
                    affected_pct=pct,
                    description=f"Non-negative column '{col}' has {n_neg:,} negative values ({pct:.2f}%).",
                    sample_values=samples,
                )
            )

    for col, (lo, hi) in contract.range_rules.items():
        if col not in df.columns or row_count == 0:
            continue
        non_null_mask = ~_null_mask(df[col])
        numeric = pd.to_numeric(df.loc[non_null_mask, col], errors="coerce")
        bad_mask = numeric.isna() | (numeric < lo) | (numeric > hi)
        n_bad = int(bad_mask.sum())
        if n_bad > 0:
            pct = round((n_bad / row_count) * 100.0, 3)
            samples = df.loc[non_null_mask, col][bad_mask].head(5).tolist()
            issues.append(
                DataQualityIssue(
                    table_name=contract.table_name,
                    column_name=col,
                    issue_type="range_violation",
                    severity="CRITICAL",
                    affected_rows=n_bad,
                    affected_pct=pct,
                    description=f"Column '{col}' has {n_bad:,} values outside [{lo}, {hi}].",
                    sample_values=samples,
                )
            )

    for col, allowed in contract.allowed_values.items():
        if col not in df.columns or row_count == 0:
            continue
        non_null_vals = df.loc[~_null_mask(df[col]), col]
        bad_mask = ~non_null_vals.isin(allowed)
        n_bad = int(bad_mask.sum())
        if n_bad > 0:
            pct = round((n_bad / row_count) * 100.0, 3)
            samples = non_null_vals[bad_mask].head(5).tolist()
            issues.append(
                DataQualityIssue(
                    table_name=contract.table_name,
                    column_name=col,
                    issue_type="allowed_values",
                    severity="WARNING",
                    affected_rows=n_bad,
                    affected_pct=pct,
                    description=f"Column '{col}' has {n_bad:,} unexpected values outside {allowed}.",
                    sample_values=samples,
                )
            )

    if reference_tables:
        for fk_col, (ref_table, ref_col) in contract.foreign_keys.items():
            if fk_col not in df.columns or ref_table not in reference_tables:
                continue
            ref_df = reference_tables[ref_table]
            if ref_col not in ref_df.columns or row_count == 0:
                continue
            fk_series = df.loc[~_null_mask(df[fk_col]), fk_col]
            ref_set = set(ref_df.loc[~_null_mask(ref_df[ref_col]), ref_col].tolist())
            orphan_values = set(fk_series.tolist()) - ref_set
            if orphan_values:
                orphan_mask = fk_series.isin(orphan_values)
                n_orphans = int(orphan_mask.sum())
                pct = round((n_orphans / row_count) * 100.0, 3)
                issues.append(
                    DataQualityIssue(
                        table_name=contract.table_name,
                        column_name=fk_col,
                        issue_type="orphan_fk",
                        severity="CRITICAL",
                        affected_rows=n_orphans,
                        affected_pct=pct,
                        description=(
                            f"Foreign key '{fk_col}' has {n_orphans:,} orphan references missing from "
                            f"{ref_table}.{ref_col}."
                        ),
                        sample_values=sorted(str(v) for v in list(orphan_values)[:5]),
                    )
                )

    cryptic_present = [col for col in contract.cryptic_columns if col in df.columns]
    for col in cryptic_present:
        issues.append(
            DataQualityIssue(
                table_name=contract.table_name,
                column_name=col,
                issue_type="cryptic_column",
                severity="INFO",
                affected_rows=row_count,
                affected_pct=100.0 if row_count > 0 else 0.0,
                description=f"Semantic gap on '{col}': {contract.cryptic_columns[col]}",
            )
        )

    if contract.binary_target_column and contract.binary_target_column in df.columns and row_count > 0:
        tcol = contract.binary_target_column
        target = pd.to_numeric(df[tcol], errors="coerce").dropna()
        if len(target) > 0:
            pos_count = int((target == 1).sum())
            pos_rate = pos_count / len(target)
            minority_rate = min(pos_rate, 1.0 - pos_rate)
            if minority_rate < 0.30:
                pct = round(pos_rate * 100.0, 2)
                issues.append(
                    DataQualityIssue(
                        table_name=contract.table_name,
                        column_name=tcol,
                        issue_type="class_imbalance",
                        severity="WARNING",
                        affected_rows=pos_count,
                        affected_pct=pct,
                        description=(
                            f"Imbalanced binary target '{tcol}' ({pct:.2f}% positive class). "
                            "Use stratified splits and AUTO_CLASS_WEIGHTS / class weighting."
                        ),
                    )
                )

    return TableAuditReport(
        table_name=contract.table_name,
        row_count=row_count,
        column_count=col_count,
        duplicate_pk_count=dup_pk_count,
        null_rates=null_rates,
        cryptic_columns=cryptic_present,
        issues=issues,
        dq_score=_compute_dq_score(issues),
    )


def audit_all_tables(tables: dict[str, pd.DataFrame]) -> tuple[list[TableAuditReport], float]:
    """Audit all registered AuraRetail tables and compute overall DQ score."""
    reports: list[TableAuditReport] = []
    for table_name, contract in TABLE_CONTRACTS.items():
        if table_name in tables:
            reports.append(audit_table(tables[table_name], contract, reference_tables=tables))
    overall = round(sum(r.dq_score for r in reports) / len(reports), 2) if reports else 0.0
    return reports, overall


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


def _build_customer_360_features(tables: dict[str, pd.DataFrame]) -> tuple[pd.Series, pd.DataFrame]:
    """Build leak-free Customer-360 numeric matrix strictly excluding churned & customer_id."""
    customers = tables["customers"]
    orders = tables["orders"]
    tickets = tables["support_tickets"]
    events = tables["web_events"]

    anchor = pd.Timestamp("2026-10-31")
    ord_df = orders.copy()
    ord_df["order_date_dt"] = pd.to_datetime(ord_df["order_date"], errors="coerce")
    ord_agg = (
        ord_df.groupby("customer_id", as_index=False)
        .agg(
            total_orders=("order_id", "nunique"),
            adjusted_orders=("rev_adj_flg", lambda s: int((s == "Y").sum())),
            net_lifetime_spend_usd=(
                "net_amount_usd",
                lambda s: float(s[(ord_df.loc[s.index, "rev_adj_flg"] == "N") & (s > 0)].sum()),
            ),
            avg_order_value_usd=("net_amount_usd", lambda s: float(s[s > 0].mean()) if (s > 0).any() else 0.0),
            last_order_dt=("order_date_dt", "max"),
            distinct_categories=("product_category", "nunique"),
        )
    )
    ord_agg["recency_days"] = (anchor - ord_agg["last_order_dt"]).dt.days.fillna(365).astype(float)
    ord_agg["return_rate"] = ord_agg["adjusted_orders"] / ord_agg["total_orders"].clip(lower=1)
    ord_agg = ord_agg.drop(columns=["last_order_dt"])

    tkt_agg = (
        tickets.groupby("customer_id", as_index=False)
        .agg(
            total_tickets=("ticket_id", "nunique"),
            escalated_tickets=("is_escalated", "sum"),
            avg_resolution_hours=("resolution_hours", "mean"),
            avg_csat_score=("csat_score", "mean"),
        )
    )

    evt_agg = (
        events.groupby("customer_id", as_index=False)
        .agg(
            web_events_90d=("event_id", "nunique"),
            avg_session_sec_90d=("session_duration_sec", "mean"),
        )
    )

    merged = (
        customers[["customer_id", "tenure_days", "email_opt_in"]]
        .merge(ord_agg, on="customer_id", how="left")
        .merge(tkt_agg, on="customer_id", how="left")
        .merge(evt_agg, on="customer_id", how="left")
    )

    zero_fill_cols = [
        "total_orders",
        "adjusted_orders",
        "net_lifetime_spend_usd",
        "avg_order_value_usd",
        "distinct_categories",
        "return_rate",
        "total_tickets",
        "escalated_tickets",
        "avg_resolution_hours",
        "web_events_90d",
        "avg_session_sec_90d",
    ]
    for col in zero_fill_cols:
        merged[col] = merged[col].fillna(0.0)
    merged["recency_days"] = merged["recency_days"].fillna(365.0)

    customer_ids = merged["customer_id"].astype(str)
    feature_cols = [c for c in merged.columns if c not in {"customer_id", "churned"}]
    assert "churned" not in feature_cols and "customer_id" not in feature_cols
    return customer_ids, merged[feature_cols]


def detect_anomalies(tables: dict[str, pd.DataFrame], random_state: int = 42) -> list[AnomalyFinding]:
    """Run univariate (Modified Z-score, Tukey IQR) and multivariate (IsolationForest) detectors."""
    findings: list[AnomalyFinding] = []

    orders = tables["orders"]
    n_orders = max(1, len(orders))

    # 1. Modified Z-score on orders.net_amount_usd
    z_ord_mask, ord_med, ord_mad, ord_max_z = _modified_z_mask(orders["net_amount_usd"], threshold=3.5)
    z_ord_count = int(z_ord_mask.sum())
    findings.append(
        AnomalyFinding(
            finding_id="ANOM-ORD-MODZ",
            table_name="orders",
            metric_or_scope="net_amount_usd",
            method="modified_z_score",
            anomaly_count=z_ord_count,
            anomaly_rate_pct=round((z_ord_count / n_orders) * 100.0, 3),
            threshold_summary=f"|Modified Z| > 3.5 (median={ord_med:.2f}, MAD={ord_mad:.2f})",
            severity="WARNING" if z_ord_count > 0 else "INFO",
            sample_record_ids=orders.loc[z_ord_mask, "order_id"].head(5).astype(str).tolist(),
            details={"median": round(ord_med, 4), "mad": round(ord_mad, 4), "max_abs_z": round(ord_max_z, 4)},
        )
    )

    # 2. Tukey Extreme IQR on orders.net_amount_usd (k = 3.0)
    net_amt = pd.to_numeric(orders["net_amount_usd"], errors="coerce").dropna()
    q1 = float(net_amt.quantile(0.25)) if not net_amt.empty else 0.0
    q3 = float(net_amt.quantile(0.75)) if not net_amt.empty else 0.0
    iqr = q3 - q1
    lower_fence = q1 - 3.0 * iqr
    upper_fence = q3 + 3.0 * iqr
    tukey_mask = (pd.to_numeric(orders["net_amount_usd"], errors="coerce") < lower_fence) | (
        pd.to_numeric(orders["net_amount_usd"], errors="coerce") > upper_fence
    )
    tukey_count = int(tukey_mask.sum())
    findings.append(
        AnomalyFinding(
            finding_id="ANOM-ORD-TUKEY",
            table_name="orders",
            metric_or_scope="net_amount_usd",
            method="tukey_iqr",
            anomaly_count=tukey_count,
            anomaly_rate_pct=round((tukey_count / n_orders) * 100.0, 3),
            threshold_summary=f"Outside 3.0*IQR fences [{lower_fence:.2f}, {upper_fence:.2f}]",
            severity="WARNING" if tukey_count > 0 else "INFO",
            sample_record_ids=orders.loc[tukey_mask, "order_id"].head(5).astype(str).tolist(),
            details={
                "q1": round(q1, 4),
                "q3": round(q3, 4),
                "iqr": round(iqr, 4),
                "lower_fence": round(lower_fence, 4),
                "upper_fence": round(upper_fence, 4),
            },
        )
    )

    # 3. Modified Z-score on support_tickets.resolution_hours
    tickets = tables["support_tickets"]
    n_tickets = max(1, len(tickets))
    z_tkt_mask, tkt_med, tkt_mad, tkt_max_z = _modified_z_mask(tickets["resolution_hours"], threshold=3.5)
    z_tkt_count = int(z_tkt_mask.sum())
    findings.append(
        AnomalyFinding(
            finding_id="ANOM-TKT-MODZ",
            table_name="support_tickets",
            metric_or_scope="resolution_hours",
            method="modified_z_score",
            anomaly_count=z_tkt_count,
            anomaly_rate_pct=round((z_tkt_count / n_tickets) * 100.0, 3),
            threshold_summary=f"|Modified Z| > 3.5 (median={tkt_med:.2f}, MAD={tkt_mad:.2f})",
            severity="WARNING" if z_tkt_count > 0 else "INFO",
            sample_record_ids=tickets.loc[z_tkt_mask, "ticket_id"].head(5).astype(str).tolist(),
            details={"median": round(tkt_med, 4), "mad": round(tkt_mad, 4), "max_abs_z": round(tkt_max_z, 4)},
        )
    )

    # 4. Multivariate IsolationForest on Customer-360 behavioral features (excluding churned & customer_id)
    customer_ids, x_df = _build_customer_360_features(tables)
    if len(x_df) >= 10:
        iso_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("model", IsolationForest(contamination=0.02, random_state=random_state)),
            ]
        )
        preds = iso_pipe.fit_predict(x_df)
        scores = iso_pipe.decision_function(x_df)
        iso_mask = preds == -1
        iso_count = int(iso_mask.sum())
        findings.append(
            AnomalyFinding(
                finding_id="ANOM-C360-ISO",
                table_name="v_customer_churn_features",
                metric_or_scope="customer_360_multivariate_features",
                method="isolation_forest",
                anomaly_count=iso_count,
                anomaly_rate_pct=round((iso_count / len(x_df)) * 100.0, 3),
                threshold_summary="IsolationForest(contamination=0.02) on scaled Customer-360 features",
                severity="INFO" if iso_count > 0 else "INFO",
                sample_record_ids=customer_ids[iso_mask].head(5).tolist(),
                details={
                    "features_used": list(x_df.columns),
                    "min_decision_score": round(float(np.min(scores)), 6),
                    "target_excluded": True,
                },
            )
        )

    return findings
