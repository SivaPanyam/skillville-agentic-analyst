"""Business impact quantification: Revenue-at-Risk, Cohort Retention, and Causal Campaign Uplift."""

from __future__ import annotations

import math
import re
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from auraretail_agent.auditor import _build_customer_360_features
from auraretail_agent.schemas import (
    CampaignUpliftEstimate,
    CohortRetentionCell,
    RevenueAtRiskItem,
    RootCauseSlice,
)

_CAT_CLAUSE_RE = re.compile(r"^([A-Za-z0-9_]+)\s+(==|!=)\s+'([^']*)'$")
_NUM_CLAUSE_RE = re.compile(r"^([A-Za-z0-9_]+)\s+(<=|>=|<|>)\s+([-+0-9.eE]+)$")


def evaluate_slice_predicate(df: pd.DataFrame, predicate: str) -> pd.Series:
    """Evaluate an AND-joined root-cause predicate string against a DataFrame."""
    cleaned = predicate.strip()
    if not cleaned:
        raise ValueError("Slice predicate must not be empty")

    mask = pd.Series(True, index=df.index, dtype=bool)
    for raw_clause in cleaned.split(" AND "):
        clause = raw_clause.strip()
        m_cat = _CAT_CLAUSE_RE.fullmatch(clause)
        if m_cat:
            col, op, val = m_cat.groups()
            if col not in df.columns:
                raise KeyError(f"Column '{col}' referenced in predicate not found in DataFrame")
            series = (
                df[col]
                .where(~df[col].isna(), "__MISSING__")
                .astype(str)
                .str.strip()
                .replace("", "__MISSING__")
            )
            mask &= (series == val) if op == "==" else (series != val)
            continue

        m_num = _NUM_CLAUSE_RE.fullmatch(clause)
        if m_num:
            col, op, val_str = m_num.groups()
            if col not in df.columns:
                raise KeyError(f"Column '{col}' referenced in predicate not found in DataFrame")
            num_s = pd.to_numeric(df[col], errors="coerce")
            valid = num_s.dropna()
            fill_val = float(valid.median()) if not valid.empty else 0.0
            num_s = num_s.fillna(fill_val)
            bound = float(val_str)
            if op == "<=":
                mask &= num_s <= bound
            elif op == ">":
                mask &= num_s > bound
            elif op == ">=":
                mask &= num_s >= bound
            else:
                mask &= num_s < bound
            continue

        raise ValueError(f"Unparseable slice predicate clause: {clause!r}")

    return mask


def _wilson_interval(p_hat: float, n: int, confidence: float = 0.95) -> tuple[float, float]:
    """Compute Wilson score confidence interval bounds in [0.0, 1.0]."""
    if n <= 0:
        return 0.0, 0.0
    p_clamped = max(0.0, min(1.0, float(p_hat)))
    z = float(stats.norm.ppf(0.5 + confidence / 2.0))
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p_clamped + z2 / (2.0 * n)) / denom
    margin = (z * math.sqrt((p_clamped * (1.0 - p_clamped)) / n + z2 / (4.0 * n * n))) / denom
    return max(0.0, center - margin), min(1.0, center + margin)


def _estimate_oof_churn_probs(
    features_df: pd.DataFrame,
    y: np.ndarray,
    random_state: int = 42,
) -> np.ndarray:
    """Compute out-of-fold LogisticRegression churn probabilities with small-N fallback."""
    n_rows = len(features_df)
    if n_rows == 0:
        return np.array([], dtype=float)

    unique_classes, counts = np.unique(y, return_counts=True)
    if len(unique_classes) < 2 or n_rows < 20 or int(counts.min()) < 5:
        base_rate = float(np.mean(y)) if n_rows > 0 else 0.0
        return np.full(n_rows, max(0.0, min(1.0, base_rate)), dtype=float)

    num_cols = [
        c
        for c in features_df.columns
        if pd.api.types.is_numeric_dtype(features_df[c])
        and not pd.api.types.is_bool_dtype(features_df[c])
    ]
    cat_cols = [c for c in features_df.columns if c not in num_cols]

    transformers: list[tuple[str, Any, list[str]]] = []
    if num_cols:
        transformers.append(
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                num_cols,
            )
        )
    if cat_cols:
        transformers.append(
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("ohe", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                cat_cols,
            )
        )

    if not transformers:
        base_rate = float(np.mean(y))
        return np.full(n_rows, max(0.0, min(1.0, base_rate)), dtype=float)

    n_splits = min(5, int(counts.min()))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    oof_probs = np.zeros(n_rows, dtype=float)

    x_work = features_df.copy()
    for col in cat_cols:
        x_work[col] = x_work[col].where(~x_work[col].isna(), "__MISSING__").astype(str)

    for train_idx, val_idx in skf.split(x_work, y):
        pipe = Pipeline(
            steps=[
                ("prep", ColumnTransformer(transformers=transformers)),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=1000,
                        solver="lbfgs",
                        random_state=random_state,
                    ),
                ),
            ]
        )
        pipe.fit(x_work.iloc[train_idx], y[train_idx])
        probs = pipe.predict_proba(x_work.iloc[val_idx])[:, 1]
        oof_probs[val_idx] = np.clip(probs, 0.0, 1.0)

    return oof_probs


def _summarize_risk_mask(
    slice_id: str,
    table_name: str,
    predicate: str,
    mask: np.ndarray,
    probs: np.ndarray,
    ltv: np.ndarray,
    confidence: float,
) -> RevenueAtRiskItem:
    """Compute expected revenue-at-risk and Wilson CI bounds for a boolean customer mask."""
    n_affected = int(mask.sum())
    if n_affected == 0:
        return RevenueAtRiskItem(
            slice_id=slice_id,
            table_name=table_name,
            predicate=predicate,
            affected_customers=0,
            mean_churn_prob=0.0,
            mean_ltv_usd=0.0,
            expected_revenue_at_risk_usd=0.0,
            ci_low_usd=0.0,
            ci_high_usd=0.0,
            confidence_level=confidence,
            summary="No matching customers in slice.",
        )

    sub_p = probs[mask]
    sub_ltv = np.maximum(0.0, ltv[mask])
    total_ltv = float(np.sum(sub_ltv))
    expected_usd = float(np.sum(sub_p * sub_ltv))
    mean_p = float(np.mean(sub_p))
    mean_ltv = float(np.mean(sub_ltv))

    p_eff = (expected_usd / total_ltv) if total_ltv > 0.0 else mean_p
    p_low, p_high = _wilson_interval(p_eff, n_affected, confidence=confidence)
    ci_low_usd = min(expected_usd, round(p_low * total_ltv, 2))
    ci_high_usd = max(expected_usd, round(p_high * total_ltv, 2))
    expected_rounded = round(expected_usd, 2)

    return RevenueAtRiskItem(
        slice_id=slice_id,
        table_name=table_name,
        predicate=predicate,
        affected_customers=n_affected,
        mean_churn_prob=round(mean_p, 4),
        mean_ltv_usd=round(mean_ltv, 2),
        expected_revenue_at_risk_usd=expected_rounded,
        ci_low_usd=round(ci_low_usd, 2),
        ci_high_usd=round(ci_high_usd, 2),
        confidence_level=confidence,
        summary=(
            f"{n_affected:,} customers | mean_churn_prob={mean_p:.2%} | "
            f"mean_clean_ltv=${mean_ltv:,.2f} | expected_at_risk=${expected_rounded:,.2f} "
            f"({int(confidence * 100)}% Wilson CI: [${ci_low_usd:,.2f}, ${ci_high_usd:,.2f}])"
        ),
    )


def compute_revenue_at_risk(
    tables: dict[str, pd.DataFrame],
    root_cause_slices: list[RootCauseSlice] | None = None,
    random_state: int = 42,
    confidence: float = 0.95,
) -> tuple[list[RevenueAtRiskItem], float]:
    """Quantify expected churn revenue-at-risk using clean LTV (rev_adj_flg=='N') and OOF churn probs."""
    if not {"customers", "orders", "support_tickets", "web_events"}.issubset(tables.keys()):
        return [], 0.0

    customers_df = tables["customers"]
    if customers_df.empty:
        return [], 0.0

    customer_ids, x_c360 = _build_customer_360_features(tables)
    c360_enriched = x_c360.copy()
    cat_cols = [
        c
        for c in ("region", "age_band", "cust_tier_cd", "primary_channel", "chnl_src_id")
        if c in customers_df.columns
    ]
    cust_lookup = customers_df.set_index(customers_df["customer_id"].astype(str))
    aligned_cust = cust_lookup.reindex(customer_ids.to_list())
    aligned_cust.index = x_c360.index

    for col in cat_cols:
        if col in {"cust_tier_cd", "chnl_src_id"}:
            c360_enriched[col] = aligned_cust[col].astype(str)
        else:
            c360_enriched[col] = aligned_cust[col]

    y = pd.to_numeric(aligned_cust["churned"], errors="coerce").fillna(0).to_numpy(dtype=int)
    oof_probs = _estimate_oof_churn_probs(c360_enriched, y, random_state=random_state)
    ltv_arr = pd.to_numeric(c360_enriched["net_lifetime_spend_usd"], errors="coerce").fillna(0.0).to_numpy(dtype=float)

    items: list[RevenueAtRiskItem] = []
    union_mask = np.zeros(len(c360_enriched), dtype=bool)
    orders_df = tables["orders"]

    for sl in root_cause_slices or []:
        cust_mask: np.ndarray | None = None
        if sl.table_name == "customers":
            try:
                series_mask = evaluate_slice_predicate(c360_enriched, sl.predicate)
                cust_mask = series_mask.to_numpy(dtype=bool)
            except (KeyError, ValueError):
                cust_mask = None
        elif sl.table_name == "orders" and not orders_df.empty and "customer_id" in orders_df.columns:
            try:
                ord_mask = evaluate_slice_predicate(orders_df, sl.predicate)
                flagged_custs = set(orders_df.loc[ord_mask, "customer_id"].astype(str))
                cust_mask = customer_ids.isin(flagged_custs).to_numpy(dtype=bool)
            except (KeyError, ValueError):
                cust_mask = None

        if cust_mask is None or not cust_mask.any():
            continue

        union_mask |= cust_mask
        items.append(
            _summarize_risk_mask(
                slice_id=sl.slice_id,
                table_name=sl.table_name,
                predicate=sl.predicate,
                mask=cust_mask,
                probs=oof_probs,
                ltv=ltv_arr,
                confidence=confidence,
            )
        )

    high_prob_mask = oof_probs >= 0.5
    if union_mask.any():
        dedup_mask = union_mask | high_prob_mask
        dedup_pred = "UNION(evaluated_root_cause_slices) OR oof_churn_prob >= 0.50"
    else:
        dedup_mask = high_prob_mask if high_prob_mask.any() else np.ones(len(c360_enriched), dtype=bool)
        dedup_pred = (
            "oof_churn_prob >= 0.50" if high_prob_mask.any() else "ALL_CUSTOMERS_FALLBACK"
        )

    total_item = _summarize_risk_mask(
        slice_id="TOTAL_HIGH_RISK_CUSTOMERS",
        table_name="customers",
        predicate=dedup_pred,
        mask=dedup_mask,
        probs=oof_probs,
        ltv=ltv_arr,
        confidence=confidence,
    )
    items.append(total_item)
    return items, float(total_item.expected_revenue_at_risk_usd)


def compute_cohort_retention(
    tables: dict[str, pd.DataFrame],
    max_cohorts: int = 12,
) -> list[CohortRetentionCell]:
    """Compute monthly signup_month x months_since_signup retention and clean net revenue."""
    customers = tables.get("customers")
    orders = tables.get("orders")
    if customers is None or orders is None or customers.empty or orders.empty:
        return []

    cust_work = customers[["customer_id", "signup_date"]].copy()
    cust_work["signup_dt"] = pd.to_datetime(cust_work["signup_date"], errors="coerce")
    cust_work = cust_work.dropna(subset=["signup_dt"])
    if cust_work.empty:
        return []

    cust_work["signup_period"] = cust_work["signup_dt"].dt.to_period("M")
    cust_work["signup_month"] = cust_work["signup_period"].astype(str)
    all_cohorts = sorted(cust_work["signup_month"].unique())
    selected_cohorts = set(all_cohorts[-max_cohorts:])
    cust_work = cust_work.loc[cust_work["signup_month"].isin(selected_cohorts)].copy()

    cohort_sizes = cust_work.groupby("signup_month")["customer_id"].nunique().to_dict()

    ord_work = orders[["customer_id", "order_date", "net_amount_usd", "rev_adj_flg"]].copy()
    ord_work["order_dt"] = pd.to_datetime(ord_work["order_date"], errors="coerce")
    ord_work = ord_work.dropna(subset=["order_dt"])
    if ord_work.empty:
        return []

    ord_work["order_period"] = ord_work["order_dt"].dt.to_period("M")
    ord_work["clean_net_usd"] = np.where(
        (ord_work["rev_adj_flg"].astype(str) == "N")
        & (pd.to_numeric(ord_work["net_amount_usd"], errors="coerce").fillna(0.0) > 0),
        pd.to_numeric(ord_work["net_amount_usd"], errors="coerce").fillna(0.0),
        0.0,
    )

    joined = ord_work.merge(
        cust_work[["customer_id", "signup_period", "signup_month"]],
        on="customer_id",
        how="inner",
    )
    if joined.empty:
        return []

    joined["months_since_signup"] = (
        (joined["order_period"].dt.year - joined["signup_period"].dt.year) * 12
        + (joined["order_period"].dt.month - joined["signup_period"].dt.month)
    )
    joined = joined.loc[joined["months_since_signup"] >= 0]
    if joined.empty:
        return []

    grouped = (
        joined.groupby(["signup_month", "months_since_signup"], as_index=False)
        .agg(
            active_customers=("customer_id", "nunique"),
            net_revenue_usd=("clean_net_usd", "sum"),
        )
        .sort_values(["signup_month", "months_since_signup"])
    )

    cells: list[CohortRetentionCell] = []
    for _, row in grouped.iterrows():
        s_month = str(row["signup_month"])
        c_size = int(cohort_sizes.get(s_month, 0))
        if c_size <= 0:
            continue
        active = min(c_size, int(row["active_customers"]))
        cells.append(
            CohortRetentionCell(
                signup_month=s_month,
                months_since_signup=int(row["months_since_signup"]),
                cohort_size=c_size,
                active_customers=active,
                retention_rate=round(active / c_size, 6),
                net_revenue_usd=round(max(0.0, float(row["net_revenue_usd"])), 2),
            )
        )
    return cells


def compute_causal_campaign_uplift(
    tables: dict[str, pd.DataFrame],
) -> list[CampaignUpliftEstimate]:
    """Estimate stratified retention ATE per campaign controlling for cust_tier_cd & region."""
    customers = tables.get("customers")
    campaigns = tables.get("marketing_campaigns")
    if customers is None or campaigns is None or customers.empty or campaigns.empty:
        return []

    cust = customers.copy()
    cust["camp_norm"] = (
        cust["last_campaign_id"]
        .where(~cust["last_campaign_id"].isna(), "")
        .astype(str)
        .str.strip()
    )
    cust["churn_num"] = pd.to_numeric(cust["churned"], errors="coerce")
    cust = cust.dropna(subset=["churn_num"]).copy()
    if cust.empty:
        return []
    cust["churn_num"] = cust["churn_num"].astype(float)
    cust["tier_str"] = cust["cust_tier_cd"].astype(str).str.strip()
    cust["region_str"] = cust["region"].astype(str).str.strip()

    unexposed_mask = cust["camp_norm"].isin({"", "NONE", "None", "nan"})
    has_unexposed = int(unexposed_mask.sum()) >= 10

    estimates: list[CampaignUpliftEstimate] = []
    for _, camp_row in campaigns.iterrows():
        cid = str(camp_row["campaign_id"]).strip()
        cname = str(camp_row.get("campaign_name", cid)).strip()
        treated_df = cust.loc[cust["camp_norm"] == cid]
        control_df = cust.loc[unexposed_mask] if has_unexposed else cust.loc[cust["camp_norm"] != cid]

        n_t = int(len(treated_df))
        n_c = int(len(control_df))
        if n_t == 0 or n_c == 0:
            continue

        t_churn = float(treated_df["churn_num"].mean())
        c_churn = float(control_df["churn_num"].mean())
        naive_ate_pp = (c_churn - t_churn) * 100.0

        combined = pd.concat(
            [
                treated_df.assign(_treated=1),
                control_df.assign(_treated=0),
            ],
            ignore_index=True,
        )

        strata_tau: list[float] = []
        strata_var: list[float] = []
        strata_weight: list[float] = []

        for _, grp in combined.groupby(["tier_str", "region_str"]):
            g_t = grp.loc[grp["_treated"] == 1, "churn_num"].to_numpy(dtype=float)
            g_c = grp.loc[grp["_treated"] == 0, "churn_num"].to_numpy(dtype=float)
            nt_s, nc_s = len(g_t), len(g_c)
            if nt_s == 0 or nc_s == 0:
                continue
            pt_s = float(np.mean(g_t))
            pc_s = float(np.mean(g_c))
            # Retention uplift = -(treated_churn - control_churn)
            tau_s = pc_s - pt_s
            var_t = (pt_s * (1.0 - pt_s)) / max(1, nt_s)
            var_c = (pc_s * (1.0 - pc_s)) / max(1, nc_s)
            if var_t == 0.0 and nt_s > 0:
                p_lap = (float(np.sum(g_t)) + 0.5) / (nt_s + 1.0)
                var_t = (p_lap * (1.0 - p_lap)) / nt_s
            if var_c == 0.0 and nc_s > 0:
                p_lap = (float(np.sum(g_c)) + 0.5) / (nc_s + 1.0)
                var_c = (p_lap * (1.0 - p_lap)) / nc_s

            strata_tau.append(tau_s)
            strata_var.append(var_t + var_c)
            strata_weight.append(float(nt_s + nc_s))

        if not strata_weight:
            strat_ate_pp = naive_ate_pp
            se_pp = 0.0
            ci_low_pp = strat_ate_pp
            ci_high_pp = strat_ate_pp
            p_val = 1.0
        else:
            total_w = float(sum(strata_weight))
            weights = [w / total_w for w in strata_weight]
            strat_ate = sum(w * tau for w, tau in zip(weights, strata_tau))
            var_strat = sum((w * w) * v for w, v in zip(weights, strata_var))
            se = math.sqrt(max(0.0, var_strat))
            strat_ate_pp = strat_ate * 100.0
            se_pp = se * 100.0
            z_crit = 1.959963984540054
            ci_low_pp = strat_ate_pp - z_crit * se_pp
            ci_high_pp = strat_ate_pp + z_crit * se_pp
            if se > 1e-12:
                z_stat = abs(strat_ate) / se
                p_val = float(2.0 * stats.norm.sf(z_stat))
            else:
                p_val = 1.0

        p_val = round(max(0.0, min(1.0, p_val)), 8)
        bias_pp = naive_ate_pp - strat_ate_pp
        sig = p_val < 0.05
        direction = "reduces churn" if strat_ate_pp > 0 else "is associated with higher churn"
        estimates.append(
            CampaignUpliftEstimate(
                campaign_id=cid,
                campaign_name=cname,
                treated_n=n_t,
                control_n=n_c,
                treated_churn_rate=round(t_churn, 6),
                control_churn_rate=round(c_churn, 6),
                naive_ate_pp=round(naive_ate_pp, 4),
                stratified_ate_pp=round(strat_ate_pp, 4),
                selection_bias_pp=round(bias_pp, 4),
                ci_low_pp=round(ci_low_pp, 4),
                ci_high_pp=round(ci_high_pp, 4),
                p_value=p_val,
                significant=sig,
                strata_used=["cust_tier_cd", "region"],
                interpretation=(
                    f"Campaign {cid} ({cname}) {direction} by {abs(strat_ate_pp):.2f} pp "
                    f"after stratifying on cust_tier_cd & region (naive={naive_ate_pp:+.2f} pp, "
                    f"selection_bias={bias_pp:+.2f} pp, p={p_val:.4g})."
                ),
            )
        )

    estimates.sort(key=lambda e: abs(e.stratified_ate_pp), reverse=True)
    return estimates
