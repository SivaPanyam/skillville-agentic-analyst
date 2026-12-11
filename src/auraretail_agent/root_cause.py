"""Decision-tree root-cause slice attribution with Fisher exact & Holm-Bonferroni testing."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from auraretail_agent.auditor import _build_customer_360_features, _modified_z_mask
from auraretail_agent.hypothesis_engine import _holm_bonferroni
from auraretail_agent.schemas import RootCauseSlice


def _prepare_tree_features(
    df: pd.DataFrame,
    feature_columns: list[str],
) -> tuple[pd.DataFrame, dict[str, tuple[str, str, str | None]]]:
    """Encode numeric and categorical features while tracking provenance for predicates.

    Returns (encoded_df, provenance_map) where provenance_map maps encoded column name ->
    (orig_col, kind ['numeric' | 'onehot'], category_value_or_None).
    """
    encoded_cols: dict[str, pd.Series] = {}
    provenance: dict[str, tuple[str, str, str | None]] = {}

    for col in feature_columns:
        if col not in df.columns:
            continue
        series = df[col]
        if series.nunique(dropna=False) <= 1:
            continue

        is_bool = pd.api.types.is_bool_dtype(series)
        is_num = pd.api.types.is_numeric_dtype(series) and not is_bool
        if is_num:
            numeric = pd.to_numeric(series, errors="coerce")
            valid = numeric.dropna()
            if valid.empty or valid.nunique() <= 1:
                continue
            med = float(valid.median())
            encoded_cols[col] = numeric.fillna(med).astype(float)
            provenance[col] = (col, "numeric", None)
        else:
            as_str = series.where(~series.isna(), "__MISSING__").astype(str).str.strip()
            as_str = as_str.replace("", "__MISSING__")
            top_cats = as_str.value_counts().head(15).index.tolist()
            if len(top_cats) <= 1:
                continue
            for cat in top_cats:
                enc_name = f"{col}__eq__{cat}"
                encoded_cols[enc_name] = (as_str == cat).astype(float)
                provenance[enc_name] = (col, "onehot", cat)

    if not encoded_cols:
        return pd.DataFrame(index=df.index), {}
    return pd.DataFrame(encoded_cols, index=df.index), provenance


def _build_raw_condition(
    enc_col: str,
    threshold: float,
    is_left: bool,
    provenance: dict[str, tuple[str, str, str | None]],
) -> tuple[str, str, str, float | str]:
    """Record an unrounded tree split condition as (orig_col, kind, op, val)."""
    orig_col, kind, cat_val = provenance[enc_col]
    if kind == "onehot":
        op = "!=" if is_left else "=="
        return (orig_col, "onehot", op, "" if cat_val is None else cat_val)
    op = "<=" if is_left else ">"
    return (orig_col, "numeric", op, float(threshold))


def _simplify_path_conditions(
    conditions: list[tuple[str, str, str, Any]],
) -> list[str]:
    """Simplify raw path conditions by tightening numeric bounds and pruning redundant one-hot clauses."""
    numeric_lower: dict[str, float] = {}
    numeric_upper: dict[str, float] = {}
    onehot_eq_cols: set[str] = set()

    for orig_col, kind, op, val in conditions:
        if kind == "numeric":
            num_val = float(val)
            if op == ">":
                prev = numeric_lower.get(orig_col, -math.inf)
                numeric_lower[orig_col] = max(prev, num_val)
            elif op == "<=":
                prev = numeric_upper.get(orig_col, math.inf)
                numeric_upper[orig_col] = min(prev, num_val)
        elif kind == "onehot" and op == "==":
            onehot_eq_cols.add(orig_col)

    clauses: list[str] = []
    emitted_numeric: set[tuple[str, str]] = set()
    emitted_onehot: set[tuple[str, str, str]] = set()

    for orig_col, kind, op, val in conditions:
        if kind == "numeric":
            if op == ">":
                key = (orig_col, ">")
                if key in emitted_numeric:
                    continue
                emitted_numeric.add(key)
                clauses.append(f"{orig_col} > {numeric_lower[orig_col]:.3g}")
            elif op == "<=":
                key = (orig_col, "<=")
                if key in emitted_numeric:
                    continue
                emitted_numeric.add(key)
                clauses.append(f"{orig_col} <= {numeric_upper[orig_col]:.3g}")
        elif kind == "onehot":
            if op == "!=" and orig_col in onehot_eq_cols:
                continue
            val_str = str(val)
            oh_key = (orig_col, op, val_str)
            if oh_key in emitted_onehot:
                continue
            emitted_onehot.add(oh_key)
            clauses.append(f"{orig_col} {op} '{val_str}'")

    return clauses


def discover_root_cause_slices(
    df: pd.DataFrame,
    anomaly_mask: pd.Series,
    feature_columns: list[str],
    table_name: str,
    anomaly_scope: str,
    max_depth: int = 3,
    min_samples_leaf: int | None = None,
    top_k: int = 5,
    random_state: int = 42,
) -> list[RootCauseSlice]:
    """Discover enriched anomaly subgroups using an entropy decision tree + Fisher exact test."""
    n_total = int(len(df))
    if n_total < 4:
        return []

    y_bool = anomaly_mask.reindex(df.index, fill_value=False).fillna(False).astype(bool)
    total_anomalies = int(y_bool.sum())
    if total_anomalies == 0 or total_anomalies == n_total:
        return []

    global_rate = total_anomalies / n_total
    if global_rate <= 0.0:
        return []

    x_encoded, provenance = _prepare_tree_features(df, feature_columns)
    if x_encoded.empty:
        return []

    min_leaf = (
        min_samples_leaf
        if min_samples_leaf is not None
        else max(2, min(20, int(0.02 * n_total)))
    )
    min_leaf = min(min_leaf, max(2, n_total // 4))

    clf = DecisionTreeClassifier(
        criterion="entropy",
        class_weight="balanced",
        max_depth=max_depth,
        min_samples_leaf=min_leaf,
        random_state=random_state,
    )
    clf.fit(x_encoded, y_bool.astype(int))

    tree = clf.tree_
    if tree.node_count <= 1:
        return []

    leaf_assignments = clf.apply(x_encoded)
    feature_names = list(x_encoded.columns)

    # Walk tree to collect raw unrounded leaf paths
    leaf_paths: list[tuple[int, list[tuple[str, str, str, float | str]]]] = []

    def _walk(node_id: int, raw_conds: list[tuple[str, str, str, float | str]]) -> None:
        left = int(tree.children_left[node_id])
        right = int(tree.children_right[node_id])
        if left == -1 and right == -1:
            leaf_paths.append((node_id, raw_conds))
            return
        feat_idx = int(tree.feature[node_id])
        thresh = float(tree.threshold[node_id])
        enc_col = feature_names[feat_idx]
        left_cond = _build_raw_condition(enc_col, thresh, is_left=True, provenance=provenance)
        right_cond = _build_raw_condition(enc_col, thresh, is_left=False, provenance=provenance)
        _walk(left, [*raw_conds, left_cond])
        _walk(right, [*raw_conds, right_cond])

    _walk(0, [])

    candidates: list[dict[str, Any]] = []
    seen_predicates: set[str] = set()
    y_arr = y_bool.to_numpy(dtype=bool)

    for leaf_id, raw_conds in leaf_paths:
        if not raw_conds:
            continue
        simplified_clauses = _simplify_path_conditions(raw_conds)
        if not simplified_clauses:
            continue
        predicate = " AND ".join(simplified_clauses)
        if predicate in seen_predicates:
            continue

        in_slice = leaf_assignments == leaf_id
        slice_size = int(in_slice.sum())
        if slice_size == 0 or slice_size == n_total:
            continue

        slice_anom = int(y_arr[in_slice].sum())
        if slice_anom == 0:
            continue

        slice_rate = slice_anom / slice_size
        lift = slice_rate / global_rate
        if lift <= 1.0:
            continue

        seen_predicates.add(predicate)
        non_slice_anom = total_anomalies - slice_anom
        non_slice_norm = (n_total - slice_size) - non_slice_anom
        contingency = [
            [slice_anom, slice_size - slice_anom],
            [non_slice_anom, non_slice_norm],
        ]
        _, p_val = stats.fisher_exact(contingency, alternative="greater")
        candidates.append(
            {
                "predicate": predicate,
                "slice_size": slice_size,
                "anomaly_count": slice_anom,
                "slice_anomaly_rate_pct": round(slice_rate * 100.0, 4),
                "global_anomaly_rate_pct": round(global_rate * 100.0, 4),
                "lift": round(float(lift), 4),
                "p_value": float(p_val),
            }
        )

    if not candidates:
        return []

    adj_ps = _holm_bonferroni([c["p_value"] for c in candidates])
    slices: list[RootCauseSlice] = []
    for idx, (cand, adj_p) in enumerate(zip(candidates, adj_ps), start=1):
        sig = adj_p < 0.05
        slices.append(
            RootCauseSlice(
                slice_id=f"RCS-{table_name[:3].upper()}-{idx:03d}",
                table_name=table_name,
                anomaly_scope=anomaly_scope,
                predicate=cand["predicate"],
                slice_size=cand["slice_size"],
                anomaly_count=cand["anomaly_count"],
                slice_anomaly_rate_pct=cand["slice_anomaly_rate_pct"],
                global_anomaly_rate_pct=cand["global_anomaly_rate_pct"],
                lift=cand["lift"],
                p_value=round(cand["p_value"], 8),
                adjusted_p_value=adj_p,
                significant=sig,
                summary=(
                    f"{cand['predicate']} captures {cand['anomaly_count']}/{cand['slice_size']} "
                    f"anomalies ({cand['slice_anomaly_rate_pct']:.2f}% vs "
                    f"{cand['global_anomaly_rate_pct']:.2f}% baseline, {cand['lift']:.2f}x lift, "
                    f"adj_p={adj_p:.4g})."
                ),
            )
        )

    slices.sort(key=lambda s: (s.significant, s.lift, s.anomaly_count), reverse=True)
    return slices[:top_k]


def run_root_cause_attribution(
    tables: dict[str, pd.DataFrame],
    top_k: int = 6,
    random_state: int = 42,
) -> list[RootCauseSlice]:
    """Run decision-tree root-cause attribution across orders and Customer-360 anomalies."""
    all_slices: list[RootCauseSlice] = []

    # 1. Orders: union of Modified Z-score and Tukey 3.0*IQR on net_amount_usd
    # Explicitly exclude amount columns (gross/discount/net) to avoid tautological splits.
    orders = tables.get("orders")
    if orders is not None and len(orders) >= 4 and "net_amount_usd" in orders.columns:
        z_mask, _, _, _ = _modified_z_mask(orders["net_amount_usd"], threshold=3.5)
        net_num = pd.to_numeric(orders["net_amount_usd"], errors="coerce")
        valid_net = net_num.dropna()
        if not valid_net.empty:
            q1 = float(valid_net.quantile(0.25))
            q3 = float(valid_net.quantile(0.75))
            iqr = q3 - q1
            tukey_mask = (net_num < (q1 - 3.0 * iqr)) | (net_num > (q3 + 3.0 * iqr))
        else:
            tukey_mask = pd.Series(False, index=orders.index)

        ord_anom_mask = z_mask | tukey_mask.fillna(False)
        ord_features = [
            c
            for c in ("region", "product_category", "quantity", "rev_adj_flg", "order_channel")
            if c in orders.columns
        ]
        all_slices.extend(
            discover_root_cause_slices(
                df=orders,
                anomaly_mask=ord_anom_mask,
                feature_columns=ord_features,
                table_name="orders",
                anomaly_scope="net_amount_usd_outliers",
                max_depth=3,
                top_k=top_k,
                random_state=random_state,
            )
        )

    # 2. Customers: IsolationForest(contamination=0.02) strictly excluding customer_id & churned
    if {"customers", "orders", "support_tickets", "web_events"}.issubset(tables.keys()):
        customer_ids, x_c360 = _build_customer_360_features(tables)
        if len(x_c360) >= 10:
            iso_pipe = Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                    ("model", IsolationForest(contamination=0.02, random_state=random_state)),
                ]
            )
            preds = iso_pipe.fit_predict(x_c360)
            iso_mask = pd.Series(preds == -1, index=x_c360.index)

            customers_df = tables["customers"]
            cat_cols = [
                c
                for c in ("region", "age_band", "cust_tier_cd", "primary_channel", "chnl_src_id")
                if c in customers_df.columns
            ]
            # Align by customer_id without leaking customer_id or churned into features
            c360_enriched = x_c360.copy()
            if cat_cols:
                cat_lookup = customers_df.set_index(customers_df["customer_id"].astype(str))[cat_cols]
                aligned_cats = cat_lookup.reindex(customer_ids.to_list())
                aligned_cats.index = x_c360.index
                for col in cat_cols:
                    if col in {"cust_tier_cd", "chnl_src_id"}:
                        c360_enriched[col] = aligned_cats[col].astype(str)
                    else:
                        c360_enriched[col] = aligned_cats[col]

            safe_features = [c for c in c360_enriched.columns if c not in {"customer_id", "churned"}]
            assert "customer_id" not in safe_features and "churned" not in safe_features

            all_slices.extend(
                discover_root_cause_slices(
                    df=c360_enriched,
                    anomaly_mask=iso_mask,
                    feature_columns=safe_features,
                    table_name="customers",
                    anomaly_scope="customer_360_isolation_forest",
                    max_depth=3,
                    top_k=top_k,
                    random_state=random_state,
                )
            )

    all_slices.sort(key=lambda s: (s.significant, s.lift, s.anomaly_count), reverse=True)
    selected = all_slices[:top_k]
    return [
        s.model_copy(update={"slice_id": f"RCS-{idx:03d}"})
        for idx, s in enumerate(selected, start=1)
    ]
