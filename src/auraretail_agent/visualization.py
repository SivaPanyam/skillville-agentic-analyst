"""Headless Matplotlib visualization generators for AuraRetail audit artifacts."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from auraretail_agent.schemas import AnomalyFinding, HypothesisTestResult


def render_anomaly_summary_chart(
    orders_df: pd.DataFrame,
    tickets_df: pd.DataFrame,
    anomalies: list[AnomalyFinding],
    output_path: Path,
) -> Path:
    """Render a 2-panel anomaly summary PNG for order net amounts and ticket resolution hours."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("AuraRetail Anomaly Detection Summary", fontsize=13, fontweight="bold")

    # Left panel: orders.net_amount_usd distribution (clipped for readability, annotated with outlier counts)
    net_amt = pd.to_numeric(orders_df["net_amount_usd"], errors="coerce").dropna()
    neg_count = int((net_amt < 0).sum())
    tukey_finding = next((a for a in anomalies if a.finding_id == "ANOM-ORD-TUKEY"), None)
    modz_finding = next((a for a in anomalies if a.finding_id == "ANOM-ORD-MODZ"), None)

    clipped = net_amt.clip(lower=-500, upper=float(np.percentile(net_amt, 99.5)) if len(net_amt) else 2000)
    axes[0].hist(clipped, bins=40, color="#2563EB", alpha=0.85, edgecolor="white")
    axes[0].axvline(0.0, color="#DC2626", linestyle="--", linewidth=1.4, label=f"Zero line (neg={neg_count})")
    if tukey_finding and "upper_fence" in tukey_finding.details:
        uf = float(tukey_finding.details["upper_fence"])
        if uf <= float(clipped.max()):
            axes[0].axvline(uf, color="#D97706", linestyle=":", linewidth=1.5, label=f"Tukey upper ({uf:.0f})")
    axes[0].set_title(
        f"Orders Net Amount (Mod-Z={modz_finding.anomaly_count if modz_finding else 0}, "
        f"Tukey={tukey_finding.anomaly_count if tukey_finding else 0})"
    )
    axes[0].set_xlabel("net_amount_usd (clipped at 99.5th pct)")
    axes[0].set_ylabel("Order count")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.25)

    # Right panel: support_tickets.resolution_hours
    res_hrs = pd.to_numeric(tickets_df["resolution_hours"], errors="coerce").dropna()
    tkt_finding = next((a for a in anomalies if a.finding_id == "ANOM-TKT-MODZ"), None)
    axes[1].hist(res_hrs, bins=35, color="#059669", alpha=0.85, edgecolor="white")
    if len(res_hrs):
        med = float(res_hrs.median())
        axes[1].axvline(med, color="#111827", linestyle="--", linewidth=1.3, label=f"Median ({med:.1f}h)")
    axes[1].set_title(
        f"Ticket Resolution Hours (Mod-Z anomalies={tkt_finding.anomaly_count if tkt_finding else 0})"
    )
    axes[1].set_xlabel("resolution_hours")
    axes[1].set_ylabel("Ticket count")
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def render_churn_drivers_chart(
    features_df: pd.DataFrame,
    campaign_df: pd.DataFrame,
    hypothesis_tests: list[HypothesisTestResult],
    output_path: Path,
) -> Path:
    """Render a 2-panel churn drivers chart comparing recency/returns and campaign churn rates."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("AuraRetail Churn Drivers & Hypothesis Evidence", fontsize=13, fontweight="bold")

    # Left panel: Normalized mean comparison (Retained vs Churned) across key drivers
    metrics = [
        ("recency_days", "Recency (days)"),
        ("return_rate", "Return rate"),
        ("escalated_tickets", "Escalated tickets"),
        ("avg_csat_score", "Avg CSAT"),
    ]
    retained = features_df[features_df["churned"] == 0]
    churned = features_df[features_df["churned"] == 1]

    labels = [lbl for _, lbl in metrics]
    ret_means = [float(retained[col].mean()) if len(retained) else 0.0 for col, _ in metrics]
    chu_means = [float(churned[col].mean()) if len(churned) else 0.0 for col, _ in metrics]

    # Express churned relative to retained (= 1.0 baseline) so disparate units share one axis
    ret_rel = [1.0 if r != 0 else 0.0 for r in ret_means]
    chu_rel = [c / r if r != 0 else 0.0 for c, r in zip(chu_means, ret_means)]

    x = np.arange(len(labels))
    width = 0.36
    axes[0].bar(x - width / 2, ret_rel, width, label="Retained (baseline=1.0)", color="#3B82F6")
    axes[0].bar(x + width / 2, chu_rel, width, label="Churned (ratio vs Retained)", color="#EF4444")
    axes[0].axhline(1.0, color="#6B7280", linestyle="--", linewidth=1.0)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=15, ha="right")
    axes[0].set_ylabel("Relative level (Retained = 1.0)")
    axes[0].set_title("Key Behavioral Drivers (Churned vs Retained)")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.25)

    # Right panel: Churn rate by campaign_id
    camp_stats = (
        campaign_df.groupby("campaign_id", as_index=False)
        .agg(churn_rate=("churned", "mean"), n=("churned", "count"))
        .sort_values("churn_rate", ascending=True)
    )
    h4 = next((h for h in hypothesis_tests if h.hypothesis_id == "H4_CAMPAIGN_CHURN_ASSOCIATION"), None)
    p_label = f"adj_p={h4.adjusted_p_value:.4g}" if h4 else ""

    bars = axes[1].barh(camp_stats["campaign_id"], camp_stats["churn_rate"] * 100.0, color="#0D9488", alpha=0.88)
    for bar, n_val in zip(bars, camp_stats["n"]):
        axes[1].text(
            bar.get_width() + 0.4,
            bar.get_y() + bar.get_height() / 2.0,
            f"{bar.get_width():.1f}% (n={n_val})",
            va="center",
            fontsize=8,
        )
    axes[1].set_xlabel("Churn rate (%)")
    axes[1].set_title(f"Churn Rate by Last Campaign ({p_label})")
    axes[1].set_xlim(0, max(35.0, float(camp_stats["churn_rate"].max() * 100.0 + 10.0)) if len(camp_stats) else 35.0)
    axes[1].grid(axis="x", alpha=0.25)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path
