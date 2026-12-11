"""Headless Matplotlib visualization generators for AuraRetail audit artifacts."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from auraretail_agent.schemas import (
    AnomalyFinding,
    DriftMetric,
    HypothesisTestResult,
    RootCauseSlice,
    SQLGuardrailSummary,
    SemanticCatalogSummary,
)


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


def render_root_cause_and_drift_chart(
    root_cause_slices: list[RootCauseSlice],
    drift_metrics: list[DriftMetric],
    semantic_summary: SemanticCatalogSummary | None,
    guardrail_summary: SQLGuardrailSummary | None,
    output_path: Path,
) -> Path:
    """Render a 2x2 summary PNG for root-cause lift, PSI drift, semantic PII, and SQL guardrails."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle(
        "AuraRetail Root-Cause Attribution, Drift, Semantic Governance & SQL Guardrails",
        fontsize=13,
        fontweight="bold",
    )

    # Panel 1 (Top-Left): Root Cause Lift
    ax_rc = axes[0, 0]
    if root_cause_slices:
        top_rc = list(reversed(root_cause_slices[:6]))
        rc_labels = [
            (s.predicate[:38] + "..." if len(s.predicate) > 41 else s.predicate) for s in top_rc
        ]
        lifts = [float(s.lift) for s in top_rc]
        colors = ["#DC2626" if s.significant else "#9CA3AF" for s in top_rc]
        bars = ax_rc.barh(rc_labels, lifts, color=colors, alpha=0.88)
        ax_rc.axvline(1.0, color="#111827", linestyle="--", linewidth=1.1, label="Baseline (1.0x)")
        max_lift = max(lifts) if lifts else 2.0
        for bar, s in zip(bars, top_rc):
            ax_rc.text(
                bar.get_width() + max_lift * 0.02,
                bar.get_y() + bar.get_height() / 2.0,
                f"{s.lift:.2f}x (n={s.anomaly_count})",
                va="center",
                fontsize=8,
            )
        ax_rc.set_xlim(0, max_lift * 1.28)
        ax_rc.legend(fontsize=8)
    else:
        ax_rc.text(0.5, 0.5, "No enriched root-cause slices", ha="center", va="center", transform=ax_rc.transAxes)
    ax_rc.set_title("Root-Cause Anomaly Attribution (Lift Ratio)")
    ax_rc.set_xlabel("Lift vs global anomaly rate")
    ax_rc.grid(axis="x", alpha=0.25)

    # Panel 2 (Top-Right): Feature Drift PSI
    ax_dr = axes[0, 1]
    if drift_metrics:
        top_drift = list(reversed(sorted(drift_metrics, key=lambda d: d.psi, reverse=True)[:8]))
        dr_labels = [f"{d.table_name}.{d.column_name}" for d in top_drift]
        psis = [float(d.psi) for d in top_drift]
        sev_colors = {"CRITICAL": "#DC2626", "WARNING": "#D97706", "INFO": "#2563EB"}
        colors = [sev_colors.get(d.severity, "#2563EB") for d in top_drift]
        bars = ax_dr.barh(dr_labels, psis, color=colors, alpha=0.88)
        ax_dr.axvline(0.10, color="#D97706", linestyle="--", linewidth=1.1, label="Moderate (0.10)")
        ax_dr.axvline(0.25, color="#DC2626", linestyle=":", linewidth=1.3, label="Significant (0.25)")
        max_psi = max(psis + [0.30])
        for bar, d in zip(bars, top_drift):
            ax_dr.text(
                bar.get_width() + max_psi * 0.02,
                bar.get_y() + bar.get_height() / 2.0,
                f"{d.psi:.4f}",
                va="center",
                fontsize=8,
            )
        ax_dr.set_xlim(0, max_psi * 1.22)
        ax_dr.legend(fontsize=8)
    else:
        ax_dr.text(0.5, 0.5, "No drift metrics computed", ha="center", va="center", transform=ax_dr.transAxes)
    ax_dr.set_title("Temporal Feature Drift (Top PSI Features)")
    ax_dr.set_xlabel("Population Stability Index (PSI)")
    ax_dr.grid(axis="x", alpha=0.25)

    # Panel 3 (Bottom-Left): Semantic PII Breakdown
    ax_pii = axes[1, 0]
    levels = ["NONE", "LOW", "MODERATE", "HIGH"]
    pii_map = semantic_summary.pii_breakdown if semantic_summary else {}
    counts = [int(pii_map.get(lvl, 0)) for lvl in levels]
    pii_colors = ["#10B981", "#3B82F6", "#F59E0B", "#EF4444"]
    bars = ax_pii.bar(levels, counts, color=pii_colors, alpha=0.88)
    max_cnt = max(counts + [1])
    for bar, cnt in zip(bars, counts):
        ax_pii.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + max_cnt * 0.02,
            str(cnt),
            ha="center",
            va="bottom",
            fontsize=9,
        )
    resolved = semantic_summary.cryptic_columns_resolved if semantic_summary else 0
    ax_pii.set_ylim(0, max_cnt * 1.18)
    ax_pii.set_title(f"Semantic Catalog PII Breakdown (Cryptic Resolved={resolved})")
    ax_pii.set_ylabel("Column count")
    ax_pii.grid(axis="y", alpha=0.25)

    # Panel 4 (Bottom-Right): SQL Guardrail Byte Budget
    ax_sq = axes[1, 1]
    if guardrail_summary and guardrail_summary.events:
        evts = guardrail_summary.events[-8:]
        q_labels = [f"{e.query_name} ({e.guardrail_status})" for e in evts]
        kb_vals = [e.estimated_bytes / 1024.0 for e in evts]
        q_colors = ["#059669" if e.guardrail_status == "allowed" else "#DC2626" for e in evts]
        bars = ax_sq.barh(q_labels, kb_vals, color=q_colors, alpha=0.88)
        max_kb = max(kb_vals + [10.0])
        for bar, kb in zip(bars, kb_vals):
            ax_sq.text(
                bar.get_width() + max_kb * 0.02,
                bar.get_y() + bar.get_height() / 2.0,
                f"{kb:,.1f} KB",
                va="center",
                fontsize=8,
            )
        budget_mb = guardrail_summary.max_bytes_billed / (1024.0 * 1024.0)
        ax_sq.set_xlim(0, max_kb * 1.25)
        ax_sq.set_title(
            f"SQL Guardrail Scan Cost (Budget={budget_mb:.0f} MB, "
            f"Allowed={guardrail_summary.allowed_count}, Blocked={guardrail_summary.blocked_count})"
        )
    else:
        ax_sq.text(0.5, 0.5, "No SQL guardrail events recorded", ha="center", va="center", transform=ax_sq.transAxes)
        ax_sq.set_title("SQL Guardrail Byte Budget")
    ax_sq.set_xlabel("Estimated scan (KB)")
    ax_sq.grid(axis="x", alpha=0.25)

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


def render_root_cause_and_drift_chart(
    root_cause_slices: list[RootCauseSlice],
    drift_metrics: list[DriftMetric],
    semantic_summary: SemanticCatalogSummary | None,
    guardrail_summary: SQLGuardrailSummary | None,
    output_path: Path,
) -> Path:
    """Render a 2x2 summary PNG for root-cause lift, PSI drift, semantic PII, and SQL guardrails."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle(
        "AuraRetail Root-Cause Attribution, Drift, Semantic Governance & SQL Guardrails",
        fontsize=13,
        fontweight="bold",
    )

    # Panel 1 (Top-Left): Root Cause Lift
    ax_rc = axes[0, 0]
    if root_cause_slices:
        top_rc = list(reversed(root_cause_slices[:6]))
        rc_labels = [
            (s.predicate[:38] + "..." if len(s.predicate) > 41 else s.predicate) for s in top_rc
        ]
        lifts = [float(s.lift) for s in top_rc]
        colors = ["#DC2626" if s.significant else "#9CA3AF" for s in top_rc]
        bars = ax_rc.barh(rc_labels, lifts, color=colors, alpha=0.88)
        ax_rc.axvline(1.0, color="#111827", linestyle="--", linewidth=1.1, label="Baseline (1.0x)")
        max_lift = max(lifts) if lifts else 2.0
        for bar, s in zip(bars, top_rc):
            ax_rc.text(
                bar.get_width() + max_lift * 0.02,
                bar.get_y() + bar.get_height() / 2.0,
                f"{s.lift:.2f}x (n={s.anomaly_count})",
                va="center",
                fontsize=8,
            )
        ax_rc.set_xlim(0, max_lift * 1.28)
        ax_rc.legend(fontsize=8)
    else:
        ax_rc.text(0.5, 0.5, "No enriched root-cause slices", ha="center", va="center", transform=ax_rc.transAxes)
    ax_rc.set_title("Root-Cause Anomaly Attribution (Lift Ratio)")
    ax_rc.set_xlabel("Lift vs global anomaly rate")
    ax_rc.grid(axis="x", alpha=0.25)

    # Panel 2 (Top-Right): Feature Drift PSI
    ax_dr = axes[0, 1]
    if drift_metrics:
        top_drift = list(reversed(sorted(drift_metrics, key=lambda d: d.psi, reverse=True)[:8]))
        dr_labels = [f"{d.table_name}.{d.column_name}" for d in top_drift]
        psis = [float(d.psi) for d in top_drift]
        sev_colors = {"CRITICAL": "#DC2626", "WARNING": "#D97706", "INFO": "#2563EB"}
        colors = [sev_colors.get(d.severity, "#2563EB") for d in top_drift]
        bars = ax_dr.barh(dr_labels, psis, color=colors, alpha=0.88)
        ax_dr.axvline(0.10, color="#D97706", linestyle="--", linewidth=1.1, label="Moderate (0.10)")
        ax_dr.axvline(0.25, color="#DC2626", linestyle=":", linewidth=1.3, label="Significant (0.25)")
        max_psi = max(psis + [0.30])
        for bar, d in zip(bars, top_drift):
            ax_dr.text(
                bar.get_width() + max_psi * 0.02,
                bar.get_y() + bar.get_height() / 2.0,
                f"{d.psi:.4f}",
                va="center",
                fontsize=8,
            )
        ax_dr.set_xlim(0, max_psi * 1.22)
        ax_dr.legend(fontsize=8)
    else:
        ax_dr.text(0.5, 0.5, "No drift metrics computed", ha="center", va="center", transform=ax_dr.transAxes)
    ax_dr.set_title("Temporal Feature Drift (Top PSI Features)")
    ax_dr.set_xlabel("Population Stability Index (PSI)")
    ax_dr.grid(axis="x", alpha=0.25)

    # Panel 3 (Bottom-Left): Semantic PII Breakdown
    ax_pii = axes[1, 0]
    levels = ["NONE", "LOW", "MODERATE", "HIGH"]
    pii_map = semantic_summary.pii_breakdown if semantic_summary else {}
    counts = [int(pii_map.get(lvl, 0)) for lvl in levels]
    pii_colors = ["#10B981", "#3B82F6", "#F59E0B", "#EF4444"]
    bars = ax_pii.bar(levels, counts, color=pii_colors, alpha=0.88)
    max_cnt = max(counts + [1])
    for bar, cnt in zip(bars, counts):
        ax_pii.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + max_cnt * 0.02,
            str(cnt),
            ha="center",
            va="bottom",
            fontsize=9,
        )
    resolved = semantic_summary.cryptic_columns_resolved if semantic_summary else 0
    ax_pii.set_ylim(0, max_cnt * 1.18)
    ax_pii.set_title(f"Semantic Catalog PII Breakdown (Cryptic Resolved={resolved})")
    ax_pii.set_ylabel("Column count")
    ax_pii.grid(axis="y", alpha=0.25)

    # Panel 4 (Bottom-Right): SQL Guardrail Byte Budget
    ax_sq = axes[1, 1]
    if guardrail_summary and guardrail_summary.events:
        evts = guardrail_summary.events[-8:]
        q_labels = [f"{e.query_name} ({e.guardrail_status})" for e in evts]
        kb_vals = [e.estimated_bytes / 1024.0 for e in evts]
        q_colors = ["#059669" if e.guardrail_status == "allowed" else "#DC2626" for e in evts]
        bars = ax_sq.barh(q_labels, kb_vals, color=q_colors, alpha=0.88)
        max_kb = max(kb_vals + [10.0])
        for bar, kb in zip(bars, kb_vals):
            ax_sq.text(
                bar.get_width() + max_kb * 0.02,
                bar.get_y() + bar.get_height() / 2.0,
                f"{kb:,.1f} KB",
                va="center",
                fontsize=8,
            )
        budget_mb = guardrail_summary.max_bytes_billed / (1024.0 * 1024.0)
        ax_sq.set_xlim(0, max_kb * 1.25)
        ax_sq.set_title(
            f"SQL Guardrail Scan Cost (Budget={budget_mb:.0f} MB, "
            f"Allowed={guardrail_summary.allowed_count}, Blocked={guardrail_summary.blocked_count})"
        )
    else:
        ax_sq.text(0.5, 0.5, "No SQL guardrail events recorded", ha="center", va="center", transform=ax_sq.transAxes)
        ax_sq.set_title("SQL Guardrail Byte Budget")
    ax_sq.set_xlabel("Estimated scan (KB)")
    ax_sq.grid(axis="x", alpha=0.25)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path
