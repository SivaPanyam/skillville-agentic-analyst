"""Snapshot history persistence and regression comparison across AuraRetail runs."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from auraretail_agent.schemas import (
    PipelineInsightsReport,
    RunComparisonReport,
    SnapshotRegression,
    _atomic_write_text,
)


def _safe_run_filename(run_id: str) -> str:
    """Sanitize run_id into a safe filename stem."""
    cleaned = "".join(ch for ch in run_id if ch.isalnum() or ch in {"-", "_"})
    if not cleaned:
        raise ValueError(f"Invalid run_id for snapshot filename: {run_id!r}")
    return f"{cleaned}.json"


def save_snapshot(report: PipelineInsightsReport, output_dir: Path) -> Path:
    """Atomically persist a report snapshot under output_dir/history/<run_id>.json."""
    history_dir = Path(output_dir) / "history"
    history_dir.mkdir(parents=True, exist_ok=True)
    snap_path = history_dir / _safe_run_filename(report.run_id)
    _atomic_write_text(snap_path, report.model_dump_json(indent=2) + "\n")
    return snap_path


def load_report(path: Path) -> PipelineInsightsReport:
    """Load and validate a persisted PipelineInsightsReport JSON file."""
    target = Path(path)
    return PipelineInsightsReport.model_validate_json(target.read_text(encoding="utf-8"))


def list_snapshots(output_dir: Path) -> list[Path]:
    """List persisted snapshot JSON paths under output_dir/history, newest first."""
    history_dir = Path(output_dir) / "history"
    if not history_dir.exists():
        return []
    files = [p for p in history_dir.glob("*.json") if p.is_file()]
    files.sort(key=lambda p: (p.stat().st_mtime, p.name), reverse=True)
    return files


def _gh_annotation(severity: str, title: str, message: str) -> str:
    """Format a GitHub Actions workflow command annotation string."""
    level = "error" if severity == "CRITICAL" else "warning"
    safe_msg = message.replace("\n", " ").strip()
    return f"::{level} title={title}::{safe_msg}"


def compare_runs(
    baseline: PipelineInsightsReport,
    current: PipelineInsightsReport,
    dq_drop_threshold: float = 2.0,
    rar_surge_pct: float = 20.0,
    high_lift_threshold: float = 2.0,
) -> RunComparisonReport:
    """Compare baseline vs current PipelineInsightsReport and emit regressions & GH annotations."""
    regressions: list[SnapshotRegression] = []

    # 1. Overall DQ score drop
    dq_delta = round(float(current.overall_dq_score - baseline.overall_dq_score), 4)
    if dq_delta <= -abs(dq_drop_threshold):
        sev = "CRITICAL" if dq_delta <= -5.0 else "WARNING"
        msg = (
            f"Overall DQ score dropped by {abs(dq_delta):.2f} pts "
            f"({baseline.overall_dq_score:.2f} -> {current.overall_dq_score:.2f})."
        )
        regressions.append(
            SnapshotRegression(
                regression_type="dq_score_drop",
                severity=sev,
                metric_name="overall_dq_score",
                baseline_value=f"{baseline.overall_dq_score:.2f}",
                current_value=f"{current.overall_dq_score:.2f}",
                delta_summary=msg,
                github_annotation=_gh_annotation(sev, "AuraRetail DQ Regression", msg),
            )
        )

    # 2. Newly drifted features
    base_drifted = {
        f"{d.table_name}.{d.column_name}": d
        for d in baseline.drift_metrics
        if d.drifted
    }
    curr_drifted = {
        f"{d.table_name}.{d.column_name}": d
        for d in current.drift_metrics
        if d.drifted
    }
    new_drifted = sorted(set(curr_drifted.keys()) - set(base_drifted.keys()))
    resolved_drifted = sorted(set(base_drifted.keys()) - set(curr_drifted.keys()))

    for feat in new_drifted:
        dm = curr_drifted[feat]
        sev = "CRITICAL" if dm.severity == "CRITICAL" else "WARNING"
        msg = (
            f"New distribution drift on {feat}: PSI={dm.psi:.4f}, "
            f"norm_wass={dm.normalized_wasserstein:.4f}, adj_p={dm.adjusted_p_value:.4g}."
        )
        regressions.append(
            SnapshotRegression(
                regression_type="new_drifted_feature",
                severity=sev,
                metric_name=feat,
                baseline_value="not_drifted",
                current_value=f"PSI={dm.psi:.4f} ({dm.severity})",
                delta_summary=msg,
                github_annotation=_gh_annotation(sev, f"AuraRetail New Drift: {feat}", msg),
            )
        )

    # 3. New high-lift root-cause slices
    base_slices = {
        f"{s.table_name}:{s.predicate}"
        for s in baseline.root_cause_slices
        if s.significant and s.lift >= high_lift_threshold
    }
    curr_high_slices = [
        s
        for s in current.root_cause_slices
        if s.significant and s.lift >= high_lift_threshold
    ]
    new_high_lift_slices: list[str] = []
    for sl in curr_high_slices:
        key = f"{sl.table_name}:{sl.predicate}"
        if key not in base_slices:
            new_high_lift_slices.append(key)
            sev = "CRITICAL" if sl.lift >= 5.0 else "WARNING"
            msg = (
                f"New high-lift anomaly slice {sl.slice_id} ({sl.table_name}): "
                f"{sl.predicate} ({sl.lift:.2f}x lift, {sl.anomaly_count}/{sl.slice_size})."
            )
            regressions.append(
                SnapshotRegression(
                    regression_type="new_high_lift_slice",
                    severity=sev,
                    metric_name=sl.slice_id,
                    baseline_value="absent",
                    current_value=f"{sl.lift:.2f}x lift",
                    delta_summary=msg,
                    github_annotation=_gh_annotation(sev, f"AuraRetail New Anomaly Slice: {sl.slice_id}", msg),
                )
            )

    # 4. Revenue-at-Risk surge
    base_rar = float(baseline.total_revenue_at_risk_usd)
    curr_rar = float(current.total_revenue_at_risk_usd)
    rar_delta = round(curr_rar - base_rar, 2)
    surge_triggered = False
    surge_pct = 0.0
    if base_rar > 0.0:
        surge_pct = (rar_delta / base_rar) * 100.0
        surge_triggered = surge_pct >= rar_surge_pct
    elif curr_rar > 0.0:
        surge_pct = 100.0
        surge_triggered = True

    if surge_triggered:
        sev = "CRITICAL" if surge_pct >= 50.0 else "WARNING"
        msg = (
            f"Deduplicated Revenue-at-Risk surged by ${rar_delta:,.2f} (+{surge_pct:.1f}%): "
            f"${base_rar:,.2f} -> ${curr_rar:,.2f}."
        )
        regressions.append(
            SnapshotRegression(
                regression_type="revenue_at_risk_surge",
                severity=sev,
                metric_name="total_revenue_at_risk_usd",
                baseline_value=f"${base_rar:,.2f}",
                current_value=f"${curr_rar:,.2f}",
                delta_summary=msg,
                github_annotation=_gh_annotation(sev, "AuraRetail Revenue-at-Risk Surge", msg),
            )
        )

    annotations = [r.github_annotation for r in regressions]
    has_blocking = any(r.severity == "CRITICAL" for r in regressions)

    return RunComparisonReport(
        baseline_run_id=baseline.run_id,
        current_run_id=current.run_id,
        compared_at_utc=datetime.now(timezone.utc).isoformat(),
        dq_score_delta=dq_delta,
        baseline_dq_score=baseline.overall_dq_score,
        current_dq_score=current.overall_dq_score,
        baseline_revenue_at_risk_usd=round(base_rar, 2),
        current_revenue_at_risk_usd=round(curr_rar, 2),
        revenue_at_risk_delta_usd=rar_delta,
        new_drifted_features=new_drifted,
        resolved_drifted_features=resolved_drifted,
        new_high_lift_slices=new_high_lift_slices,
        regressions=regressions,
        has_blocking_regression=has_blocking,
        github_annotations=annotations,
    )
