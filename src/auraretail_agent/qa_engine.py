"""Grounded natural-language Q&A engine with optional Gemini + deterministic fallback."""

from __future__ import annotations

import json
import os
from typing import Any

from auraretail_agent.schemas import (
    PipelineInsightsReport,
    QAResponse,
    SemanticCatalog,
)


def _build_grounded_context(
    report: PipelineInsightsReport,
    semantic_catalog: SemanticCatalog | None = None,
) -> dict[str, Any]:
    """Serialize compact, strictly grounded report & catalog evidence for Q&A."""
    context: dict[str, Any] = {
        "run_id": report.run_id,
        "execution_mode": report.execution_mode,
        "overall_dq_score": report.overall_dq_score,
        "dataset_summary": report.dataset_summary,
        "table_audits": [
            {
                "table_name": t.table_name,
                "row_count": t.row_count,
                "dq_score": t.dq_score,
                "duplicate_pk_count": t.duplicate_pk_count,
                "cryptic_columns": t.cryptic_columns,
                "top_issues": [
                    {
                        "column_name": i.column_name,
                        "issue_type": i.issue_type,
                        "severity": i.severity,
                        "affected_rows": i.affected_rows,
                        "affected_pct": i.affected_pct,
                    }
                    for i in t.issues[:4]
                ],
            }
            for t in report.table_audits
        ],
        "anomalies": [
            {
                "finding_id": a.finding_id,
                "table_name": a.table_name,
                "method": a.method,
                "anomaly_count": a.anomaly_count,
                "anomaly_rate_pct": a.anomaly_rate_pct,
                "severity": a.severity,
            }
            for a in report.anomalies
        ],
        "root_cause_slices": [
            {
                "slice_id": s.slice_id,
                "table_name": s.table_name,
                "predicate": s.predicate,
                "slice_size": s.slice_size,
                "anomaly_count": s.anomaly_count,
                "lift": s.lift,
                "adjusted_p_value": s.adjusted_p_value,
                "significant": s.significant,
            }
            for s in report.root_cause_slices
        ],
        "hypothesis_tests": [
            {
                "hypothesis_id": h.hypothesis_id,
                "title": h.title,
                "test_name": h.test_name,
                "statistic": h.statistic,
                "p_value": h.p_value,
                "adjusted_p_value": h.adjusted_p_value,
                "effect_size_name": h.effect_size_name,
                "effect_size": h.effect_size,
                "significant": h.significant,
                "interpretation": h.interpretation,
            }
            for h in report.hypothesis_tests
        ],
        "drift_metrics": [
            {
                "table_name": d.table_name,
                "column_name": d.column_name,
                "psi": d.psi,
                "normalized_wasserstein": d.normalized_wasserstein,
                "adjusted_p_value": d.adjusted_p_value,
                "severity": d.severity,
                "drifted": d.drifted,
            }
            for d in report.drift_metrics[:10]
        ],
        "total_revenue_at_risk_usd": report.total_revenue_at_risk_usd,
        "revenue_at_risk": [
            {
                "slice_id": r.slice_id,
                "affected_customers": r.affected_customers,
                "mean_churn_prob": r.mean_churn_prob,
                "expected_revenue_at_risk_usd": r.expected_revenue_at_risk_usd,
                "ci_low_usd": r.ci_low_usd,
                "ci_high_usd": r.ci_high_usd,
            }
            for r in report.revenue_at_risk
        ],
        "campaign_uplift": [
            {
                "campaign_id": c.campaign_id,
                "campaign_name": c.campaign_name,
                "naive_ate_pp": c.naive_ate_pp,
                "stratified_ate_pp": c.stratified_ate_pp,
                "selection_bias_pp": c.selection_bias_pp,
                "p_value": c.p_value,
                "significant": c.significant,
            }
            for c in report.campaign_uplift
        ],
        "semantic_catalog_summary": (
            report.semantic_catalog_summary.model_dump()
            if report.semantic_catalog_summary is not None
            else None
        ),
        "sql_guardrail_summary": (
            {
                "allowed_count": report.sql_guardrail_summary.allowed_count,
                "blocked_count": report.sql_guardrail_summary.blocked_count,
                "total_estimated_bytes": report.sql_guardrail_summary.total_estimated_bytes,
            }
            if report.sql_guardrail_summary is not None
            else None
        ),
    }
    if semantic_catalog is not None:
        context["semantic_catalog_cryptic_entries"] = [
            {
                "table_name": e.table_name,
                "column_name": e.column_name,
                "business_name": e.business_name,
                "code_mappings": e.code_mappings,
                "pii_classification": e.pii_classification,
                "recommended_dataplex_tag": e.recommended_dataplex_tag,
            }
            for e in semantic_catalog.entries
            if e.is_cryptic or e.pii_classification == "HIGH"
        ]
    return context


def _deterministic_qa(
    question: str,
    report: PipelineInsightsReport,
    semantic_catalog: SemanticCatalog | None = None,
) -> QAResponse:
    """Route question keywords to exact grounded facts and structured citations."""
    q = question.lower()
    sections: list[str] = []
    citations: list[str] = [f"run_id={report.run_id}"]

    matched_any = False

    if any(k in q for k in ("dq", "quality", "score", "null", "orphan", "duplicate", "audit")):
        matched_any = True
        citations.append(f"dq_score={report.overall_dq_score}")
        table_bits = ", ".join(
            f"{t.table_name}={t.dq_score:.2f}" for t in report.table_audits
        )
        sections.append(
            f"Data Quality (run {report.run_id}): overall_dq_score={report.overall_dq_score:.2f}/100 "
            f"({table_bits})."
        )

    if any(k in q for k in ("slice", "root cause", "root-cause", "rcs", "lift", "subgroup", "segment")):
        matched_any = True
        if report.root_cause_slices:
            top_slices = report.root_cause_slices[:3]
            for sl in top_slices:
                citations.append(sl.slice_id)
            slice_desc = "; ".join(
                f"{sl.slice_id} [{sl.table_name}]: {sl.predicate} "
                f"({sl.lift:.2f}x lift, {sl.anomaly_count}/{sl.slice_size}, adj_p={sl.adjusted_p_value:.4g})"
                for sl in top_slices
            )
            sections.append(f"Root-Cause Slices: {slice_desc}.")
        else:
            sections.append("Root-Cause Slices: no enriched anomaly slices were identified.")

    if any(k in q for k in ("hypothes", "churn", "recency", "csat", "return", "p-value", "p_value", "h1", "h2", "h3", "h4")):
        matched_any = True
        for h in report.hypothesis_tests:
            citations.append(h.hypothesis_id)
        hyp_desc = "; ".join(
            f"{h.hypothesis_id} ({h.test_name}): {h.effect_size_name}={h.effect_size}, "
            f"adj_p={h.adjusted_p_value:.4g}, significant={h.significant}"
            for h in report.hypothesis_tests
        )
        sections.append(f"Hypothesis Tests (Holm-Bonferroni): {hyp_desc}.")

    if any(k in q for k in ("revenue", "risk", "rar", "ltv", "usd", "dollar", "financial", "impact")):
        matched_any = True
        citations.append(f"total_revenue_at_risk_usd={report.total_revenue_at_risk_usd:.2f}")
        for item in report.revenue_at_risk:
            citations.append(f"revenue_at_risk:{item.slice_id}")
        if report.revenue_at_risk:
            top_items = "; ".join(
                f"{r.slice_id}: ${r.expected_revenue_at_risk_usd:,.2f} "
                f"(95% Wilson CI [${r.ci_low_usd:,.2f}, ${r.ci_high_usd:,.2f}], n={r.affected_customers})"
                for r in report.revenue_at_risk[:4]
            )
            sections.append(
                f"Revenue-at-Risk: deduplicated total_revenue_at_risk_usd=${report.total_revenue_at_risk_usd:,.2f}. "
                f"Breakdown: {top_items}."
            )
        else:
            sections.append(
                f"Revenue-at-Risk: total_revenue_at_risk_usd=${report.total_revenue_at_risk_usd:,.2f}."
            )

    if any(k in q for k in ("campaign", "uplift", "causal", "ate", "bias", "marketing")):
        matched_any = True
        if report.campaign_uplift:
            for c in report.campaign_uplift[:4]:
                citations.append(f"campaign:{c.campaign_id}")
            camp_desc = "; ".join(
                f"{c.campaign_id} ({c.campaign_name}): stratified_ATE={c.stratified_ate_pp:+.2f} pp "
                f"(naive={c.naive_ate_pp:+.2f} pp, selection_bias={c.selection_bias_pp:+.2f} pp, p={c.p_value:.4g})"
                for c in report.campaign_uplift[:4]
            )
            sections.append(f"Causal Campaign Uplift (stratified on cust_tier_cd & region): {camp_desc}.")
        else:
            sections.append("Causal Campaign Uplift: no campaign uplift estimates available.")

    if any(k in q for k in ("cohort", "retention", "signup")):
        matched_any = True
        citations.append("cohort_retention")
        if report.cohort_retention:
            m0 = [c for c in report.cohort_retention if c.months_since_signup == 0]
            avg_m0 = sum(c.retention_rate for c in m0) / len(m0) if m0 else 0.0
            sections.append(
                f"Cohort Retention: {len(report.cohort_retention)} cells across "
                f"{len({c.signup_month for c in report.cohort_retention})} signup cohorts "
                f"(mean month-0 active rate={avg_m0:.1%})."
            )
        else:
            sections.append("Cohort Retention: no cohort cells computed.")

    if any(k in q for k in ("drift", "psi", "wasserstein", "shift", "distribution")):
        matched_any = True
        drifted = [d for d in report.drift_metrics if d.drifted]
        for d in (drifted or report.drift_metrics)[:4]:
            citations.append(f"drift_metrics:{d.table_name}.{d.column_name}")
        if drifted:
            drift_desc = "; ".join(
                f"{d.table_name}.{d.column_name} (PSI={d.psi:.4f}, severity={d.severity}, adj_p={d.adjusted_p_value:.4g})"
                for d in drifted[:4]
            )
            sections.append(f"Drift Monitoring: {len(drifted)} drifted feature(s): {drift_desc}.")
        else:
            sections.append(
                f"Drift Monitoring: 0 of {len(report.drift_metrics)} checked features exceeded dual-gated drift thresholds."
            )

    if any(k in q for k in ("catalog", "semantic", "cryptic", "pii", "dataplex", "cust_tier_cd", "chnl_src_id", "rev_adj_flg")):
        matched_any = True
        citations.append("semantic_catalog")
        if semantic_catalog is not None:
            cryptic = [e for e in semantic_catalog.entries if e.is_cryptic]
            cryptic_str = "; ".join(
                f"{e.table_name}.{e.column_name} ({e.business_name}: {e.code_mappings})"
                for e in cryptic
            )
            sections.append(
                f"Semantic Catalog: {semantic_catalog.total_columns} columns cataloged, "
                f"{semantic_catalog.cryptic_columns_resolved} cryptic columns resolved ({cryptic_str})."
            )
        elif report.semantic_catalog_summary is not None:
            sc = report.semantic_catalog_summary
            sections.append(
                f"Semantic Catalog Summary: {sc.total_columns} columns, "
                f"{sc.cryptic_columns_resolved} cryptic columns resolved, "
                f"HIGH PII={sc.high_pii_columns}."
            )

    if any(k in q for k in ("anomal", "outlier", "tukey", "z-score", "zscore", "isolation")):
        matched_any = True
        for a in report.anomalies:
            citations.append(a.finding_id)
        anom_desc = "; ".join(
            f"{a.finding_id} ({a.table_name}.{a.metric_or_scope}): {a.anomaly_count} flagged ({a.anomaly_rate_pct:.2f}%)"
            for a in report.anomalies
        )
        sections.append(f"Anomaly Findings: {anom_desc}.")

    if any(k in q for k in ("sql", "guardrail", "repair", "bytes", "budget")):
        matched_any = True
        citations.append("sql_guardrail_summary")
        gs = report.sql_guardrail_summary
        gs_str = (
            f"allowed={gs.allowed_count}, blocked={gs.blocked_count}, estimated_bytes={gs.total_estimated_bytes:,}"
            if gs is not None
            else "unavailable"
        )
        sections.append(
            f"SQL Guardrails & Repairs: {gs_str}; repairs_succeeded={report.execution_trace.sql_repairs_succeeded}, "
            f"repairs_failed={report.execution_trace.sql_repairs_failed}."
        )

    if not matched_any:
        citations.append(f"dq_score={report.overall_dq_score}")
        if report.root_cause_slices:
            citations.append(report.root_cause_slices[0].slice_id)
        for h in report.hypothesis_tests:
            citations.append(h.hypothesis_id)
        citations.append(f"total_revenue_at_risk_usd={report.total_revenue_at_risk_usd:.2f}")
        sig_h = [h.hypothesis_id for h in report.hypothesis_tests if h.significant]
        top_slice = (
            f"{report.root_cause_slices[0].slice_id} ({report.root_cause_slices[0].lift:.2f}x lift)"
            if report.root_cause_slices
            else "none"
        )
        sections.append(
            f"Executive Summary (run {report.run_id}): overall_dq_score={report.overall_dq_score:.2f}/100, "
            f"total_anomalies={sum(a.anomaly_count for a in report.anomalies)}, "
            f"top_slice={top_slice}, significant_hypotheses={sig_h}, "
            f"total_revenue_at_risk_usd=${report.total_revenue_at_risk_usd:,.2f}."
        )

    # Deduplicate citations preserving order
    unique_citations = list(dict.fromkeys(citations))
    return QAResponse(
        question=question,
        answer=" ".join(sections),
        mode="deterministic_fallback",
        run_id=report.run_id,
        citations=unique_citations,
        model_name=None,
    )


def answer_question(
    question: str,
    report: PipelineInsightsReport,
    semantic_catalog: SemanticCatalog | None = None,
    model_name: str = "gemini-2.5-flash",
) -> QAResponse:
    """Answer a question strictly grounded in PipelineInsightsReport (+ optional SemanticCatalog)."""
    cleaned_q = question.strip()
    if not cleaned_q:
        raise ValueError("Question must not be empty")

    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if api_key:
        try:
            from google import genai  # lazy import

            context = _build_grounded_context(report, semantic_catalog=semantic_catalog)
            prompt = (
                "You are AuraRetail's grounded analytics assistant. Answer the user's question "
                "using ONLY the facts in the JSON context below. Cite exact IDs (run_id, RCS-*, "
                "H1-H4, ANOM-*, column names, and numbers). Do not invent metrics.\n\n"
                f"CONTEXT_JSON:\n{json.dumps(context, indent=2)}\n\n"
                f"QUESTION: {cleaned_q}"
            )
            client = genai.Client(api_key=api_key)
            resp = client.models.generate_content(model=model_name, contents=prompt)
            text = (getattr(resp, "text", None) or "").strip()
            if text:
                fallback_refs = _deterministic_qa(
                    cleaned_q, report, semantic_catalog=semantic_catalog
                ).citations
                return QAResponse(
                    question=cleaned_q,
                    answer=text,
                    mode="gemini_grounded",
                    run_id=report.run_id,
                    citations=fallback_refs,
                    model_name=model_name,
                )
        except Exception:
            pass

    return _deterministic_qa(cleaned_q, report, semantic_catalog=semantic_catalog)
