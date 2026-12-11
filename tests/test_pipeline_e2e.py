"""End-to-end integration tests for Pipeline orchestration and CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from auraretail_agent import PipelineConfig, PipelineInsightsReport, run_pipeline
from auraretail_agent.cli import main as cli_main


def test_run_pipeline_e2e(tmp_path: Path) -> None:
    cfg = PipelineConfig(
        mode="local",
        n_customers=500,
        seed=42,
        data_dir=tmp_path / "generated",
        campaigns_csv=tmp_path / "campaigns.csv",
        output_dir=tmp_path / "artifacts",
        log_path=tmp_path / "logs" / "agent_trace.jsonl",
        regenerate=True,
    )
    report = run_pipeline(config=cfg, entry_point="pytest_e2e")

    assert isinstance(report, PipelineInsightsReport)
    assert report.dataset_summary["customers"] == 500
    assert len(report.table_audits) == 5
    assert 0.0 < report.overall_dq_score < 100.0
    assert len(report.anomalies) == 4
    assert len(report.hypothesis_tests) == 4
    assert report.execution_trace.sql_repairs_succeeded >= 1
    assert report.execution_trace.sql_repairs_failed == 0

    report_path = cfg.output_dir / "pipeline_report.json"
    assert report_path.exists()
    reloaded = PipelineInsightsReport.model_validate_json(report_path.read_text(encoding="utf-8"))
    assert reloaded.run_id == report.run_id

    for chart_key in ("anomaly_summary", "churn_drivers"):
        chart_file = Path(report.chart_paths[chart_key])
        assert chart_file.exists() and chart_file.stat().st_size > 1000

    assert cfg.log_path.exists()
    events = [json.loads(line) for line in cfg.log_path.read_text(encoding="utf-8").splitlines()]
    assert any(e["event"] == "sql.repair_attempt" for e in events)
    assert any(e["event"] == "pipeline.complete" for e in events)


def test_cli_export_schema_and_json_summary(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    schema_out = tmp_path / "output_schema.json"
    rc_schema = cli_main(["--export-schema", str(schema_out), "--json-summary"])
    assert rc_schema == 0
    assert schema_out.exists()
    schema_meta = json.loads(capsys.readouterr().out)
    assert schema_meta["title"] == "PipelineInsightsReport"

    rc_run = cli_main(
        [
            "--mode",
            "local",
            "--customers",
            "400",
            "--seed",
            "42",
            "--data-dir",
            str(tmp_path / "generated"),
            "--campaigns-csv",
            str(tmp_path / "campaigns.csv"),
            "--output-dir",
            str(tmp_path / "artifacts"),
            "--log-path",
            str(tmp_path / "logs" / "trace.jsonl"),
            "--regenerate",
            "--json-summary",
        ]
    )
    assert rc_run == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["dataset_summary"]["customers"] == 400
    assert summary["sql_repairs_succeeded"] >= 1
    assert summary["sql_repairs_failed"] == 0
    assert Path(summary["report_path"]).exists()
