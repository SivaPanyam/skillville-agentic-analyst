"""Structured JSONL observability logger with secret/PII redaction."""

from __future__ import annotations

import json
import re
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

_SENSITIVE_KEY_RE = re.compile(
    r"(password|token|secret|api_key|email|credential)",
    re.IGNORECASE,
)


def _redact_value(value: Any) -> Any:
    """Recursively redact values under secret or PII-bearing keys."""
    if isinstance(value, dict):
        sanitized: dict[str, Any] = {}
        for k, v in value.items():
            key_str = str(k)
            if _SENSITIVE_KEY_RE.search(key_str):
                sanitized[key_str] = "[REDACTED]"
            else:
                sanitized[key_str] = _redact_value(v)
        return sanitized
    if isinstance(value, list):
        return [_redact_value(item) for item in value]
    if isinstance(value, tuple):
        return [_redact_value(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    return value


class TraceLogger:
    """Appends structured JSONL trace events and tracks step-level latency."""

    def __init__(self, run_id: str, entry_point: str, log_path: Path) -> None:
        self.run_id = run_id
        self.entry_point = entry_point
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._start_perf = time.perf_counter()
        self.total_events = 0
        self.errors: list[str] = []
        self.step_durations_ms: dict[str, float] = {}

    def log_event(
        self,
        event: str,
        status: str = "info",
        duration_ms: float | None = None,
        **fields: Any,
    ) -> dict[str, Any]:
        """Serialize, redact, and append a single structured JSONL trace event."""
        record: dict[str, Any] = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "run_id": self.run_id,
            "entry_point": self.entry_point,
            "event": event,
            "status": status,
        }
        if duration_ms is not None:
            record["duration_ms"] = round(float(duration_ms), 3)
        if fields:
            record["fields"] = _redact_value(fields)

        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, default=str) + "\n")

        self.total_events += 1
        if status == "error":
            err_msg = str(fields.get("error_message") or fields.get("error") or event)
            self.errors.append(err_msg)
        return record

    @contextmanager
    def span(self, step: str, **start_fields: Any) -> Iterator[dict[str, Any]]:
        """Time a pipeline step and emit start/end or error trace events."""
        self.log_event(f"{step}.start", status="started", **start_fields)
        span_meta: dict[str, Any] = {}
        t0 = time.perf_counter()
        try:
            yield span_meta
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            self.step_durations_ms[step] = round(elapsed_ms, 3)
            self.log_event(
                f"{step}.error",
                status="error",
                duration_ms=elapsed_ms,
                error_type=type(exc).__name__,
                error_message=str(exc),
                **span_meta,
            )
            raise
        else:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            self.step_durations_ms[step] = round(elapsed_ms, 3)
            self.log_event(
                f"{step}.end",
                status="ok",
                duration_ms=elapsed_ms,
                **span_meta,
            )

    def summarize(self) -> dict[str, Any]:
        """Return aggregated trace metrics for ExecutionTrace construction."""
        total_ms = round((time.perf_counter() - self._start_perf) * 1000.0, 3)
        return {
            "run_id": self.run_id,
            "entry_point": self.entry_point,
            "log_path": str(self.log_path),
            "total_events": self.total_events,
            "total_duration_ms": total_ms,
            "errors": list(self.errors),
            "step_durations_ms": dict(self.step_durations_ms),
        }
