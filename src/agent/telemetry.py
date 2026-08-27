"""
agent/telemetry.py — Structured run telemetry for observability.

Records per-query execution metadata for product-level monitoring.
"""
from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field, asdict


@dataclass
class RunTelemetry:
    """Telemetry for a single agent run."""
    query_hash: str = ""
    query_preview: str = ""
    route_log: list[str] = field(default_factory=list)
    tool_calls_used: int = 0
    citation_count: int = 0
    confidence: str = "medium"
    latency_ms: float = 0.0
    error: str | None = None
    is_ood: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


class TelemetryCollector:
    """Collects and exports run telemetry data."""

    def __init__(self):
        self.runs: list[RunTelemetry] = []

    def start_run(self, query: str) -> RunTelemetry:
        t = RunTelemetry(
            query_hash=hashlib.sha256(query.encode()).hexdigest()[:16],
            query_preview=query[:120],
        )
        return t

    def finish_run(self, telemetry: RunTelemetry) -> None:
        self.runs.append(telemetry)

    def export(self) -> list[dict]:
        return [r.to_dict() for r in self.runs]

    def summary(self) -> dict:
        if not self.runs:
            return {"total_runs": 0}
        n = len(self.runs)
        lats = [r.latency_ms for r in self.runs if r.latency_ms > 0]
        errors = [r for r in self.runs if r.error]
        return {
            "total_runs": n,
            "avg_latency_ms": round(sum(lats) / len(lats), 1) if lats else 0,
            "max_latency_ms": round(max(lats), 1) if lats else 0,
            "error_count": len(errors),
            "ood_count": sum(1 for r in self.runs if r.is_ood),
            "avg_citations": round(sum(r.citation_count for r in self.runs) / n, 2),
            "avg_tool_calls": round(sum(r.tool_calls_used for r in self.runs) / n, 2),
        }


class Timer:
    """Simple context-manager timer for measuring latency."""
    def __init__(self):
        self.start_time = 0.0
        self.elapsed_ms = 0.0

    def __enter__(self):
        self.start_time = time.perf_counter()
        return self

    def __exit__(self, *args):
        self.elapsed_ms = (time.perf_counter() - self.start_time) * 1000
