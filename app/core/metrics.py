"""Small in-process metrics registry for the localhost demo."""

from __future__ import annotations

import math
import threading
import time
from collections import Counter, deque
from typing import Any


def _percentile(values: list[float], percentile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = (len(ordered) - 1) * percentile
    lower = math.floor(index)
    upper = math.ceil(index)
    if lower == upper:
        return ordered[lower]
    weight = index - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


class MetricsRegistry:
    """Thread-safe counters and recent latency samples."""

    def __init__(self, latency_window: int = 512):
        self._lock = threading.Lock()
        self._started_at = time.time()
        self._counters: Counter[str] = Counter()
        self._http_statuses: Counter[str] = Counter()
        self._analysis_latencies: deque[float] = deque(maxlen=latency_window)
        self._http_latencies: deque[float] = deque(maxlen=latency_window)
        self._active_sessions = 0
        self._pending_analyses = 0

    def record_http(self, status_code: int, latency_ms: float) -> None:
        with self._lock:
            self._counters["http_requests_total"] += 1
            if status_code >= 500:
                self._counters["http_server_errors_total"] += 1
            elif status_code >= 400:
                self._counters["http_client_errors_total"] += 1
            self._http_statuses[str(status_code)] += 1
            self._http_latencies.append(float(latency_ms))

    def record_analysis(self, *, latency_ms: float) -> None:
        with self._lock:
            self._counters["analyses_total"] += 1
            self._analysis_latencies.append(float(latency_ms))

    def record_analysis_failure(self) -> None:
        with self._lock:
            self._counters["analysis_failures_total"] += 1

    def record_queue_rejection(self) -> None:
        with self._lock:
            self._counters["inference_queue_rejections_total"] += 1

    def record_session_eviction(self) -> None:
        with self._lock:
            self._counters["session_evictions_total"] += 1

    def set_active_sessions(self, count: int) -> None:
        with self._lock:
            self._active_sessions = max(0, int(count))

    def set_pending_analyses(self, count: int) -> None:
        with self._lock:
            self._pending_analyses = max(0, int(count))

    @staticmethod
    def _latency_summary(values: deque[float]) -> dict[str, float | int]:
        samples = list(values)
        return {
            "samples": len(samples),
            "average_ms": (
                round(sum(samples) / len(samples), 3) if samples else 0.0
            ),
            "p50_ms": round(_percentile(samples, 0.50), 3),
            "p95_ms": round(_percentile(samples, 0.95), 3),
            "max_ms": round(max(samples), 3) if samples else 0.0,
        }

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "uptime_seconds": round(time.time() - self._started_at, 3),
                "counters": dict(self._counters),
                "http_statuses": dict(self._http_statuses),
                "gauges": {
                    "active_sessions": self._active_sessions,
                    "pending_analyses": self._pending_analyses,
                },
                "analysis_latency": self._latency_summary(
                    self._analysis_latencies
                ),
                "http_latency": self._latency_summary(self._http_latencies),
            }


metrics = MetricsRegistry()
