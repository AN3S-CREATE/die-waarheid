"""
Lightweight in-process metrics for Die Waarheid.

Exposes counters and timings in Prometheus text exposition format without
adding a hard dependency on the Prometheus client library. Metrics are
process-local; for multi-worker deployments scrape each worker or aggregate
at the platform level.
"""

from __future__ import annotations

import threading
import time
from collections import defaultdict
from typing import Dict, Tuple

_MAX_SERIES = 2000


class MetricsRegistry:
    """Thread-safe request counters and latency summaries."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._started_at = time.time()
        self._requests: Dict[Tuple[str, str, int], int] = defaultdict(int)
        self._duration_sum: Dict[Tuple[str, str], float] = defaultdict(float)
        self._duration_count: Dict[Tuple[str, str], int] = defaultdict(int)
        self._errors_total = 0
        self._inflight = 0

    def inc_inflight(self, delta: int) -> None:
        with self._lock:
            self._inflight = max(0, self._inflight + delta)

    def observe_request(self, method: str, path: str, status_code: int, duration_seconds: float) -> None:
        method = method.upper()
        key = (method, path, int(status_code))
        with self._lock:
            if len(self._requests) < _MAX_SERIES or key in self._requests:
                self._requests[key] += 1
                self._duration_sum[(method, path)] += max(0.0, duration_seconds)
                self._duration_count[(method, path)] += 1
            if status_code >= 500:
                self._errors_total += 1

    def snapshot(self) -> Dict[str, object]:
        with self._lock:
            return {
                "uptime_seconds": round(time.time() - self._started_at, 3),
                "inflight_requests": self._inflight,
                "errors_total": self._errors_total,
                "requests_total": sum(self._requests.values()),
                "series": len(self._requests),
            }

    def render_prometheus(self) -> str:
        lines = [
            "# HELP die_waarheid_uptime_seconds Process uptime in seconds.",
            "# TYPE die_waarheid_uptime_seconds gauge",
            f"die_waarheid_uptime_seconds {time.time() - self._started_at:.3f}",
            "# HELP die_waarheid_http_inflight_requests Requests currently being served.",
            "# TYPE die_waarheid_http_inflight_requests gauge",
            f"die_waarheid_http_inflight_requests {self._inflight}",
            "# HELP die_waarheid_http_errors_total Unhandled server errors.",
            "# TYPE die_waarheid_http_errors_total counter",
            f"die_waarheid_http_errors_total {self._errors_total}",
            "# HELP die_waarheid_http_requests_total HTTP requests by method, path and status.",
            "# TYPE die_waarheid_http_requests_total counter",
        ]
        with self._lock:
            requests = sorted(self._requests.items())
            durations = sorted(self._duration_sum.items())
            for (method, path, status_code), count in requests:
                lines.append(
                    f'die_waarheid_http_requests_total{{method="{method}",path="{path}",status="{status_code}"}} {count}'
                )
            lines += [
                "# HELP die_waarheid_http_request_duration_seconds Request latency summary.",
                "# TYPE die_waarheid_http_request_duration_seconds summary",
            ]
            for (method, path), total in durations:
                count = self._duration_count[(method, path)]
                labels = f'method="{method}",path="{path}"'
                lines.append(f"die_waarheid_http_request_duration_seconds_sum{{{labels}}} {total:.6f}")
                lines.append(f"die_waarheid_http_request_duration_seconds_count{{{labels}}} {count}")
        return "\n".join(lines) + "\n"


metrics = MetricsRegistry()
