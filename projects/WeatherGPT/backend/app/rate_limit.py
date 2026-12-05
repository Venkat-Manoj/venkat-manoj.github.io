"""Configurable single-process in-memory sliding-window rate limiter.

Note: This protects a single FastAPI worker process in memory. For multi-replica
or distributed deployments, replace with a shared Redis/API-gateway rate limiter.
"""
from __future__ import annotations

from collections import defaultdict, deque
import threading
import time


class InMemoryRateLimiter:
    """Thread-safe per-client sliding-window rate limiter."""

    def __init__(self, max_requests: int = 60, window_seconds: int = 60, enabled: bool = True) -> None:
        self.max_requests = max(1, int(max_requests))
        self.window_seconds = max(1, int(window_seconds))
        self.enabled = bool(enabled)
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def check(self, client_key: str, *, now: float | None = None) -> tuple[bool, int]:
        """Record a request for client_key and return (allowed, retry_after_seconds)."""
        if not self.enabled:
            return True, 0
        ts = time.monotonic() if now is None else float(now)
        cutoff = ts - self.window_seconds
        with self._lock:
            bucket = self._hits[client_key]
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()
            if len(bucket) >= self.max_requests:
                retry_after = max(1, int((bucket[0] + self.window_seconds) - ts) + 1)
                return False, retry_after
            bucket.append(ts)
            return True, 0

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()
