"""Best-effort event publishing that can never break agent execution."""

from __future__ import annotations

import json
import os
import time
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from typing import Any, Iterator
from urllib.request import Request, urlopen


_trace_id: ContextVar[str | None] = ContextVar("agent_trace_id", default=None)


def set_trace_id(value: str | None = None) -> str:
    trace_id = value or str(uuid.uuid4())
    _trace_id.set(trace_id)
    return trace_id


def publish(
    component: str,
    operation_name: str,
    event_type: str,
    *,
    status: str | None = None,
    details: dict[str, Any] | None = None,
    duration_ms: float | None = None,
    trace_id: str | None = None,
) -> None:
    """Publish a redacted event with a short timeout; silently degrade offline."""
    if os.getenv("AGENT_LIVE_EVENTS", "1").lower() in {"0", "false", "off"}:
        return
    event = {
        "event_id": str(uuid.uuid4()),
        "trace_id": trace_id or _trace_id.get() or "unscoped",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "component": component,
        "operation": operation_name,
        "event_type": event_type,
        "status": status or ("running" if event_type == "started" else "success"),
        "details": details or {},
    }
    if duration_ms is not None:
        event["duration_ms"] = round(duration_ms, 2)
    try:
        body = json.dumps(event).encode("utf-8")
        request = Request(
            os.getenv("AGENT_EVENT_URL", "http://127.0.0.1:8010/events"),
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(request, timeout=float(os.getenv("AGENT_EVENT_TIMEOUT", "0.15"))):
            pass
    except Exception:
        # Visualization is observability, never a runtime dependency.
        return


@contextmanager
def operation(
    component: str,
    operation_name: str,
    *,
    details: dict[str, Any] | None = None,
    trace_id: str | None = None,
) -> Iterator[None]:
    started = time.perf_counter()
    publish(component, operation_name, "started", details=details, trace_id=trace_id)
    try:
        yield
    except Exception as exc:
        publish(
            component,
            operation_name,
            "failed",
            status="failed",
            details={"error_type": type(exc).__name__},
            duration_ms=(time.perf_counter() - started) * 1000,
            trace_id=trace_id,
        )
        raise
    else:
        publish(
            component,
            operation_name,
            "completed",
            duration_ms=(time.perf_counter() - started) * 1000,
            trace_id=trace_id,
        )

