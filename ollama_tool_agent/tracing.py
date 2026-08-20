"""LangSmith integration with a no-dependency fallback.

Install ``langsmith`` and set ``LANGSMITH_TRACING=true`` to send traces.
Keeping the fallback makes the core agent usable when observability is off.
"""

from __future__ import annotations

import os
from typing import Any, Callable, TypeVar

F = TypeVar("F", bound=Callable[..., Any])


def _redact_trace_payload(value: Any) -> Any:
    """Keep useful shapes and sizes without exporting prompt or result content."""
    if isinstance(value, str):
        return {"redacted": True, "characters": len(value)}
    if isinstance(value, dict):
        return {str(key): _redact_trace_payload(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return {"redacted_collection": True, "items": len(value)}
    if value is None or isinstance(value, (bool, int, float)):
        return value
    return {"redacted": True, "type": type(value).__name__}

try:
    from langsmith import Client as _LangSmithClient
    from langsmith import traceable as _langsmith_traceable
except ImportError:
    _LangSmithClient = None
    _langsmith_traceable = None

if _langsmith_traceable is None and os.getenv("LANGSMITH_TRACING", "").lower() in {"1", "true", "yes", "on"}:
    raise RuntimeError(
        "LANGSMITH_TRACING is enabled, but langsmith is not installed. "
        "Run: python -m pip install langsmith"
    )

_TRACING_ENABLED = os.getenv("LANGSMITH_TRACING", "").lower() in {"1", "true", "yes", "on"}
_client = _LangSmithClient() if _LangSmithClient is not None and _TRACING_ENABLED else None


def traceable(*, name: str, run_type: str = "chain") -> Callable[[F], F]:
    """Return LangSmith's decorator, or a transparent offline fallback."""
    if _langsmith_traceable is not None:
        options: dict[str, Any] = {
            "name": name,
            "run_type": run_type,
            "process_inputs": _redact_trace_payload,
            "process_outputs": _redact_trace_payload,
        }
        if _client is not None:
            options["client"] = _client
        return _langsmith_traceable(**options)

    def decorator(function: F) -> F:
        return function

    return decorator


def flush_traces() -> None:
    """Synchronously upload any traces buffered by this short-lived CLI."""
    if _client is not None:
        flush = getattr(_client, "flush", None)
        if flush is not None:
            flush()


def tracing_status() -> dict[str, Any]:
    """Return non-secret diagnostics for the active process configuration."""
    return {
        "sdk_installed": _langsmith_traceable is not None,
        "tracing_enabled": _TRACING_ENABLED,
        "api_key_set": bool(os.getenv("LANGSMITH_API_KEY")),
        "project": os.getenv("LANGSMITH_PROJECT", "default"),
        "endpoint": os.getenv("LANGSMITH_ENDPOINT", "https://api.smith.langchain.com"),
        "workspace_id_set": bool(os.getenv("LANGSMITH_WORKSPACE_ID")),
    }
