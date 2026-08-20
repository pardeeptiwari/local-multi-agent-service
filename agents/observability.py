"""Tracing layer for the agent service.

This module is the *only* place the agent code touches an observability SDK.
It exposes a drop-in replacement for ``opik.track`` and
``opik.opik_context.update_current_trace`` with two important properties:

1.  **It always records an in-process span tree.**  Every ``@track``-wrapped
    call is appended to a local :class:`SpanModel` tree whose field names mirror
    Opik's own ``SpanModel`` (``name`` / ``type`` / ``input`` / ``output`` /
    ``start_time`` / ``end_time`` / ``metadata`` / ``spans``).  That tree is what
    the Step-1 metrics receive as ``task_span``.

2.  **It ships to Opik when Opik is configured, and is a no-op otherwise.**
    Set ``OPIK_API_KEY`` (+ ``OPIK_WORKSPACE``) or ``OPIK_URL_OVERRIDE`` and the
    same decorated functions additionally produce real Opik traces.  With no
    credentials the agent and the whole eval suite still run end to end.

Why record locally even when Opik is on?  Because ``task_span`` is then handed
to the metric synchronously, in-process, immediately after the task runs - no
network round-trip, no dependence on the trace being flushed and indexed
server-side, and therefore no flaky tests (Section 3.3 of the design doc).  If
you instead drive the run through ``opik.evaluation.evaluate()``, Opik injects
its own ``task_span`` and the metrics keep working unchanged, because the field
names are identical.
"""

from __future__ import annotations

import contextvars
import functools
import inspect
import itertools
import os
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

__all__ = [
    "SpanModel",
    "track",
    "update_current_trace",
    "capture_trace",
    "opik_enabled",
    "current_span",
]

_id_counter = itertools.count(1)


# --------------------------------------------------------------------------- #
# Span model - field-compatible with opik.rest_api SpanModel
# --------------------------------------------------------------------------- #
@dataclass
class SpanModel:
    """Mirror of Opik's span shape, so metrics are agnostic to the source."""

    name: str
    type: str = "general"
    id: str = field(default_factory=lambda: f"span-{next(_id_counter):06d}")
    input: Dict[str, Any] = field(default_factory=dict)
    output: Optional[Dict[str, Any]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    tags: List[str] = field(default_factory=list)
    start_time: float = 0.0
    end_time: Optional[float] = None
    error_info: Optional[Dict[str, Any]] = None
    spans: List["SpanModel"] = field(default_factory=list)

    # convenience -----------------------------------------------------------
    def walk(self):
        """Depth-first iteration over this span and all descendants."""
        yield self
        for child in self.spans:
            yield from child.walk()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "type": self.type,
            "input": self.input,
            "output": self.output,
            "metadata": self.metadata,
            "tags": list(self.tags),
            "start_time": self.start_time,
            "end_time": self.end_time,
            "error_info": self.error_info,
            "spans": [s.to_dict() for s in self.spans],
        }


_current_span: contextvars.ContextVar[Optional[SpanModel]] = contextvars.ContextVar(
    "agent_current_span", default=None
)
_root_span: contextvars.ContextVar[Optional[SpanModel]] = contextvars.ContextVar(
    "agent_root_span", default=None
)


def current_span() -> Optional[SpanModel]:
    return _current_span.get()


# --------------------------------------------------------------------------- #
# Optional real-Opik bridge
# --------------------------------------------------------------------------- #
def _truthy(value: Optional[str]) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def opik_enabled() -> bool:
    """True when Opik is both installed and configured.

    ``OPIK_ENABLED=0`` force-disables it even if credentials are present, which
    is what CI uses to keep the deterministic offline path under test.
    """
    if "OPIK_ENABLED" in os.environ and not _truthy(os.environ["OPIK_ENABLED"]):
        return False
    if not (os.getenv("OPIK_API_KEY") or os.getenv("OPIK_URL_OVERRIDE")):
        return False
    try:
        import opik  # noqa: F401
    except Exception:  # pragma: no cover - depends on install state
        return False
    return True


def _opik_track(**kwargs):  # pragma: no cover - exercised only with credentials
    import opik

    return opik.track(**kwargs)


# --------------------------------------------------------------------------- #
# The decorator
# --------------------------------------------------------------------------- #
def track(
    func: Optional[Callable] = None,
    *,
    name: Optional[str] = None,
    type: str = "general",  # noqa: A002 - matches Opik's parameter name
    capture_input: bool = True,
    capture_output: bool = True,
):
    """Drop-in stand-in for ``opik.track``.

    Nested calls are linked automatically as child spans of whichever tracked
    function is on the call stack - no manual span-id passing, exactly as the
    design doc requires.  Adding a new tool means adding one decorator.
    """

    def decorator(fn: Callable) -> Callable:
        span_name = name or fn.__name__
        signature = inspect.signature(fn)

        local_wrapper = _make_local_wrapper(
            fn, signature, span_name, type, capture_input, capture_output
        )

        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            if opik_enabled():
                # Wrap the locally-traced callable so Opik sees the same
                # boundaries, and the local tree is still populated.
                opik_wrapped = _opik_track(name=span_name, type=type)(local_wrapper)
                return opik_wrapped(*args, **kwargs)
            return local_wrapper(*args, **kwargs)

        wrapper.__wrapped_span_name__ = span_name  # type: ignore[attr-defined]
        wrapper.__wrapped_span_type__ = type  # type: ignore[attr-defined]
        return wrapper

    if func is not None:
        return decorator(func)
    return decorator


def _make_local_wrapper(fn, signature, span_name, span_type, capture_input, capture_output):
    @functools.wraps(fn)
    def local_wrapper(*args, **kwargs):
        span = SpanModel(name=span_name, type=span_type, start_time=time.time())

        if capture_input:
            try:
                bound = signature.bind_partial(*args, **kwargs)
                bound.apply_defaults()
                span.input = {k: _safe(v) for k, v in bound.arguments.items()}
            except TypeError:
                span.input = {"args": _safe(args), "kwargs": _safe(kwargs)}

        parent = _current_span.get()
        if parent is None:
            root_token = _root_span.set(span)
        else:
            parent.spans.append(span)
            root_token = None
        span_token = _current_span.set(span)

        try:
            result = fn(*args, **kwargs)
        except Exception as exc:
            span.error_info = {"exception_type": type(exc).__name__, "message": str(exc)}
            span.end_time = time.time()
            raise
        else:
            if capture_output:
                span.output = result if isinstance(result, dict) else {"output": _safe(result)}
            span.end_time = time.time()
            return result
        finally:
            _current_span.reset(span_token)
            if root_token is not None:
                # keep the completed root reachable for capture_trace()
                _root_span.set(span)

    return local_wrapper


def _safe(value: Any) -> Any:
    """Best-effort JSON-friendly rendering; never raises."""
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, dict):
        return {str(k): _safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_safe(v) for v in value]
    try:
        return str(value)
    except Exception:  # pragma: no cover
        return "<unrepresentable>"


# --------------------------------------------------------------------------- #
# Trace metadata
# --------------------------------------------------------------------------- #
def update_current_trace(metadata: Optional[Dict[str, Any]] = None, **extra) -> None:
    """Stand-in for ``opik.opik_context.update_current_trace``.

    Attaches metadata (session id, model/prompt/playbook version, environment)
    to the *root* span of the current trace so results can be sliced by version
    later - this is what powers the Step-3 regression comparisons.
    """
    payload = dict(metadata or {})
    payload.update(extra)

    root = _root_span.get()
    if root is not None:
        root.metadata.update(payload)

    if opik_enabled():  # pragma: no cover - needs credentials
        try:
            import opik.opik_context as opik_context

            opik_context.update_current_trace(metadata=payload)
        except Exception:
            pass


# --------------------------------------------------------------------------- #
# Capturing a trace for evaluation
# --------------------------------------------------------------------------- #
class _TraceCapture:
    """Context manager that isolates and returns one root span."""

    def __init__(self) -> None:
        self.span: Optional[SpanModel] = None
        self._tokens = ()

    def __enter__(self) -> "_TraceCapture":
        self._tokens = (_current_span.set(None), _root_span.set(None))
        return self

    def __exit__(self, *exc) -> bool:
        self.span = _root_span.get()
        span_token, root_token = self._tokens
        _current_span.reset(span_token)
        _root_span.reset(root_token)
        return False


def capture_trace() -> _TraceCapture:
    """Run agent code inside this block to get its root span.

    >>> with capture_trace() as trace:
    ...     reply = run_agent(...)
    >>> trace.span  # -> SpanModel with the full nested tool-call tree
    """
    return _TraceCapture()
