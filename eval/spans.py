"""Span-tree helpers shared by every custom metric.

Deliberately defensive: the same functions have to work on

* :class:`agents.observability.SpanModel` (what the offline runner produces),
* Opik's own ``SpanModel`` / ``span_public`` objects (what
  ``opik.evaluation.evaluate()`` injects as ``task_span``), and
* plain dicts (what the unit-test fixtures use).

So everything goes through :func:`_get`, which tries attribute access and then
key access.  A metric that hard-codes one of the three shapes breaks the moment
you flip between local and Opik-backed runs, and that breakage tends to show up
as a *passing* score on empty data, which is the worst possible failure mode
for a gate.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional

TOOL_SPAN_TYPES = {"tool", "tool_call", "function"}


def _get(obj: Any, key: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def iter_spans(span: Any) -> Iterable[Any]:
    """Depth-first walk over a span and all of its descendants."""
    if span is None:
        return
    yield span
    for child in _get(span, "spans", []) or []:
        yield from iter_spans(child)


def _sort_key(span: Any, index: int):
    start = _get(span, "start_time")
    if start is None:
        return (1, index, 0)
    try:
        return (0, float(start), index)
    except (TypeError, ValueError):
        # datetime objects (Opik) compare fine among themselves
        return (0, start, index)


def extract_tool_calls(task_span: Any) -> List[Dict[str, Any]]:
    """Return every tool call in the trace, in the order it actually happened.

    Each entry is ``{"name", "input", "output", "start_time", "span"}``.  Order
    is reconstructed from ``start_time`` rather than from tree position,
    because a concurrent or re-entrant agent can append children in an order
    that does not match execution.
    """
    found = [s for s in iter_spans(task_span) if str(_get(s, "type", "")).lower() in TOOL_SPAN_TYPES]

    decorated = sorted(
        ((i, s) for i, s in enumerate(found)),
        key=lambda pair: _sort_key(pair[1], pair[0]),
    )

    calls: List[Dict[str, Any]] = []
    for _, span in decorated:
        calls.append(
            {
                "name": _get(span, "name") or "<unnamed>",
                "input": _get(span, "input") or {},
                "output": _get(span, "output"),
                "start_time": _get(span, "start_time"),
                "span": span,
            }
        )
    return calls


def trace_is_usable(task_span: Any, min_tool_spans: int = 1) -> Optional[str]:
    """Guard against scoring an empty or truncated trace.

    Returns ``None`` when the trace looks usable, otherwise a human-readable
    reason.  Section 8 of the design doc calls this out as the top risk: a
    metric with no data to check silently *passes*, so every custom metric
    calls this first and fails loudly instead.
    """
    if task_span is None:
        return "no task_span was supplied - instrumentation is missing or the runner did not pass it"
    spans = list(iter_spans(task_span))
    if len(spans) <= 1:
        return "trace contains no child spans - only the top-level agent function appears to be instrumented"
    tools = [s for s in spans if str(_get(s, "type", "")).lower() in TOOL_SPAN_TYPES]
    if len(tools) < min_tool_spans:
        return f"trace contains {len(tools)} tool spans, expected at least {min_tool_spans}"
    missing_io = [
        _get(s, "name")
        for s in tools
        if _get(s, "input") in (None, {}) or _get(s, "output") in (None, {})
    ]
    if missing_io:
        return f"tool spans missing captured input or output: {sorted(set(map(str, missing_io)))}"
    return None
