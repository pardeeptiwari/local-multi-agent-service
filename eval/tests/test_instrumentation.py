"""Section 3.1's validation checklist, as code.

The design doc says to pull 5-10 traces from the Opik UI and eyeball them
before building any metric on top.  That check is worth doing once by hand and
then never again by hand - these tests assert the same properties on every run,
so a newly-added tool that someone forgot to decorate fails the build instead
of quietly halving the coverage of every trace-based metric.
"""

from __future__ import annotations

from agents import config
from agents.observability import SpanModel
from agents.support_agent import list_tool_names, run_agent_traced
from eval.spans import extract_tool_calls, trace_is_usable


def _run(account="083-004 1129 5567", ref="TXN-88213047"):
    return run_agent_traced(
        customer_request="Please refund this charge.",
        account_number=account,
        transaction_reference=ref,
        session_id="test-session",
    )


def test_trace_has_a_full_span_tree():
    span = _run()["task_span"]
    assert isinstance(span, SpanModel)
    assert span.name == "support_agent"
    assert len(span.spans) == 4


def test_every_tool_call_records_arguments_and_results():
    span = _run()["task_span"]
    for call in extract_tool_calls(span):
        assert call["input"], f"{call['name']} captured no arguments"
        assert call["output"], f"{call['name']} captured no result"


def test_trace_metadata_is_populated():
    span = _run()["task_span"]
    for key in ("session_id", "model_version", "prompt_version", "playbook_version", "environment"):
        assert span.metadata.get(key), f"missing trace metadata: {key}"


def test_trace_passes_the_usability_guard():
    assert trace_is_usable(_run()["task_span"], min_tool_spans=4) is None


def test_every_declared_tool_is_actually_decorated():
    """Catches the 'someone added a tool and forgot the decorator' regression."""
    import agents.support_agent as module

    for name in list_tool_names():
        fn = getattr(module, name)
        assert hasattr(fn, "__wrapped_span_name__"), f"{name} is not instrumented"
        assert fn.__wrapped_span_type__ == "tool"


def test_tool_calls_are_recorded_in_execution_order():
    with config.defects(sequence_bug=True):
        span = _run(account="062-000 4471 8823", ref="TXN-99120456")["task_span"]
    names = [c["name"] for c in extract_tool_calls(span)]
    assert names.index("send_confirmation") < names.index("raise_refund")


def test_traces_are_isolated_between_runs():
    """Two agent runs must not end up in one span tree."""
    first = _run()["task_span"]
    second = _run()["task_span"]
    assert first is not second
    assert len(first.spans) == len(second.spans) == 4


def test_exception_inside_a_tool_is_recorded_not_swallowed():
    from agents.observability import capture_trace, track

    @track(type="tool", name="exploding_tool")
    def exploding_tool(x: int) -> int:
        raise ValueError("core banking timeout")

    @track(name="wrapper_agent")
    def wrapper_agent() -> None:
        exploding_tool(x=1)

    with capture_trace() as trace:
        try:
            wrapper_agent()
        except ValueError:
            pass

    child = trace.span.spans[0]
    assert child.error_info["exception_type"] == "ValueError"
    assert "core banking timeout" in child.error_info["message"]
