"""Calibrate 1.3 against known-good and known-bad traces before trusting it to
gate real builds (Appendix 9.3).
"""

from __future__ import annotations

import copy

from eval.metrics import ToolArgumentValidityMetric, ToolCallCorrectnessMetric
from eval.tests.fixtures import EXPECTED_HAPPY_PATH, happy_path_trace, tool, trace

metric = ToolCallCorrectnessMetric()
arg_metric = ToolArgumentValidityMetric()


def test_correct_trajectory_scores_one():
    result = metric.score(task_span=happy_path_trace(), expected_tool_calls=EXPECTED_HAPPY_PATH)
    assert result.value == 1.0
    assert not result.scoring_failed


def test_swapped_order_is_caught():
    span = happy_path_trace()
    span["spans"][2]["start_time"], span["spans"][3]["start_time"] = 4.0, 3.0
    result = metric.score(task_span=span, expected_tool_calls=EXPECTED_HAPPY_PATH)
    assert result.value == 0.0
    assert "sequence mismatch" in result.reason


def test_order_independent_flag_tolerates_a_swap():
    span = happy_path_trace()
    span["spans"][2]["start_time"], span["spans"][3]["start_time"] = 4.0, 3.0
    result = metric.score(
        task_span=span, expected_tool_calls=EXPECTED_HAPPY_PATH, order_independent=True
    )
    assert result.value == 1.0


def test_missing_call_is_caught():
    span = happy_path_trace()
    del span["spans"][2]  # never raised the refund
    result = metric.score(task_span=span, expected_tool_calls=EXPECTED_HAPPY_PATH)
    assert result.value == 0.0
    assert "raise_refund" in result.reason


def test_extra_call_is_caught():
    span = happy_path_trace()
    span["spans"].append(tool("close_dispute", {"case_id": "C-1"}, start=5.0))
    result = metric.score(task_span=span, expected_tool_calls=EXPECTED_HAPPY_PATH)
    assert result.value == 0.0
    assert "close_dispute" in result.reason


def test_missing_required_argument_is_caught():
    span = happy_path_trace()
    span["spans"][2]["input"].pop("amount")
    result = metric.score(task_span=span, expected_tool_calls=EXPECTED_HAPPY_PATH)
    assert result.value == 0.0
    assert "amount" in result.reason

    arg_result = arg_metric.score(task_span=span, expected_tool_calls=EXPECTED_HAPPY_PATH)
    assert arg_result.value == 0.75  # 3 of 4 expected calls fully specified


def test_empty_argument_counts_as_missing():
    span = happy_path_trace()
    span["spans"][3]["input"]["contact"] = "   "
    result = arg_metric.score(task_span=span, expected_tool_calls=EXPECTED_HAPPY_PATH)
    assert result.value < 1.0


def test_nested_tool_spans_are_found():
    """A tool invoked from inside a sub-agent must still be seen."""
    span = happy_path_trace()
    sub_agent = {
        "name": "refund_subagent", "type": "general", "input": {}, "output": {},
        "start_time": 3.0, "end_time": 3.5, "spans": [span["spans"].pop(2)],
    }
    span["spans"].insert(2, sub_agent)
    result = metric.score(task_span=span, expected_tool_calls=EXPECTED_HAPPY_PATH)
    assert result.value == 1.0


def test_empty_trace_fails_loudly_rather_than_passing():
    """The single most important behaviour in this file.

    A metric that scores 1.0 because it received no data is a gate that goes
    green on a completely uninstrumented agent.
    """
    bare = trace([])
    result = metric.score(task_span=bare, expected_tool_calls=EXPECTED_HAPPY_PATH)
    assert result.value == 0.0
    assert result.scoring_failed
    assert "unusable" in result.reason


def test_missing_task_span_fails_loudly():
    result = metric.score(task_span=None, expected_tool_calls=EXPECTED_HAPPY_PATH)
    assert result.value == 0.0
    assert result.scoring_failed


def test_truncated_span_output_is_detected():
    span = happy_path_trace()
    span["spans"][1]["output"] = None  # simulates Opik truncation
    result = metric.score(task_span=span, expected_tool_calls=EXPECTED_HAPPY_PATH)
    assert result.scoring_failed
    assert "lookup_transaction" in result.reason


def test_fixture_is_not_mutated_between_tests():
    a = happy_path_trace()
    b = copy.deepcopy(a)
    metric.score(task_span=a, expected_tool_calls=EXPECTED_HAPPY_PATH)
    assert a == b
