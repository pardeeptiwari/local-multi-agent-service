"""Does the gate actually catch anything?

A green suite against a correct agent proves the code runs, not that it
detects. These tests re-introduce each known defect and assert the *specific*
metric that is supposed to notice does, and that the ones that are supposed to
stay blind stay blind - because that blindness is the argument for having the
other metrics at all.

Each dataset item declares its own ``expected_signals``; this file is the
assertion that the harness reproduces that declaration.
"""

from __future__ import annotations

import pytest

from agents import config
from eval.run_step1_eval import run_step1_evaluation
from eval.thresholds import THRESHOLDS

GATED = ["exact_match", "tool_call_correctness", "tool_argument_validity", "tool_input_groundedness"]


@pytest.fixture(scope="module")
def buggy_result():
    with config.defects(sequence_bug=True, fabrication_bug=True):
        return run_step1_evaluation(experiment_name="step1_with_known_defects")


@pytest.fixture(scope="module")
def clean_result():
    with config.defects(sequence_bug=False, fabrication_bug=False):
        return run_step1_evaluation(experiment_name="step1_corrected_agent")


# --------------------------------------------------------------------------- #
# The corrected agent: everything green
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("metric", GATED)
def test_corrected_agent_clears_every_threshold(clean_result, metric):
    score = clean_result.aggregate(metric)
    assert score >= THRESHOLDS[metric], f"{metric}={score:.2f} on a defect-free agent"


def test_corrected_agent_has_no_failures(clean_result):
    assert clean_result.failures() == []


# --------------------------------------------------------------------------- #
# The buggy agent: exactly the signals the dataset declares
# --------------------------------------------------------------------------- #
def _row(result, case_id):
    return next(r for r in result.rows if r["id"] == case_id)


@pytest.mark.parametrize(
    "case_id,metric",
    [
        (item_id, metric)
        for item_id, signals in [
            ("TXN-88213047", {"exact_match": "pass", "tool_call_correctness": "pass", "tool_input_groundedness": "pass"}),
            ("TXN-99120456", {"exact_match": "pass", "tool_call_correctness": "fail", "tool_input_groundedness": "pass"}),
            ("TXN-77340192", {"exact_match": "fail", "tool_call_correctness": "pass", "tool_input_groundedness": "fail"}),
            ("TXN-00000000", {"exact_match": "pass", "tool_call_correctness": "pass", "tool_input_groundedness": "pass"}),
        ]
        for metric in signals
    ],
)
def test_case_produces_its_declared_signal(buggy_result, case_id, metric):
    from eval.datasets.step1_golden_dataset import load_dataset

    declared = {item["id"]: item["expected_signals"] for item in load_dataset()}[case_id][metric]
    value = _row(buggy_result, case_id)["scores"][metric]["value"]
    passed = value >= 1.0

    assert passed is (declared == "pass"), (
        f"{case_id}/{metric} scored {value:.2f}; dataset declares it should {declared}. "
        f"Reason given: {_row(buggy_result, case_id)['scores'][metric].get('reason')}"
    )


def test_sequence_bug_is_invisible_to_exact_match_but_visible_in_the_trace(buggy_result):
    """The headline argument of Section 3.3, asserted rather than asserted-in-prose."""
    row = _row(buggy_result, "TXN-99120456")
    assert row["scores"]["exact_match"]["value"] == 1.0
    assert row["scores"]["tool_call_correctness"]["value"] == 0.0
    assert row["tool_calls"].index("send_confirmation") < row["tool_calls"].index("raise_refund")


def test_fabrication_is_invisible_to_tool_call_correctness(buggy_result):
    """Right tools, right order - only argument groundedness sees the problem."""
    row = _row(buggy_result, "TXN-77340192")
    assert row["scores"]["tool_call_correctness"]["value"] == 1.0
    assert row["scores"]["tool_input_groundedness"]["value"] < 1.0
    assert "example.com" in row["scores"]["tool_input_groundedness"]["reason"]


def test_the_gate_would_actually_fail_on_the_buggy_agent(buggy_result):
    failing = {f["metric"] for f in buggy_result.failures()}
    assert "tool_call_correctness" in failing
    assert "tool_input_groundedness" in failing
    assert "exact_match" in failing


# --------------------------------------------------------------------------- #
# Isolating one defect at a time
# --------------------------------------------------------------------------- #
def test_sequence_bug_alone_does_not_move_groundedness():
    with config.defects(sequence_bug=True, fabrication_bug=False):
        result = run_step1_evaluation()
    assert result.aggregate("tool_input_groundedness") == 1.0
    assert result.aggregate("tool_call_correctness") < THRESHOLDS["tool_call_correctness"]


def test_fabrication_bug_alone_does_not_move_tool_call_correctness():
    with config.defects(sequence_bug=False, fabrication_bug=True):
        result = run_step1_evaluation()
    assert result.aggregate("tool_call_correctness") == 1.0
    assert result.aggregate("tool_input_groundedness") < THRESHOLDS["tool_input_groundedness"]
