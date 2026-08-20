"""Section 6 - the build gate.

Deliberately a plain PyTest module.  A Step-1 regression then fails the build
the exact same way any other failing unit test does: no separate dashboard to
watch, no manual sign-off step to remember, and it reuses the CI runner and
failure-reporting path the team already has rather than introducing a second,
parallel gating mechanism.

One assertion per metric rather than one big compound assert, so a red build
names the metric that broke in the test-report line itself.
"""

from __future__ import annotations

import pytest

from eval.opik_compat import judge_backend
from eval.reporting import write_html, write_json, write_markdown
from eval.run_step1_eval import ARTIFACT_DIR, run_step1_evaluation
from eval.thresholds import JUDGE_FLOOR, THRESHOLDS


@pytest.fixture(scope="module")
def result():
    """One evaluation run shared by every assertion below.

    Run once, assert many: re-running the agent per metric would multiply LLM
    judge cost by the number of thresholds for no additional signal.
    """
    res = run_step1_evaluation()
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    write_json(res, ARTIFACT_DIR / "step1_results.json")
    write_markdown(res, ARTIFACT_DIR / "step1_report.md")
    write_html(res, ARTIFACT_DIR / "step1_report.html")
    return res


def _explain(result, metric: str) -> str:
    offenders = [
        f"{row['id']}={row['scores'][metric]['value']:.2f} ({row['scores'][metric].get('reason')})"
        for row in result.rows
        if metric in row["scores"] and row["scores"][metric]["value"] < 1.0
    ]
    return "; ".join(offenders) or "no per-case detail"


# --------------------------------------------------------------------------- #
# 1.2 Exact match
# --------------------------------------------------------------------------- #
def test_exact_match_rate(result):
    threshold = THRESHOLDS["exact_match"]
    score = result.aggregate("exact_match")
    assert score >= threshold, f"exact_match {score:.2f} < {threshold:.2f} :: {_explain(result, 'exact_match')}"


# --------------------------------------------------------------------------- #
# 1.3 Tool call correctness
# --------------------------------------------------------------------------- #
def test_tool_call_correctness_rate(result):
    threshold = THRESHOLDS["tool_call_correctness"]
    score = result.aggregate("tool_call_correctness")
    assert score >= threshold, (
        f"tool_call_correctness {score:.2f} < {threshold:.2f} :: "
        f"{_explain(result, 'tool_call_correctness')}"
    )


def test_argument_validity_rate(result):
    """Zero tolerance: a missing required argument breaks the tool downstream."""
    threshold = THRESHOLDS["tool_argument_validity"]
    score = result.aggregate("tool_argument_validity")
    assert score >= threshold, (
        f"tool_argument_validity {score:.2f} < {threshold:.2f} :: "
        f"{_explain(result, 'tool_argument_validity')}"
    )


# --------------------------------------------------------------------------- #
# 1.4 Tool input groundedness
# --------------------------------------------------------------------------- #
def test_tool_input_groundedness_rate(result):
    threshold = THRESHOLDS["tool_input_groundedness"]
    score = result.aggregate("tool_input_groundedness")
    assert score >= threshold, (
        f"tool_input_groundedness {score:.2f} < {threshold:.2f} :: "
        f"{_explain(result, 'tool_input_groundedness')}"
    )


# --------------------------------------------------------------------------- #
# 1.5 LLM judge - average and floor
# --------------------------------------------------------------------------- #
def _require_real_judge():
    if judge_backend().startswith("heuristic"):
        pytest.skip(
            "No LLM judge configured (set OPENAI_API_KEY or another provider key). "
            "The heuristic stand-in reports a score but must not gate a release."
        )


def test_llm_judge_average(result):
    _require_real_judge()
    threshold = THRESHOLDS["g_eval_metric"]
    score = result.aggregate("g_eval_metric")
    assert score >= threshold, f"g_eval average {score:.2f} < {threshold:.2f} :: {_explain(result, 'g_eval_metric')}"


def test_llm_judge_floor(result):
    """Catches one badly broken case hiding inside a healthy average."""
    _require_real_judge()
    score = result.min("g_eval_metric")
    assert score >= JUDGE_FLOOR, f"worst-case g_eval {score:.2f} < {JUDGE_FLOOR:.2f} :: {_explain(result, 'g_eval_metric')}"


# --------------------------------------------------------------------------- #
# Harness integrity - the gate is only worth as much as the data behind it
# --------------------------------------------------------------------------- #
def test_no_metric_failed_to_score(result):
    """A metric that errored, or scored an empty trace, must not read as a pass."""
    broken = [
        f"{row['id']}/{name}: {score.get('reason')}"
        for row in result.rows
        for name, score in row["scores"].items()
        if score.get("scoring_failed")
    ]
    assert not broken, "metrics failed to score: " + "; ".join(broken)


def test_every_case_produced_a_trace(result):
    empty = [row["id"] for row in result.rows if not row["tool_calls"]]
    assert not empty, (
        f"cases produced no tool spans: {empty}. Instrumentation is missing - "
        "every trace-based metric would silently pass."
    )
