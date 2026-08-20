"""1.3 - Tool-call correctness.

Deterministic, spec-driven comparison of the tool calls the agent *actually*
made against the ones the golden dataset says it should have made.  No LLM
judge: tool selection and ordering are objectively verifiable against a spec,
so a heuristic comparison is cheaper, faster, and fully reproducible run to run
(no judge variance turning a gate flaky).

This is the check that catches the class of bug where the agent arrives at a
correct-looking *answer* through an incorrect *process* - the high-value refund
case in the golden dataset sends the customer's confirmation before the refund
is raised, and the reply text is byte-identical either way.  Exact match (3.2)
cannot see it.  Reading the trace can.

The metric declares a ``task_span`` parameter.  Opik detects that signature and
injects the span tree produced during the task's execution; the offline runner
does the same.  Either way the tree arrives synchronously, in-process, with no
network round-trip and no dependence on server-side indexing.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

from eval.opik_compat import BaseMetric, ScoreResult
from eval.spans import extract_tool_calls, trace_is_usable

__all__ = ["ToolCallCorrectnessMetric", "ToolArgumentValidityMetric", "analyse_tool_calls"]


def _expected_names(expected: Sequence[Dict[str, Any]]) -> List[str]:
    return [str(item.get("name")) for item in expected or []]


def _arg_present(call_input: Dict[str, Any], arg: str) -> bool:
    if not isinstance(call_input, dict) or arg not in call_input:
        return False
    value = call_input[arg]
    return value is not None and str(value).strip() != ""


def _pair_calls(expected: Sequence[Dict[str, Any]], actual: Sequence[Dict[str, Any]]):
    """Greedy name-based pairing so argument checks survive an order mismatch."""
    remaining = list(actual)
    pairs = []
    for spec in expected or []:
        match = next((c for c in remaining if c["name"] == spec.get("name")), None)
        if match is not None:
            remaining.remove(match)
        pairs.append((spec, match))
    return pairs, remaining


def analyse_tool_calls(
    task_span: Any,
    expected_tool_calls: Sequence[Dict[str, Any]],
    order_independent: bool = False,
) -> Dict[str, Any]:
    """Shared analysis used by both metrics below and by the report."""
    actual = extract_tool_calls(task_span)
    actual_names = [c["name"] for c in actual]
    expected_names = _expected_names(expected_tool_calls)

    if order_independent:
        sequence_ok = sorted(actual_names) == sorted(expected_names)
    else:
        sequence_ok = actual_names == expected_names

    missing = [n for n in expected_names if actual_names.count(n) < expected_names.count(n)]
    extra = [n for n in actual_names if expected_names.count(n) < actual_names.count(n)]

    pairs, _unmatched = _pair_calls(expected_tool_calls, actual)
    arg_issues: List[str] = []
    arg_checks_total = 0
    arg_checks_passed = 0
    for spec, call in pairs:
        required = list(spec.get("required_args") or [])
        arg_checks_total += 1
        if call is None:
            arg_issues.append(f"{spec.get('name')}: call never made")
            continue
        absent = [a for a in required if not _arg_present(call["input"], a)]
        if absent:
            arg_issues.append(f"{spec.get('name')}: missing required arg(s) {absent}")
        else:
            arg_checks_passed += 1

    return {
        "actual_names": actual_names,
        "expected_names": expected_names,
        "sequence_ok": sequence_ok,
        "missing": sorted(set(missing)),
        "extra": sorted(set(extra)),
        "arg_issues": arg_issues,
        "arg_checks_total": arg_checks_total,
        "arg_checks_passed": arg_checks_passed,
        "calls": actual,
    }


class ToolCallCorrectnessMetric(BaseMetric):
    """Pass/fail on the whole trajectory: right tools, right order, right args."""

    def __init__(
        self,
        name: str = "tool_call_correctness",
        track: bool = True,
        require_trace: bool = True,
    ) -> None:
        super().__init__(name=name, track=track)
        self.require_trace = require_trace

    def score(
        self,
        task_span: Any = None,
        expected_tool_calls: Optional[Sequence[Dict[str, Any]]] = None,
        order_independent: bool = False,
        **_ignored,
    ) -> ScoreResult:
        expected_tool_calls = expected_tool_calls or []
        min_tools = 1 if expected_tool_calls else 0

        problem = trace_is_usable(task_span, min_tool_spans=min_tools)
        if problem and self.require_trace:
            # Fail loudly rather than scoring 1.0 on an empty trace.  A metric
            # that passes when it has no data is worse than no metric at all.
            return ScoreResult(
                value=0.0,
                name=self.name,
                reason=f"trace unusable: {problem}",
                scoring_failed=True,
            )

        a = analyse_tool_calls(task_span, expected_tool_calls, order_independent)

        problems: List[str] = []
        if not a["sequence_ok"]:
            problems.append(
                f"sequence mismatch: expected {a['expected_names']}, got {a['actual_names']}"
            )
        if a["missing"]:
            problems.append(f"missing calls: {a['missing']}")
        if a["extra"]:
            problems.append(f"unexpected calls: {a['extra']}")
        problems.extend(a["arg_issues"])

        passed = not problems
        return ScoreResult(
            value=1.0 if passed else 0.0,
            name=self.name,
            reason="; ".join(problems) if problems else "tool calls match the expected trajectory",
            metadata={
                "sequence_ok": a["sequence_ok"],
                "actual": a["actual_names"],
                "expected": a["expected_names"],
                "arg_checks_total": a["arg_checks_total"],
                "arg_checks_passed": a["arg_checks_passed"],
            },
        )


class ToolArgumentValidityMetric(BaseMetric):
    """Argument Validity Rate (Section 5.1) as its own gate.

    Split out from tool-call correctness on purpose: a missing required
    argument is close to guaranteed to break the tool call downstream, so it
    gets a zero-tolerance threshold of its own (5.3) rather than being averaged
    into a broader trajectory score where three passing checks can hide it.
    """

    def __init__(self, name: str = "tool_argument_validity", track: bool = True) -> None:
        super().__init__(name=name, track=track)

    def score(
        self,
        task_span: Any = None,
        expected_tool_calls: Optional[Sequence[Dict[str, Any]]] = None,
        order_independent: bool = False,
        **_ignored,
    ) -> ScoreResult:
        expected_tool_calls = expected_tool_calls or []
        if not expected_tool_calls:
            return ScoreResult(value=1.0, name=self.name, reason="no expected tool calls declared")

        a = analyse_tool_calls(task_span, expected_tool_calls, order_independent)
        total = a["arg_checks_total"] or 1
        value = a["arg_checks_passed"] / total
        return ScoreResult(
            value=round(value, 4),
            name=self.name,
            reason="; ".join(a["arg_issues"]) or "all required arguments present on every expected call",
            metadata={
                "arg_checks_total": a["arg_checks_total"],
                "arg_checks_passed": a["arg_checks_passed"],
            },
        )
