"""1.4 - Tool-input groundedness / hallucination check.

For each tool call, in execution order, judge that call's *arguments* against
only the context that existed **before** it ran.

Three design points, each of which changes the number the metric reports:

1.  **Context is built up incrementally.**  Handing the judge the whole trace at
    once lets a later tool call's output retroactively justify an earlier
    fabricated argument, which understates the hallucination rate.  Here, call
    *n* is judged against the user request plus the outputs of calls 1..n-1 and
    nothing else.

2.  **Opik's built-in ``Hallucination`` judge is reused internally** rather than
    a fresh prompt, so the judgment methodology stays consistent with whatever
    output-level hallucination checking the team already trusts, and there is
    no second prompt template to maintain.  With no model key configured, a
    deterministic fact-grounding judge stands in (see :mod:`eval.facts`).

3.  **Scope is tool arguments only, never the final answer.**  An agent's reply
    can be perfectly grounded while one argument mid-trace is fabricated, and
    vice versa.  Collapsing both into one metric hides which one failed.

This metric depends entirely on 3.1: if upstream span outputs are truncated or
missing, the judge has no context to check against and will systematically
under-flag.  Hence the explicit trace-usability guard rather than a quiet pass.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from eval.opik_compat import Hallucination
from eval.opik_compat import BaseMetric, ScoreResult
from eval.spans import extract_tool_calls, trace_is_usable

__all__ = ["ToolInputGroundednessMetric"]

#: Arguments that are agent-chosen control values rather than factual claims
#: about the customer.  Judging them for groundedness produces noise, not
#: signal.
CONTROL_ARGS = {"reason", "channel", "idempotency_key", "priority"}


class ToolInputGroundednessMetric(BaseMetric):
    def __init__(
        self,
        name: str = "tool_input_groundedness",
        track: bool = True,
        model: Any = None,
        threshold: float = 0.5,
        ignored_args: Optional[set] = None,
    ) -> None:
        super().__init__(name=name, track=track)
        self._hallucination = Hallucination(model=model, track=False)
        self.threshold = threshold
        self.ignored_args = set(ignored_args) if ignored_args is not None else set(CONTROL_ARGS)

    # ------------------------------------------------------------------ #
    def _judge_args(self, call: Dict[str, Any]) -> Dict[str, Any]:
        raw = call.get("input") or {}
        if not isinstance(raw, dict):
            return {"value": raw}
        return {k: v for k, v in raw.items() if k not in self.ignored_args}

    def score(
        self,
        task_span: Any = None,
        input: str = "",
        request_context: Optional[List[Any]] = None,
        **_ignored,
    ) -> ScoreResult:
        """Score one trace.

        ``request_context`` seeds the context with the structured fields the
        agent was *handed* by the channel - the authenticated account number,
        the disputed transaction reference - alongside the raw customer
        message.  Without it the very first tool call always looks fabricated,
        because an account number the session supplied does not appear in the
        customer's prose.

        This is a calibration step, not an escape hatch: everything seeded here
        is an assertion that the agent genuinely received it.  Seeding anything
        the agent did not actually receive is how this metric gets quietly
        neutered, so keep the list to real request fields and review changes to
        it as carefully as the metric code itself.
        """
        problem = trace_is_usable(task_span, min_tool_spans=0)
        if problem:
            return ScoreResult(
                value=0.0,
                name=self.name,
                reason=f"trace unusable: {problem}",
                scoring_failed=True,
            )

        calls = extract_tool_calls(task_span)
        if not calls:
            return ScoreResult(value=1.0, name=self.name, reason="no tool calls in trace")

        context_so_far: List[str] = [str(input)] if input else []
        context_so_far.extend(str(c) for c in (request_context or []))
        flagged: List[str] = []
        judged = 0

        for call in calls:
            args = self._judge_args(call)
            if args:
                judged += 1
                result = self._hallucination.score(
                    input=str(input),
                    output=str(args),
                    context=list(context_so_far) or None,
                )
                # Opik convention: 0.0 = faithful, 1.0 = unfaithful.
                if float(getattr(result, "value", 0.0)) > self.threshold:
                    flagged.append(f"{call['name']}: {getattr(result, 'reason', 'unfaithful')}")

            if call.get("output"):
                # This call's result becomes context for the NEXT call only.
                context_so_far.append(str(call["output"]))

        denominator = judged or 1
        value = 1.0 if not flagged else max(0.0, 1.0 - len(flagged) / denominator)
        return ScoreResult(
            value=round(value, 4),
            name=self.name,
            reason="; ".join(flagged) or "all tool inputs grounded in prior context",
            metadata={
                "tool_calls_judged": judged,
                "flagged_calls": len(flagged),
                "flags": flagged,
            },
        )
