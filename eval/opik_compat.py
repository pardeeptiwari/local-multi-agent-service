"""One import surface for Opik primitives, with working offline fallbacks.

Every metric in ``eval/metrics/`` imports ``BaseMetric`` and ``ScoreResult``
from here rather than from ``opik`` directly.  When Opik is installed the real
classes are re-exported unchanged, so the metrics are genuine Opik metrics and
their scores land in the Opik experiment view.  When it is not, tiny local
equivalents with the same API keep the whole suite runnable with zero
credentials.

The same idea applies to the three built-in metrics the design doc leans on:

* ``Equals``        (3.2) - trivially reimplemented offline.
* ``Hallucination`` (3.4) - offline fallback is the deterministic fact-grounding
  judge in :mod:`eval.facts`.
* ``GEval``         (3.5) - offline fallback is a transparent rubric heuristic.

:func:`judge_backend` reports which one is actually in play, and the CI gate
uses it to decide whether the LLM-judge thresholds are allowed to gate a build.
Scoring a build on a placeholder judge would be worse than not scoring it.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from agents.observability import opik_enabled
from eval import facts

__all__ = [
    "ScoreResult",
    "BaseMetric",
    "Equals",
    "Hallucination",
    "GEval",
    "judge_backend",
    "using_real_opik_metrics",
    "judge_model_name",
]


# --------------------------------------------------------------------------- #
# Capability detection
# --------------------------------------------------------------------------- #
def _model_key_present() -> bool:
    return any(
        os.getenv(k)
        for k in (
            "OPENAI_API_KEY",
            "ANTHROPIC_API_KEY",
            "AZURE_OPENAI_API_KEY",
            "GEMINI_API_KEY",
            "OPIK_JUDGE_MODEL_KEY",
        )
    )


def judge_model_name() -> str:
    return os.getenv("EVAL_JUDGE_MODEL", "gpt-4o-mini")


def using_real_opik_metrics() -> bool:
    """True when Opik's own metric implementations are importable."""
    try:
        import opik.evaluation.metrics  # noqa: F401
    except Exception:
        return False
    return True


def judge_backend() -> str:
    """``"geval:<model>"`` when a real LLM judge is wired, else ``"heuristic"``."""
    if using_real_opik_metrics() and _model_key_present():
        return f"geval:{judge_model_name()}"
    return "heuristic"


# --------------------------------------------------------------------------- #
# Offline primitives
# --------------------------------------------------------------------------- #
@dataclass
class _ScoreResult:
    value: float
    name: str = "score"
    reason: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    scoring_failed: bool = False


class _BaseMetric:
    """Minimal stand-in for ``opik.evaluation.metrics.base_metric.BaseMetric``."""

    def __init__(self, name: str = "metric", track: bool = True) -> None:
        self.name = name
        self.track = track

    def score(self, *args, **kwargs) -> "_ScoreResult":  # pragma: no cover - abstract
        raise NotImplementedError


class _Equals(_BaseMetric):
    def __init__(self, name: str = "equals", case_sensitive: bool = False, track: bool = True):
        super().__init__(name=name, track=track)
        self.case_sensitive = case_sensitive

    def score(self, output: str = "", reference: str = "", **_ignored) -> _ScoreResult:
        a, b = str(output).strip(), str(reference).strip()
        if not self.case_sensitive:
            a, b = a.casefold(), b.casefold()
        # Collapse incidental whitespace: a doubled space is not the failure
        # mode this check exists to catch.
        a, b = " ".join(a.split()), " ".join(b.split())
        equal = a == b
        return _ScoreResult(
            value=1.0 if equal else 0.0,
            name=self.name,
            reason="exact match" if equal else f"expected {b!r}, got {a!r}",
        )


class _HeuristicHallucination(_BaseMetric):
    """Deterministic stand-in for Opik's ``Hallucination`` metric.

    Same contract as the real one: **0.0 = faithful, 1.0 = unfaithful**.
    """

    def __init__(self, name: str = "hallucination", model: Any = None, track: bool = True):
        super().__init__(name=name, track=track)
        self.model = model

    def score(self, input: str = "", output: str = "", context=None, **_ignored) -> _ScoreResult:
        pool = list(context or [])
        if input:
            pool.append(input)
        ungrounded = facts.ungrounded_facts(output, pool)
        if not ungrounded:
            return _ScoreResult(value=0.0, name=self.name, reason="all checkable facts appear in context")
        rendered = ", ".join(f"{facts.describe(f)[0]} {facts.describe(f)[1]!r}" for f in ungrounded)
        return _ScoreResult(
            value=1.0,
            name=self.name,
            reason=f"not supported by context: {rendered}",
            metadata={"ungrounded_facts": ungrounded},
        )


class _HeuristicGEval(_BaseMetric):
    """Transparent rubric stand-in for ``GEval`` when no judge model is available.

    It scores structural properties of a reply (does it commit to an outcome,
    does it reference the transaction, is it more than a stub) rather than
    pretending to grade nuance.  ``judge_backend()`` reports ``"heuristic"`` so
    the CI gate knows not to treat these numbers as a release signal.
    """

    def __init__(
        self,
        name: str = "g_eval_metric",
        task_introduction: str = "",
        evaluation_criteria: str = "",
        track: bool = True,
        **_ignored,
    ):
        super().__init__(name=name, track=track)
        self.task_introduction = task_introduction
        self.evaluation_criteria = evaluation_criteria

    def score(self, input: str = "", output: str = "", **kwargs) -> _ScoreResult:
        text = str(output or "").strip()
        if not text:
            return _ScoreResult(value=0.0, name=self.name, reason="empty reply")

        reasons: List[str] = []
        value = 0.55

        committed = any(
            phrase in text.lower()
            for phrase in ("has been processed", "no refund has been raised", "could not verify")
        )
        if committed:
            value += 0.20
        else:
            reasons.append("does not state a definite outcome")

        reference = str(kwargs.get("transaction_reference") or "")
        if reference and reference.lower() in text.lower():
            value += 0.15
        elif reference:
            reasons.append("does not name the disputed transaction")

        if len(text.split()) >= 12:
            value += 0.10
        else:
            reasons.append("reply is very short")

        value = round(min(value, 1.0), 4)
        return _ScoreResult(
            value=value,
            name=self.name,
            reason="; ".join(reasons) or "clear, specific, and states the outcome",
            metadata={"backend": "heuristic"},
        )


# --------------------------------------------------------------------------- #
# Export: real Opik classes when available, fallbacks otherwise
# --------------------------------------------------------------------------- #
if using_real_opik_metrics():  # pragma: no cover - requires the opik package
    from opik.evaluation.metrics import base_metric as _opik_base
    from opik.evaluation.metrics import score_result as _opik_score

    BaseMetric = _opik_base.BaseMetric  # type: ignore[assignment]
    ScoreResult = _opik_score.ScoreResult  # type: ignore[assignment]

    from opik.evaluation.metrics import Equals as _OpikEquals  # type: ignore

    Equals = _OpikEquals  # type: ignore[assignment]

    if _model_key_present():
        from opik.evaluation.metrics import GEval as _OpikGEval  # type: ignore
        from opik.evaluation.metrics import Hallucination as _OpikHallucination  # type: ignore

        GEval = _OpikGEval  # type: ignore[assignment]
        Hallucination = _OpikHallucination  # type: ignore[assignment]
    else:
        GEval = _HeuristicGEval  # type: ignore[assignment]
        Hallucination = _HeuristicHallucination  # type: ignore[assignment]
else:
    BaseMetric = _BaseMetric  # type: ignore[assignment]
    ScoreResult = _ScoreResult  # type: ignore[assignment]
    Equals = _Equals  # type: ignore[assignment]
    Hallucination = _HeuristicHallucination  # type: ignore[assignment]
    GEval = _HeuristicGEval  # type: ignore[assignment]


def opik_tracing_active() -> bool:
    return opik_enabled()
