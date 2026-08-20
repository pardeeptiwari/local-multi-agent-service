"""Section 5.3 gating thresholds and Section 5.2 composite weights.

Single source of truth, imported by both the CI gate and the report writer, so
a number can never drift between "what we print" and "what we enforce".

These are *starting points*.  Calibrate them against your own golden dataset's
baseline run before treating them as a contract - a threshold copied from a
design document and never re-derived is a threshold nobody trusts.
"""

from __future__ import annotations

import os
from typing import Dict

THRESHOLDS: Dict[str, float] = {
    # Deterministic tasks should very rarely fail; the bar tolerates only
    # edge-case ambiguity.
    "exact_match": float(os.getenv("GATE_EXACT_MATCH", "0.90")),
    # Process errors are structural bugs, not judgement calls - higher bar than
    # the subjective metrics.
    "tool_call_correctness": float(os.getenv("GATE_TOOL_CALL_CORRECTNESS", "0.95")),
    # A missing required argument is close to guaranteed to break the tool call
    # downstream. Zero tolerance.
    "tool_argument_validity": float(os.getenv("GATE_ARG_VALIDITY", "1.00")),
    # Fabricated data sent to a tool is a correctness *and* trust issue.
    "tool_input_groundedness": float(os.getenv("GATE_GROUNDEDNESS", "0.98")),
    # Some subjectivity is expected in open-ended grading.
    "g_eval_metric": float(os.getenv("GATE_JUDGE_AVERAGE", "0.85")),
}

#: No single trace may score below this - catches one badly broken case hiding
#: inside a healthy average.
JUDGE_FLOOR = float(os.getenv("GATE_JUDGE_FLOOR", "0.50"))

#: Composite is a dashboard summary only, never the gate itself: averaging can
#: mask one badly-failing category behind three passing ones (Section 5.2).
COMPOSITE_WEIGHTS: Dict[str, float] = {
    "exact_match": 0.20,
    "tool_call_correctness": 0.30,
    "tool_input_groundedness": 0.30,
    "g_eval_metric": 0.20,
}

#: Metrics whose thresholds only gate a build when a real LLM judge is wired
#: up.  Gating on a placeholder judge is worse than not gating at all.
JUDGE_DEPENDENT = {"g_eval_metric"}
