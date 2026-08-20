"""Runtime configuration for the reference agent.

Two things live here:

* **Version metadata** - stamped onto every trace via
  ``update_current_trace`` so results can be sliced by model / prompt /
  playbook version (Section 3.1, and the input to Step-3 regression work).
* **Defect flags** - the reference agent ships with two *deliberate*,
  individually toggleable bugs.  They exist so the eval suite can be shown
  catching real failures rather than asserting on a happy path.  Turn them off
  and the same gate goes green, which is the demonstration that the metrics
  measure the agent and not the harness.
"""

from __future__ import annotations

import contextlib
import os

MODEL_VERSION = os.getenv("MODEL_VERSION", "support-agent-llm-2026.06")
PROMPT_VERSION = os.getenv("PROMPT_VERSION", "refund-prompt-v7")
PLAYBOOK_VERSION = os.getenv("PLAYBOOK_VERSION", "au-retail-refunds-v3")
ENVIRONMENT = os.getenv("ENVIRONMENT", "local")

#: Refunds at or above this amount follow the high-value approval path.
HIGH_VALUE_REFUND_THRESHOLD = float(os.getenv("HIGH_VALUE_REFUND_THRESHOLD", "1000"))


def _flag(name: str, default: str = "0") -> bool:
    return str(os.getenv(name, default)).strip().lower() in {"1", "true", "yes", "on"}


#
# Both default to **off**, so a fresh clone has a green build.  Turning one on
# is how you demonstrate - or regression-test - that the gate actually bites:
# ``make demo-bugs``, or the ``defects`` context manager below.
#
#: BUG 1 - on the high-value path the agent sends the customer confirmation
#: *before* the refund is actually raised.  The reply text the customer sees is
#: identical either way, so exact-match scoring cannot see this.  Only a check
#: against the trace (3.3) catches it.
SEQUENCE_BUG_ENABLED = _flag("SEQUENCE_BUG_ENABLED")

#: BUG 2 - when the playbook demands a written confirmation but the customer
#: has no email on file, the agent invents a plausible address instead of
#: falling back to SMS.  The tool call itself is the right tool in the right
#: position, so 3.3 passes; only groundedness of the *arguments* (3.4) catches
#: it.
FABRICATION_BUG_ENABLED = _flag("FABRICATION_BUG_ENABLED")


def defect_flags() -> dict:
    return {
        "sequence_bug_enabled": SEQUENCE_BUG_ENABLED,
        "fabrication_bug_enabled": FABRICATION_BUG_ENABLED,
    }


@contextlib.contextmanager
def defects(sequence_bug: bool = False, fabrication_bug: bool = False):
    """Temporarily re-introduce a known bug.

    Used by the "does the gate actually catch anything?" tests.  A green suite
    against a correct agent proves nothing on its own - it has to be paired
    with a run where a real defect is present and the gate goes red.
    """
    global SEQUENCE_BUG_ENABLED, FABRICATION_BUG_ENABLED
    previous = (SEQUENCE_BUG_ENABLED, FABRICATION_BUG_ENABLED)
    SEQUENCE_BUG_ENABLED, FABRICATION_BUG_ENABLED = sequence_bug, fabrication_bug
    try:
        yield
    finally:
        SEQUENCE_BUG_ENABLED, FABRICATION_BUG_ENABLED = previous


def trace_metadata(session_id: str) -> dict:
    return {
        "session_id": session_id,
        "model_version": MODEL_VERSION,
        "prompt_version": PROMPT_VERSION,
        "playbook_version": PLAYBOOK_VERSION,
        "environment": ENVIRONMENT,
        **defect_flags(),
    }
