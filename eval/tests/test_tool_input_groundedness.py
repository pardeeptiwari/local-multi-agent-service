"""Calibrate 1.4, including the property that makes it worth having:
context is what existed *before* each call, never the whole trace.
"""

from __future__ import annotations

from eval.facts import extract_facts, ungrounded_facts
from eval.metrics import ToolInputGroundednessMetric
from eval.tests.fixtures import happy_path_trace, tool, trace

REQUEST = "I've been charged twice for the same Woolworths purchase."
REQUEST_CONTEXT = [
    "authenticated account_number: 083-004 1129 5567",
    "disputed transaction_reference: TXN-88213047",
]

metric = ToolInputGroundednessMetric()


def _score(span):
    return metric.score(task_span=span, input=REQUEST, request_context=REQUEST_CONTEXT)


def test_grounded_trace_scores_one():
    result = _score(happy_path_trace())
    assert result.value == 1.0


def test_fabricated_email_is_flagged():
    span = happy_path_trace()
    span["spans"][3]["input"].update({"channel": "email", "contact": "priya.raman@example.com"})
    result = _score(span)
    assert result.value < 1.0
    assert "send_confirmation" in result.reason
    assert "example.com" in result.reason


def test_fabricated_amount_is_flagged():
    span = happy_path_trace()
    span["spans"][2]["input"]["amount"] = "450.00"  # ledger says 45.00
    result = _score(span)
    assert result.value < 1.0
    assert "450.00" in result.reason


def test_later_output_cannot_retroactively_justify_an_earlier_argument():
    """The whole reason context is accumulated incrementally.

    Here a *later* tool call reveals the email address that an *earlier* call
    already used.  Judging against the full trace would call this grounded and
    understate the hallucination rate; judging against prior context only -
    correctly - does not.
    """
    span = trace(
        [
            tool("verify_customer", {"account_number": "083-004 1129 5567"},
                 {"verified": True, "mobile": "0455 118 902"}, start=1.0),
            tool("send_confirmation",
                 {"channel": "email", "contact": "guessed.address@examplemail.com.au",
                  "message": "Your refund is being processed."},
                 {"delivered": True}, start=2.0),
            tool("load_contact_preferences", {"account_number": "083-004 1129 5567"},
                 {"email": "guessed.address@examplemail.com.au"}, start=3.0),
        ]
    )
    result = _score(span)
    assert result.value < 1.0
    assert "guessed.address@examplemail.com.au" in result.reason


def test_control_arguments_are_not_judged():
    """`reason`/`channel` are agent choices, not factual claims about the customer."""
    span = happy_path_trace()
    span["spans"][2]["input"]["reason"] = "suspected_merchant_duplicate_posting"
    assert _score(span).value == 1.0


def test_missing_span_output_fails_loudly():
    span = happy_path_trace()
    span["spans"][0]["output"] = None
    result = _score(span)
    assert result.scoring_failed
    assert result.value == 0.0


# --------------------------------------------------------------------------- #
# Fact extraction - the engine behind the offline judge
# --------------------------------------------------------------------------- #
def test_amount_normalisation_matches_across_formats():
    """The ledger writes 2150.00; the customer message writes $2,150.00."""
    assert extract_facts("amount 2150.00") == extract_facts("total of $2,150.00")


def test_phone_normalisation_ignores_spacing():
    assert extract_facts("0455 118 902") == extract_facts("0455118902")


def test_prose_is_not_treated_as_a_fact():
    """Flagging unmatched English words would make the gate untrustworthy."""
    assert ungrounded_facts("we are very sorry about this inconvenience", ["refund request"]) == []


def test_unknown_reference_is_ungrounded():
    assert ungrounded_facts("TXN-11112222", ["TXN-88213047"]) == ["ref:TXN11112222"]
