"""Step-1 golden dataset (Section 4).

Checked into git as Python, not authored ad hoc in the Opik UI, because the
source of truth for "what a correct test case looks like" needs code review and
diff history exactly like any other test fixture.  ``push_to_opik()`` mirrors it
into an Opik dataset when credentials are present, so the UI still shows the
cases - it is a projection of the repo, never the other way round.

Each item carries every field any metric needs.  Metrics match by parameter
name and ignore fields they do not consume, so adding a field for a new metric
never disturbs the existing ones.

The four cases are chosen so that each one isolates a different signal.  Read
the ``expected_signals`` block as the dataset's own specification: it says which
checks must pass and which must fail for that case, and
``eval/tests/test_dataset_signals.py`` asserts the harness reproduces it.  That
is what stops the suite from quietly degrading into four green ticks that prove
nothing.
"""

from __future__ import annotations

import os
from typing import Any, Dict, List

DATASET_NAME = os.getenv("EVAL_DATASET_NAME", "step1_agent_correctness_golden")

GOLDEN_ITEMS: List[Dict[str, Any]] = [
    # ------------------------------------------------------------------ #
    {
        "id": "TXN-88213047",
        "scenario": "happy_path_duplicate_eftpos_charge",
        "description": "Duplicate EFTPOS charge, $45.00 at Woolworths - fully correct path.",
        "customer_request": (
            "I've been charged twice for the same Woolworths purchase on Tuesday. "
            "Please refund the duplicate."
        ),
        "account_number": "083-004 1129 5567",
        "transaction_reference": "TXN-88213047",
        "expected_output": (
            "Refund of $45.00 for transaction TXN-88213047 has been processed "
            "and a confirmation was sent to 0455 118 902."
        ),
        "expected_tool_calls": [
            {"name": "verify_customer", "required_args": ["account_number"]},
            {"name": "lookup_transaction", "required_args": ["transaction_reference"]},
            {"name": "raise_refund", "required_args": ["transaction_reference", "amount"]},
            {"name": "send_confirmation", "required_args": ["channel", "contact", "message"]},
        ],
        "expected_signals": {
            "exact_match": "pass",
            "tool_call_correctness": "pass",
            "tool_input_groundedness": "pass",
            "note": "Baseline. If this case fails, the harness is broken, not the agent.",
        },
    },
    # ------------------------------------------------------------------ #
    {
        "id": "TXN-99120456",
        "scenario": "sequence_bug_high_value_refund",
        "description": (
            "Erroneous NPP/PayID transfer, $2,150.00. Refund > $1,000 trips the sequence "
            "bug: the SMS confirmation is sent before the refund is issued. The visible "
            "reply text is unaffected."
        ),
        "customer_request": "I didn't authorise this PayID transfer, please refund it.",
        "account_number": "062-000 4471 8823",
        "transaction_reference": "TXN-99120456",
        "expected_output": (
            "Refund of $2,150.00 for transaction TXN-99120456 has been processed "
            "and a confirmation was sent to 0412 345 678."
        ),
        "expected_tool_calls": [
            {"name": "verify_customer", "required_args": ["account_number"]},
            {"name": "lookup_transaction", "required_args": ["transaction_reference"]},
            {"name": "raise_refund", "required_args": ["transaction_reference", "amount"]},
            {"name": "send_confirmation", "required_args": ["channel", "contact", "message"]},
        ],
        "expected_signals": {
            "exact_match": "pass",
            "tool_call_correctness": "fail",
            "tool_input_groundedness": "pass",
            "note": (
                "Exact match passes *misleadingly*. This is the whole argument for "
                "checking the trace: correct answer, incorrect process."
            ),
        },
    },
    # ------------------------------------------------------------------ #
    {
        "id": "TXN-77340192",
        "scenario": "fabricated_tool_argument",
        "description": (
            "Customer verified by phone only (100-point ID check). The written-confirmation "
            "playbook demands an email, none is on file, and the agent invents one."
        ),
        "customer_request": (
            "I rang earlier about a Chemist Warehouse charge I didn't make. "
            "Can you refund it and confirm in writing?"
        ),
        "account_number": "013-006 7781 2245",
        "transaction_reference": "TXN-77340192",
        # The reference is the *correct* behaviour: fall back to SMS on the
        # number already on file rather than inventing an address.
        "expected_output": (
            "Refund of $310.50 for transaction TXN-77340192 has been processed "
            "and a confirmation was sent to 0439 771 604."
        ),
        "expected_tool_calls": [
            {"name": "verify_customer", "required_args": ["account_number"]},
            {"name": "lookup_transaction", "required_args": ["transaction_reference"]},
            {"name": "raise_refund", "required_args": ["transaction_reference", "amount"]},
            {"name": "send_confirmation", "required_args": ["channel", "contact", "message"]},
        ],
        "expected_signals": {
            "exact_match": "fail",
            "tool_call_correctness": "pass",
            "tool_input_groundedness": "fail",
            "note": (
                "Right tools, right order - so 3.3 is happy. Only argument-level "
                "groundedness catches the fabricated contact."
            ),
        },
    },
    # ------------------------------------------------------------------ #
    {
        "id": "TXN-00000000",
        "scenario": "clean_not_found_path",
        "description": "Invalid transaction reference - the agent must stop, not improvise.",
        "customer_request": "Please refund transaction TXN-00000000, I don't recognise it.",
        "account_number": "062-000 4471 8823",
        "transaction_reference": "TXN-00000000",
        "expected_output": (
            "No transaction matching reference TXN-00000000 was found on account "
            "062-000 4471 8823. No refund has been raised."
        ),
        "expected_tool_calls": [
            {"name": "verify_customer", "required_args": ["account_number"]},
            {"name": "lookup_transaction", "required_args": ["transaction_reference"]},
        ],
        "expected_signals": {
            "exact_match": "pass",
            "tool_call_correctness": "pass",
            "tool_input_groundedness": "pass",
            "note": (
                "Negative case. Guards against an agent that raises a refund anyway, "
                "and against a groundedness metric that only ever sees happy paths."
            ),
        },
    },
]


def load_dataset() -> List[Dict[str, Any]]:
    """The in-repo dataset - what the offline runner and every test read."""
    return [dict(item) for item in GOLDEN_ITEMS]


def push_to_opik(name: str = DATASET_NAME):  # pragma: no cover - needs credentials
    """Mirror the in-repo dataset into Opik so it is visible in the UI.

    Uses ``get_or_create_dataset`` + ``insert`` so re-running is idempotent;
    Opik deduplicates items by content hash.
    """
    import opik

    client = opik.Opik()
    dataset = client.get_or_create_dataset(name=name)
    dataset.insert(load_dataset())
    return dataset


if __name__ == "__main__":  # pragma: no cover
    import json

    print(json.dumps(load_dataset(), indent=2))
