"""Hand-built span trees for unit-testing the metrics in isolation.

Written as plain dicts on purpose: it proves the metrics work against any of
the three span shapes they can receive (our SpanModel, Opik's, a dict), and it
lets a test describe a pathological trace - truncated output, out-of-order
timestamps, a tool that was never called - that would be awkward to provoke
from the real agent.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional


def tool(
    name: str,
    inputs: Dict[str, Any],
    output: Optional[Dict[str, Any]] = None,
    start: float = 0.0,
) -> Dict[str, Any]:
    return {
        "name": name,
        "type": "tool",
        "input": inputs,
        "output": output if output is not None else {"ok": True},
        "start_time": start,
        "end_time": start + 0.01,
        "spans": [],
    }


def trace(children: List[Dict[str, Any]], name: str = "support_agent") -> Dict[str, Any]:
    return {
        "name": name,
        "type": "general",
        "input": {"customer_request": "refund please"},
        "output": {"output": "done"},
        "start_time": 0.0,
        "end_time": 1.0,
        "metadata": {"model_version": "test"},
        "spans": children,
    }


def happy_path_trace() -> Dict[str, Any]:
    return trace(
        [
            tool("verify_customer", {"account_number": "083-004 1129 5567"},
                 {"verified": True, "mobile": "0455 118 902"}, start=1.0),
            tool("lookup_transaction",
                 {"account_number": "083-004 1129 5567", "transaction_reference": "TXN-88213047"},
                 {"found": True, "amount": "45.00", "transaction_reference": "TXN-88213047"}, start=2.0),
            tool("raise_refund", {"transaction_reference": "TXN-88213047", "amount": "45.00"},
                 {"refund_id": "RFND-70001", "status": "processed"}, start=3.0),
            tool("send_confirmation",
                 {"channel": "sms", "contact": "0455 118 902",
                  "message": "Refund of $45.00 for transaction TXN-88213047 has been processed."},
                 {"delivered": True}, start=4.0),
        ]
    )


EXPECTED_HAPPY_PATH = [
    {"name": "verify_customer", "required_args": ["account_number"]},
    {"name": "lookup_transaction", "required_args": ["transaction_reference"]},
    {"name": "raise_refund", "required_args": ["transaction_reference", "amount"]},
    {"name": "send_confirmation", "required_args": ["channel", "contact", "message"]},
]
