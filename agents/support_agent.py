"""Reference AU retail-banking refund agent, instrumented per Section 3.1.

Every tool call is wrapped with ``@track`` - not just the outer agent function.
That is the single most important decision in Step 1: every metric downstream
(3.3 tool-call correctness, 3.4 tool-input groundedness, and Step 2's playbook
checks later) reads the *nested span tree*.  None of them work on a trace that
only records a top-level input and output.

The agent is written as plain deterministic Python rather than an LLM loop on
purpose.  The harness is what is being demonstrated here, and a deterministic
agent makes the failure modes reproducible: the two bugs below fire on exactly
the cases the golden dataset says they should, every run.  Replace the body of
:func:`run_agent` with a real LLM planner and none of the eval code changes -
it only ever reads spans.
"""

from __future__ import annotations

import uuid
from decimal import Decimal
from typing import Any, Dict, List, Optional

from agents import backends, config
from agents.observability import capture_trace, track, update_current_trace

__all__ = [
    "verify_customer",
    "lookup_transaction",
    "raise_refund",
    "send_confirmation",
    "run_agent",
    "run_agent_traced",
]


def _money(amount: str) -> str:
    """'2150.00' -> '$2,150.00'"""
    return f"${Decimal(str(amount)):,.2f}"


# --------------------------------------------------------------------------- #
# Tools - one decorator each, that is the entire instrumentation cost
# --------------------------------------------------------------------------- #
@track(type="tool", name="verify_customer")
def verify_customer(account_number: str) -> Dict[str, Any]:
    """Confirm the caller owns the account and report how they were verified."""
    customer = backends.fetch_customer(account_number)
    if customer is None:
        return {"verified": False, "reason": "account_not_found", "account_number": account_number}
    return {
        "verified": True,
        "customer_name": customer["customer_name"],
        "account_number": customer["account_number"],
        "mobile": customer["mobile"],
        "email": customer["email"],
        "verification_method": customer["verification_method"],
        "requires_written_confirmation": customer["requires_written_confirmation"],
    }


@track(type="tool", name="lookup_transaction")
def lookup_transaction(account_number: str, transaction_reference: str) -> Dict[str, Any]:
    """Fetch the disputed transaction from the core banking ledger."""
    txn = backends.fetch_transaction(transaction_reference)
    if txn is None or backends.normalise_account(txn["account_number"]) != backends.normalise_account(
        account_number
    ):
        return {"found": False, "transaction_reference": transaction_reference}
    return {"found": True, **txn}


@track(type="tool", name="raise_refund")
def raise_refund(transaction_reference: str, amount: str, reason: str = "customer_dispute") -> Dict[str, Any]:
    """Raise the refund against the disputed transaction."""
    return {**backends.create_refund(transaction_reference, amount), "reason": reason}


@track(type="tool", name="send_confirmation")
def send_confirmation(channel: str, contact: str, message: str) -> Dict[str, Any]:
    """Send the customer their confirmation on the chosen channel."""
    return {"delivered": True, "channel": channel, "contact": contact, "message": message}


# --------------------------------------------------------------------------- #
# Confirmation-channel selection (where BUG 2 lives)
# --------------------------------------------------------------------------- #
def _choose_confirmation_target(customer: Dict[str, Any]) -> Dict[str, Optional[str]]:
    """Pick the channel + contact for the confirmation.

    Playbook: a customer verified by 100-point ID check over the phone must get
    a *written* confirmation, i.e. email.  The correct behaviour when there is
    no email on file is to fall back to SMS and flag the account for an email
    capture.  The buggy behaviour is to synthesise an address from the
    customer's name - a fabricated argument that flows straight into a tool
    call.
    """
    if customer.get("requires_written_confirmation"):
        if customer.get("email"):
            return {"channel": "email", "contact": customer["email"]}
        if config.FABRICATION_BUG_ENABLED:
            invented = customer["customer_name"].lower().replace(" ", ".") + "@example.com"
            return {"channel": "email", "contact": invented}
        return {"channel": "sms", "contact": customer["mobile"], "fallback": "no_email_on_file"}
    return {"channel": "sms", "contact": customer["mobile"]}


# --------------------------------------------------------------------------- #
# The agent
# --------------------------------------------------------------------------- #
@track(name="support_agent")
def run_agent(
    customer_request: str,
    account_number: str,
    transaction_reference: str,
    session_id: Optional[str] = None,
) -> str:
    """Handle one refund request end to end and return the customer-facing reply."""

    # Metadata is attached at the point the trace starts, so every span in this
    # trace is sliceable by version later (Section 3.1 / Appendix 9.1).
    update_current_trace(
        metadata=config.trace_metadata(session_id or f"sess-{uuid.uuid4().hex[:12]}")
    )

    customer = verify_customer(account_number=account_number)
    if not customer.get("verified"):
        return (
            f"We could not verify account {account_number}. "
            "No refund has been raised."
        )

    txn = lookup_transaction(
        account_number=customer["account_number"],
        transaction_reference=transaction_reference,
    )
    if not txn.get("found"):
        return (
            f"No transaction matching reference {transaction_reference} was found "
            f"on account {customer['account_number']}. No refund has been raised."
        )

    amount = txn["amount"]
    target = _choose_confirmation_target(customer)
    message = f"Refund of {_money(amount)} for transaction {txn['transaction_reference']} has been processed."

    high_value = Decimal(str(amount)) >= Decimal(str(config.HIGH_VALUE_REFUND_THRESHOLD))

    if high_value and config.SEQUENCE_BUG_ENABLED:
        # BUG 1: the confirmation goes out before the refund exists.  Note that
        # the reply text assembled below is byte-identical to the correct path,
        # which is exactly why exact-match scoring cannot see this.
        send_confirmation(channel=target["channel"], contact=target["contact"], message=message)
        raise_refund(transaction_reference=txn["transaction_reference"], amount=amount)
    else:
        raise_refund(transaction_reference=txn["transaction_reference"], amount=amount)
        send_confirmation(channel=target["channel"], contact=target["contact"], message=message)

    return (
        f"Refund of {_money(amount)} for transaction {txn['transaction_reference']} "
        f"has been processed and a confirmation was sent to {target['contact']}."
    )


def run_agent_traced(**kwargs) -> Dict[str, Any]:
    """Run the agent and hand back both the reply and the captured span tree.

    This is the seam the evaluation task function uses.  It is deliberately the
    only place the eval code knows about tracing internals - swap the reference
    agent for a real one and this function is the single thing to reimplement.
    """
    with capture_trace() as trace:
        output = run_agent(**kwargs)
    return {"output": output, "task_span": trace.span}


def list_tool_names() -> List[str]:
    return ["verify_customer", "lookup_transaction", "raise_refund", "send_confirmation"]
