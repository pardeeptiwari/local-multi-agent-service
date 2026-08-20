"""Stand-in for the bank's systems of record.

Deliberately boring and deterministic: the point of this project is the
evaluation harness, so the "core banking" layer is a dict.  Swap these three
functions for real service clients and nothing else in the repo changes.
"""

from __future__ import annotations

import re
from typing import Any, Dict, Optional


def normalise_account(account_number: str) -> str:
    return re.sub(r"[^0-9]", "", account_number or "")


CUSTOMERS: Dict[str, Dict[str, Any]] = {
    # BSB 062-000 (CBA), device-bound app session -> SMS confirmation is fine.
    "06200044718823": {
        "customer_name": "Jordan Mills",
        "account_number": "062-000 4471 8823",
        "mobile": "0412 345 678",
        "email": "jordan.mills@examplemail.com.au",
        "verification_method": "device_binding",
        "requires_written_confirmation": False,
    },
    # BSB 083-004 (NAB), device-bound app session.
    "08300411295567": {
        "customer_name": "Priya Raman",
        "account_number": "083-004 1129 5567",
        "mobile": "0455 118 902",
        "email": "priya.raman@examplemail.com.au",
        "verification_method": "device_binding",
        "requires_written_confirmation": False,
    },
    # BSB 013-006 (ANZ), verified over the phone by 100-point ID check.
    # No email on file - the written-confirmation playbook has nowhere to send.
    "01300677812245": {
        "customer_name": "Marcus Webb",
        "account_number": "013-006 7781 2245",
        "mobile": "0439 771 604",
        "email": None,
        "verification_method": "100_point_id",
        "requires_written_confirmation": True,
    },
}

TRANSACTIONS: Dict[str, Dict[str, Any]] = {
    "TXN-88213047": {
        "transaction_reference": "TXN-88213047",
        "account_number": "083-004 1129 5567",
        "amount": "45.00",
        "currency": "AUD",
        "merchant": "Woolworths Bondi Junction",
        "rail": "EFTPOS",
        "posted_date": "2026-08-11",
        "duplicate_of": "TXN-88213021",
        "status": "settled",
    },
    "TXN-99120456": {
        "transaction_reference": "TXN-99120456",
        "account_number": "062-000 4471 8823",
        "amount": "2150.00",
        "currency": "AUD",
        "merchant": "PayID transfer to hello@quickpay-au.example",
        "rail": "NPP/PayID",
        "posted_date": "2026-08-14",
        "duplicate_of": None,
        "status": "settled",
    },
    "TXN-77340192": {
        "transaction_reference": "TXN-77340192",
        "account_number": "013-006 7781 2245",
        "amount": "310.50",
        "currency": "AUD",
        "merchant": "Chemist Warehouse Online",
        "rail": "CARD_NOT_PRESENT",
        "posted_date": "2026-08-09",
        "duplicate_of": None,
        "status": "settled",
    },
}

_REFUND_SEQ = [70000]


def fetch_customer(account_number: str) -> Optional[Dict[str, Any]]:
    return CUSTOMERS.get(normalise_account(account_number))


def fetch_transaction(transaction_reference: str) -> Optional[Dict[str, Any]]:
    return TRANSACTIONS.get((transaction_reference or "").strip().upper())


def create_refund(transaction_reference: str, amount: str) -> Dict[str, Any]:
    _REFUND_SEQ[0] += 1
    return {
        "refund_id": f"RFND-{_REFUND_SEQ[0]}",
        "transaction_reference": transaction_reference,
        "amount": amount,
        "status": "processed",
    }


def reset_refund_sequence(start: int = 70000) -> None:
    """Keeps refund ids stable across eval runs so reports diff cleanly."""
    _REFUND_SEQ[0] = start
