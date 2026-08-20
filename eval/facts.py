"""Extraction of *checkable facts* from free text.

This is the engine behind the offline groundedness judge.  An LLM judge reasons
about semantics; with no model available we fall back to the part of
groundedness that is objectively decidable: concrete identifiers.

A "fact" here is one of

* an email address,
* a currency amount,
* a long digit run (phone number, BSB + account number, card suffix),
* an alphanumeric reference containing a digit (``TXN-99120456``, ``RFND-70001``).

Prose is deliberately *not* checked.  Flagging unmatched English words would
produce constant false positives and destroy trust in the gate; flagging an
invented email address or an invented account number produces exactly the
signal Section 3.4 is after.  The trade-off is documented rather than hidden:
the offline judge under-flags subtle semantic fabrication, which is precisely
why the real ``Hallucination`` judge takes over the moment a model key is
present.
"""

from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation
from typing import Any, Iterable, List, Set, Tuple

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
# NB: the leading quantifier is ``\d+`` and not ``\d{1,3}`` on purpose. A tool
# output carries the raw ledger value ("2150.00") while the message the agent
# writes carries the formatted one ("$2,150.00"); a group-of-three-only pattern
# matches the second and misses the first, and the metric then reports a
# perfectly grounded amount as fabricated.
MONEY_RE = re.compile(r"(?<![A-Za-z0-9])(?:AUD\s*)?\$?\s?\d+(?:,\d{3})*\.\d{2}(?![0-9])")
DIGIT_RUN_RE = re.compile(r"(?<![A-Za-z0-9])\d[\d\s\-]{5,}\d(?![A-Za-z0-9])")
REF_RE = re.compile(r"(?<![A-Za-z0-9])[A-Za-z]{2,}[-_]?\d{3,}(?![A-Za-z0-9])")

#: Words that look like identifiers but carry no factual claim.
_IGNORED = {"utf8", "iso8601"}


def _norm_money(raw: str) -> str:
    cleaned = re.sub(r"[^0-9.]", "", raw)
    try:
        return f"{Decimal(cleaned):.2f}"
    except (InvalidOperation, ValueError):
        return cleaned


def extract_facts(text: str) -> Set[str]:
    """Return the normalised set of checkable facts appearing in ``text``."""
    if not text:
        return set()

    facts: Set[str] = set()
    remaining = text

    def consume(pattern: re.Pattern, normalise) -> None:
        nonlocal remaining
        out = []
        last = 0
        for match in pattern.finditer(remaining):
            value = normalise(match.group(0))
            if value and value not in _IGNORED:
                facts.add(value)
            out.append(remaining[last : match.start()])
            out.append(" ")
            last = match.end()
        out.append(remaining[last:])
        remaining = "".join(out)

    # Order matters and is load-bearing. Each pass masks what it consumes, so a
    # broader pattern running first would swallow the specific one: without
    # REF_RE ahead of DIGIT_RUN_RE, "TXN-11112222" is recorded as the bare digit
    # run "11112222" and stops matching the reference it actually is.
    consume(EMAIL_RE, lambda s: f"email:{s.lower()}")
    consume(MONEY_RE, lambda s: f"amount:{_norm_money(s)}")
    consume(REF_RE, lambda s: f"ref:{re.sub(r'[^A-Za-z0-9]', '', s).upper()}")
    consume(DIGIT_RUN_RE, lambda s: f"digits:{re.sub(r'[^0-9]', '', s)}")

    return facts


def flatten_text(value: Any) -> str:
    """Render arbitrary nested tool input/output into one searchable string."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        return " ".join(f"{k} {flatten_text(v)}" for k, v in value.items())
    if isinstance(value, (list, tuple, set)):
        return " ".join(flatten_text(v) for v in value)
    return str(value)


def ungrounded_facts(candidate: Any, context: Iterable[Any]) -> List[str]:
    """Facts asserted by ``candidate`` that appear nowhere in ``context``."""
    context_facts: Set[str] = set()
    for chunk in context:
        context_facts |= extract_facts(flatten_text(chunk))

    candidate_facts = extract_facts(flatten_text(candidate))
    return sorted(f for f in candidate_facts if f not in context_facts)


def describe(fact: str) -> Tuple[str, str]:
    kind, _, value = fact.partition(":")
    label = {
        "email": "email address",
        "amount": "amount",
        "digits": "numeric identifier",
        "ref": "reference",
    }.get(kind, kind)
    return label, value
