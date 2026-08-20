"""1.5 (second half) - semantic-similarity pre-filter.

An LLM judge call has real latency and real token cost, and most production
traffic does not need one - only borderline cases do.  So in production the
cheap signal runs on everything and only sub-threshold outputs are routed to
GEval.  In CI the golden dataset is small enough that the full judge runs
unfiltered, and the pre-filter is recorded as a diagnostic rather than used to
skip cases.

Two backends, same interface:

* **embeddings** when an embedding provider is configured - the real thing;
* **lexical cosine** over token frequency vectors otherwise - a coarse but
  honest stand-in that needs no network, so the routing logic itself stays
  testable in CI.
"""

from __future__ import annotations

import math
import os
import re
from collections import Counter
from typing import Any, List, Optional

from eval.opik_compat import BaseMetric, ScoreResult

__all__ = ["SemanticSimilarityMetric", "cosine_similarity", "should_route_to_judge"]

_TOKEN_RE = re.compile(r"[a-z0-9$.,-]+")


def _tokens(text: str) -> List[str]:
    return _TOKEN_RE.findall((text or "").lower())


def _lexical_vector(text: str) -> Counter:
    return Counter(_tokens(text))


def cosine_similarity(a: Any, b: Any) -> float:
    """Cosine similarity of two Counters or two numeric sequences."""
    if isinstance(a, Counter) and isinstance(b, Counter):
        keys = set(a) | set(b)
        dot = sum(a[k] * b[k] for k in keys)
        na = math.sqrt(sum(v * v for v in a.values()))
        nb = math.sqrt(sum(v * v for v in b.values()))
    else:
        dot = sum(x * y for x, y in zip(a, b))
        na = math.sqrt(sum(x * x for x in a))
        nb = math.sqrt(sum(y * y for y in b))
    if not na or not nb:
        return 0.0
    return round(dot / (na * nb), 6)


def _embedding_backend_available() -> bool:
    if not os.getenv("OPENAI_API_KEY"):
        return False
    try:
        import openai  # noqa: F401
    except Exception:
        return False
    return True


class SemanticSimilarityMetric(BaseMetric):
    """Similarity between the agent's reply and the reference answer."""

    def __init__(
        self,
        name: str = "semantic_similarity",
        track: bool = True,
        model: Optional[str] = None,
    ) -> None:
        super().__init__(name=name, track=track)
        self.model = model or os.getenv("EVAL_EMBEDDING_MODEL", "text-embedding-3-small")
        self._use_embeddings = _embedding_backend_available()

    def _embed(self, text: str):  # pragma: no cover - requires credentials
        from openai import OpenAI

        client = OpenAI()
        return client.embeddings.create(model=self.model, input=text).data[0].embedding

    def score(self, output: str = "", reference: str = "", **_ignored) -> ScoreResult:
        if not output or not reference:
            return ScoreResult(value=0.0, name=self.name, reason="missing output or reference")

        if self._use_embeddings:  # pragma: no cover - requires credentials
            try:
                value = cosine_similarity(self._embed(output), self._embed(reference))
                backend = f"embeddings:{self.model}"
            except Exception as exc:
                value = cosine_similarity(_lexical_vector(output), _lexical_vector(reference))
                backend = f"lexical (embedding call failed: {exc})"
        else:
            value = cosine_similarity(_lexical_vector(output), _lexical_vector(reference))
            backend = "lexical"

        return ScoreResult(
            value=round(max(0.0, min(1.0, value)), 4),
            name=self.name,
            reason=f"{backend} cosine similarity",
            metadata={"backend": backend},
        )


def should_route_to_judge(similarity: float, threshold: float = 0.92) -> bool:
    """Routing rule: only borderline cases are worth paying an LLM judge for."""
    return similarity < threshold
