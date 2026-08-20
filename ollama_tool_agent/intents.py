"""Pydantic-validated Ollama intent classification."""

from __future__ import annotations

import json
import os
from typing import Any, Literal, Protocol

from pydantic import BaseModel, Field

from .tracing import traceable


IntentName = Literal[
    "reporting",
    "pos_analysis",
    "pos_data_management",
    "currency_exchange",
    "stock_quote",
    "calculator",
    "weather",
    "conversation",
    "unknown",
]

RequestKind = Literal["conversation", "actionable", "unclear"]


class RequestContext(BaseModel):
    """High-level meaning determined before selecting a specialist agent."""

    kind: RequestKind
    confidence: float = Field(ge=0, le=1)
    reason: str


class IntentDecision(BaseModel):
    intent: IntentName
    confidence: float = Field(ge=0, le=1)
    reason: str


class ChatClient(Protocol):
    def chat(self, payload: dict[str, Any]) -> dict[str, Any]: ...


class LLMIntentClassifier:
    def __init__(self, client: ChatClient, model: str, threshold: float | None = None):
        self.client = client
        self.model = model
        # The LLM's self-reported confidence is not a calibrated probability, so
        # the threshold is a coarse routing knob, not a reliability guarantee.
        # Keeping it configurable and traced lets misroutes be observed and tuned.
        self.threshold = threshold if threshold is not None else float(os.getenv("OLLAMA_INTENT_THRESHOLD", "0.72"))

    @traceable(name="intent_classification", run_type="chain")
    def classify(
        self,
        prompt: str,
        previous_domain: str | None = None,
        previous_request: str | None = None,
    ) -> IntentDecision:
        # A new chat has no reliable domain context. First decide whether the
        # user is actually asking the system to do something; only then choose
        # a specialist. This prevents a greeting or casual sentence that looks
        # like a ticker/location from immediately invoking a tool.
        if previous_domain is None:
            context = self._understand_context(prompt)
            if context is not None:
                if context.kind == "conversation":
                    return IntentDecision(
                        intent="conversation",
                        confidence=context.confidence,
                        reason=f"Fresh-chat context: {context.reason}",
                    )
                if context.kind == "unclear" or context.confidence < self.threshold:
                    return IntentDecision(
                        intent="unknown",
                        confidence=context.confidence,
                        reason=f"Fresh-chat context unclear: {context.reason}",
                    )
        decision = self._ollama(prompt, previous_domain, previous_request)
        if decision.confidence < self.threshold:
            return IntentDecision(
                intent="unknown",
                confidence=decision.confidence,
                reason=f"Below routing threshold: {decision.reason}",
            )
        return decision

    @traceable(name="request_context_understanding", run_type="chain")
    def _understand_context(self, prompt: str) -> RequestContext | None:
        """Understand a fresh turn before committing to an agent route.

        ``None`` is a compatibility fallback for clients/models that return the
        old intent schema despite Ollama's requested structured-output schema.
        """
        schema = RequestContext.model_json_schema()
        response = self.client.chat({
            "model": self.model,
            "stream": False,
            "format": schema,
            "options": {"temperature": 0},
            "messages": [
                {"role": "system", "content": (
                    "Understand the user's message before any agent or tool is selected. "
                    "Classify it as conversation when it is a greeting, thanks, casual chat, "
                    "a capability question, or contains no request to perform a task. Classify "
                    "it as actionable only when the user clearly requests information or an "
                    "operation. A bare identifier may be actionable only when it clearly names "
                    "a known business entity such as a conventional ticker; do not infer a task "
                    "from an ordinary short word. Use unclear when meaning is insufficient. "
                    "Return only JSON matching the schema and never answer the user."
                )},
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": (
                    '{"kind":"conversation","confidence":0.99,"reason":"Greeting with no task"}'
                )},
                {"role": "user", "content": "What is the weather in Delhi?"},
                {"role": "assistant", "content": (
                    '{"kind":"actionable","confidence":0.99,"reason":"Requests weather information"}'
                )},
                {"role": "user", "content": prompt},
            ],
        })
        content = str(response.get("message", {}).get("content", ""))
        try:
            return RequestContext.model_validate_json(content)
        except Exception:
            return None

    def _ollama(
        self,
        prompt: str,
        previous_domain: str | None,
        previous_request: str | None,
    ) -> IntentDecision:
        schema = IntentDecision.model_json_schema()
        response = self.client.chat({
            "model": self.model,
            "stream": False,
            "format": schema,
            "options": {"temperature": 0},
            "messages": [
                {"role": "system", "content": (
                    "Classify the request for routing. reporting creates or edits business reports; "
                    "pos_analysis reads or queries sales/POS data without producing a report; "
                    "pos_data_management creates, inserts, updates, deletes, or seeds POS data; calculator performs "
                    "currency_exchange handles standalone live currency-rate or amount-conversion requests; "
                    "stock_quote handles requests for the current/latest price or identity lookup of a stock ticker "
                    "or listed company, including a bare company/ticker name such as 'Infosys India', 'IRCTC', or "
                    "'Tata Consultancy Services'; "
                    "arithmetic; weather handles weather, forecasts, and follow-up locations or units; "
                    "conversation handles greetings and casual conversation; unknown is unsupported. Return only "
                    "JSON matching the supplied schema. Never answer the user's request. A follow-up that "
                    "edits, converts, or refers to the previous report remains reporting. A location-only "
                    "reply after a weather request remains weather. Examples: previous weather request plus "
                    "'Delhi', 'F', 'C', 'Fahrenheit', or 'Celsius' is weather; previous report plus "
                    "'add a column' is reporting. Greetings, capability questions, thanks, corrections, and "
                    "rejections of a previous task are conversation. 'Hi', 'what can you do?', and "
                    "'I do not want weather' are conversation, not weather. Classify the user's intent, not "
                    "words mentioned inside a negation. A number-only reply after a POS request asking how many "
                    "rows remains pos_data_management. The word 'analysis' does not make a request reporting: "
                    "'create dummy data for POS analysis' is pos_data_management because its requested action is create. "
                    "A simple factual sales lookup is pos_analysis even when it contains the word sales. Only classify "
                    "as reporting when the user asks to create, show, generate, convert, or modify a report, summary, "
                    "breakdown, table, or executive presentation. 'What are total sales?' is pos_analysis; "
                    "'Generate a total-sales report' is reporting. Standalone live currency-rate questions such as "
                    "'1 USD to INR' or 'USD INR exchange rate' are currency_exchange because the POS agent owns the "
                    "live exchange-rate capability; they are not calculator or conversation requests. A company name "
                    "containing a country is not weather: 'Infosys India' is stock_quote. A genuine location-only "
                    "reply is weather only when the previous request was actually asking for a weather location."
                )},
                {"role": "user", "content": "Previous conversation domain: none\nCurrent request: hi"},
                {"role": "assistant", "content": '{"intent":"conversation","confidence":0.99,"reason":"Greeting"}'},
                {"role": "user", "content": "Previous conversation domain: weather\nCurrent request: I do not want weather"},
                {"role": "assistant", "content": '{"intent":"conversation","confidence":0.99,"reason":"Rejects previous weather task"}'},
                {"role": "user", "content": "Previous conversation domain: weather\nCurrent request: Delhi"},
                {"role": "assistant", "content": '{"intent":"weather","confidence":0.99,"reason":"Location supplied for weather follow-up"}'},
                {"role": "user", "content": "Previous conversation domain: pos_data_management\nPrevious user request: create more dummy POS data\nCurrent request: 100"},
                {"role": "assistant", "content": '{"intent":"pos_data_management","confidence":0.99,"reason":"Row count supplied for POS data-management follow-up"}'},
                {"role": "user", "content": "Previous conversation domain: none\nCurrent request: Create more dummy data for POS analysis"},
                {"role": "assistant", "content": '{"intent":"pos_data_management","confidence":0.99,"reason":"Requests creation of POS data"}'},
                {"role": "user", "content": "Previous conversation domain: none\nCurrent request: What are total sales?"},
                {"role": "assistant", "content": '{"intent":"pos_analysis","confidence":0.99,"reason":"Direct factual lookup of POS sales"}'},
                {"role": "user", "content": "Previous conversation domain: none\nCurrent request: Generate a total-sales report"},
                {"role": "assistant", "content": '{"intent":"reporting","confidence":0.99,"reason":"Requests creation of a report"}'},
                {"role": "user", "content": "Previous conversation domain: none\nCurrent request: 1 USD to INR"},
                {"role": "assistant", "content": '{"intent":"currency_exchange","confidence":0.99,"reason":"Standalone live exchange-rate lookup"}'},
                {"role": "user", "content": "Previous conversation domain: pos_analysis\nCurrent request: 1 INR to PKR"},
                {"role": "assistant", "content": '{"intent":"currency_exchange","confidence":0.99,"reason":"Standalone currency conversion follow-up"}'},
                {"role": "user", "content": "Previous conversation domain: none\nCurrent request: What is the current stock price of AAPL?"},
                {"role": "assistant", "content": '{"intent":"stock_quote","confidence":0.99,"reason":"Requests a current stock quote"}'},
                {"role": "user", "content": "Previous conversation domain: none\nCurrent request: Infosys India"},
                {"role": "assistant", "content": '{"intent":"stock_quote","confidence":0.99,"reason":"Bare name of a listed Indian company"}'},
                {"role": "user", "content": "Previous conversation domain: conversation\nCurrent request: IRCTC"},
                {"role": "assistant", "content": '{"intent":"stock_quote","confidence":0.99,"reason":"Bare listed-company ticker"}'},
                {"role": "user", "content": (
                    f"Previous conversation domain: {previous_domain or 'none'}\n"
                    f"Previous user request: {previous_request or 'none'}\n"
                    f"Current request: {prompt}"
                )},
            ],
        })
        content = str(response.get("message", {}).get("content", ""))
        try:
            return IntentDecision.model_validate_json(content)
        except Exception:
            return IntentDecision(intent="unknown", confidence=0, reason="Classifier returned invalid JSON")


# Backward-compatible import for callers created before routing became LLM-only.
HybridIntentClassifier = LLMIntentClassifier
