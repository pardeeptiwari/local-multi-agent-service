"""CLI for the tool agent."""

import argparse
import asyncio
import json
import os
import re
import sys
import traceback
import uuid
from typing import Annotated, Any, Iterable, Literal

from pydantic import BaseModel, ConfigDict, Field

from .config import load_dotenv, positive_float, validate_service_url
from .errors import UserFacingError

# LangSmith reads its configuration when the decorated modules are imported.
# Load the project file first; explicit shell variables still take precedence.
load_dotenv()

from .agent import OllamaClient, ToolAgent
from .intents import IntentDecision, LLMIntentClassifier
from .tracing import flush_traces, tracing_status
from live_observability import operation, publish, set_trace_id


COUNTRY_CURRENCIES = {
    "bangladesh": "BDT",
    "bangladeshi": "BDT",
    "india": "INR",
    "indian": "INR",
    "united states": "USD",
    "american": "USD",
    "europe": "EUR",
    "european": "EUR",
    "united kingdom": "GBP",
    "british": "GBP",
}
MAX_HISTORY_MESSAGES = 20
MAX_WEATHER_TURNS = 6
MAX_PROMPT_CHARACTERS = 10_000

DomainName = Literal[
    "sales_report", "pos_analysis", "pos_data_management", "currency_exchange",
    "stock_quote", "calculator", "weather", "conversation",
]


class HistoryMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role: Literal["user", "assistant"]
    content: str = Field(max_length=MAX_PROMPT_CHARACTERS)


class RouterState(BaseModel):
    """Validated, bounded state suitable for persistence across requests."""

    model_config = ConfigDict(extra="forbid")

    last_domain: DomainName | None = None
    last_report_prompt: str | None = Field(default=None, max_length=MAX_PROMPT_CHARACTERS)
    report_features: set[Literal["cumulative_share", "price_per_item"]] = Field(default_factory=set)
    last_user_prompt: str | None = Field(default=None, max_length=MAX_PROMPT_CHARACTERS)
    weather_turns: list[Annotated[str, Field(max_length=MAX_PROMPT_CHARACTERS)]] = Field(
        default_factory=list, max_length=MAX_WEATHER_TURNS
    )
    conversation_history: list[HistoryMessage] = Field(default_factory=list, max_length=MAX_HISTORY_MESSAGES)
    pending_pos_prompt: str | None = Field(default=None, max_length=MAX_PROMPT_CHARACTERS)


class POSCommand(BaseModel):
    """Structured command envelope for a validated POS write."""

    model_config = ConfigDict(extra="forbid")

    action: Literal["create", "insert", "add", "generate", "seed", "update", "delete"]
    request: str = Field(min_length=1, max_length=MAX_PROMPT_CHARACTERS)
    confirmed: Literal[True]


def _contains_word(lowered: str, phrases: Iterable[str]) -> bool:
    """Word-boundary match so e.g. 'india' doesn't fire inside 'indiana'."""
    return any(re.search(rf"\b{re.escape(phrase)}\b", lowered) for phrase in phrases)


def _is_sales_report(prompt: str) -> bool:
    lowered = prompt.lower()
    return _contains_word(lowered, ("sales",)) and _contains_word(
        lowered, ("report", "summary", "performance", "category", "transaction", "total")
    )


def _requested_currency(prompt: str) -> str | None:
    lowered = prompt.lower()
    for country, currency in COUNTRY_CURRENCIES.items():
        if _contains_word(lowered, (country,)):
            return currency
    match = re.search(r"\b(?:in|to|into)\s+([A-Za-z]{3})\b", prompt)
    return match.group(1).upper() if match else None


def _stock_symbol(prompt: str) -> str | None:
    """Extract a ticker or company-name query without passing the whole prompt."""
    cash_tag = re.search(r"\$([A-Za-z][A-Za-z0-9.:-]{0,19})\b", prompt)
    if cash_tag:
        return cash_tag.group(1).upper()
    patterns = (
        r"\b(?:ticker|symbol)\s+([A-Za-z][A-Za-z0-9.:-]{0,19})\b",
        r"\b(?:stock\s+price|share\s+price|price|quote)\s+(?:of|for)\s+([A-Za-z][A-Za-z0-9 .&():_-]{0,99}?)(?:\?|$)",
        r"^\s*([A-Za-z][A-Za-z0-9.:-]{0,19})\s+(?:stock\s+price|share\s+price|quote)\s*\??\s*$",
    )
    for pattern in patterns:
        match = re.search(pattern, prompt, flags=re.IGNORECASE)
        if match:
            return match.group(1).strip().upper()
    standalone = re.fullmatch(r"\s*\$?([A-Za-z]{1,6}(?:[.:-][A-Za-z0-9]{1,8})?)\s*\??\s*", prompt)
    if standalone:
        return standalone.group(1).upper()
    # This fallback is only consumed after the validated stock_quote route has
    # been selected. It allows company names without making every conversational
    # phrase look like a ticker to the deterministic routing safety rule.
    company_name = re.fullmatch(r"\s*([A-Za-z0-9][A-Za-z0-9 .&():_-]{1,99})\s*\??\s*", prompt)
    return company_name.group(1).strip().upper() if company_name else None


def _looks_like_explicit_ticker(prompt: str) -> bool:
    """Accept ticker-only turns only when the user wrote ticker-like syntax.

    Case matters here: ``AAPL`` and ``$aapl`` are deliberate ticker forms,
    while ordinary lowercase words such as ``hi`` must not invoke market data.
    """
    stripped = prompt.strip().rstrip("?").strip()
    return bool(
        re.fullmatch(r"\$[A-Za-z][A-Za-z0-9.:-]{0,19}", stripped)
        or re.fullmatch(r"[A-Z][A-Z0-9.:-]{0,19}", stripped)
    )


def _pos_write_action(prompt: str) -> str | None:
    """Return a constrained mutation verb only when the user requests a POS write."""
    lowered = prompt.lower()
    if not _contains_word(lowered, ("pos", "sale", "sales", "row", "rows", "dummy", "data")):
        return None
    for action in ("delete", "update", "insert", "seed", "create", "add", "generate"):
        if _contains_word(lowered, (action,)):
            return action
    return None


def _writes_enabled() -> bool:
    return os.getenv("POS_WRITES_ENABLED", "").lower() in {"1", "true", "yes", "on"}


def _is_confirmation(prompt: str) -> bool:
    return prompt.strip().lower() in {"confirm", "confirmed", "yes, confirm", "yes confirm"}


def _configured_url(variable: str, default: str) -> str:
    return validate_service_url(os.getenv(variable, default), name=variable)


class ConversationRouter:
    """Keeps enough domain context to route report follow-ups correctly."""

    def __init__(self, classifier: LLMIntentClassifier | None = None) -> None:
        self.last_domain: str | None = None
        self.last_report_prompt: str | None = None
        self.report_features: set[str] = set()
        self.classifier = classifier
        self.last_user_prompt: str | None = None
        self.weather_turns: list[str] = []
        self.conversation_history: list[dict[str, str]] = []
        self.pending_pos_prompt: str | None = None

    def _report_prompt_with_features(self) -> str | None:
        if not self.last_report_prompt:
            return None
        additions = []
        if "cumulative_share" in self.report_features:
            additions.append("Include a cumulative percentage sales column derived from the Share column.")
        if "price_per_item" in self.report_features:
            additions.append("Include a Price per item column calculated as Original sales divided by Items sold.")
        return " ".join([self.last_report_prompt, *additions])

    def reporting_prompt(self, prompt: str) -> str | None:
        if _is_sales_report(prompt):
            self.last_domain = "sales_report"
            self.last_report_prompt = prompt
            self.report_features.clear()
            return self._report_prompt_with_features()
        lowered = prompt.lower()
        if self.last_domain == "sales_report" and _contains_word(lowered, ("wrong", "incorrect")):
            return self._report_prompt_with_features()
        # "same report" is unambiguously a reporting request even if the CLI
        # was restarted and its in-memory session state was lost.
        report_follow_up = _contains_word(
            lowered,
            (
                "same report", "convert it", "convert this", "show it", "another currency",
                "column", "share", "cumulative", "table",
            ),
        ) and (self.last_domain == "sales_report" or _contains_word(lowered, ("report",)))
        if report_follow_up:
            currency = _requested_currency(prompt)
            if currency:
                self.last_report_prompt = (
                    f"Generate an executive sales report in {currency} showing overall sales, "
                    "category performance, transaction counts and currency-conversion details."
                )
                return self._report_prompt_with_features()
            if self.last_report_prompt and _contains_word(lowered, ("column", "share", "cumulative", "table")):
                if _contains_word(lowered, ("cumulative", "share column")):
                    self.report_features.add("cumulative_share")
                if _contains_word(lowered, ("price per item", "original sales divided by items sold")):
                    self.report_features.add("price_per_item")
                return self._report_prompt_with_features()
        return None

    def to_dict(self) -> dict[str, Any]:
        """Serialize session state so it can be persisted across processes/requests."""
        return {
            "last_domain": self.last_domain,
            "last_report_prompt": self.last_report_prompt,
            "report_features": sorted(self.report_features),
            "last_user_prompt": self.last_user_prompt,
            "weather_turns": list(self.weather_turns),
            "conversation_history": list(self.conversation_history),
            "pending_pos_prompt": self.pending_pos_prompt,
        }

    def load_dict(self, state: dict[str, Any]) -> None:
        """Restore session state previously produced by to_dict()."""
        validated = RouterState.model_validate(state)
        self.last_domain = validated.last_domain
        self.last_report_prompt = validated.last_report_prompt
        self.report_features = set(validated.report_features)
        self.last_user_prompt = validated.last_user_prompt
        self.weather_turns = list(validated.weather_turns)
        self.conversation_history = [message.model_dump() for message in validated.conversation_history]
        self.pending_pos_prompt = validated.pending_pos_prompt

    def classify(self, prompt: str) -> IntentDecision:
        if self.classifier is None:
            # Used by lightweight unit tests and backwards-compatible callers.
            if _is_sales_report(prompt):
                return IntentDecision(intent="reporting", confidence=0.99, reason="Sales reporting terms")
            return IntentDecision(intent="unknown", confidence=0, reason="No classifier configured")
        decision = self.classifier.classify(
            prompt,
            previous_domain=self.last_domain,
            previous_request=(
                " | ".join(self.weather_turns)
                if self.last_domain == "weather" and self.weather_turns
                else self.last_user_prompt
            ),
        )
        # The LLM remains the primary classifier, but live market-data requests
        # must never fall through to conversational generation. This constrained
        # correction only fires when a safe ticker/company query can be extracted
        # and the turn explicitly asks for a stock/share price or quote, or is a
        # ticker-only follow-up to an existing stock conversation.
        lowered = prompt.lower()
        extracted_stock = _stock_symbol(prompt)
        explicit_stock_request = (
            extracted_stock is not None
            and (
                _contains_word(lowered, ("stock price", "share price", "stock quote", "quote"))
                or ("stock" in lowered and "price" in lowered)
            )
        )
        stock_follow_up = self.last_domain == "stock_quote" and extracted_stock is not None
        catalog_stock = None
        if (
            not explicit_stock_request
            and not _looks_like_explicit_ticker(prompt)
            and extracted_stock is not None
            and len(prompt.split()) <= 8
        ):
            try:
                from stock_agent.agent import resolve_exact_listed_company
                catalog_stock = resolve_exact_listed_company(extracted_stock)
            except Exception:
                catalog_stock = None
        # Some valid exchange symbols are also ordinary words (HI, ON, ARE,
        # etc.). A short, all-lowercase word is therefore insufficient evidence
        # by itself; explicit stock language, a cashtag, or ticker casing removes
        # the ambiguity.
        if catalog_stock is not None and re.fullmatch(r"[a-z]{1,6}", prompt.strip()):
            catalog_stock = None

        # Treat an LLM route as a proposal, not permission to invoke a tool.
        # Stock lookup needs evidence in the user's actual message. This is an
        # intent-specific route contract, rather than a list of greeting words.
        if decision.intent == "stock_quote" and not (
            explicit_stock_request
            or stock_follow_up
            or _looks_like_explicit_ticker(prompt)
            or catalog_stock is not None
        ):
            publish(
                "router",
                "routing_rejected",
                "completed",
                details={"rejected_intent": "stock_quote", "reason": "missing_stock_evidence"},
            )
            return IntentDecision(
                intent="conversation",
                confidence=1.0,
                reason="Rejected unsupported stock route; no stock evidence in the request",
            )
        if (
            explicit_stock_request
            or stock_follow_up
            or _looks_like_explicit_ticker(prompt)
            or catalog_stock is not None
        ) and decision.intent != "stock_quote":
            publish(
                "router",
                "routing_override",
                "completed",
                details={
                    "from_intent": decision.intent,
                    "to_intent": "stock_quote",
                    "catalog_symbol": catalog_stock[0] if catalog_stock else None,
                },
            )
            return IntentDecision(
                intent="stock_quote",
                confidence=1.0,
                reason=f"Validated listed-company request overrides {decision.intent} route",
            )
        return decision


def _send_reporting(prompt: str, report_prompt: str, router: ConversationRouter) -> str:
    try:
        from a2a_agents.pos_client import send
    except ModuleNotFoundError as exc:
        if exc.name == "a2a":
            raise UserFacingError("The A2A SDK is not installed; install the project's A2A dependencies") from exc
        raise
    result = asyncio.run(send(report_prompt, _configured_url("REPORTING_A2A_URL", "http://127.0.0.1:8003")))
    router.last_user_prompt = prompt
    return result


def _send_pos(prompt: str, decision: IntentDecision, router: ConversationRouter,
              previous_domain: str | None, previous_prompt: str | None,
              confirmed_prompt: str | None) -> str:
    effective_prompt = confirmed_prompt or prompt
    if decision.intent == "pos_data_management":
        action = _pos_write_action(effective_prompt)
        if action and not _writes_enabled():
            raise UserFacingError("POS writes are disabled. Set POS_WRITES_ENABLED=true only for an authorized session.")
        if action and confirmed_prompt is None:
            router.pending_pos_prompt = effective_prompt
            return f"This will {action} POS data. Type 'confirm' to authorize this exact change, or enter anything else to cancel."
        if action:
            router.pending_pos_prompt = None
            effective_prompt = POSCommand(action=action, request=effective_prompt, confirmed=True).model_dump_json()
    elif previous_domain in {"pos_analysis", "pos_data_management", "currency_exchange"} and previous_prompt:
        effective_prompt = f"Previous POS request: {previous_prompt}\nUser follow-up: {prompt}"
    from a2a_agents.pos_client import send

    result = asyncio.run(send(effective_prompt, _configured_url("POS_A2A_URL", "http://127.0.0.1:8002")))
    router.last_domain, router.last_user_prompt = decision.intent, prompt
    return result


def _send_stock(prompt: str, router: ConversationRouter) -> str:
    from a2a_agents.stock_client import get_quote

    symbol = _stock_symbol(prompt)
    router.last_domain, router.last_user_prompt = "stock_quote", prompt
    if not symbol:
        return "Which stock ticker symbol should I look up? For example: AAPL, MSFT, or IBM."
    quote = asyncio.run(get_quote(
        symbol,
        _configured_url("STOCK_A2A_URL", "http://127.0.0.1:8004"),
        positive_float(os.getenv("A2A_TIMEOUT", "30"), name="A2A_TIMEOUT"),
    ))
    freshness = "fresh" if quote.is_fresh else f"{quote.quote_age_seconds:,} seconds old"
    company, currency = (f" ({quote.matched_name})" if quote.matched_name else ""), (f" {quote.currency}" if quote.currency else "")
    return (
        f"{quote.symbol}{company} quote: {quote.price:,.2f}{currency}. Change: {quote.change:+,.2f} "
        f"({quote.change_percent:+.2f}%). Open: {quote.open:,.2f}; high: {quote.high:,.2f}; "
        f"low: {quote.low:,.2f}; previous close: {quote.previous_close:,.2f}. "
        f"Provider timestamp: {quote.provider_timestamp} ({freshness}). Source: {quote.provider}."
    )


def _send_utility(agent: ToolAgent, prompt: str, intent: str,
                  router: ConversationRouter, previous_domain: str | None) -> str:
    router.last_domain = intent
    effective_prompt = prompt
    if intent == "weather":
        if previous_domain != "weather":
            router.weather_turns.clear()
        router.weather_turns = [*router.weather_turns, prompt][-MAX_WEATHER_TURNS:]
        if len(router.weather_turns) > 1:
            effective_prompt = "Weather conversation so far:\n- " + "\n- ".join(router.weather_turns) + "\nUse the weather tool now with the combined information."
    result = agent.run(effective_prompt, required_tool=intent)
    router.last_user_prompt = prompt
    return result


def _send_conversation(agent: ToolAgent, prompt: str, router: ConversationRouter) -> str:
    router.last_domain, router.last_user_prompt = "conversation", prompt
    result = agent.converse(prompt, router.conversation_history)
    router.conversation_history = [*router.conversation_history,
        {"role": "user", "content": prompt}, {"role": "assistant", "content": result}
    ][-MAX_HISTORY_MESSAGES:]
    return result


def _dispatch(agent: ToolAgent, prompt: str, router: ConversationRouter | None = None) -> str:
    """Route cross-domain requests while preserving the simple original CLI."""
    router = router or ConversationRouter()
    if not isinstance(prompt, str) or not prompt.strip():
        raise UserFacingError("Prompt must not be empty")
    if len(prompt) > MAX_PROMPT_CHARACTERS:
        raise UserFacingError(f"Prompt must be at most {MAX_PROMPT_CHARACTERS:,} characters")
    set_trace_id(str(uuid.uuid4()))
    publish("user", "request", "started", details={"prompt_length": len(prompt)})
    previous_domain = router.last_domain
    previous_prompt = router.last_user_prompt
    # The LLM selects the destination for every turn. Rule-based session logic
    # only expands a reporting follow-up after the LLM chose Reporting.
    confirmed_pos_prompt = None
    if router.pending_pos_prompt and _is_confirmation(prompt):
        confirmed_pos_prompt = router.pending_pos_prompt
        decision = IntentDecision(intent="pos_data_management", confidence=1, reason="Confirmed pending POS write")
    else:
        if router.pending_pos_prompt:
            router.pending_pos_prompt = None
        with operation("router", "classify_intent"):
            decision = router.classify(prompt)
    publish("router", "route_selected", "completed", details={"intent": decision.intent, "confidence": decision.confidence})
    report_prompt = router.reporting_prompt(prompt) if decision.intent == "reporting" else None
    if decision.intent == "reporting":
        if report_prompt is None:
            report_prompt = prompt
            router.last_domain = "sales_report"
            router.last_report_prompt = prompt
            router.report_features.clear()
        return _send_reporting(prompt, report_prompt, router)
    if decision.intent in {"pos_analysis", "pos_data_management", "currency_exchange"}:
        return _send_pos(prompt, decision, router, previous_domain, previous_prompt, confirmed_pos_prompt)
    if decision.intent == "stock_quote":
        return _send_stock(prompt, router)
    if decision.intent in {"calculator", "weather"}:
        return _send_utility(agent, prompt, decision.intent, router, previous_domain)
    if decision.intent == "conversation":
        return _send_conversation(agent, prompt, router)
    return (
        "I’m not quite sure what you’d like me to do. Could you say a little more?"
    )


# Only explicitly designated errors carry messages safe to show to users.
# Everything else is logged internally and replaced with a generic message.
def _safe_error_message(exc: Exception) -> str:
    if isinstance(exc, UserFacingError):
        return str(exc)
    return "An unexpected error occurred while processing your request."


def _report_error(exc: Exception) -> None:
    print(f"Error: {_safe_error_message(exc)}")
    traceback.print_exc(file=sys.stderr)


def main() -> None:
    parser = argparse.ArgumentParser(description="Ollama calculator/weather agent")
    parser.add_argument("prompt", nargs="*")
    parser.add_argument("--model", default=os.getenv("OLLAMA_MODEL", "llama3.2"))
    parser.add_argument("--url", default=os.getenv("OLLAMA_URL", "http://localhost:11434"))
    parser.add_argument("--trace-status", action="store_true", help="Print LangSmith configuration diagnostics")
    args = parser.parse_args()
    if args.trace_status:
        print(json.dumps(tracing_status(), indent=2))
        return
    agent = ToolAgent(args.model, OllamaClient(args.url))
    router = ConversationRouter(LLMIntentClassifier(agent.client, agent.model))
    if args.prompt:
        try:
            print(_dispatch(agent, " ".join(args.prompt), router))
        except Exception as exc:
            _report_error(exc)
        finally:
            flush_traces()
        return
    print("Multi-agent assistant. Type 'exit' to quit.")
    try:
        while True:
            try:
                prompt = input("> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if prompt.lower() in {"exit", "quit"}:
                break
            if prompt:
                try:
                    print(_dispatch(agent, prompt, router))
                except Exception as exc:
                    _report_error(exc)
    finally:
        flush_traces()


if __name__ == "__main__":
    main()
