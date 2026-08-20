import json

import pytest
from pydantic import ValidationError

from ollama_tool_agent.cli import (
    MAX_HISTORY_MESSAGES, ConversationRouter, _is_sales_report, _requested_currency,
    _safe_error_message, _send_pos, _stock_symbol,
)
from ollama_tool_agent.errors import ExternalServiceError, UserFacingError
from ollama_tool_agent.intents import IntentDecision


class MisroutingClassifier:
    def classify(self, prompt, previous_domain=None, previous_request=None):
        return IntentDecision(intent="conversation", confidence=0.95, reason="Small model misroute")


class StockMisroutingClassifier:
    def classify(self, prompt, previous_domain=None, previous_request=None):
        return IntentDecision(intent="stock_quote", confidence=0.99, reason="Small model misroute")


def test_sales_reports_route_to_reporting_agent():
    assert _is_sales_report("Generate an executive sales report in USD")
    assert _is_sales_report("Show category sales performance")


def test_calculator_and_weather_stay_with_utility_agent():
    assert not _is_sales_report("What is 125 * 8?")
    assert not _is_sales_report("What is the weather in Noida?")


def test_category_sales_is_a_reporting_request():
    assert _is_sales_report("What are the total category wise sales in EUR?")


def test_report_follow_up_retains_domain_and_changes_currency():
    router = ConversationRouter()
    assert router.reporting_prompt("Generate the sales report in USD") is not None
    follow_up = router.reporting_prompt("Now show the same report in EUR")
    assert follow_up is not None
    assert "in EUR" in follow_up


def test_country_currency_is_resolved_for_follow_up():
    assert _requested_currency("convert it into Bangladesh currency") == "BDT"


def test_country_currency_does_not_match_inside_other_words():
    # "india" is a substring of "indiana"; word-boundary matching must not fire here.
    assert _requested_currency("I grew up in Indiana") is None


def test_router_state_round_trips_through_to_dict():
    router = ConversationRouter()
    router.reporting_prompt("Generate the sales report in USD")
    router.reporting_prompt("Create a cumulative sales percentage column")
    restored = ConversationRouter()
    restored.load_dict(router.to_dict())
    assert restored.to_dict() == router.to_dict()


def test_router_rejects_invalid_or_oversized_persisted_state():
    router = ConversationRouter()
    with pytest.raises(ValidationError):
        router.load_dict({"last_domain": "administrator"})
    with pytest.raises(ValidationError):
        router.load_dict({"conversation_history": [
            {"role": "user", "content": "x"} for _ in range(MAX_HISTORY_MESSAGES + 1)
        ]})
    with pytest.raises(ValidationError):
        router.load_dict({"weather_turns": ["x" * 10_001]})


def test_conversation_history_is_bounded():
    router = ConversationRouter()
    router.load_dict({"conversation_history": [
        {"role": "user", "content": str(index)} for index in range(MAX_HISTORY_MESSAGES)
    ]})
    assert len(router.conversation_history) == MAX_HISTORY_MESSAGES


def test_pos_writes_require_authorization_and_confirmation(monkeypatch):
    decision = IntentDecision(intent="pos_data_management", confidence=1, reason="test")
    router = ConversationRouter()
    monkeypatch.delenv("POS_WRITES_ENABLED", raising=False)
    with pytest.raises(UserFacingError, match="disabled"):
        _send_pos("create 10 dummy POS rows", decision, router, None, None, None)

    monkeypatch.setenv("POS_WRITES_ENABLED", "true")
    confirmation = _send_pos("create 10 dummy POS rows", decision, router, None, None, None)
    assert "confirm" in confirmation
    assert router.pending_pos_prompt == "create 10 dummy POS rows"


def test_confirmed_pos_write_uses_structured_envelope(monkeypatch):
    sent = []

    async def fake_send(message, _url):
        sent.append(message)
        return "done"

    monkeypatch.setenv("POS_WRITES_ENABLED", "true")
    monkeypatch.setattr("a2a_agents.pos_client.send", fake_send)
    decision = IntentDecision(intent="pos_data_management", confidence=1, reason="test")
    router = ConversationRouter()
    result = _send_pos("confirm", decision, router, None, None, "create 10 dummy POS rows")
    payload = json.loads(sent[0])
    assert result == "done"
    assert payload == {"action": "create", "request": "create 10 dummy POS rows", "confirmed": True}


def test_only_explicitly_public_errors_are_shown_to_users():
    assert _safe_error_message(UserFacingError("safe detail")) == "safe detail"
    assert "internal.example" not in _safe_error_message(
        ExternalServiceError("request to internal.example failed")
    )


def test_same_report_routes_even_after_cli_restart():
    follow_up = ConversationRouter().reporting_prompt("Now show the same report in EUR")
    assert follow_up is not None
    assert "in EUR" in follow_up


def test_report_table_edit_retains_reporting_context():
    router = ConversationRouter()
    router.reporting_prompt("Generate the sales report in USD")
    follow_up = router.reporting_prompt("Create another column of percentage cumulative sales")
    assert follow_up is not None
    assert "cumulative percentage sales column" in follow_up


def test_multiple_report_columns_accumulate_across_turns():
    router = ConversationRouter()
    router.reporting_prompt("Generate the sales report in USD")
    router.reporting_prompt("Create a cumulative sales percentage column")
    follow_up = router.reporting_prompt(
        "Create another column of price per item i.e. Original sales divided by Items sold"
    )
    assert "cumulative percentage sales column" in follow_up
    assert "Price per item column" in follow_up


def test_stock_symbol_is_extracted_from_supported_phrasings():
    assert _stock_symbol("What is the current stock price of AAPL?") == "AAPL"
    assert _stock_symbol("MSFT quote") == "MSFT"
    assert _stock_symbol("ticker IBM") == "IBM"
    assert _stock_symbol("$TSLA") == "TSLA"
    assert _stock_symbol("What is the current stock price of LIC India?") == "LIC INDIA"
    assert _stock_symbol("Infosys India") == "INFOSYS INDIA"


def test_explicit_stock_request_cannot_fall_through_to_conversation():
    router = ConversationRouter(MisroutingClassifier())
    decision = router.classify("What is the current stock price of LIC India?")
    assert decision.intent == "stock_quote"
    assert "overrides conversation" in decision.reason


def test_non_stock_conversation_is_not_overridden():
    router = ConversationRouter(MisroutingClassifier())
    assert router.classify("Tell me a joke").intent == "conversation"


def test_lowercase_casual_word_cannot_invoke_stock_agent(monkeypatch):
    monkeypatch.setattr(
        "stock_agent.agent._indian_equity_catalog",
        lambda: (("HI.NS", "Example Hi Limited", "NSE"),),
    )
    router = ConversationRouter(StockMisroutingClassifier())

    decision = router.classify("hi")

    assert decision.intent == "conversation"
    assert "no stock evidence" in decision.reason


def test_explicit_uppercase_ticker_survives_stock_route_contract():
    router = ConversationRouter(StockMisroutingClassifier())

    assert router.classify("AAPL").intent == "stock_quote"


def test_catalog_company_name_corrects_llm_misroute(monkeypatch):
    monkeypatch.setattr(
        "stock_agent.agent._indian_equity_catalog",
        lambda: (
            ("INFY.NS", "Infosys Limited", "NSE"),
            ("IRCTC.NS", "Indian Railway Catering And Tourism Corporation Limited", "NSE"),
            ("NDTV.NS", "New Delhi Television Limited", "NSE"),
        ),
    )
    router = ConversationRouter(MisroutingClassifier())
    assert router.classify("Infosys India").intent == "stock_quote"
    assert router.classify("IRCTC").intent == "stock_quote"
    assert router.classify("Delhi").intent == "conversation"
