import sqlite3

import pytest

from pos_agent.agent import POSAgent, _text_tool_calls
from pos_agent.database import add_dummy_sales, initialize_database, sales_summary


def test_database_contains_exactly_100_seed_rows(tmp_path):
    path = tmp_path / "pos.db"
    assert initialize_database(path) == 100
    assert initialize_database(path) == 100
    with sqlite3.connect(path) as connection:
        assert connection.execute("SELECT COUNT(*) FROM sales").fetchone()[0] == 100


def test_sales_summary_uses_database_values(tmp_path):
    path = tmp_path / "pos.db"
    initialize_database(path)
    summary = sales_summary(path)
    assert summary["summaries"][0]["transactions"] == 100
    assert summary["summaries"][0]["currency"] == "INR"
    assert summary["summaries"][0]["total_sales"] > 0


def test_recovers_textual_tool_call_from_llama_response():
    content = '''I will convert it now.
{"name": "get_exchange_rate", "parameters": {"from_currency": "INR", "to_currency": "USD"}}'''
    calls = _text_tool_calls(content, {"get_exchange_rate"})
    assert calls == [{"function": {"name": "get_exchange_rate", "arguments": {
        "from_currency": "INR", "to_currency": "USD"
    }}}]


def test_does_not_execute_unknown_textual_tool_call():
    assert _text_tool_calls('{"name":"delete_database","parameters":{}}', {"query_pos_sales"}) == []


def test_detects_sales_conversion_intent_without_model_call(tmp_path):
    agent = object.__new__(POSAgent)
    intent = agent._conversion_intent("Show Beverage sales in USD")
    assert intent == {"target": "USD", "category": "Beverages", "product": None}


def test_detects_standalone_exchange_rate_intent():
    agent = object.__new__(POSAgent)
    assert agent._exchange_rate_intent("1 USD to INR") == (1.0, "USD", "INR")
    assert agent._exchange_rate_intent("25.5 eur into usd?") == (25.5, "EUR", "USD")
    assert agent._exchange_rate_intent(
        "Previous POS request: 1 USD to INR\nUser follow-up: 1 INR to PKR"
    ) == (1.0, "INR", "PKR")
    assert agent._exchange_rate_intent("What are total sales in USD?") is None


def test_add_dummy_sales_appends_requested_rows(tmp_path):
    path = tmp_path / "pos.db"
    initialize_database(path)
    result = add_dummy_sales(25, path)
    assert result == {"rows_added": 25, "total_rows": 125, "currency": "INR"}


def test_dummy_sales_count_is_bounded(tmp_path):
    with pytest.raises(ValueError):
        add_dummy_sales(10_001, tmp_path / "pos.db")
