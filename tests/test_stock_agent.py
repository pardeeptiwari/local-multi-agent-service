import json
from datetime import datetime, timezone

import pytest

from stock_agent.agent import StockAgent, resolve_exact_listed_company


class FakeResponse:
    def __init__(self, data):
        self.data = data

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return None

    def read(self):
        return json.dumps(self.data).encode()


def test_stock_quote_maps_finnhub_fields(monkeypatch):
    timestamp = int(datetime.now(timezone.utc).timestamp())
    captured = {}

    def fake_urlopen(request, timeout):
        captured["url"] = request.full_url
        captured["token"] = request.get_header("X-finnhub-token")
        return FakeResponse({"c": 225.5, "d": 2.5, "dp": 1.12, "h": 227, "l": 221,
                             "o": 222, "pc": 223, "t": timestamp})

    monkeypatch.setattr("stock_agent.agent.urlopen", fake_urlopen)
    quote = StockAgent(api_key="secret", timeout=3).get_quote("aapl")
    assert quote["symbol"] == "AAPL"
    assert quote["price"] == 225.5
    assert quote["is_fresh"] is True
    assert "secret" not in captured["url"]
    assert captured["token"] == "secret"


def test_stock_agent_requires_api_key(monkeypatch):
    monkeypatch.delenv("FINNHUB_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="FINNHUB_API_KEY"):
        StockAgent().get_quote("AAPL")


def test_stock_agent_rejects_unsafe_symbol():
    with pytest.raises(ValueError):
        StockAgent(api_key="key").get_quote("AAPL&token=stolen")


def test_stock_agent_rejects_empty_quote(monkeypatch):
    monkeypatch.setattr("stock_agent.agent.urlopen", lambda *args, **kwargs: FakeResponse({"c": 0, "t": 0}))
    with pytest.raises(ValueError, match="No quote"):
        StockAgent(api_key="key").get_quote("UNKNOWN")


def test_company_name_is_resolved_before_quote(monkeypatch):
    timestamp = int(datetime.now(timezone.utc).timestamp())
    requested = []
    monkeypatch.setattr(
        "stock_agent.agent._indian_equity_catalog",
        lambda: (("LICI.NS", "Life Insurance Corporation Of India", "NSE"),),
    )

    def fake_urlopen(request, timeout):
        requested.append(request.full_url)
        return FakeResponse({"c": 812.2, "d": -8.3, "dp": -1.01, "h": 820, "l": 808,
                             "o": 818, "pc": 820.5, "t": timestamp})

    monkeypatch.setattr("stock_agent.agent.urlopen", fake_urlopen)
    quote = StockAgent(api_key="secret").get_quote("LIC India")
    assert quote["symbol"] == "LICI.NS"
    assert quote["matched_name"] == "Life Insurance Corporation Of India"
    assert "symbol=LICI.NS" in requested[0]


def test_entitlement_failure_uses_no_key_fallback(monkeypatch):
    timestamp = int(datetime.now(timezone.utc).timestamp())

    def fake_urlopen(request, timeout):
        if "finnhub.io/api/v1/quote" in request.full_url:
            from urllib.error import HTTPError
            raise HTTPError(request.full_url, 403, "Forbidden", {}, None)
        return FakeResponse({"chart": {"result": [{"meta": {
            "regularMarketPrice": 413.1, "previousClose": 410.0,
            "regularMarketDayHigh": 415.0, "regularMarketDayLow": 405.0,
            "regularMarketOpen": 408.0, "regularMarketTime": timestamp,
            "currency": "INR", "marketState": "REGULAR",
        }}]}})

    monkeypatch.setattr("stock_agent.agent.urlopen", fake_urlopen)
    quote = StockAgent(api_key="secret").get_quote("LICI.NS")
    assert quote["price"] == 413.1
    assert quote["currency"] == "INR"
    assert quote["provider"] == "Yahoo Finance chart"


def test_generic_nse_ticker_is_resolved_from_catalog(monkeypatch):
    timestamp = int(datetime.now(timezone.utc).timestamp())
    monkeypatch.setattr(
        "stock_agent.agent._indian_equity_catalog",
        lambda: (
            ("IRCTC.NS", "Indian Railway Catering & Tourism Corporation Limited", "NSE"),
            ("TCS.NS", "Tata Consultancy Services Limited", "NSE"),
        ),
    )

    def fake_available(self, symbol):
        if symbol != "IRCTC.NS":
            return {"c": 0, "t": 0}
        return {"c": 705.0, "d": 5.0, "dp": 0.71, "h": 710, "l": 695,
                "o": 700, "pc": 700, "t": timestamp, "_provider": "test", "_currency": "INR"}

    monkeypatch.setattr(StockAgent, "_fetch_available_quote", fake_available)
    quote = StockAgent(api_key="key").get_quote("IRCTC")
    assert quote["symbol"] == "IRCTC.NS"
    assert "Indian Railway" in quote["matched_name"]


def test_generic_company_name_is_resolved_from_catalog(monkeypatch):
    monkeypatch.setattr(
        "stock_agent.agent._indian_equity_catalog",
        lambda: (
            ("TCS.NS", "Tata Consultancy Services Limited", "NSE"),
            ("532540.BO", "Tata Consultancy Services Limited", "BSE"),
        ),
    )
    candidates = StockAgent(api_key="key")._catalog_candidates("Tata Consultancy Services")
    assert candidates[0][0] == "TCS.NS"


def test_exact_catalog_resolution_distinguishes_company_from_location(monkeypatch):
    monkeypatch.setattr(
        "stock_agent.agent._indian_equity_catalog",
        lambda: (
            ("INFY.NS", "Infosys Limited", "NSE"),
            ("IRCTC.NS", "Indian Railway Catering And Tourism Corporation Limited", "NSE"),
            ("NDTV.NS", "New Delhi Television Limited", "NSE"),
        ),
    )
    assert resolve_exact_listed_company("Infosys India")[0] == "INFY.NS"
    assert resolve_exact_listed_company("IRCTC")[0] == "IRCTC.NS"
    assert resolve_exact_listed_company("Delhi") is None
