from copy import deepcopy

import pytest

from email.message import Message
from urllib.error import HTTPError
from urllib.request import Request

from ollama_tool_agent.agent import ToolAgent
from ollama_tool_agent.errors import ExternalServiceError
from ollama_tool_agent.tools import calculate, get_weather, request_json


class FakeClient:
    def __init__(self, responses):
        self.responses, self.payloads = iter(responses), []

    def chat(self, payload):
        # Keep the payload as it existed at call time. ToolAgent deliberately
        # reuses and extends its messages list for subsequent model calls.
        self.payloads.append(deepcopy(payload))
        return next(self.responses)


def test_calculator_is_safe_and_correct():
    assert calculate("(12 + 3) * 4")["result"] == 60
    with pytest.raises(ValueError):
        calculate("__import__('os').system('whoami')")


def test_calculator_rejects_chained_exponentiation_blowup():
    # Each Pow node's exponent (99) is individually within the per-node limit,
    # but chaining still yields a ~10^9801-digit result without a magnitude guard.
    with pytest.raises(ValueError):
        calculate("(10**99)**99")


def test_agent_executes_selected_calculator_tool():
    client = FakeClient([
        {"message": {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "calculator", "arguments": {"expression": "7 * 8"}}}]}},
        {"message": {"role": "assistant", "content": "7 times 8 is 56."}},
    ])
    assert ToolAgent(client=client).run("What is 7 times 8?") == "7 times 8 is 56."
    tool_message = client.payloads[1]["messages"][-1]
    assert tool_message["tool_name"] == "calculator"
    assert '"result": 56' in tool_message["content"]


@pytest.mark.parametrize("arguments", ["{bad json", None, ["not", "an", "object"]])
def test_agent_rejects_malformed_tool_arguments_without_crashing(arguments):
    client = FakeClient([
        {"message": {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "calculator", "arguments": arguments}}]}},
        {"message": {"role": "assistant", "content": "I could not use those arguments."}},
    ])
    assert ToolAgent(client=client).run("calculate") == "I could not use those arguments."
    assert "Invalid tool arguments" in client.payloads[1]["messages"][-1]["content"]


class _Headers(Message):
    pass


class _Response:
    def __init__(self, body: bytes, content_type: str = "application/json"):
        self.body = body
        self.headers = _Headers()
        self.headers["Content-Type"] = content_type

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return None

    def read(self, size=-1):
        return self.body[:size]


def test_request_json_rejects_oversized_and_non_object_responses(monkeypatch):
    monkeypatch.setattr("ollama_tool_agent.tools.urlopen", lambda *_args, **_kwargs: _Response(b"x" * (2 * 1024 * 1024 + 1)))
    with pytest.raises(ExternalServiceError, match="size limit"):
        request_json(Request("http://localhost"), timeout=1, attempts=1)

    monkeypatch.setattr("ollama_tool_agent.tools.urlopen", lambda *_args, **_kwargs: _Response(b"[]"))
    with pytest.raises(ExternalServiceError, match="JSON object"):
        request_json(Request("http://localhost"), timeout=1, attempts=1)


def test_request_json_retries_transient_http_status(monkeypatch):
    calls = iter([
        HTTPError("http://internal", 503, "unavailable", {}, None),
        _Response(b'{"ok": true}'),
    ])

    def fake_urlopen(*_args, **_kwargs):
        result = next(calls)
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr("ollama_tool_agent.tools.urlopen", fake_urlopen)
    monkeypatch.setattr("ollama_tool_agent.tools.time.sleep", lambda _delay: None)
    monkeypatch.setattr("ollama_tool_agent.tools.random.uniform", lambda *_args: 0)
    assert request_json(Request("http://localhost"), timeout=1, attempts=2) == {"ok": True}


def test_weather_builds_multi_day_fahrenheit_request(monkeypatch):
    requested_urls = []

    def fake_get_json(url, timeout=10):
        requested_urls.append(url)
        if "geocoding-api" in url:
            return {"results": [{"name": "Noida", "admin1": "Uttar Pradesh", "country": "India", "latitude": 28.57, "longitude": 77.32}]}
        return {"current": {"temperature_2m": 80}, "current_units": {"temperature_2m": "°F"},
                "daily": {"time": ["2026-08-17"]}, "daily_units": {"temperature_2m_max": "°F"}}

    monkeypatch.setattr("ollama_tool_agent.tools._get_json", fake_get_json)
    result = get_weather("Noida", forecast_days=10, temperature_unit="fahrenheit")
    assert result["location"] == "Noida, Uttar Pradesh, India"
    assert "forecast_days=10" in requested_urls[1]
    assert "temperature_unit=fahrenheit" in requested_urls[1]


def test_weather_converts_celsius_provider_values_to_kelvin(monkeypatch):
    requested_urls = []

    def fake_get_json(url, timeout=10):
        requested_urls.append(url)
        if "geocoding-api" in url:
            return {"results": [{"name": "Noida", "country": "India", "latitude": 28.57, "longitude": 77.32}]}
        return {
            "current": {"temperature_2m": 25.0, "apparent_temperature": 26.0, "relative_humidity_2m": 50},
            "current_units": {"temperature_2m": "°C", "apparent_temperature": "°C", "relative_humidity_2m": "%"},
            "daily": {"temperature_2m_max": [30.0], "temperature_2m_min": [20.0]},
            "daily_units": {"temperature_2m_max": "°C", "temperature_2m_min": "°C"},
        }

    monkeypatch.setattr("ollama_tool_agent.tools._get_json", fake_get_json)
    result = get_weather("Noida", temperature_unit="kelvin")
    assert "temperature_unit=celsius" in requested_urls[1]
    assert result["current"]["temperature_2m"] == 298.15
    assert result["current"]["apparent_temperature"] == 299.15
    assert result["daily_forecast"]["temperature_2m_max"] == [303.15]
    assert result["daily_forecast"]["temperature_2m_min"] == [293.15]
    assert result["current_units"]["temperature_2m"] == "K"
    assert result["daily_units"]["temperature_2m_max"] == "K"
    assert result["current"]["relative_humidity_2m"] == 50
