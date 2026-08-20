"""Tool implementations exposed to the Ollama model."""

from __future__ import annotations

import ast
import json
import math
import operator
import random
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from .errors import ExternalServiceError
from .tracing import traceable

_BINARY_OPERATORS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
                     ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
                     ast.Mod: operator.mod, ast.Pow: operator.pow}
_UNARY_OPERATORS = {ast.UAdd: operator.pos, ast.USub: operator.neg}
# Bounds the magnitude of any intermediate value, not just Pow exponents: a
# per-node exponent cap alone still allows chained exponentiation such as
# "(10**99)**99" to produce a ~10^9801-digit integer and burn CPU/memory.
_MAX_MAGNITUDE = 10**18
_MAX_RESPONSE_BYTES = 2 * 1024 * 1024
_RETRYABLE_HTTP_STATUS = frozenset({429, 502, 503, 504})


def _evaluate(node: ast.AST) -> int | float:
    if isinstance(node, ast.Expression):
        return _evaluate(node.body)
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPERATORS:
        left, right = _evaluate(node.left), _evaluate(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("Exponent is too large")
        result = _BINARY_OPERATORS[type(node.op)](left, right)
        if abs(result) > _MAX_MAGNITUDE:
            raise ValueError("Result is too large")
        return result
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPERATORS:
        return _UNARY_OPERATORS[type(node.op)](_evaluate(node.operand))
    raise ValueError("Only numbers, parentheses, and + - * / // % ** are allowed")


@traceable(name="calculator", run_type="tool")
def calculate(expression: str) -> dict[str, Any]:
    """Safely evaluate an arithmetic expression."""
    if len(expression) > 200:
        raise ValueError("Expression is too long")
    result = _evaluate(ast.parse(expression, mode="eval"))
    if isinstance(result, float) and not math.isfinite(result):
        raise ValueError("Result is not finite")
    return {"expression": expression, "result": result}


def request_json(request: Request, timeout: float, attempts: int = 2, backoff: float = 0.5) -> dict[str, Any]:
    """Perform an HTTP request, retrying transient failures and raising a clean error otherwise."""
    if timeout <= 0 or attempts < 1 or backoff < 0:
        raise ValueError("HTTP timeout and attempts must be positive; backoff cannot be negative")
    last_exc: Exception | None = None
    for attempt in range(attempts):
        try:
            with urlopen(request, timeout=timeout) as response:
                content_type = response.headers.get_content_type()
                if content_type not in {"application/json", "text/json"}:
                    raise ExternalServiceError("Upstream service returned an unsupported content type")
                body = response.read(_MAX_RESPONSE_BYTES + 1)
                if len(body) > _MAX_RESPONSE_BYTES:
                    raise ExternalServiceError("Upstream service response exceeded the size limit")
                decoded = json.loads(body)
                if not isinstance(decoded, dict):
                    raise ExternalServiceError("Upstream service returned an invalid JSON object")
                return decoded
        except HTTPError as exc:
            last_exc = exc
            if exc.code in _RETRYABLE_HTTP_STATUS and attempt + 1 < attempts:
                retry_after = exc.headers.get("Retry-After") if exc.headers else None
                try:
                    delay = float(retry_after) if retry_after is not None else backoff * (2**attempt)
                except ValueError:
                    delay = backoff * (2**attempt)
                time.sleep(max(0, delay) + random.uniform(0, min(backoff, 0.1)))
                continue
            raise ExternalServiceError("Upstream service request failed") from exc
        except (URLError, TimeoutError) as exc:
            last_exc = exc
            if attempt + 1 < attempts:
                time.sleep(backoff * (2**attempt) + random.uniform(0, min(backoff, 0.1)))
                continue
    raise ExternalServiceError("Upstream service is unavailable") from last_exc


def _get_json(url: str, timeout: float = 10) -> dict[str, Any]:
    request = Request(url, headers={"User-Agent": "ollama-tool-agent/1.0"})
    return request_json(request, timeout=timeout)


def _celsius_to_kelvin(value: Any) -> Any:
    """Convert scalar/list Celsius values while preserving missing values."""
    if isinstance(value, list):
        return [_celsius_to_kelvin(item) for item in value]
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return round(float(value) + 273.15, 2)
    return value


def _convert_weather_to_kelvin(data: dict[str, Any]) -> None:
    """Convert only Open-Meteo temperature fields; humidity/wind remain unchanged."""
    temperature_fields = {
        "current": ("temperature_2m", "apparent_temperature"),
        "daily": ("temperature_2m_max", "temperature_2m_min"),
    }
    unit_sections = {"current": "current_units", "daily": "daily_units"}
    for section, fields in temperature_fields.items():
        values = data.get(section) or {}
        units = data.get(unit_sections[section]) or {}
        for field in fields:
            if field in values:
                values[field] = _celsius_to_kelvin(values[field])
            if field in units:
                units[field] = "K"


@traceable(name="weather", run_type="tool")
def get_weather(
    location: str,
    forecast_days: int = 1,
    temperature_unit: str = "celsius",
) -> dict[str, Any]:
    """Return current conditions and a forecast using Open-Meteo."""
    forecast_days = max(1, min(int(forecast_days), 16))
    temperature_unit = temperature_unit.lower()
    if temperature_unit not in {"celsius", "fahrenheit", "kelvin"}:
        raise ValueError("temperature_unit must be 'celsius', 'fahrenheit', or 'kelvin'")
    geo_query = urlencode({"name": location, "count": 1, "language": "en", "format": "json"})
    geo = _get_json(f"https://geocoding-api.open-meteo.com/v1/search?{geo_query}")
    matches = geo.get("results") or []
    if not matches:
        return {"error": f"Location not found: {location}"}
    place = matches[0]
    query = urlencode({
        "latitude": place["latitude"],
        "longitude": place["longitude"],
        "current": "temperature_2m,apparent_temperature,relative_humidity_2m,wind_speed_10m,weather_code",
        "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max,wind_speed_10m_max",
        # Open-Meteo accepts Celsius/Fahrenheit. Kelvin is an application-level
        # unit, fetched in Celsius and converted deterministically below.
        "temperature_unit": "celsius" if temperature_unit == "kelvin" else temperature_unit,
        "forecast_days": forecast_days,
        "timezone": "auto",
    })
    data = _get_json(f"https://api.open-meteo.com/v1/forecast?{query}")
    if temperature_unit == "kelvin":
        _convert_weather_to_kelvin(data)
    return {
        "location": ", ".join(str(v) for v in (place.get("name"), place.get("admin1"), place.get("country")) if v),
        "current": data.get("current", {}),
        "current_units": data.get("current_units", {}),
        "daily_forecast": data.get("daily", {}),
        "daily_units": data.get("daily_units", {}),
    }


TOOL_FUNCTIONS = {"calculator": calculate, "weather": get_weather}
TOOL_SCHEMAS = [
    {"type": "function", "function": {"name": "calculator", "description": "Evaluate an arithmetic expression.",
     "parameters": {"type": "object", "properties": {"expression": {"type": "string"}}, "required": ["expression"]}}},
    {"type": "function", "function": {
        "name": "weather",
        "description": "Get current weather or a weather forecast for up to 16 days. Always use this tool for weather requests.",
        "parameters": {
            "type": "object",
            "properties": {
                "location": {"type": "string", "description": "City or place name"},
                "forecast_days": {"type": "integer", "minimum": 1, "maximum": 16, "description": "Number of forecast days requested; default 1"},
                "temperature_unit": {"type": "string", "enum": ["celsius", "fahrenheit", "kelvin"], "description": "Requested temperature unit; default celsius"},
            },
            "required": ["location"],
        },
    }},
]
