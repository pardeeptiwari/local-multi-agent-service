"""Small Ollama tool-calling loop."""

from __future__ import annotations

import json
from typing import Any
from urllib.request import Request

from .config import positive_float, validate_service_url
from .tools import TOOL_FUNCTIONS, TOOL_SCHEMAS, calculate, request_json
from .tracing import traceable
from live_observability import operation


class OllamaClient:
    def __init__(self, base_url: str = "http://localhost:11434", timeout: float = 120):
        self.url = f"{validate_service_url(base_url, name='OLLAMA_URL')}/api/chat"
        self.timeout = positive_float(timeout, name="Ollama timeout")

    @traceable(name="ollama_chat", run_type="llm")
    def chat(self, payload: dict[str, Any]) -> dict[str, Any]:
        request = Request(self.url, data=json.dumps(payload).encode(),
                          headers={"Content-Type": "application/json"}, method="POST")
        return request_json(request, timeout=self.timeout)


class ToolAgent:
    def __init__(self, model: str = "llama3.2", client: OllamaClient | None = None, max_steps: int = 4):
        if not isinstance(max_steps, int) or isinstance(max_steps, bool) or max_steps < 1:
            raise ValueError("max_steps must be a positive integer")
        self.model, self.client, self.max_steps = model, client or OllamaClient(), max_steps

    @traceable(name="calculator_agent", run_type="chain")
    def calculate_expression(self, expression: str) -> dict[str, Any]:
        """Stable programmatic interface used by other agents."""
        return calculate(expression)

    @traceable(name="conversation_agent", run_type="chain")
    def converse(self, user_input: str, history: list[dict[str, str]] | None = None) -> str:
        """Natural conversation without exposing or accidentally invoking tools."""
        messages: list[dict[str, str]] = [{
            "role": "system",
            "content": (
                "You are a friendly, concise conversational assistant and gateway to specialist agents. "
                "Chat naturally. Do not claim to call a tool in this mode and do not ask for weather details "
                "unless the user actually requests weather. If asked about capabilities, explain that you can "
                "help with calculations, live weather, POS sales analysis, currency conversion, and management "
                "sales reports. Acknowledge corrections or rejected suggestions without arguing."
            ),
        }]
        messages.extend((history or [])[-8:])
        messages.append({"role": "user", "content": user_input})
        response = self.client.chat({"model": self.model, "messages": messages, "stream": False})
        return str(response.get("message", {}).get("content", "")).strip()

    @traceable(name="calculator_weather_agent", run_type="chain")
    def run(self, user_input: str, required_tool: str | None = None) -> str:
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": (
                "You have exactly two tools: calculator and weather. You MUST call weather for every "
                "weather, temperature, or forecast request, including multi-day forecasts. You MUST call "
                    "calculator for arithmetic. Infer forecast_days and temperature_unit from the user's words. "
                    "Weather supports celsius, fahrenheit, and kelvin; pass the requested unit directly. "
                    "For weather, location is required but temperature unit is optional and defaults to Celsius: "
                    "if location is missing, ask for location first. Never ask for a unit before a missing location. "
                    "Never claim that tools are unavailable and never invent, convert, or alter tool results. After "
                    "a tool returns, repeat its numeric values with exactly the units returned by the tool."
            )},
            {"role": "user", "content": user_input},
        ]
        used_tools: set[str] = set()
        for _ in range(self.max_steps):
            response = self.client.chat({"model": self.model, "messages": messages,
                                         "tools": TOOL_SCHEMAS, "stream": False})
            message = response.get("message", {})
            messages.append(message)
            calls = message.get("tool_calls") or []
            if not calls:
                if required_tool and required_tool not in used_tools:
                    messages.append({
                        "role": "user",
                        "content": (
                            f"You must call the {required_tool} tool before answering. "
                            "If a required argument is missing, ask for it; do not invent a result."
                        ),
                    })
                    continue
                return str(message.get("content", "")).strip()
            for call in calls:
                function = call.get("function", {})
                name, arguments = function.get("name"), function.get("arguments", {})
                if name:
                    used_tools.add(name)
                try:
                    if isinstance(arguments, str):
                        arguments = json.loads(arguments)
                    if not isinstance(arguments, dict):
                        raise ValueError("Tool arguments must be a JSON object")
                    tool = TOOL_FUNCTIONS.get(name)
                    with operation("utility", str(name), details={"argument_names": sorted(arguments)}):
                        result = tool(**arguments) if tool else {"error": f"Unknown tool: {name}"}
                except (TypeError, ValueError, json.JSONDecodeError):
                    result = {"error": "Invalid tool arguments"}
                except Exception:
                    result = {"error": "Tool execution failed"}
                messages.append({"role": "tool", "tool_name": name, "content": json.dumps(result)})
        raise RuntimeError("Agent exceeded the maximum number of tool-call steps")
