"""Ollama POS agent that delegates calculations to the utility agent."""

from __future__ import annotations

import json
import asyncio
import os
import re
import time
from pathlib import Path
from typing import Any
from urllib.parse import quote
from urllib.request import Request, urlopen

from ollama_tool_agent.agent import OllamaClient
from ollama_tool_agent.tracing import traceable
from live_observability import operation

from .database import (
    DEFAULT_DB_PATH,
    PRODUCTS,
    add_dummy_sales,
    initialize_database,
    reporting_snapshot,
    sales_summary,
)
from a2a_agents.calculator_client import CalculatorA2AClient

POS_TOOL_SCHEMAS = [
    {"type": "function", "function": {"name": "query_pos_sales", "description": "Get total sales, transaction count, and items sold from the POS database.", "parameters": {"type": "object", "properties": {"product": {"type": "string"}, "category": {"type": "string"}}}}},
    {"type": "function", "function": {"name": "get_exchange_rate", "description": "Fetch the latest currency conversion rate.", "parameters": {"type": "object", "properties": {"from_currency": {"type": "string"}, "to_currency": {"type": "string"}}, "required": ["from_currency", "to_currency"]}}},
    {"type": "function", "function": {"name": "ask_calculator_agent", "description": "Ask the separate calculator/weather agent to perform arithmetic. Use this for every currency conversion calculation.", "parameters": {"type": "object", "properties": {"expression": {"type": "string"}}, "required": ["expression"]}}},
]


def _text_tool_calls(content: str, allowed_names: set[str]) -> list[dict[str, Any]]:
    """Recover tool calls that a model emitted as JSON in normal text."""
    decoder = json.JSONDecoder()
    calls: list[dict[str, Any]] = []
    position = 0
    while position < len(content):
        start = content.find("{", position)
        if start < 0:
            break
        try:
            value, length = decoder.raw_decode(content[start:])
        except json.JSONDecodeError:
            position = start + 1
            continue
        position = start + length
        if not isinstance(value, dict) or value.get("name") not in allowed_names:
            continue
        arguments = value.get("arguments", value.get("parameters", {}))
        if isinstance(arguments, dict):
            calls.append({"function": {"name": value["name"], "arguments": arguments}})
    return calls


class POSAgent:
    def __init__(self, model: str = "llama3.2", client: OllamaClient | None = None,
                 db_path: Path = DEFAULT_DB_PATH, max_steps: int = 8):
        self.model = model
        self.client = client or OllamaClient()
        self.db_path = db_path
        self.max_steps = max_steps
        self.calculator_a2a = CalculatorA2AClient(
            os.getenv("CALCULATOR_A2A_URL", "http://127.0.0.1:8001"),
            timeout=float(os.getenv("A2A_TIMEOUT", "30")),
        )
        initialize_database(db_path)

    @traceable(name="query_pos_sales", run_type="tool")
    def query_pos_sales(self, product: str | None = None, category: str | None = None) -> dict[str, Any]:
        with operation("pos", "query_pos_sales", details={"filtered": bool(product or category)}):
            return sales_summary(self.db_path, product, category)

    @traceable(name="reporting_snapshot", run_type="tool")
    def get_reporting_snapshot(self) -> dict[str, Any]:
        with operation("pos", "reporting_snapshot"):
            return reporting_snapshot(self.db_path)

    @traceable(name="add_dummy_pos_sales", run_type="tool")
    def add_dummy_pos_sales(self, count: int) -> dict[str, Any]:
        with operation("pos", "add_dummy_pos_sales", details={"count": count}):
            return add_dummy_sales(count, self.db_path)

    @traceable(name="converted_reporting_snapshot", run_type="chain")
    def get_converted_reporting_snapshot(self, target_currency: str) -> dict[str, Any]:
        snapshot = self.get_reporting_snapshot()
        source = str(snapshot["currency"])
        target = target_currency.upper()
        rate_data = self.get_exchange_rate(source, target)
        rate = float(rate_data["rate"])

        def convert(amount: float) -> float:
            delegated = self.ask_calculator_agent(f"{float(amount)} * {rate}")
            return float(delegated["calculator_agent_response"]["result"])

        return {
            "source_currency": source,
            "target_currency": target,
            "rate": rate,
            "rate_date": rate_data["date"],
            "transactions": snapshot["transactions"],
            "items_sold": snapshot["items_sold"],
            "total_sales": snapshot["total_sales"],
            "converted_total_sales": convert(snapshot["total_sales"]),
            "categories": [
                {**category, "converted_sales": convert(category["total_sales"])}
                for category in snapshot["categories"]
            ],
        }

    @traceable(name="get_exchange_rate", run_type="tool")
    def get_exchange_rate(self, from_currency: str, to_currency: str) -> dict[str, Any]:
        source, target = from_currency.upper(), to_currency.upper()
        timeout = float(os.getenv("EXCHANGE_RATE_TIMEOUT", "30"))
        urls = [
            (f"https://api.frankfurter.dev/v2/rate/{quote(source)}/{quote(target)}", "v2"),
            (f"https://api.frankfurter.dev/v1/latest?base={quote(source)}&symbols={quote(target)}", "v1"),
        ]
        errors = []
        with operation("pos", "get_exchange_rate", details={"pair": f"{source}/{target}"}):
            for attempt in range(2):
                for url, version in urls:
                    try:
                        request = Request(url, headers={"User-Agent": "ollama-pos-agent/1.0"})
                        with urlopen(request, timeout=timeout) as response:
                            data = json.load(response)
                        rate = data["rate"] if version == "v2" else data["rates"][target]
                        return {"from_currency": source, "to_currency": target,
                                "rate": rate, "date": data["date"], "provider": f"Frankfurter {version}"}
                    except Exception as exc:
                        errors.append(f"{version}: {type(exc).__name__}")
                if attempt == 0:
                    time.sleep(0.5)
        raise RuntimeError(
            "The live exchange-rate service did not respond after retries "
            f"({', '.join(errors)}). Check internet access or try again later."
        )

    @traceable(name="delegate_to_calculator_agent", run_type="tool")
    def ask_calculator_agent(self, expression: str) -> dict[str, Any]:
        with operation("pos", "ask_calculator_agent"):
            answer = asyncio.run(self.calculator_a2a.calculate(expression))
        return {"expression": expression, "calculator_agent_response": answer.model_dump()}

    def _conversion_intent(self, user_input: str) -> dict[str, str | None] | None:
        """Recognize sales currency conversions and safe optional POS filters."""
        if "sale" not in user_input.lower():
            return None
        match = re.search(r"\b(?:in|to|into)\s+([A-Za-z]{3})\b", user_input)
        if not match:
            return None
        target = match.group(1).upper()
        category_aliases = {
            "Beverages": ("beverage", "beverages"),
            "Food": ("food",),
            "Bakery": ("bakery",),
        }
        lowered = user_input.lower()
        category = next(
            (name for name, aliases in category_aliases.items()
             if any(re.search(rf"\b{re.escape(alias)}\b", lowered) for alias in aliases)),
            None,
        )
        product = next((name for name, _, _ in PRODUCTS
                        if name.lower() in user_input.lower()), None)
        return {"target": target, "category": category, "product": product}

    def _exchange_rate_intent(self, user_input: str) -> tuple[float, str, str] | None:
        """Recognize standalone `1 USD to INR` and currency-pair rate queries."""
        # The conversational gateway includes previous POS context for follow-up
        # turns. Classification must use the current turn, not require the whole
        # wrapped message to look like a currency expression.
        candidate = user_input.rsplit("User follow-up:", 1)[-1].strip()
        match = re.search(
            r"^\s*(?:(\d+(?:\.\d+)?)\s+)?([A-Za-z]{3})\s+(?:to|in|into)\s+([A-Za-z]{3})\s*\??\s*$",
            candidate,
            flags=re.IGNORECASE,
        )
        if not match:
            return None
        amount = float(match.group(1) or 1)
        return amount, match.group(2).upper(), match.group(3).upper()

    def _run_conversion(self, intent: dict[str, str | None]) -> str:
        sales = self.query_pos_sales(product=intent["product"], category=intent["category"])
        summaries = sales.get("summaries") or []
        if not summaries:
            return "No matching POS sales were found."
        if len(summaries) != 1:
            return "The matching sales contain multiple source currencies and cannot be converted as one total."
        summary = summaries[0]
        source, target = str(summary["currency"]), str(intent["target"])
        amount = float(summary["total_sales"])
        rate_data = self.get_exchange_rate(source, target)
        rate = float(rate_data["rate"])
        calculation = self.ask_calculator_agent(f"{amount} * {rate}")
        result = calculation["calculator_agent_response"]["result"]
        filter_text = ""
        if intent["category"]:
            filter_text = f" for category {intent['category']}"
        elif intent["product"]:
            filter_text = f" for product {intent['product']}"
        return (
            f"Total sales{filter_text}: {amount:,.2f} {source}. "
            f"Reference rate on {rate_data['date']}: 1 {source} = {rate} {target}. "
            f"Calculator agent: {amount} × {rate} = {float(result):,.2f}. "
            f"Converted total: {float(result):,.2f} {target}."
        )

    @traceable(name="pos_agent", run_type="chain")
    def run(self, user_input: str) -> str:
        lowered = user_input.lower()
        if "dummy" in lowered and any(word in lowered for word in ("create", "add", "generate", "insert")):
            match = re.search(r"\b(\d+)\b", user_input)
            if not match:
                return "How many dummy POS sales rows would you like me to add? Please provide a number from 1 to 10,000."
            result = self.add_dummy_pos_sales(int(match.group(1)))
            return (
                f"Added {result['rows_added']:,} dummy POS sales rows. "
                f"The database now contains {result['total_rows']:,} rows."
            )
        rate_intent = self._exchange_rate_intent(user_input)
        if rate_intent is not None:
            amount, source, target = rate_intent
            rate_data = self.get_exchange_rate(source, target)
            rate = float(rate_data["rate"])
            calculation = self.ask_calculator_agent(f"{amount} * {rate}")
            result = float(calculation["calculator_agent_response"]["result"])
            return (
                f"Reference rate on {rate_data['date']}: 1 {source} = {rate} {target}. "
                f"Calculator agent: {amount:g} × {rate} = {result:,.4f}. "
                f"Converted amount: {result:,.4f} {target}."
            )
        conversion_intent = self._conversion_intent(user_input)
        if conversion_intent is not None:
            return self._run_conversion(conversion_intent)
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": (
                "You are a POS sales analyst. Never invent sales or exchange rates. For sales questions, "
                "call query_pos_sales. If the requested output currency differs from the database currency, "
                "then call get_exchange_rate, then call ask_calculator_agent with total_sales * rate. "
                "You MUST use all three tools in that order for currency-converted sales. Present the original "
                "amount, rate and date, calculation, and converted amount. Use native tool calls; never print a "
                "tool-call JSON object as your response. Do not stop after merely saying you will call a tool."
            )},
            {"role": "user", "content": user_input},
        ]
        tools = {"query_pos_sales": self.query_pos_sales,
                 "get_exchange_rate": self.get_exchange_rate,
                 "ask_calculator_agent": self.ask_calculator_agent}
        for _ in range(self.max_steps):
            response = self.client.chat({"model": self.model, "messages": messages,
                                         "tools": POS_TOOL_SCHEMAS, "stream": False})
            message = response.get("message", {})
            messages.append(message)
            calls = message.get("tool_calls") or []
            if not calls:
                calls = _text_tool_calls(str(message.get("content", "")), set(tools))
            if not calls:
                return str(message.get("content", "")).strip()
            for call in calls:
                function = call.get("function", {})
                name, arguments = function.get("name"), function.get("arguments", {})
                if isinstance(arguments, str):
                    arguments = json.loads(arguments)
                try:
                    result = tools[name](**arguments)
                except Exception as exc:
                    result = {"error": str(exc)}
                messages.append({"role": "tool", "tool_name": name, "content": json.dumps(result)})
        raise RuntimeError("POS agent exceeded the maximum number of tool-call steps")
