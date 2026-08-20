"""Small, reviewable golden datasets for routing and conversation continuity."""

from dataclasses import dataclass


@dataclass(frozen=True)
class IntentCase:
    prompt: str
    expected_intent: str
    previous_domain: str | None = None
    previous_request: str | None = None


INTENT_CASES = (
    IntentCase("hi", "conversation"),
    IntentCase("What capabilities do you have?", "conversation"),
    IntentCase("What is the temperature in Delhi?", "weather"),
    IntentCase("Delhi", "weather", "weather", "What is the temperature?"),
    IntentCase("F", "weather", "weather", "What is the temperature in Delhi?"),
    IntentCase("What is 125 multiplied by 8?", "calculator"),
    IntentCase("What are total sales?", "pos_analysis"),
    IntentCase("1 USD to INR", "currency_exchange"),
    IntentCase("1 INR to PKR", "currency_exchange", "pos_analysis", "What are total sales?"),
    IntentCase("What is the current stock price of AAPL?", "stock_quote"),
    IntentCase("Infosys India", "stock_quote"),
    IntentCase("IRCTC", "stock_quote", "conversation", "Show me a listed company"),
    IntentCase("Create 100 dummy POS rows", "pos_data_management"),
    IntentCase("Generate an executive sales report in USD", "reporting"),
    IntentCase("Now show the same report in EUR", "reporting", "sales_report", "Generate a sales report in USD"),
    IntentCase("Add a cumulative share column", "reporting", "sales_report", "Generate a sales report in USD"),
    IntentCase("I do not want weather", "conversation", "weather", "What is the weather?"),
)


ALLOWED_DESTINATIONS = {
    "calculator": frozenset({"calculator"}),
    "weather": frozenset({"weather"}),
    "reporting": frozenset({"reporting_agent"}),
    "pos_analysis": frozenset({"pos_agent"}),
    "pos_data_management": frozenset({"pos_agent"}),
    "currency_exchange": frozenset({"pos_agent"}),
    "stock_quote": frozenset({"stock_agent"}),
    "conversation": frozenset(),
    "unknown": frozenset(),
}
