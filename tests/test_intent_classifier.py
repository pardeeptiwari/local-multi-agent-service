from ollama_tool_agent.intents import LLMIntentClassifier


class FakeClient:
    def __init__(self, content):
        self.content = content
        self.calls = 0
        self.last_payload = None

    def chat(self, payload):
        self.calls += 1
        self.last_payload = payload
        return {"message": {"content": self.content}}


def test_fresh_actionable_request_uses_context_then_domain_classification():
    client = FakeClient('{"intent":"weather","confidence":0.99,"reason":"Weather request"}')
    classifier = LLMIntentClassifier(client, "test")
    assert classifier.classify("What is the weather in Noida?").intent == "weather"
    # This legacy fake returns an intent-shaped response to both calls. The
    # context pass safely falls back, then the domain pass accepts the intent.
    assert client.calls == 2


def test_ambiguous_request_uses_validated_ollama_result():
    client = FakeClient('{"intent":"pos_analysis","confidence":0.9,"reason":"Business data query"}')
    decision = LLMIntentClassifier(client, "test").classify("How did the store do?")
    assert decision.intent == "pos_analysis"
    assert client.calls == 2


def test_low_confidence_becomes_unknown():
    client = FakeClient('{"intent":"reporting","confidence":0.4,"reason":"Ambiguous"}')
    assert LLMIntentClassifier(client, "test").classify("Help me").intent == "unknown"


def test_previous_domain_is_sent_to_classifier():
    client = FakeClient('{"intent":"reporting","confidence":0.95,"reason":"Report follow-up"}')
    classifier = LLMIntentClassifier(client, "test")
    classifier.classify(
        "Add another column",
        previous_domain="sales_report",
        previous_request="Generate a sales report",
    )
    assert client.calls == 1


def test_greeting_can_route_to_conversation():
    client = FakeClient('{"intent":"conversation","confidence":0.99,"reason":"Greeting"}')
    assert LLMIntentClassifier(client, "test").classify("hi").intent == "conversation"


class SequencedClient:
    def __init__(self, responses):
        self.responses = iter(responses)

    def chat(self, payload):
        return {"message": {"content": next(self.responses)}}


def test_fresh_chat_understands_context_before_domain_routing():
    client = SequencedClient([
        '{"kind":"conversation","confidence":0.99,"reason":"Casual opening with no task"}',
    ])

    decision = LLMIntentClassifier(client, "test").classify("hey there")

    assert decision.intent == "conversation"
    assert decision.reason.startswith("Fresh-chat context:")


def test_actionable_fresh_chat_continues_to_specialist_routing():
    client = SequencedClient([
        '{"kind":"actionable","confidence":0.99,"reason":"Requests a forecast"}',
        '{"intent":"weather","confidence":0.99,"reason":"Weather request"}',
    ])

    decision = LLMIntentClassifier(client, "test").classify("Will it rain in Delhi?")

    assert decision.intent == "weather"


def test_rejection_can_route_to_conversation():
    client = FakeClient('{"intent":"conversation","confidence":0.98,"reason":"Rejecting prior suggestion"}')
    decision = LLMIntentClassifier(client, "test").classify(
        "I don't want a weather forecast", previous_domain="weather"
    )
    assert decision.intent == "conversation"


def test_pos_data_creation_has_separate_intent():
    client = FakeClient(
        '{"intent":"pos_data_management","confidence":0.99,"reason":"Creates POS rows"}'
    )
    decision = LLMIntentClassifier(client, "test").classify(
        "Create more dummy data for POS analysis"
    )
    assert decision.intent == "pos_data_management"


def test_direct_total_sales_lookup_can_route_to_pos_analysis():
    client = FakeClient(
        '{"intent":"pos_analysis","confidence":0.99,"reason":"Direct POS lookup"}'
    )
    decision = LLMIntentClassifier(client, "test").classify("What are total sales?")
    assert decision.intent == "pos_analysis"


def test_classifier_prompt_contains_sales_lookup_contrast():
    client = FakeClient(
        '{"intent":"pos_analysis","confidence":0.99,"reason":"Direct POS lookup"}'
    )
    LLMIntentClassifier(client, "test").classify("What are total sales?")
    assert "'What are total sales?' is pos_analysis" in client.last_payload["messages"][0]["content"]


def test_classifier_prompt_routes_live_fx_lookup_to_pos():
    client = FakeClient(
        '{"intent":"currency_exchange","confidence":0.99,"reason":"Live FX lookup"}'
    )
    decision = LLMIntentClassifier(client, "test").classify("1 USD to INR")
    assert decision.intent == "currency_exchange"
    assert "'1 USD to INR'" in client.last_payload["messages"][0]["content"]


def test_stock_price_request_can_route_to_stock_agent():
    client = FakeClient(
        '{"intent":"stock_quote","confidence":0.99,"reason":"Current stock quote"}'
    )
    decision = LLMIntentClassifier(client, "test").classify("What is the current stock price of AAPL?")
    assert decision.intent == "stock_quote"


def test_bare_listed_company_can_route_to_stock_agent():
    client = FakeClient(
        '{"intent":"stock_quote","confidence":0.99,"reason":"Listed company name"}'
    )
    decision = LLMIntentClassifier(client, "test").classify("Infosys India")
    assert decision.intent == "stock_quote"
    assert "'Infosys India' is stock_quote" in client.last_payload["messages"][0]["content"]
