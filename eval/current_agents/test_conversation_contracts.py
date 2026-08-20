from ollama_tool_agent.cli import ConversationRouter


def test_report_currency_follow_up_keeps_reporting_context():
    router = ConversationRouter()
    router.reporting_prompt("Generate the sales report in USD")
    follow_up = router.reporting_prompt("Now show the same report in EUR")
    assert follow_up is not None
    assert "in EUR" in follow_up


def test_report_column_follow_up_keeps_previous_currency_and_feature():
    router = ConversationRouter()
    router.reporting_prompt("Generate the sales report in USD")
    follow_up = router.reporting_prompt("Add a cumulative share column")
    assert follow_up is not None
    assert "in USD" in follow_up
    assert "cumulative percentage sales column" in follow_up


def test_weather_context_survives_state_serialization():
    router = ConversationRouter()
    router.last_domain = "weather"
    router.last_user_prompt = "What is the temperature?"
    router.weather_turns = ["What is the temperature?", "Delhi"]
    restored = ConversationRouter()
    restored.load_dict(router.to_dict())
    assert restored.last_domain == "weather"
    assert restored.weather_turns[-1] == "Delhi"

