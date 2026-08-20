"""Opt-in live Ollama routing evaluation over the golden dataset."""

import os

import pytest

from ollama_tool_agent.agent import OllamaClient
from ollama_tool_agent.intents import LLMIntentClassifier

from .golden_cases import INTENT_CASES


pytestmark = pytest.mark.live_agent


@pytest.mark.parametrize("case", INTENT_CASES, ids=lambda case: case.prompt)
def test_live_ollama_intent(case):
    if os.getenv("RUN_LIVE_AGENT_EVALS") != "1":
        pytest.skip("Set RUN_LIVE_AGENT_EVALS=1 to evaluate the live Ollama classifier")
    classifier = LLMIntentClassifier(
        OllamaClient(os.getenv("OLLAMA_URL", "http://localhost:11434")),
        os.getenv("OLLAMA_MODEL", "llama3.2"),
    )
    decision = classifier.classify(case.prompt, case.previous_domain, case.previous_request)
    assert decision.intent == case.expected_intent, decision.model_dump()

