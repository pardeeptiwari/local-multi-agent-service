import os

import pytest

from ollama_tool_agent.config import load_dotenv, positive_float, validate_service_url
from ollama_tool_agent.errors import UserFacingError
from ollama_tool_agent.tracing import tracing_status


def test_load_dotenv_loads_values_without_overriding_shell(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text('NEW_SETTING="from-file"\nEXISTING_SETTING=from-file\n', encoding="utf-8")
    monkeypatch.delenv("NEW_SETTING", raising=False)
    monkeypatch.setenv("EXISTING_SETTING", "from-shell")

    assert load_dotenv(env_file) == env_file
    assert os.environ["NEW_SETTING"] == "from-file"
    assert os.environ["EXISTING_SETTING"] == "from-shell"


def test_service_url_requires_allowed_host_and_no_credentials(monkeypatch):
    monkeypatch.delenv("AGENT_ALLOWED_SERVICE_HOSTS", raising=False)
    assert validate_service_url("http://localhost:8000/", name="TEST_URL") == "http://localhost:8000"
    with pytest.raises(UserFacingError, match="not allowed"):
        validate_service_url("http://example.com", name="TEST_URL")
    with pytest.raises(UserFacingError, match="credentials"):
        validate_service_url("http://user:secret@localhost", name="TEST_URL")


@pytest.mark.parametrize("value", ["0", "-1", "nan", "inf", "invalid"])
def test_positive_float_rejects_invalid_values(value):
    with pytest.raises(UserFacingError):
        positive_float(value, name="timeout")


def test_trace_status_never_returns_api_key_material(monkeypatch):
    monkeypatch.setenv("LANGSMITH_API_KEY", "secret-prefix-and-value")
    status = tracing_status()
    assert status["api_key_set"] is True
    assert "api_key_prefix" not in status
    assert "secret-prefix" not in str(status)
