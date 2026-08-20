"""Ollama agent with calculator and weather tools."""

from typing import Any

__all__ = ["ToolAgent"]


def __getattr__(name: str) -> Any:
    """Import lazily so the CLI can load .env before tracing initializes."""
    if name == "ToolAgent":
        from .agent import ToolAgent

        return ToolAgent
    raise AttributeError(name)
