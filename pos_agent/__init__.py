"""POS database agent with calculator-agent delegation."""

from typing import Any

__all__ = ["POSAgent"]


def __getattr__(name: str) -> Any:
    """Import lazily so the CLI can load .env before tracing initializes."""
    if name == "POSAgent":
        from .agent import POSAgent

        return POSAgent
    raise AttributeError(name)
