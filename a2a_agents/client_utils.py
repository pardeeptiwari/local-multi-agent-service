"""Compatibility helpers for A2A SDK v1 response envelopes."""

from typing import Any

from a2a.helpers import get_message_text


def response_task(response: Any) -> Any | None:
    """Extract a Task from a direct response, tuple, or SendMessageResponse."""
    candidate = response[0] if isinstance(response, tuple) else response
    if hasattr(candidate, "task"):
        try:
            if candidate.HasField("task"):
                candidate = candidate.task
        except (AttributeError, ValueError):
            candidate = candidate.task
    return candidate if hasattr(candidate, "artifacts") else None


def task_failure(task: Any, fallback: str) -> RuntimeError:
    """Expose the remote agent's terminal failure message when available."""
    try:
        message = task.status.message
        text = get_message_text(message)
        if text:
            return RuntimeError(f"Remote A2A task failed: {text}")
    except (AttributeError, ValueError):
        pass
    return RuntimeError(fallback)
