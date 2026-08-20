"""A2A executor exposing the existing safe calculator agent."""

import json

from a2a.helpers import get_message_text, new_task_from_user_message, new_text_part
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.tasks import TaskUpdater
from a2a.utils.errors import UnsupportedOperationError

from ollama_tool_agent.agent import ToolAgent
from live_observability import publish

from .models import CalculationRequest, CalculationResult


class CalculatorAgentExecutor(AgentExecutor):
    def __init__(self) -> None:
        self.agent = ToolAgent()

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        task = context.current_task
        if task is None:
            task = new_task_from_user_message(context.message)
            await event_queue.enqueue_event(task)
        updater = TaskUpdater(event_queue=event_queue, task_id=task.id, context_id=task.context_id)
        await updater.start_work()
        publish("calc", "a2a_calculation", "started", trace_id=task.context_id, details={"task_id": task.id})
        try:
            request = CalculationRequest.model_validate_json(get_message_text(context.message))
            calculation = self.agent.calculate_expression(request.expression)
            result = CalculationResult(expression=request.expression, result=float(calculation["result"]))
            await updater.add_artifact(
                parts=[new_text_part(result.model_dump_json(), media_type="application/json")],
                name="calculation-result",
            )
            await updater.complete()
            publish("calc", "a2a_calculation", "completed", trace_id=task.context_id)
        except Exception as exc:
            publish("calc", "a2a_calculation", "failed", status="failed", trace_id=task.context_id,
                    details={"error_type": type(exc).__name__})
            await updater.failed(message=updater.new_agent_message([new_text_part(str(exc))]))

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        raise UnsupportedOperationError()
