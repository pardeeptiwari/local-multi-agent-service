"""A2A executor exposing the Finnhub-backed Stock Agent."""

from a2a.helpers import get_message_text, new_task_from_user_message, new_text_part
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.tasks import TaskUpdater
from a2a.utils.errors import UnsupportedOperationError

from live_observability import publish
from stock_agent.agent import StockAgent

from .models import StockQuoteRequest, StockQuoteResult


class StockAgentExecutor(AgentExecutor):
    def __init__(self) -> None:
        self.agent = StockAgent()

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        task = context.current_task
        if task is None:
            task = new_task_from_user_message(context.message)
            await event_queue.enqueue_event(task)
        updater = TaskUpdater(event_queue=event_queue, task_id=task.id, context_id=task.context_id)
        await updater.start_work()
        publish("stock", "a2a_quote", "started", trace_id=task.context_id, details={"task_id": task.id})
        try:
            request = StockQuoteRequest.model_validate_json(get_message_text(context.message))
            quote = StockQuoteResult.model_validate(self.agent.get_quote(request.query))
            await updater.add_artifact(
                parts=[new_text_part(quote.model_dump_json(), media_type="application/json")],
                name="stock-quote",
            )
            await updater.complete()
            publish("stock", "a2a_quote", "completed", trace_id=task.context_id,
                    details={"symbol": quote.symbol, "fresh": quote.is_fresh})
        except Exception as exc:
            publish("stock", "a2a_quote", "failed", status="failed", trace_id=task.context_id,
                    details={"error_type": type(exc).__name__})
            await updater.failed(message=updater.new_agent_message([new_text_part(str(exc))]))

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        raise UnsupportedOperationError()
