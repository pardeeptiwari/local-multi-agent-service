"""A2A executor exposing the POS agent to other A2A clients."""

import asyncio
import json

from a2a.helpers import get_message_text, new_task_from_user_message, new_text_part
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.tasks import TaskUpdater
from a2a.utils.errors import UnsupportedOperationError

from pos_agent.agent import POSAgent
from live_observability import publish

from .models import (
    ConvertedSalesSnapshot,
    ConvertedSalesSnapshotRequest,
    SalesSnapshot,
    SalesSnapshotRequest,
)


class POSAgentExecutor(AgentExecutor):
    def __init__(self) -> None:
        self.agent = POSAgent()

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        task = context.current_task
        if task is None:
            task = new_task_from_user_message(context.message)
            await event_queue.enqueue_event(task)
        updater = TaskUpdater(event_queue=event_queue, task_id=task.id, context_id=task.context_id)
        await updater.start_work()
        publish("pos", "a2a_task", "started", trace_id=task.context_id, details={"task_id": task.id})
        try:
            request_text = get_message_text(context.message)
            try:
                converted_request = ConvertedSalesSnapshotRequest.model_validate_json(request_text)
            except Exception:
                converted_request = None
            try:
                snapshot_request = SalesSnapshotRequest.model_validate_json(request_text)
            except Exception:
                snapshot_request = None
            if converted_request is not None:
                converted = ConvertedSalesSnapshot.model_validate(
                    await asyncio.to_thread(
                        self.agent.get_converted_reporting_snapshot,
                        converted_request.target_currency,
                    )
                )
                result = converted.model_dump_json()
                media_type = "application/json"
                artifact_name = "converted-sales-snapshot"
            elif snapshot_request is not None:
                snapshot = SalesSnapshot.model_validate(
                    await asyncio.to_thread(self.agent.get_reporting_snapshot)
                )
                result = snapshot.model_dump_json()
                media_type = "application/json"
                artifact_name = "sales-snapshot"
            else:
                result = await asyncio.to_thread(self.agent.run, request_text)
                media_type = "text/plain"
                artifact_name = "pos-analysis"
            await updater.add_artifact(parts=[new_text_part(result, media_type=media_type)], name=artifact_name)
            await updater.complete()
            publish("pos", "a2a_task", "completed", trace_id=task.context_id, details={"artifact": artifact_name})
        except Exception as exc:
            publish("pos", "a2a_task", "failed", status="failed", trace_id=task.context_id,
                    details={"error_type": type(exc).__name__})
            await updater.failed(message=updater.new_agent_message([new_text_part(str(exc))]))

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        raise UnsupportedOperationError()
