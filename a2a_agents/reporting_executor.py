"""Reporting Agent executor that consumes the POS Agent over A2A."""

import os
import re

from a2a.helpers import get_message_text, new_task_from_user_message, new_text_part
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.tasks import TaskUpdater
from a2a.utils.errors import UnsupportedOperationError
from live_observability import publish

from .pos_client_api import POSA2AClient


class ReportingAgentExecutor(AgentExecutor):
    def __init__(self) -> None:
        self.pos_client = POSA2AClient(
            os.getenv("POS_A2A_URL", "http://127.0.0.1:8002"),
            float(os.getenv("A2A_TIMEOUT", "60")),
        )

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        task = context.current_task
        if task is None:
            task = new_task_from_user_message(context.message)
            await event_queue.enqueue_event(task)
        updater = TaskUpdater(event_queue=event_queue, task_id=task.id, context_id=task.context_id)
        await updater.start_work()
        publish("reporting", "a2a_report", "started", trace_id=task.context_id, details={"task_id": task.id})
        try:
            request = get_message_text(context.message)
            lowered_request = request.lower()
            include_cumulative = "cumulative" in lowered_request
            include_price_per_item = (
                "price per item" in lowered_request
                or "original sales divided by items sold" in lowered_request
            )
            currency_match = re.search(r"\b(?:in|to|into)\s+([A-Za-z]{3})\b", request)
            target_currency = currency_match.group(1).upper() if currency_match else None
            if target_currency:
                converted = await self.pos_client.converted_sales_snapshot(target_currency)
                currency = converted.source_currency
                transactions = converted.transactions
                items_sold = converted.items_sold
                total_sales = converted.total_sales
                categories = converted.categories
            else:
                snapshot = await self.pos_client.sales_snapshot()
                currency = snapshot.currency
                transactions = snapshot.transactions
                items_sold = snapshot.items_sold
                total_sales = snapshot.total_sales
                categories = snapshot.categories
            lines = [
                "# POS Sales Report",
                "",
                f"Request: {request}",
                "",
                "## Executive summary",
                f"- Transactions: {transactions:,}",
                f"- Items sold: {items_sold:,}",
                f"- Total sales: {total_sales:,.2f} {currency}",
            ]
            if target_currency:
                lines.extend([
                    f"- Converted total: {converted.converted_total_sales:,.2f} {target_currency}",
                    f"- Reference rate ({converted.rate_date}): 1 {currency} = {converted.rate} {target_currency}",
                    "",
                    "## Category breakdown",
                ])
            else:
                lines.extend([
                    "",
                    "## Category breakdown",
                ])
            headers = ["Category", "Transactions", "Items sold", "Original sales" if target_currency else "Sales"]
            if target_currency:
                headers.append("Converted sales")
            if include_price_per_item:
                headers.append("Price per item")
            headers.append("Share")
            if include_cumulative:
                headers.append("Cumulative share")
            lines.append("| " + " | ".join(headers) + " |")
            lines.append("|" + "|".join(["---"] + ["---:"] * (len(headers) - 1)) + "|")
            cumulative_share = 0.0
            for category in categories:
                share = category.total_sales / total_sales * 100 if total_sales else 0
                cumulative_share += share
                cells = [
                    category.category,
                    f"{category.transactions:,}",
                    f"{category.items_sold:,}",
                    f"{category.total_sales:,.2f} {currency}",
                ]
                if target_currency:
                    cells.append(f"{category.converted_sales:,.2f} {target_currency}")
                if include_price_per_item:
                    price = category.total_sales / category.items_sold if category.items_sold else 0
                    cells.append(f"{price:,.2f} {currency}")
                cells.append(f"{share:.1f}%")
                if include_cumulative:
                    cells.append(f"{min(cumulative_share, 100.0):.1f}%")
                lines.append("| " + " | ".join(cells) + " |")
            await updater.add_artifact(parts=[new_text_part("\n".join(lines), media_type="text/markdown")],
                                       name="management-sales-report")
            await updater.complete()
            publish("reporting", "a2a_report", "completed", trace_id=task.context_id,
                    details={"currency": target_currency or currency})
        except Exception as exc:
            publish("reporting", "a2a_report", "failed", status="failed", trace_id=task.context_id,
                    details={"error_type": type(exc).__name__})
            await updater.failed(message=updater.new_agent_message([new_text_part(str(exc))]))

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        raise UnsupportedOperationError()
