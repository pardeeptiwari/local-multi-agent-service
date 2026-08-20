"""Structured A2A client for the stock quote agent."""

from __future__ import annotations

import httpx
from a2a.client import A2ACardResolver, ClientConfig, create_client
from a2a.helpers import get_artifact_text, new_text_message
from a2a.types import Role, SendMessageRequest

from .client_utils import response_task, task_failure
from .models import StockQuoteRequest, StockQuoteResult


async def get_quote(query: str, base_url: str, timeout: float = 30) -> StockQuoteResult:
    payload = StockQuoteRequest(query=query).model_dump_json()
    async with httpx.AsyncClient(timeout=timeout) as http_client:
        card = await A2ACardResolver(httpx_client=http_client, base_url=base_url.rstrip("/")).get_agent_card()
        client = await create_client(agent=card, client_config=ClientConfig(streaming=False, httpx_client=http_client))
        task = None
        try:
            async for response in client.send_message(
                SendMessageRequest(message=new_text_message(payload, role=Role.ROLE_USER))
            ):
                candidate = response_task(response)
                if candidate is not None:
                    task = candidate
        finally:
            await client.close()
    if task is None or not task.artifacts:
        if task is not None:
            raise task_failure(task, "Stock A2A agent returned no quote artifact")
        raise RuntimeError("Stock A2A agent returned no task")
    return StockQuoteResult.model_validate_json(get_artifact_text(task.artifacts[-1]))
