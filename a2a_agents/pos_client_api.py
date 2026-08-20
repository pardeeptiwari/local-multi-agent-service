"""Structured A2A client used by the Reporting Agent."""

import httpx
from a2a.client import A2ACardResolver, ClientConfig, create_client
from a2a.helpers import get_artifact_text, new_text_message
from a2a.types import Role, SendMessageRequest

from .models import (
    ConvertedSalesSnapshot,
    ConvertedSalesSnapshotRequest,
    SalesSnapshot,
    SalesSnapshotRequest,
)
from .client_utils import response_task, task_failure


class POSA2AClient:
    def __init__(self, base_url: str, timeout: float = 60):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    async def sales_snapshot(self) -> SalesSnapshot:
        text = await self._request(SalesSnapshotRequest().model_dump_json())
        return SalesSnapshot.model_validate_json(text)

    async def converted_sales_snapshot(self, target_currency: str) -> ConvertedSalesSnapshot:
        request = ConvertedSalesSnapshotRequest(target_currency=target_currency.upper())
        text = await self._request(request.model_dump_json())
        return ConvertedSalesSnapshot.model_validate_json(text)

    async def _request(self, payload: str) -> str:
        async with httpx.AsyncClient(timeout=self.timeout) as http_client:
            card = await A2ACardResolver(httpx_client=http_client, base_url=self.base_url).get_agent_card()
            client = await create_client(
                agent=card, client_config=ClientConfig(streaming=False, httpx_client=http_client)
            )
            task = None
            try:
                message = new_text_message(
                    payload, role=Role.ROLE_USER
                )
                async for response in client.send_message(SendMessageRequest(message=message)):
                    candidate = response_task(response)
                    if candidate is not None:
                        task = candidate
            finally:
                await client.close()
        if task is None or not task.artifacts:
            if task is not None:
                raise task_failure(task, "POS A2A agent returned no sales snapshot artifact")
            raise RuntimeError("POS A2A agent returned no task")
        return get_artifact_text(task.artifacts[-1])
