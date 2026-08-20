"""A2A client used by the POS agent to delegate calculations."""

from __future__ import annotations

import json
from typing import Any

import httpx
from a2a.client import A2ACardResolver, ClientConfig, create_client
from a2a.helpers import get_artifact_text, new_text_message
from a2a.types import Role, SendMessageRequest

from .models import CalculationRequest, CalculationResult
from .client_utils import response_task, task_failure


class CalculatorA2AClient:
    def __init__(self, base_url: str, timeout: float = 30):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    async def calculate(self, expression: str) -> CalculationResult:
        payload = CalculationRequest(expression=expression).model_dump_json()
        timeout = httpx.Timeout(self.timeout)
        async with httpx.AsyncClient(timeout=timeout) as http_client:
            card = await A2ACardResolver(httpx_client=http_client, base_url=self.base_url).get_agent_card()
            client = await create_client(
                agent=card,
                client_config=ClientConfig(streaming=False, httpx_client=http_client),
            )
            task: Any = None
            try:
                request = SendMessageRequest(
                    message=new_text_message(payload, role=Role.ROLE_USER)
                )
                async for response in client.send_message(request):
                    candidate = response_task(response)
                    if candidate is not None:
                        task = candidate
            finally:
                await client.close()
        if task is None or not task.artifacts:
            if task is not None:
                raise task_failure(task, "Calculator A2A agent returned no result artifact")
            raise RuntimeError("Calculator A2A agent returned no task")
        artifact_text = get_artifact_text(task.artifacts[-1])
        return CalculationResult.model_validate_json(artifact_text)
