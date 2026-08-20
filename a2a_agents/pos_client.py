"""Command-line A2A client for the remote POS agent."""

import argparse
import asyncio
import os

from ollama_tool_agent.config import load_dotenv

load_dotenv()

import httpx
from a2a.client import A2ACardResolver, ClientConfig, create_client
from a2a.helpers import get_artifact_text, new_text_message
from a2a.types import Role, SendMessageRequest

from .client_utils import response_task, task_failure


async def send(question: str, base_url: str) -> str:
    async with httpx.AsyncClient(timeout=120) as http_client:
        card = await A2ACardResolver(httpx_client=http_client, base_url=base_url).get_agent_card()
        client = await create_client(
            agent=card, client_config=ClientConfig(streaming=False, httpx_client=http_client)
        )
        task = None
        try:
            request = SendMessageRequest(message=new_text_message(question, role=Role.ROLE_USER))
            async for response in client.send_message(request):
                candidate = response_task(response)
                if candidate is not None:
                    task = candidate
        finally:
            await client.close()
    if task is None or not task.artifacts:
        if task is not None:
            raise task_failure(task, "A2A agent returned no result artifact")
        raise RuntimeError("A2A agent returned no task")
    return get_artifact_text(task.artifacts[-1])


def main() -> None:
    parser = argparse.ArgumentParser(description="Send a request to the POS A2A agent")
    parser.add_argument("prompt", nargs="+")
    parser.add_argument("--url", default=os.getenv("POS_A2A_URL", "http://127.0.0.1:8002"))
    args = parser.parse_args()
    print(asyncio.run(send(" ".join(args.prompt), args.url)))


if __name__ == "__main__":
    main()
