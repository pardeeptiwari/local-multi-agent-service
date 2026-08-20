"""Run the Reporting Agent as an A2A v1 server."""

import os

from ollama_tool_agent.config import load_dotenv

load_dotenv()

import uvicorn
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.routes import create_agent_card_routes, create_jsonrpc_routes
from a2a.server.tasks import InMemoryTaskStore
from a2a.types import AgentCapabilities, AgentCard, AgentInterface, AgentSkill
from starlette.applications import Starlette

from .reporting_executor import ReportingAgentExecutor


def create_app() -> Starlette:
    host, port = os.getenv("REPORTING_A2A_HOST", "127.0.0.1"), int(os.getenv("REPORTING_A2A_PORT", "8003"))
    url = os.getenv("REPORTING_A2A_URL", f"http://{host}:{port}")
    card = AgentCard(
        name="Reporting Agent", description="Creates management reports from structured POS Agent data.",
        version="1.0.0", default_input_modes=["text/plain"], default_output_modes=["text/markdown"],
        capabilities=AgentCapabilities(streaming=False),
        supported_interfaces=[AgentInterface(protocol_binding="JSONRPC", url=url, protocol_version="1.0")],
        skills=[AgentSkill(
            id="sales-report", name="Generate sales report",
            description="Produces an executive POS report with category performance.",
            tags=["reporting", "sales", "management"], examples=["Generate the management sales report"],
            input_modes=["text/plain"], output_modes=["text/markdown"],
        )],
    )
    handler = DefaultRequestHandler(
        agent_executor=ReportingAgentExecutor(), task_store=InMemoryTaskStore(), agent_card=card
    )
    return Starlette(routes=[*create_agent_card_routes(card), *create_jsonrpc_routes(handler, "/")])


app = create_app()


if __name__ == "__main__":
    uvicorn.run(app, host=os.getenv("REPORTING_A2A_HOST", "127.0.0.1"),
                port=int(os.getenv("REPORTING_A2A_PORT", "8003")))
