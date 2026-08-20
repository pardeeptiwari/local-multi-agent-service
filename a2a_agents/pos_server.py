"""Run the POS agent as an A2A v1 JSON-RPC server."""

import os

from ollama_tool_agent.config import load_dotenv

load_dotenv()

import uvicorn
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.routes import create_agent_card_routes, create_jsonrpc_routes
from a2a.server.tasks import InMemoryTaskStore
from a2a.types import AgentCapabilities, AgentCard, AgentInterface, AgentSkill
from starlette.applications import Starlette

from .pos_executor import POSAgentExecutor


def create_app() -> Starlette:
    host = os.getenv("POS_A2A_HOST", "127.0.0.1")
    port = int(os.getenv("POS_A2A_PORT", "8002"))
    public_url = os.getenv("POS_A2A_URL", f"http://{host}:{port}")
    card = AgentCard(
        name="POS Sales Agent",
        description="Analyzes POS sales and delegates arithmetic to a remote A2A calculator agent.",
        version="1.0.0",
        default_input_modes=["text/plain", "application/json"],
        default_output_modes=["text/plain", "application/json"],
        capabilities=AgentCapabilities(streaming=False),
        supported_interfaces=[AgentInterface(protocol_binding="JSONRPC", url=public_url, protocol_version="1.0")],
        skills=[AgentSkill(
            id="sales-analysis", name="POS sales analysis",
            description="Queries sales and converts totals into requested currencies.",
            tags=["pos", "sales", "currency"], examples=["What are the total sales in USD?"],
            input_modes=["text/plain"], output_modes=["text/plain"],
        ), AgentSkill(
            id="sales-snapshot", name="Structured sales snapshot",
            description="Returns validated overall and category POS sales totals for reporting agents.",
            tags=["pos", "reporting", "structured-data"],
            examples=['{"operation":"sales_snapshot"}'],
            input_modes=["application/json"], output_modes=["application/json"],
        ), AgentSkill(
            id="converted-sales-snapshot", name="Converted sales snapshot",
            description="Returns sales totals converted by the remote Calculator Agent using a live rate.",
            tags=["pos", "currency", "a2a", "reporting"],
            examples=['{"operation":"converted_sales_snapshot","target_currency":"USD"}'],
            input_modes=["application/json"], output_modes=["application/json"],
        )],
    )
    handler = DefaultRequestHandler(agent_executor=POSAgentExecutor(), task_store=InMemoryTaskStore(), agent_card=card)
    return Starlette(routes=[*create_agent_card_routes(card), *create_jsonrpc_routes(handler, "/")])


app = create_app()


def main() -> None:
    uvicorn.run(app, host=os.getenv("POS_A2A_HOST", "127.0.0.1"), port=int(os.getenv("POS_A2A_PORT", "8002")))


if __name__ == "__main__":
    main()
