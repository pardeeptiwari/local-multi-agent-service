"""Run the stock quote agent as an A2A v1 JSON-RPC server."""

import os

from ollama_tool_agent.config import load_dotenv

load_dotenv()

import uvicorn
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.routes import create_agent_card_routes, create_jsonrpc_routes
from a2a.server.tasks import InMemoryTaskStore
from a2a.types import AgentCapabilities, AgentCard, AgentInterface, AgentSkill
from starlette.applications import Starlette

from .stock_executor import StockAgentExecutor


def create_app() -> Starlette:
    host = os.getenv("STOCK_A2A_HOST", "127.0.0.1")
    port = int(os.getenv("STOCK_A2A_PORT", "8004"))
    public_url = os.getenv("STOCK_A2A_URL", f"http://{host}:{port}")
    card = AgentCard(
        name="Stock Quote Agent",
        description="Fetches timestamped stock quotes from Finnhub without inventing market prices.",
        version="1.0.0",
        default_input_modes=["application/json"],
        default_output_modes=["application/json"],
        capabilities=AgentCapabilities(streaming=False),
        supported_interfaces=[AgentInterface(protocol_binding="JSONRPC", url=public_url, protocol_version="1.0")],
        skills=[AgentSkill(
            id="stock-quote", name="Get stock quote",
            description="Fetch the latest available quote for a ticker symbol.",
            tags=["stock", "quote", "market-data"], examples=['{"query":"AAPL"}', '{"query":"LIC India"}'],
            input_modes=["application/json"], output_modes=["application/json"],
        )],
    )
    handler = DefaultRequestHandler(
        agent_executor=StockAgentExecutor(), task_store=InMemoryTaskStore(), agent_card=card
    )
    return Starlette(routes=[*create_agent_card_routes(card), *create_jsonrpc_routes(handler, "/")])


app = create_app()


def main() -> None:
    uvicorn.run(app, host=os.getenv("STOCK_A2A_HOST", "127.0.0.1"),
                port=int(os.getenv("STOCK_A2A_PORT", "8004")))


if __name__ == "__main__":
    main()
