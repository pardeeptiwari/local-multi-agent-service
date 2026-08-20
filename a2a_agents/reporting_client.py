"""CLI client for the Reporting A2A Agent."""

import argparse
import asyncio
import os

from ollama_tool_agent.config import load_dotenv

load_dotenv()

from .pos_client import send


def main() -> None:
    parser = argparse.ArgumentParser(description="Request an A2A management report")
    parser.add_argument("prompt", nargs="+", default=["Generate a POS sales report"])
    parser.add_argument("--url", default=os.getenv("REPORTING_A2A_URL", "http://127.0.0.1:8003"))
    args = parser.parse_args()
    print(asyncio.run(send(" ".join(args.prompt), args.url)))


if __name__ == "__main__":
    main()
