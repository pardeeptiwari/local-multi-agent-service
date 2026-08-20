"""CLI for the POS database agent."""

import argparse
import os

from ollama_tool_agent.config import load_dotenv

load_dotenv()

from ollama_tool_agent.agent import OllamaClient
from ollama_tool_agent.tracing import flush_traces

from .agent import POSAgent


def main() -> None:
    parser = argparse.ArgumentParser(description="Ollama POS sales agent")
    parser.add_argument("prompt", nargs="*")
    parser.add_argument("--model", default=os.getenv("OLLAMA_MODEL", "llama3.2"))
    parser.add_argument("--url", default=os.getenv("OLLAMA_URL", "http://localhost:11434"))
    args = parser.parse_args()
    agent = POSAgent(args.model, OllamaClient(args.url))
    try:
        if args.prompt:
            try:
                print(agent.run(" ".join(args.prompt)))
            except Exception as exc:
                print(f"Error: {exc}")
            return
        print("POS sales agent. Type 'exit' to quit.")
        while True:
            prompt = input("> ").strip()
            if prompt.lower() in {"exit", "quit"}:
                break
            if prompt:
                try:
                    print(agent.run(prompt))
                except Exception as exc:
                    print(f"Error: {exc}")
    finally:
        flush_traces()


if __name__ == "__main__":
    main()
