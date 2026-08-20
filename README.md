# Local Multi-Agent Service with Ollama and A2A

A security-conscious Python multi-agent system that routes natural-language requests to specialized calculator, weather, point-of-sale, reporting, currency, and stock agents. It runs local language models through [Ollama](https://ollama.com/) and uses the Agent2Agent (A2A) protocol for service-to-service communication.

The repository also includes deterministic agent evaluations, optional LangSmith and Opik tracing, a live observability service, and a GitHub Actions correctness gate.

## Highlights

- Local Ollama-powered intent classification and conversation
- Safe AST-based arithmetic instead of `eval`
- Live weather through Open-Meteo
- SQLite-backed POS analysis and sample-data generation
- A2A calculator, POS, reporting, and stock services
- Structured stock quote requests and validated responses
- Explicit authorization and confirmation for POS writes
- Bounded HTTP responses, retries, timeouts, and trusted-host validation
- Redacted tracing and safe user-facing error boundaries
- Deterministic correctness tests and optional live evaluations

## Architecture

```text
User / CLI
    |
    v
ConversationRouter + Ollama intent classifier
    |
    +-- calculator / weather --------> local ToolAgent
    +-- conversation ----------------> local Ollama chat
    +-- POS / currency --------------> POS A2A service
    +-- reporting -------------------> Reporting A2A service
    +-- stock quote -----------------> Stock A2A service
                                          |
                                          v
                                    external quote API

Optional telemetry:
    LangSmith / Opik / live event viewer / ClickHouse evaluation input
```

## Repository layout

| Path | Purpose |
| --- | --- |
| `ollama_tool_agent/` | Main CLI, routing, calculator/weather tools, configuration, and tracing |
| `pos_agent/` | SQLite POS agent and deterministic sample-data utilities |
| `stock_agent/` | Stock symbol resolution, provider integration, and freshness checks |
| `a2a_agents/` | A2A clients, servers, executors, and request/response models |
| `live_observability/` | Best-effort live event publishing and visualization service |
| `agents/` | Evaluation/demo agents and supporting backends |
| `eval/` | Datasets, metrics, correctness gates, and reporting |
| `tests/` | Application unit and integration tests |
| `artifacts/` | Generated evaluation output; ignored except for `.gitkeep` |

## Requirements

- Python 3.11 or newer
- [Ollama](https://ollama.com/download)
- GNU Make is optional; every command also has a direct Python equivalent

The default Ollama model is `llama3.2`.

## Quick start

```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git
cd YOUR_REPOSITORY
python -m venv .venv
```

Activate the environment:

```bash
# Linux/macOS
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1
```

Install dependencies and prepare local configuration:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
cp .env.example .env
ollama pull llama3.2
```

On Windows, replace `cp` with `Copy-Item .env.example .env`.

Start Ollama if needed, then launch the gateway:

```bash
python -m ollama_tool_agent.cli
```

Or send a single request:

```bash
python -m ollama_tool_agent.cli "What is (125 * 8) + 40?"
python -m ollama_tool_agent.cli "What is the weather in Delhi for 3 days?"
```

## Running the A2A services

Open separate terminals from the repository root:

```bash
python -m a2a_agents.calculator_server
python -m a2a_agents.pos_server
python -m a2a_agents.reporting_server
python -m a2a_agents.stock_server
```

| Service | Default URL |
| --- | --- |
| Ollama | `http://localhost:11434` |
| Calculator A2A | `http://127.0.0.1:8001` |
| POS A2A | `http://127.0.0.1:8002` |
| Reporting A2A | `http://127.0.0.1:8003` |
| Stock A2A | `http://127.0.0.1:8004` |
| Live events | `http://127.0.0.1:8010` |

## Configuration

Copy `.env.example` to `.env` and set only the integrations you use. `.env` is ignored by Git and must never be committed.

| Variable | Description |
| --- | --- |
| `OLLAMA_URL` | Trusted Ollama HTTP endpoint |
| `OLLAMA_MODEL` | Ollama chat and classification model |
| `AGENT_ALLOWED_SERVICE_HOSTS` | Comma-separated host allowlist for configured services |
| `A2A_TIMEOUT` | Positive stock A2A request timeout |
| `POS_WRITES_ENABLED` | Enables the POS write confirmation flow when `true` |
| `FINNHUB_API_KEY` | Optional key for live stock quotes |
| `LANGSMITH_TRACING` | Enables LangSmith tracing when `true` |
| `LANGSMITH_API_KEY` | Optional LangSmith credential |
| `AGENT_LIVE_EVENTS` | Enables best-effort local event publication |
| `CLICKHOUSE_URL` | Optional source for trace-based evaluations |

### Remote service hosts

Service URLs default to loopback addresses. Explicitly trust any remote host:

```dotenv
AGENT_ALLOWED_SERVICE_HOSTS=localhost,127.0.0.1,agents.example.com
OLLAMA_URL=https://agents.example.com
```

Credentials embedded in service URLs are rejected. Use dedicated environment variables instead.

### POS write safety

POS mutations are disabled by default. For an authorized local session:

```dotenv
POS_WRITES_ENABLED=true
```

The gateway still asks the user to type `confirm` before sending the exact pending mutation as a validated structured command. Add identity-based authorization before exposing write-capable services to multiple users.

## Testing

Run the complete suite:

```bash
python -m pytest -q
```

Run deterministic evaluations and the CI gate:

```bash
python -m pytest eval/tests -q
python -m pytest eval/ci -q
```

Useful Make targets:

```bash
make test
make gate
make eval
make eval-current
```

Live tests require their corresponding services, models, and credentials and are skipped otherwise.

## Evaluation and observability

Generate the Step 1 evaluation report:

```bash
python -m eval.run_step1_eval
```

Generated reports go to `artifacts/`, which is excluded from Git. Optional integrations include LangSmith, Opik, ClickHouse, and the local live-observability service.

Trace processors redact string content and retain structural metadata such as length. Review provider retention settings before enabling telemetry with production traffic.

## Security model

- Tool calls use an explicit function allowlist and validated object arguments.
- Calculator expressions use a restricted AST with length and magnitude limits.
- External JSON responses have content-type and 2 MiB size limits.
- Transient upstream errors use bounded exponential backoff.
- Service URLs accept HTTP(S), reject embedded credentials, and enforce a host allowlist.
- Persisted router state uses strict Pydantic schemas and bounded histories.
- Only explicitly public error messages are returned verbatim.
- Stock requests need deterministic evidence before tool invocation.
- POS writes require an authorization flag and per-request confirmation.

See [SECURITY.md](SECURITY.md) for reporting and deployment guidance.

## CI

GitHub Actions runs the complete test suite and deterministic evaluation gate on pushes to `main` and relevant pull requests. Optional online integrations are not required for the default CI path.

## Contributing

Read [CONTRIBUTING.md](CONTRIBUTING.md), add tests for behavior changes, and never commit credentials, local databases, caches, or generated reports.

## License

No license has been selected yet. Add a `LICENSE` file before inviting external reuse or contributions.
