# Task Doer Agent

An autonomous, human-in-the-loop AI coding agent built with **LangGraph**. Give it a task in plain English and it will plan the work, write Python code, execute and test it through real tools, repair it iteratively — and pause for your approval before delivering the final result.

All inference runs **locally** through [Ollama](https://ollama.com/). No cloud API keys are required.

> **Status:** Work in progress — the planning/ReAct workflow, MCP tool discovery, Docker-sandboxed execution, and human-in-the-loop approval loop are functional and actively being extended.

---

## How It Works

The agent is a LangGraph `StateGraph` with six nodes. Routing is dynamic — nodes return a `Command` that decides where to go next:

```
 START
   │
   ▼
┌──────────────┐  Loads long-term memories, decomposes the task into a
│ getting_task │  TaskPlan (up to 7 steps), and stores it in state.
└──────┬───────┘
       ▼
┌────────────┐  Runs a ReAct (Reason → Act → Observe) loop for each plan
│ write_code │  step using MCP-discovered tools, then asks the LLM for the
└─────┬──────┘  final code as structured ResultCode output.
      ▼
┌───────────┐  The tester model calls the available execution tools, reviews
│ test_code │  the runtime output, and returns a structured TesterResult.
└─────┬─────┘
      │
      ├─ issues found & attempt < 2 ──► code_fixer ──► back to test_code
      ▼
┌────────────────┐  ⏸ Uses interrupt() to pause the graph, print the code,
│ human_decision │    and wait for your approval or rejection + feedback.
└─────┬──────────┘
      │
      ├─ rejected (+ feedback) ──► code_fixer ──► test_code
      ▼ approve
┌─────────────┐  Saves the approved code to long-term memory and prints it.
│ show_result │
└─────┬───────┘
      ▼
     END
```

### The agent loop in detail

1. **`getting_task`** — Searches the long-term store (`(user_id, "memories")` namespace) for previous code, decomposes the task with `TaskDecomposer` into a `TaskPlan`, and writes the plan + prompt into state.
2. **`write_code`** — Executes each plan step through a `ReAct` agent backed by the MCP tools, then invokes the writer model with structured output (`ResultCode`) so the model returns valid JSON containing the complete code. Results, observations, and the current step are checkpointed in state.
3. **`test_code`** — Binds the available MCP tools to the tester model, executes the tool calls it requests, feeds the real runtime results back as `ToolMessage`s, and asks for a structured `TesterResult` verdict (`result`, `description`, `syntactic_issue`, `logic_issue`). If no MCP tools are available, it falls back to the local Docker-sandboxed `python_code_executer`.
4. **`code_fixer`** — Sends the current code plus tester/human feedback to the fixer model with `ResultCode` structured output (raw output included for inspection). Retries up to twice; if the model fails to produce valid structured code both times, the previous code is kept so the graph doesn't crash. Always routes back to `test_code`. Tester-driven fixes are capped at **2 attempts** via the `attempt` state field.
5. **`human_decision`** — Uses LangGraph's `interrupt()` to pause and show the code in the terminal. Accepts booleans, dicts (`{"approved": ..., "feedback": ...}`), or plain strings. Rejection with feedback routes to `code_fixer`; rejection without feedback uses a default revise prompt.
6. **`show_result`** — Persists the final approved code in long-term memory and prints it before ending the graph.

---

## Features

- 🤖 **Fully local LLM** — runs on Ollama (`llama3.2:latest`), no API keys or cloud costs
- 🧭 **Task planning + ReAct** — decomposes tasks into ordered steps and executes each with Reason/Act/Observe cycles
- 🔌 **MCP tool support** — discovers tools from stdio or HTTP MCP servers via `MCPAdapter` (`app/configs/mcp_configs.json`) and exposes them to both the ReAct planner and the code tester
- 🛠️ **Docker-sandboxed execution** — `python_code_executer` runs generated code in a throwaway `python:3.12-slim` container with no network, read-only filesystem, memory/CPU/PID limits, dropped capabilities, and a 15s timeout
- 🔁 **Self-healing fix loop** — tester feedback drives a dedicated `code_fixer` node (up to 2 attempts), and failed fixes fall back safely instead of crashing the graph
- 🧑‍⚖️ **Human-in-the-loop approval** — the graph interrupts and waits for explicit `yes`/`no`, plus optional feedback, before finishing
- 💾 **Checkpointed state** — in-memory in development, Redis + Postgres in production; thread IDs make interrupt/resume reliable
- 🧠 **Long-term memory** — approved code is stored per user in a LangGraph store and reused as context for future tasks
- 📐 **Structured output** — Pydantic schemas (`ResultCode`, `TesterResult`, `TaskPlan`, `PlanStep`) keep model responses machine-readable
- 📊 **Observability** — Arize Phoenix / OpenTelemetry tracing via `openinference-instrumentation-langchain`
- 🐳 **Docker Compose stack** — bundled agent image (with Docker CLI), Phoenix, Postgres, and Redis

---

## Project Structure

```
task-doer-agent/
├── main.py                              # Interactive CLI entry point
├── app/
│   ├── __init__.py                      # Loads .env before other modules
│   ├── graph.py                         # LangGraph workflow + checkpointer/store setup
│   ├── hitl.py                          # Human-in-the-loop approval parsing
│   ├── observability.py                 # Phoenix/OpenTelemetry setup
│   ├── configs/
│   │   ├── config.yaml                  # Planned model/prompt configuration reference
│   │   └── mcp_configs.json             # MCP server definitions (stdio + HTTP)
│   ├── nodes/
│   │   └── task_doer_nodes.py           # All 6 node implementations
│   ├── planning/
│   │   ├── decomposer.py                # Task -> TaskPlan decomposition
│   │   └── react.py                     # ReAct loop used for each plan step
│   ├── states/
│   │   └── task_doer_agent_state.py     # Pydantic schemas + TypedDict graph state
│   ├── templates/
│   │   ├── decomposer_prompt/decomposer.txt
│   │   ├── ReAct_prompt/React.txt
│   │   └── tester_prompt/tester.txt
│   ├── tools/
│   │   └── task_doer_tools.py           # Sandboxed executor + MCP discovery helpers
│   └── utils/
│       └── util.py                      # Sync/async bridge + console logger
├── tests/
│   └── test_workflow.py                 # Mocked unit + graph tests
├── phoenix-monitorin/
│   └── docker-compose.yml               # Legacy Phoenix + Postgres + Redis stack
├── docker-compose.yml                   # Full stack: agent + Phoenix + Postgres + Redis
├── Dockerfile                           # Multi-stage Python 3.12 image + Docker CLI
├── requirements.txt
└── README.md
```

---

## Getting Started

### Prerequisites

- **Python 3.10+**
- **[Ollama](https://ollama.com/)** installed and running locally
- **Docker** installed and the daemon running (needed for the sandboxed code executor)
- Optional: MCP servers if you want the agent to discover extra tools

### 1. Install Ollama and pull the model

```bash
# Start the Ollama server (if not already running)
ollama serve

# Pull the model hard-coded in the current implementation
ollama pull llama3.2:latest

# Pull the sandbox Python image used by python_code_executer
docker pull python:3.12-slim
```

### 2. Clone and set up the project

```bash
git clone git@github.com:Abolmw4/task-doer-agent.git
cd task-doer-agent

python -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
```

### 3. Configure the environment

`app/__init__.py` loads a local `.env` file automatically before other modules read environment variables. Create a `.env` file, for example:

```dotenv
# development = in-memory checkpointer/store (no services required)
# production  = Redis (short-term memory) + Postgres (long-term memory)
MODE=development

# Used only when MODE=production
SHORT_TERM_MEMORY_URL=redis://localhost:6380
LONG_TERM_MEMORY_URL=postgresql://postgres:postgres@localhost:5432/postgres?sslmode=disable

# Phoenix tracing endpoint (optional)
PHOENIX_COLLECTOR_ENDPOINT=http://127.0.0.1:6006/v1/traces
```

> Note: `app/graph.py` defaults to `MODE=production` if `MODE` is unset. Set
> `MODE=development` explicitly to run without Redis/Postgres.

### 4. Configure MCP tools

Tools are read from `app/configs/mcp_configs.json`. The checked-in file points to local, machine-specific paths and an HTTP server:

```json
{
  "mcpServers": {
    "mcp-python-interpreter": {
      "command": "/path/to/mcp-python-interpreter",
      "args": [
        "--dir",
        "/path/to/task-doer-agent",
        "--python-path",
        "/path/to/python"
      ],
      "env": {
        "MCP_ALLOW_SYSTEM_ACCESS": "0"
      }
    },
    "mcp-sandboxd": {
      "type": "http",
      "url": "http://localhost:8080/mcp"
    }
  }
}
```

- Update the paths/commands and server URLs for your machine.
- Remove servers you are not running. Tool discovery is lazy (on first use), so importing the app does not start MCP servers.
- Verify discovery with:

```bash
python -m app.tools.task_doer_tools
```

This prints each tool's name, description, and arguments. If no MCP tools are discovered, `test_code` falls back to the Docker-sandboxed `python_code_executer`.

### 5. Run the agent

```bash
python main.py
```

You'll be prompted for a task title and description. When the agent reaches the human decision point, it prints the generated code and asks:

```
Do you approve this code? (yes/no):
```

- Type **`yes`** (or `y`, `true`, `approve`, `approved`) to approve and finish.
- Anything else rejects the code — the agent then asks for feedback, loops through `code_fixer` → `test_code`, and comes back for approval. Empty input and `no`/`false` are always treated as rejection.

Type `exit` at the task-title prompt to quit.

### Running your own task programmatically

`run_agent(task_title, description)` in `main.py` is reusable. The initial graph state looks like:

```python
inital_state: TaskDoerAgent = {
    "code_id": "code-101",
    "result_code": None,
    "task": "Your task title",
    "description": "A detailed description of what you want built",
    "prompt": None,
    "tester_result": None,
    "plan": None,
    "current_step": 0,
    "step_results": None,
    "latest_observation": None,
    "attempt": 0,
}
```

---

## Configuration

Settings are read from environment variables (a local `.env` file is loaded automatically).

| Variable | Default | Used when | Description |
|---|---|---|---|
| `MODE` | `production` | always | `development` uses in-memory checkpointing + store; `production` uses Redis + Postgres |
| `SHORT_TERM_MEMORY_URL` | `redis://localhost:6380` | `MODE=production` | Redis connection string for short-term checkpoints |
| `LONG_TERM_MEMORY_URL` | `postgresql://postgres:postgres@localhost:5432/postgres?sslmode=disable` | `MODE=production` | Postgres connection string for long-term memory |
| `PHOENIX_COLLECTOR_ENDPOINT` | `http://127.0.0.1:6006/v1/traces` | always | OpenTelemetry/Phoenix trace endpoint |
| `OLLAMA_HOST` | `http://host.docker.internal:11434` (Compose only) | Docker Compose | Intended Ollama URL for the containerized agent |

Current limitations:

- Model settings are **hard-coded** in `app/nodes/task_doer_nodes.py` as `ChatOllama(model="llama3.2:latest", base_url="http://localhost:11434", ...)`. The `OLLAMA_HOST` value in Compose is not read by the current Python code, and `app/configs/config.yaml` (`gemma4:12b` and prompt paths) is a configuration reference not yet wired into runtime.
- `app/configs/mcp_configs.json` is read from disk at import time and is not yet overridable via environment variables.

### Production mode (Redis + Postgres)

`MODE=production` enables persistent short-term (Redis) and long-term (Postgres) memory. The root `docker-compose.yml` starts Phoenix, Postgres, Redis, and an agent image:

```bash
# Build and start the full stack in the foreground (interactive agent TTY)
docker compose up --build

# Or start only the backing services and run the agent locally (recommended today)
docker compose up -d db redis phoenix
MODE=production python main.py
```

Services exposed by Compose:

| Service | Container | Ports |
|---|---|---|
| Phoenix UI / OTLP HTTP | `task-doer-phoenix` | `127.0.0.1:6006` |
| OTLP gRPC | `task-doer-phoenix` | `127.0.0.1:4317` |
| Postgres | `task-doer-db` | `127.0.0.1:5432` |
| Redis | `task-doer-redis` | `127.0.0.1:6380` |
| Agent | `task-doer-agent` | interactive TTY |

The Docker Compose agent mounts `/var/run/docker.sock` so generated code can be run in isolated `python:3.12-slim` containers, and uses `group_add: ["999"]` so the non-root `appuser` can access the socket. Adjust the GID if `ls -ln /var/run/docker.sock` differs on your host.

> Because the Ollama base URL is currently hard-coded to `http://localhost:11434`, the
> containerized agent cannot reach an Ollama server running on the host until that URL
> is made configurable (or changed to `host.docker.internal`). Running the Python
> agent locally against Compose-managed Postgres/Redis/Phoenix is the reliable option
> today.
>
> The legacy `phoenix-monitorin/docker-compose.yml` is superseded by the root
> `docker-compose.yml`.

### Phoenix tracing

`setup_phoenix()` in `app/observability.py` configures an OTLP HTTP exporter and instruments LangChain/LangGraph. With Phoenix running, traces appear at <http://127.0.0.1:6006>. If Phoenix is not running, tracing export errors are non-fatal to the workflow.

### Tests

The test suite is fully mocked and does not require Ollama, Docker, or any database:

```bash
python -m pytest tests -q
```

---

## Security Notice

Generated code execution has two paths:

- **`python_code_executer`** runs Python inside a locked-down Docker container (`--network none`, `--read-only`, 256 MB RAM, 1 CPU, PID limit, `/tmp` tmpfs only, dropped capabilities, `no-new-privileges`, 15s timeout, stdin closed). The sandbox relies on a working Docker daemon and image.
- **Configured MCP servers** — tools discovered from `mcp_configs.json` (for example `mcp-python-interpreter` or an HTTP `mcp-sandboxd`) are called by the ReAct planner and tester. Their isolation and permissions depend entirely on how those servers are configured; they may execute code or access files outside Docker.

Other cautions:

- The Compose agent mounts the host Docker socket, which is effectively root-equivalent access to the host Docker daemon. Only run it on a machine/container you trust.
- Review generated code at the human approval step — that is what it exists for.
- Do not point the agent at tasks involving credentials, sensitive files, or the network.

---

## Roadmap

The project is under active development. Planned improvements:

- [x] Dependency manifest (`requirements.txt`)
- [x] Environment-based configuration (`.env` support for mode, database URLs, tracing)
- [x] Task decomposition + ReAct step execution
- [x] MCP tool discovery and adaptation (`MCPAdapter`, stdio + HTTP)
- [x] Docker-sandboxed code execution with timeout and stdin protection
- [x] Separate `code_fixer` node consuming tester/human feedback
- [x] Persistent checkpointing (Redis + Postgres in production mode)
- [x] Docker Compose stack (agent + Phoenix + Postgres + Redis)
- [x] Mocked test suite (no external services required)
- [ ] CLI arguments/flags for tasks instead of interactive prompts only
- [ ] Wire `app/configs/config.yaml` and per-node model/prompt settings into runtime
- [ ] Make Ollama URL and MCP server config environment-configurable
- [ ] More tools (file I/O, web search, package installation)
- [ ] Additional sandbox backends (`nsjail`, MCP sandbox servers)

---

## Tech Stack

- **[LangGraph](https://langchain-ai.github.io/langgraph/)** — agent graph, routing, interrupts, checkpointing, long-term store
- **[LangChain](https://www.langchain.com/)** — tool definitions, MCP adapter, structured output
- **[Ollama](https://ollama.com/)** — local model serving (`llama3.2:latest`)
- **[Pydantic](https://docs.pydantic.dev/)** — state and schema validation
- **[Arize Phoenix](https://phoenix.arize.com/) / OpenTelemetry** — tracing and observability
- **Docker / Docker Compose** — code-execution sandbox and local service stack

---

## Contributing

Contributions are welcome! The codebase is small and a good starting point for learning LangGraph. Open an issue or a pull request at [github.com/Abolmw4/task-doer-agent](https://github.com/Abolmw4/task-doer-agent).

---

## License

MIT — see [LICENSE](LICENSE).
