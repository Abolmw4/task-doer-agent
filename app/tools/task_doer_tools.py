from langchain.tools import tool
from langchain.mcp import MCPAdapter
from langchain_core.tools import BaseTool
from typing import Dict, Any, List, Optional
import json
import asyncio
import subprocess
import uuid
from pathlib import Path

EXECUTION_TIMEOUT = 15
DOCKER_IMAGE = "python:3.12-slim"  # run once before using the agent: docker pull python:3.12-slim

MCP_CONFIGS_PATH = Path(__file__).resolve().parent.parent / "configs" / "mcp_configs.json"


@tool
def python_code_executer(code: str):
    """Execute non-interactive Python tests and return output.

    Mock input() when testing interactive programs. Execution times out after
    15 seconds; stdin is closed so interactive prompts cannot block the agent.
    The code runs inside an isolated Docker container (no network, limited
    memory/CPU), so third-party libraries are NOT available.

    Args:
        code (str): the code snipet

    Returns:
        _type_: return result of execute code.
    """
    container_name = f"code-sandbox-{uuid.uuid4().hex[:8]}"
    command = [
        "docker", "run", "--rm",
        "--name", container_name,
        "--network", "none",             # no internet access
        "--memory", "256m",              # memory limit
        "--cpus", "1",                   # CPU limit
        "--pids-limit", "128",           # no fork bombs
        "--read-only",                   # container filesystem is read-only
        "--tmpfs", "/tmp:rw,size=64m",   # only /tmp is writable
        "--cap-drop", "ALL",
        "--security-opt", "no-new-privileges",
        DOCKER_IMAGE,
        "python", "-c", code,
    ]
    try:
        result = subprocess.run(
            command,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=EXECUTION_TIMEOUT,
        )
    except subprocess.TimeoutExpired:
        # killing the docker client does not stop the container, so kill it explicitly
        subprocess.run(["docker", "kill", container_name], capture_output=True)
        return f"Python execution failed: timed out after {EXECUTION_TIMEOUT} seconds. Use non-interactive tests and mock input()."
    except FileNotFoundError:
        raise RuntimeError("Docker is not installed or not in PATH.")

    output = result.stdout + result.stderr

    # 125 = Docker itself failed (daemon not running, image missing, bad permission...).
    # That is an infrastructure problem, not a problem in the generated code.
    if result.returncode == 125:
        raise RuntimeError(f"Docker could not start the sandbox container: {output}")

    if result.returncode:
        return f"Python execution failed (exit {result.returncode}): {output}"
    return output or "Execution successful. No output"


def load_mcp_configs(configs: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Load MCP server configs from JSON unless explicit configs are provided."""
    if configs is not None:
        return configs
    with MCP_CONFIGS_PATH.open(mode="r", encoding="utf-8") as json_file:
        return json.load(json_file)


MCP_CONFIGS = load_mcp_configs()


async def task_doer_tolls(configs: Optional[Dict[str, Any]] = None) -> List[BaseTool]:
    """Discover and adapt all tools exposed by the configured MCP servers."""
    adapter = MCPAdapter(load_mcp_configs(configs))
    async with adapter:
        tools = await adapter.list_tools()
    return tools


def tool_result_to_text(result: Any) -> str:
    """Convert an MCP/LangChain tool result (content blocks, tuple, ...) to text."""
    if isinstance(result, str):
        return result
    if isinstance(result, tuple):
        result = result[0] if result else ""
    if isinstance(result, list):
        parts: List[str] = []
        for block in result:
            if isinstance(block, dict):
                text = block.get("text")
                if text is not None:
                    parts.append(str(text))
                else:
                    parts.append(json.dumps(block, ensure_ascii=False))
            else:
                text = getattr(block, "text", None)
                parts.append(str(text) if text is not None else str(block))
        return "\n".join(parts)
    if isinstance(result, dict):
        text = result.get("text")
        return str(text) if text is not None else json.dumps(result, ensure_ascii=False)
    return str(result)


if __name__ == "__main__":
    tools = asyncio.run(task_doer_tolls())
    for tool in tools:
        print("name:", tool.name)
        print("description:", tool.description)
        print("args:", tool.args)
        print("************")
