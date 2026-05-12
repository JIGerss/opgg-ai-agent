from __future__ import annotations

from typing import Any


def build_local_mcp_server_config(command: str = "python") -> dict[str, dict[str, Any]]:
    return {
        "opgg-ai-agent": {
            "transport": "stdio",
            "command": command,
            "args": ["-m", "mcp_server"],
        }
    }


async def load_local_mcp_tools(command: str = "python"):
    from langchain_mcp_adapters.client import MultiServerMCPClient

    client = MultiServerMCPClient(build_local_mcp_server_config(command=command))
    return await client.get_tools()
