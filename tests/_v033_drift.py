"""Drift checks shared by the guidance (SERVER_INSTRUCTIONS) and bundled-skill tests.

Every ``kg_*`` tool named in a guidance text must exist in the live ``list_tools()`` result,
every ``param=`` inside a ``kg_tool(...)`` call must be a parameter of that tool, and every other
``param=`` token must be a parameter of some tool.
"""

from __future__ import annotations

import asyncio
import json
import re
from typing import Any

_CALL_RE = re.compile(r"\b(kg_\w+)\(([^()]*)\)")
_TOOL_RE = re.compile(r"\b(kg_\w+)\b")
_PARAM_RE = re.compile(r"\b([a-z_][a-z0-9_]*)=")


def tool_params(mcp: Any) -> dict[str, set[str]]:
    """Map tool name -> parameter names from the live MCP tool schemas."""
    tools = asyncio.run(mcp.list_tools())
    return {t.name: set((t.input_schema or {}).get("properties", {})) for t in tools}


def drift_problems(text: str, params: dict[str, set[str]]) -> list[str]:
    """Return human-readable drift problems (empty list means the text is consistent)."""
    problems: list[str] = []
    all_params = set().union(*params.values()) if params else set()
    for name in sorted(set(_TOOL_RE.findall(text))):
        if name not in params:
            problems.append(f"unknown tool {name}")
    covered: set[tuple[int, int]] = set()
    for match in _CALL_RE.finditer(text):
        tool, args = match.group(1), match.group(2)
        covered.add(match.span(2))
        for param in _PARAM_RE.findall(args):
            if tool in params and param not in params[tool]:
                problems.append(f"{tool} has no parameter {param}")
    for match in _PARAM_RE.finditer(text):
        if any(start <= match.start() < end for start, end in covered):
            continue
        if match.group(1) not in all_params:
            problems.append(f"unknown parameter {match.group(1)}=")
    return problems


def schema_chars(mcp: Any) -> int:
    """§C.2 metric: sum(len(json.dumps(tool.model_dump(exclude_none=True)))) over list_tools()."""
    tools = asyncio.run(mcp.list_tools())
    return sum(len(json.dumps(tool.model_dump(exclude_none=True))) for tool in tools)
