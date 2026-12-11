"""v0.3.3-c: MCP server instructions, docstring direction sentences, schema budget."""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any

from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

from kg_mcp.guidance import MAX_INSTRUCTIONS_CHARS, SERVER_INSTRUCTIONS, build_instructions
from kg_mcp.server import create_server
from kg_mcp.tools import _strip_schema_titles
from tests._v033_drift import drift_problems, schema_chars, tool_params

DEFAULT_BUDGET = 19_500
READ_ONLY_BUDGET = 13_500


def _server(tmp_path: Path, **kwargs: Any) -> tuple[Any, Any]:
    return create_server(db_path=tmp_path / "g.json", workspace_root=tmp_path, **kwargs)


def _live_instructions(tmp_path: Path, *extra: str) -> str | None:
    async def _run() -> str | None:
        src_dir = str(Path(__file__).resolve().parents[1] / "src")
        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "kg_mcp.server", "--db-path", str(tmp_path / "live.json"),
                  "--workspace-root", str(tmp_path), *extra],
            cwd=str(tmp_path),
            env={**os.environ, "PYTHONPATH": src_dir},
        )
        async with stdio_client(params) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                init = await session.initialize()
                return init.instructions

    return asyncio.run(_run())


def test_instructions_sent_on_initialize_and_bounded(tmp_path: Path) -> None:
    for extra in ((), ("--read-only",), ("--read-only", "--no-source-tools")):
        text = _live_instructions(tmp_path, *extra)
        assert text and len(text) <= MAX_INSTRUCTIONS_CHARS
        assert text.startswith("kg-mcp: code knowledge graph")
        assert ("kg_read_symbol" in text) is ("--no-source-tools" not in extra)
    assert len(SERVER_INSTRUCTIONS) <= MAX_INSTRUCTIONS_CHARS
    assert len(build_instructions(source_tools=False)) <= MAX_INSTRUCTIONS_CHARS


def test_read_symbol_line_only_when_tool_registered(tmp_path: Path) -> None:
    mcp, _ctx = _server(tmp_path)
    registered = "kg_read_symbol" in tool_params(mcp)
    assert ("kg_read_symbol" in (mcp.instructions or "")) is registered
    assert "kg_read_symbol" not in build_instructions(source_tools=False)
    assert "kg_read_symbol" in build_instructions(source_tools=True)


def test_instructions_name_only_existing_tools_and_params(tmp_path: Path) -> None:
    for kwargs in ({}, {"read_only": True}, {"read_only": True, "source_tools": False}):
        mcp, _ctx = _server(tmp_path, **kwargs)
        assert drift_problems(mcp.instructions or "", tool_params(mcp)) == []


def test_drift_checker_catches_problems(tmp_path: Path) -> None:
    mcp, _ctx = _server(tmp_path)
    params = tool_params(mcp)
    assert drift_problems('kg_get_subclasses(x)', params) == ["unknown tool kg_get_subclasses"]
    assert drift_problems('kg_find_path(a, b, scope_prefix="x")', params) == [
        "kg_find_path has no parameter scope_prefix"
    ]
    assert drift_problems("pass bogus_flag=True", params) == ["unknown parameter bogus_flag="]


def test_no_benchmark_task_names_in_instructions() -> None:
    lowered = SERVER_INSTRUCTIONS.lower()
    for leaked in ("deepinfer", "inputmetadata", "t4", "t7", "_get_runtime_max_model_len"):
        assert leaked not in lowered


def test_direction_sentences_in_docstrings(tmp_path: Path) -> None:
    mcp, _ctx = _server(tmp_path)
    tools = {t.name: t for t in asyncio.run(mcp.list_tools())}
    assert "Files that import this file" in tools["kg_importers"].description
    assert "Files this file imports" in tools["kg_imports"].description
    assert "Classes that inherit from this class" in tools["kg_subclasses"].description
    assert "Classes this class inherits from" in tools["kg_bases"].description
    search = tools["kg_search_nodes"].description
    for word in ("within", "query_fields"):
        assert word in search
    assert "kg_rank" in search
    assert "cycle-fallback" in tools["kg_rank"].description
    for name in ("kg_analyze_blast_radius", "kg_find_path"):
        assert "kg_" in tools[name].description


def test_schema_budget(tmp_path: Path) -> None:
    default_mcp, _ = _server(tmp_path)
    ro_mcp, _ = _server(tmp_path, read_only=True)
    default_total = schema_chars(default_mcp) + len(default_mcp.instructions or "")
    ro_total = schema_chars(ro_mcp) + len(ro_mcp.instructions or "")
    assert default_total <= DEFAULT_BUDGET, default_total
    assert ro_total <= READ_ONLY_BUDGET, ro_total


def test_schema_titles_stripped_but_bounds_kept(tmp_path: Path) -> None:
    mcp, _ctx = _server(tmp_path)
    for tool in asyncio.run(mcp.list_tools()):
        assert '"title"' not in json.dumps(tool.input_schema), tool.name
        assert '"title"' not in json.dumps(tool.output_schema or {}), tool.name
    search = next(t for t in asyncio.run(mcp.list_tools()) if t.name == "kg_search_nodes")
    limit = search.input_schema["properties"]["limit"]
    assert limit["maximum"] == 200 and limit["default"] == 25

    schema = {
        "title": "Args",
        "properties": {
            "title": {"title": "Title", "type": "string"},
            "x": {"anyOf": [{"type": "array", "items": {"title": "I", "type": "string"}}, {"type": "null"}]},
        },
        "$defs": {"M": {"title": "M", "type": "object"}},
    }
    _strip_schema_titles(schema)
    assert schema == {
        "properties": {
            "title": {"type": "string"},  # a parameter literally named 'title' survives
            "x": {"anyOf": [{"type": "array", "items": {"type": "string"}}, {"type": "null"}]},
        },
        "$defs": {"M": {"type": "object"}},
    }
