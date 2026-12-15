"""Shared helpers for the v0.4.0 tests: tool calls, next_call execution, graph builders."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import Any

from kg_mcp.engine import LayeredKnowledgeGraph
from kg_mcp.server import create_server

FB_META = {"reason": "cycle_fallback", "original_relation": "depends_on"}
REPOS_DIR = Path(
    os.environ.get("KG_MCP_BENCH_REPOS")
    or Path(__file__).resolve().parents[1] / "benchmarks" / "repos"
)


def payload_of(raw: Any) -> Any:
    """Payload of a CallToolResult (structured content unwrapped, else parsed text)."""
    structured = getattr(raw, "structuredContent", None)
    if structured is None:
        structured = getattr(raw, "structured_content", None)
    if structured is not None:
        if isinstance(structured, dict) and set(structured) == {"result"}:
            return structured["result"]
        return structured
    return json.loads("\n".join(b.text for b in raw.content if getattr(b, "type", None) == "text"))


def call(mcp: Any, name: str, args: dict[str, Any]) -> dict[str, Any]:
    async def _run() -> Any:
        return payload_of(await mcp.call_tool(name, args))

    return asyncio.run(_run())


def follow(mcp: Any, result: dict[str, Any]) -> dict[str, Any]:
    """Execute ``result['next_call']`` exactly as emitted; it must succeed."""
    nc = result["next_call"]
    assert set(nc) == {"tool", "args"}, nc
    res = call(mcp, nc["tool"], nc["args"])
    assert res["ok"] is True, (nc, res)
    return res


def server(tmp_path: Path, **kwargs: Any) -> tuple[Any, Any]:
    return create_server(db_path=tmp_path / "g.json", workspace_root=tmp_path, **kwargs)


def add_files(graph: LayeredKnowledgeGraph, edges: list[tuple[str, str]]) -> None:
    """Create file nodes for every endpoint and the depends_on edges."""
    graph.upsert_batch(
        nodes=[
            {"node_id": fid, "node_type": "file"}
            for fid in sorted({fid for edge in edges for fid in edge})
        ],
        edges=[{"source": s, "target": t, "relation": "depends_on"} for s, t in edges],
    )


def write_tree(root: Path, files: dict[str, str | bytes]) -> None:
    for rel, text in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(text, bytes):
            path.write_bytes(text)
        else:
            path.write_text(text, encoding="utf-8")
