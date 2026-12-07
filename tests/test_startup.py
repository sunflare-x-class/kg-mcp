"""Server startup tests for v0.3.1-c: layer-subset startup with dormant edges, and clean failure."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

from kg_mcp.engine import LayeredKnowledgeGraph
from kg_mcp.storage import GraphStorage


def _payload(raw: Any) -> Any:
    structured = getattr(raw, "structuredContent", None)
    if structured is not None:
        if isinstance(structured, dict) and set(structured) == {"result"}:
            return structured["result"]
        return structured
    text = "\n".join(
        block.text for block in getattr(raw, "content", []) if getattr(block, "type", None) == "text"
    )
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def test_server_starts_with_layer_subset_live(tmp_path: Path) -> None:
    db_path = tmp_path / "g.json"
    graph = LayeredKnowledgeGraph()
    graph.add_node("pkg", "module")
    graph.add_node("a.py", "file")
    graph.add_node("b.py", "file")
    graph.add_edge("a.py", "pkg", "part_of")
    graph.add_edge("a.py", "b.py", "depends_on")
    GraphStorage(db_path).save(graph)

    stderr_path = tmp_path / "stderr.log"

    async def _run() -> None:
        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "kg_mcp.server", "--db-path", str(db_path), "--layers", "structural"],
        )
        with stderr_path.open("w", encoding="utf-8") as errlog:
            async with stdio_client(params, errlog=errlog) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    stats = _payload(await session.call_tool("kg_graph_stats", {}))
                    assert stats["ok"] is True
                    assert stats["dormant_edges_by_relation"] == {"depends_on": 1}
                    assert stats["edges_by_relation"] == {"part_of": 1}

                    # A mutation forces a save; dormant edges must be written back.
                    added = _payload(
                        await session.call_tool(
                            "kg_add_node", {"node_id": "c.py", "node_type": "file"}
                        )
                    )
                    assert added["ok"] is True

    asyncio.run(_run())

    assert "dormant" in stderr_path.read_text(encoding="utf-8")
    saved = json.loads(db_path.read_text(encoding="utf-8"))
    assert {"source": "a.py", "target": "b.py", "relation": "depends_on", "metadata": {}} in saved[
        "edges"
    ]
    assert "c.py" in {n["id"] for n in saved["nodes"]}


def test_server_corrupt_db_exits_2_without_stdout(tmp_path: Path) -> None:
    db_path = tmp_path / "corrupt.json"
    db_path.write_text("{not json", encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, "-m", "kg_mcp.server", "--db-path", str(db_path)],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert proc.returncode == 2
    assert proc.stdout == ""
    assert "failed to start" in proc.stderr
    assert "Traceback" not in proc.stderr
