"""Tests for v0.3.5 leftover fixes (F1-F6)."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any

import pytest
from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client
from mcp.server.mcpserver.exceptions import ToolError

from kg_mcp.ast_sync import sync_python_project
from kg_mcp.engine import LayeredKnowledgeGraph
from kg_mcp.server import create_server
from kg_mcp.storage import GraphStorage
from kg_mcp.telemetry import summarize_telemetry


async def _call(mcp: Any, name: str, arguments: dict[str, Any] | None = None) -> Any:
    raw = await mcp.call_tool(name, arguments or {})
    if isinstance(raw, tuple):
        if len(raw) > 1 and isinstance(raw[1], dict):
            return raw[1].get("result", raw[1])
        text = "\n".join(getattr(b, "text", str(b)) for b in raw[0])
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return text
    if getattr(raw, "structuredContent", None) is not None:
        sc = raw.structuredContent
        if isinstance(sc, dict) and set(sc.keys()) == {"result"}:
            return sc["result"]
        return sc
    texts = [
        b.text for b in getattr(raw, "content", []) if getattr(b, "type", None) == "text"
    ]
    joined = "\n".join(texts)
    try:
        return json.loads(joined)
    except json.JSONDecodeError:
        return joined


def _seed_f1(tmp_path: Path, *, log_path: Path | None = None) -> tuple[Any, Any]:
    mcp, ctx = create_server(db_path=tmp_path / "f1.json", log_path=log_path)
    ctx.graph.add_node("pkg/a.py", "file", "A")
    ctx.graph.add_node("pkg/b.py", "file", "B")
    ctx.graph.add_edge("pkg/b.py", "pkg/a.py", "depends_on")
    ctx.storage.save(ctx.graph)
    return mcp, ctx


def test_f1_tool_manager_wrapper_installed(tmp_path: Path) -> None:
    mcp, _ctx = _seed_f1(tmp_path)
    assert getattr(mcp._tool_manager.call_tool, "_kg_telemetry_wrapped", False) is True


def test_f1_unknown_arguments_rejected_with_replacements(tmp_path: Path) -> None:
    log_path = tmp_path / "f1_tel.jsonl"
    mcp, ctx = _seed_f1(tmp_path, log_path=log_path)

    async def _run() -> None:
        cases = [
            ("kg_search_nodes", {"scope_prefix": "pkg/"}, "within"),
            ("kg_search_nodes", {"neighbor_prefix": "pkg/"}, "count_outside"),
            ("kg_search_nodes", {"relation": "depends_on"}, "relations"),
            ("kg_analyze_blast_radius", {"node_id": "pkg/a.py", "id_prefix": "pkg/"}, "within"),
            ("kg_importers", {"node_id": "pkg/a.py", "depth": 3}, "transitive=True"),
        ]
        for tool_name, args, expected_hint in cases:
            with pytest.raises(ToolError) as exc_info:
                await _call(mcp, tool_name, args)
            msg = str(exc_info.value)
            assert expected_hint in msg, (tool_name, msg)
            assert "Accepted arguments:" in msg

        # Valid call still succeeds
        ok_res = await _call(mcp, "kg_search_nodes", {"within": "pkg/"})
        assert ok_res["ok"] is True and ok_res["count"] == 2

        # Mutating tool rejects unknown args and leaves graph unchanged
        rev_before = ctx.graph.revision
        with pytest.raises(ToolError, match="Unknown argument"):
            await _call(
                mcp,
                "kg_add_node",
                {"node_id": "pkg/c.py", "node_type": "file", "extra_arg": 123},
            )
        assert ctx.graph.revision == rev_before
        assert "pkg/c.py" not in ctx.graph._nodes

    try:
        asyncio.run(_run())
    finally:
        ctx.telemetry.close()

    events = [
        json.loads(line)
        for line in log_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(events) == 7
    assert [e["error_type"] for e in events[:5]] == ["UnknownArgumentError"] * 5
    assert events[5]["ok"] is True
    assert events[6]["error_type"] == "UnknownArgumentError"


def test_f1_live_stdio_rejects_unknown_argument(tmp_path: Path) -> None:
    db_path = tmp_path / "stdio_f1.json"
    mcp, ctx = _seed_f1(tmp_path)
    ctx.storage.path = db_path
    ctx.storage.save(ctx.graph)
    repo_root = Path(__file__).resolve().parents[1]

    async def _run() -> None:
        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "kg_mcp.server", "--db-path", str(db_path)],
            cwd=str(repo_root),
        )
        async with stdio_client(params) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()
                bad = await session.call_tool("kg_search_nodes", {"scope_prefix": "pkg/"})
                assert bad.is_error is True
                text = "\n".join(getattr(b, "text", "") for b in bad.content)
                assert "scope_prefix" in text
                assert "within" in text

                good = await session.call_tool("kg_search_nodes", {"within": "pkg/"})
                assert good.is_error is False

    asyncio.run(_run())


def test_f2_direct_via_cycle_fallback_by_edge(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    (repo / "pkg").mkdir(parents=True)
    (repo / "tests").mkdir(parents=True)
    (repo / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "pkg" / "a.py").write_text("class Base:\n    pass\n", encoding="utf-8")
    (repo / "pkg" / "b.py").write_text(
        "from pkg.a import Base\n\nclass Sub(Base):\n    pass\n", encoding="utf-8"
    )
    (repo / "pkg" / "c.py").write_text("import pkg.b\nimport pkg.d\n", encoding="utf-8")
    (repo / "pkg" / "d.py").write_text("import pkg.c\n", encoding="utf-8")
    (repo / "tests" / "t1.py").write_text("import pkg.a\n", encoding="utf-8")
    (repo / "tests" / "t2.py").write_text("import pkg.a\n", encoding="utf-8")

    db_path = tmp_path / "f2.json"
    graph = LayeredKnowledgeGraph()
    storage = GraphStorage(db_path)
    sync_python_project(graph, storage, repo)

    mcp, _ctx = create_server(db_path=db_path, workspace_root=repo)

    async def _run() -> None:
        imp_a = await _call(mcp, "kg_importers", {"node_id": "pkg/a.py"})
        assert imp_a["results"] == ["pkg/b.py", "tests/t1.py", "tests/t2.py"]
        assert "via_cycle_fallback" not in imp_a

        # Direct link that exists ONLY as a cycle edge is flagged even if also reachable
        # via a longer normal path (pkg/x.py -> pkg/y.py -> pkg/z.py and pkg/x.py -[fb]-> pkg/z.py).
        await _call(
            mcp,
            "kg_upsert_batch",
            {
                "nodes": [
                    {"node_id": "pkg/x.py", "node_type": "file"},
                    {"node_id": "pkg/y.py", "node_type": "file"},
                    {"node_id": "pkg/z.py", "node_type": "file"},
                ],
                "edges": [
                    {"source": "pkg/x.py", "target": "pkg/y.py", "relation": "depends_on"},
                    {"source": "pkg/y.py", "target": "pkg/z.py", "relation": "depends_on"},
                    {
                        "source": "pkg/x.py",
                        "target": "pkg/z.py",
                        "relation": "related_to",
                        "metadata": {"reason": "cycle_fallback", "original_relation": "depends_on"},
                    },
                ],
            },
        )
        direct_x = await _call(mcp, "kg_imports", {"node_id": "pkg/x.py"})
        assert direct_x["results"] == ["pkg/y.py", "pkg/z.py"]
        assert direct_x["via_cycle_fallback"] == ["pkg/z.py"]

    asyncio.run(_run())


def test_f4_short_ids_in_topological_sort_and_export_context(tmp_path: Path) -> None:
    mcp, _ctx = _seed_f1(tmp_path)

    async def _run() -> None:
        topo = await _call(
            mcp,
            "kg_topological_sort",
            {"relation": "depends_on", "subset_nodes": "a.py, b.py"},
        )
        assert topo["ok"] is True
        assert topo["order"] == ["pkg/a.py", "pkg/b.py"]
        assert topo["resolved_from"] == "a.py, b.py"

        # Ambiguity in subset_nodes stays an error
        await _call(mcp, "kg_add_node", {"node_id": "other/a.py", "node_type": "file"})
        amb = await _call(
            mcp,
            "kg_topological_sort",
            {"relation": "depends_on", "subset_nodes": "a.py, b.py"},
        )
        assert amb["ok"] is False
        assert amb["error_type"] == "NodeNotFoundError"
        assert "candidates" in amb

        # kg_export_context: Resolved from line only when resolved
        exact = await _call(mcp, "kg_export_context", {"seed_node_id": "pkg/b.py"})
        assert isinstance(exact, str)
        assert "Resolved from:" not in exact

        short = await _call(mcp, "kg_export_context", {"seed_node_id": "b.py"})
        assert isinstance(short, str)
        assert "Resolved from: `b.py`" in short
        assert len(short) <= 8000

    asyncio.run(_run())


def test_f3_telemetry_pairs_repeats_and_failed_corrections(tmp_path: Path) -> None:
    # 1. Summary: 3 consecutive same-tool calls -> 2 pairs; same call in 2 sessions -> 0 repeats;
    #    <redacted: args_preview ignored for repeats.
    log_path = tmp_path / "f3_summary.jsonl"
    records = [
        {
            "event_version": 2,
            "seq": 1,
            "ts": "2026-12-10T00:00:00.000Z",
            "session_id": "s1",
            "run_id": "r1",
            "tool": "kg_get_node",
            "duration_ms": 1.0,
            "ok": True,
            "error_type": None,
            "response_chars": 50,
            "args": {"node_id": "a.py"},
            "summary": {},
        },
        {
            "event_version": 2,
            "seq": 2,
            "ts": "2026-12-10T00:00:01.000Z",
            "session_id": "s1",
            "run_id": "r1",
            "tool": "kg_get_node",
            "duration_ms": 1.0,
            "ok": True,
            "error_type": None,
            "response_chars": 50,
            "args_preview": '{"query":"<redacted:5 chars>"}',
            "summary": {},
        },
        {
            "event_version": 2,
            "seq": 3,
            "ts": "2026-12-10T00:00:02.000Z",
            "session_id": "s1",
            "run_id": "r1",
            "tool": "kg_get_node",
            "duration_ms": 1.0,
            "ok": True,
            "error_type": None,
            "response_chars": 50,
            "args_preview": '{"query":"<redacted:5 chars>"}',
            "summary": {},
        },
        # Session s2: identical call to s1 seq 1 -> 0 repeats, no cross-session pair
        {
            "event_version": 2,
            "seq": 1,
            "ts": "2026-12-10T00:01:00.000Z",
            "session_id": "s2",
            "run_id": "r2",
            "tool": "kg_get_node",
            "duration_ms": 1.0,
            "ok": True,
            "error_type": None,
            "response_chars": 50,
            "args": {"node_id": "a.py"},
            "summary": {},
        },
    ]
    log_path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    summary = summarize_telemetry(log_path)
    assert summary["tool_pairs"] == {"kg_get_node -> kg_get_node": 2}
    assert summary["repeated_identical_calls"] == 0

    # 2. Corrected call that fails (or returns markdown) still logs the correction in telemetry
    tel_log = tmp_path / "f3_corr.jsonl"
    mcp, ctx = _seed_f1(tmp_path, log_path=tel_log)

    async def _run() -> None:
        # Fails with NodeNotFoundError after node_id alias correction
        bad = await _call(mcp, "kg_get_node", {"seed_node_id": "missing.py"})
        assert bad["ok"] is False
        # Succeeds returning markdown after node_id -> seed_node_id + max_hops string correction
        md = await _call(
            mcp, "kg_export_context", {"node_id": "pkg/a.py", "max_hops": "1"}
        )
        assert isinstance(md, str)

    try:
        asyncio.run(_run())
    finally:
        ctx.telemetry.close()

    events = [
        json.loads(line)
        for line in tel_log.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert events[0]["ok"] is False
    assert "seed_node_id → node_id" in events[0]["corrections"]
    assert events[1]["ok"] is True
    assert "node_id → seed_node_id" in events[1]["corrections"]
    assert any("max_hops" in c for c in events[1]["corrections"])
