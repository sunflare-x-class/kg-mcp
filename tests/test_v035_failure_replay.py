"""Failure-replay, core-profile, schema-budget, and live-stdio tests for v0.3.5."""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any

from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

from kg_mcp import __version__
from kg_mcp.guidance import MAX_INSTRUCTIONS_CHARS, build_instructions
from kg_mcp.server import create_server
from tests._v033_drift import schema_chars

CORE_TOOLS = {
    "kg_importers",
    "kg_imports",
    "kg_subclasses",
    "kg_bases",
    "kg_rank",
    "kg_search_nodes",
    "kg_get_node",
    "kg_analyze_blast_radius",
    "kg_find_path",
    "kg_topological_sort",
    "kg_read_symbol",
}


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


def _build_fixture_db(tmp_path: Path) -> Path:
    db_path = tmp_path / "fixture.json"
    (tmp_path / "pkg").mkdir(exist_ok=True)
    (tmp_path / "tests").mkdir(exist_ok=True)
    (tmp_path / "pkg" / "base.py").write_text("class Base:\n    pass\n", encoding="utf-8")

    async def _seed() -> None:
        mcp, _ = create_server(db_path=db_path, workspace_root=tmp_path)
        await _call(
            mcp,
            "kg_upsert_batch",
            {
                "nodes": [
                    {"node_id": "pkg/base.py", "node_type": "file", "description": "Base file"},
                    {"node_id": "pkg/app.py", "node_type": "file", "description": "App file"},
                    {"node_id": "tests/test_app.py", "node_type": "file", "description": "Test"},
                    {"node_id": "pkg/base.py:Base", "node_type": "class", "description": "Base"},
                    {
                        "node_id": "pkg/app.py:Child",
                        "node_type": "class",
                        "description": "Child of Base",
                    },
                    {
                        "node_id": "pkg/app.py:Helper",
                        "node_type": "class",
                        "description": "Mentions Base in description",
                    },
                ],
                "edges": [
                    {"source": "pkg/app.py", "target": "pkg/base.py", "relation": "depends_on"},
                    {
                        "source": "tests/test_app.py",
                        "target": "pkg/base.py",
                        "relation": "depends_on",
                    },
                    {
                        "source": "pkg/app.py:Child",
                        "target": "pkg/base.py:Base",
                        "relation": "inherits_from",
                    },
                ],
            },
        )

    asyncio.run(_seed())
    return db_path


def test_v035_failure_replay_all_classes(tmp_path: Path) -> None:
    db_path = _build_fixture_db(tmp_path)
    log_path = tmp_path / "replay.jsonl"

    async def _run() -> None:
        mcp, ctx = create_server(
            db_path=db_path,
            workspace_root=tmp_path,
            profile="core",
            log_path=log_path,
        )
        try:
            # 1. Lineage direction confusion fixed by intent-named tools
            subs = await _call(mcp, "kg_subclasses", {"node_id": "pkg/base.py:Base"})
            assert subs["results"] == ["pkg/app.py:Child"]
            bases = await _call(mcp, "kg_bases", {"node_id": "pkg/app.py:Child"})
            assert bases["results"] == ["pkg/base.py:Base"]

            # 2. node_type="Class" accepted with correction
            cls_search = await _call(
                mcp, "kg_search_nodes", {"node_type": "Class", "query": "Base"}
            )
            assert cls_search["ok"] is True
            assert cls_search["total_matches"] == 1  # S3: Base only, not Child/Helper
            assert cls_search["description_only_matches"] == 2
            assert any("node_type" in c for c in cls_search["input_corrections"])

            # 3. String where list expected, string max_hops, clamped limit
            hubs = await _call(
                mcp,
                "kg_search_nodes",
                {
                    "node_type": "file",
                    "relations": "imports",
                    "within": "pkg/",
                    "sort_by": "IN_DEGREE",
                    "limit": 500,
                },
            )
            assert hubs["ok"] is True
            base_hub = next(m for m in hubs["matches"] if m["id"] == "pkg/base.py")
            # 4. within='pkg/' excludes tests/test_app.py (1, not 2)
            assert base_hub["in_degree"] == 1

            topo = await _call(
                mcp,
                "kg_topological_sort",
                {"relation": "imports", "subset_nodes": "pkg/base.py, pkg/app.py"},
            )
            assert topo["ok"] is True
            assert topo["order"] == ["pkg/base.py", "pkg/app.py"]

            # 5. seed_node_id alias + class name resolution
            node = await _call(mcp, "kg_get_node", {"seed_node_id": "Base"})
            assert node["ok"] is True
            assert node["id"] == "pkg/base.py:Base"
            assert node["resolved_from"] == "Base"

            # 6. Argument-validation failure logged in telemetry v2
            try:
                await _call(mcp, "kg_search_nodes", {"limit": "not_an_int"})
            except Exception:
                pass
        finally:
            ctx.telemetry.close()

        events = [
            json.loads(line)
            for line in log_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert events[-1]["ok"] is False
        assert events[-1]["error_type"] == "ValidationError"
        assert events[-1]["profile"] == "core"
        assert events[-1]["server_version"] == __version__ == "0.3.5"

    asyncio.run(_run())


def test_core_profile_and_schema_budgets(tmp_path: Path, monkeypatch: Any) -> None:
    db_path = _build_fixture_db(tmp_path)

    core_mcp, core_ctx = create_server(db_path=db_path, workspace_root=tmp_path, profile="core")
    ro_full_mcp, _ = create_server(
        db_path=db_path, workspace_root=tmp_path, read_only=True, profile="full"
    )
    full_mcp, _ = create_server(db_path=db_path, workspace_root=tmp_path, profile="full")

    assert core_ctx.read_only is True
    core_names = {t.name for t in asyncio.run(core_mcp.list_tools())}
    assert core_names == CORE_TOOLS
    assert len(core_names) == 11

    core_total = schema_chars(core_mcp) + len(core_mcp.instructions or "")
    ro_total = schema_chars(ro_full_mcp) + len(ro_full_mcp.instructions or "")
    full_total = schema_chars(full_mcp) + len(full_mcp.instructions or "")
    assert core_total <= 10_500, core_total
    assert ro_total <= 13_500, ro_total
    assert full_total <= 19_500, full_total

    instr = build_instructions(source_tools=True, profile="core")
    assert len(instr) <= MAX_INSTRUCTIONS_CHARS
    assert "kg_list_schema" not in instr
    assert "kg_trace_requirement_coverage" not in instr


def test_live_stdio_both_profiles(tmp_path: Path) -> None:
    db_path = _build_fixture_db(tmp_path)
    repo_root = Path(__file__).resolve().parents[1]

    async def _run_profile(profile: str, expected_count: int) -> set[str]:
        params = StdioServerParameters(
            command=sys.executable,
            args=[
                "-m",
                "kg_mcp.server",
                "--db-path",
                str(db_path),
                "--workspace-root",
                str(tmp_path),
                "--profile",
                profile,
            ],
            cwd=str(repo_root),
        )
        async with stdio_client(params) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()
                tools = (await session.list_tools()).tools
                names = {t.name for t in tools}
                assert len(names) == expected_count
                res = await session.call_tool("kg_importers", {"node_id": "pkg/base.py"})
                assert res.is_error is False
                return names

    core_names = asyncio.run(_run_profile("core", 11))
    assert core_names == CORE_TOOLS
    full_names = asyncio.run(_run_profile("full", 23))
    assert CORE_TOOLS <= full_names

    # Also verify KG_MCP_PROFILE env var works
    async def _run_env() -> None:
        env = dict(os.environ, KG_MCP_PROFILE="core")
        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "kg_mcp.server", "--db-path", str(db_path), "--workspace-root", str(tmp_path)],
            cwd=str(repo_root),
            env=env,
        )
        async with stdio_client(params) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()
                names = {t.name for t in (await session.list_tools()).tools}
                assert names == CORE_TOOLS

    asyncio.run(_run_env())
