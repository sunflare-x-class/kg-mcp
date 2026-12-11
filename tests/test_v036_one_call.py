"""v0.3.6-e: one-call question shapes, S4/S5 gates, schema budgets, median size reduction."""

from __future__ import annotations

import asyncio
import json
import statistics
from pathlib import Path
from typing import Any

from kg_mcp.ast_sync import sync_python_project
from kg_mcp.guidance import MAX_INSTRUCTIONS_CHARS, build_instructions
from kg_mcp.server import create_server
from tests._v033_drift import drift_problems, schema_chars, tool_params


def _call(mcp: Any, name: str, args: dict[str, Any]) -> Any:
    raw = asyncio.run(mcp.call_tool(name, args))
    if isinstance(raw, tuple):
        for item in raw:
            if isinstance(item, dict):
                return item
    if hasattr(raw, "structuredContent") and raw.structuredContent:
        sc = raw.structuredContent
        return sc["result"] if isinstance(sc, dict) and "result" in sc else sc
    content = getattr(raw, "content", raw)
    for block in content:
        text = getattr(block, "text", None)
        if text:
            try:
                return json.loads(text)
            except json.JSONDecodeError:
                return text
    raise AssertionError(f"Unexpected tool result for {name}: {raw!r}")


def _seed_fixture(tmp_path: Path) -> tuple[Any, Any]:
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "a.py").write_text(
        "class BaseA:\n    pass\n\ndef helper_a():\n    return 1\n",
        encoding="utf-8",
    )
    (tmp_path / "pkg" / "b.py").write_text(
        "class BaseB:\n    pass\n",
        encoding="utf-8",
    )
    (tmp_path / "pkg" / "c.py").write_text(
        "import pkg.a\nimport pkg.b\n\nclass Multi(BaseA, BaseB):\n    pass\n",
        encoding="utf-8",
    )
    mcp, ctx = create_server(db_path=tmp_path / "one_call.json", workspace_root=tmp_path)
    g = ctx.graph
    g.add_node("pkg", "module", "Package root")
    for fid, desc in (
        ("pkg/a.py", "A " + "x" * 100),
        ("pkg/b.py", "B " + "y" * 100),
        ("pkg/c.py", "C " + "z" * 100),
        ("pkg/d.py", "D " + "w" * 100),
    ):
        g.add_node(fid, "file", desc)
        g.add_edge(fid, "pkg", "part_of")
    g.add_edge("pkg/c.py", "pkg/a.py", "depends_on")
    g.add_edge("pkg/c.py", "pkg/b.py", "depends_on")
    g.add_edge("pkg/d.py", "pkg/a.py", "depends_on")

    g.add_node("pkg/a.py:BaseA", "class", "BaseA")
    g.add_node("pkg/b.py:BaseB", "class", "BaseB")
    g.add_node("pkg/c.py:Multi", "class", "Multi")
    g.add_edge("pkg/c.py:Multi", "pkg/a.py:BaseA", "inherits_from")
    g.add_edge("pkg/c.py:Multi", "pkg/b.py:BaseB", "inherits_from")
    ctx.storage.save(g)
    return mcp, ctx


def test_one_call_question_shapes(tmp_path: Path) -> None:
    mcp, _ = _seed_fixture(tmp_path)

    # 1. Classes with >= 2 direct bases -> 1 call
    q1 = _call(mcp, "kg_rank", {"by": "bases", "at_least": 2, "within": "pkg/"})
    assert q1["ok"] is True
    assert q1["results"] == [{"id": "pkg/c.py:Multi", "n": 2}]

    # 2. Files that import both A and B -> 1 call
    q2 = _call(mcp, "kg_importers", {"node_ids": ["pkg/a.py", "pkg/b.py"], "combine": "all"})
    assert q2["ok"] is True
    assert q2["results"] == ["pkg/c.py"]

    # 3. Batch summary of many nodes -> 1 call (instead of N kg_get_node calls)
    q3 = _call(mcp, "kg_get_node", {"node_ids": ["pkg/a.py", "pkg/b.py", "pkg/c.py", "pkg/d.py"]})
    assert q3["ok"] is True and q3["count"] == 4
    assert all("incoming" not in item for item in q3["results"])

    # 4. Compact schema -> 1 call
    q4 = _call(mcp, "kg_list_schema", {})
    assert q4["ok"] is True and isinstance(q4["relations"]["depends_on"], str)

    # 5. Function body -> 1 call (or next_call from node_type='function')
    q5 = _call(mcp, "kg_read_symbol", {"symbol": "helper_a", "match": "substring"})
    assert q5["ok"] is True and q5["found"] is True


def test_s4_export_context_non_exhaustive_and_out_of_core(tmp_path: Path) -> None:
    mcp, _ = _seed_fixture(tmp_path)
    tools = {t.name: t for t in asyncio.run(mcp.list_tools())}
    first_line = (tools["kg_export_context"].description or "").splitlines()[0].lower()
    assert "ranked and truncated, not exhaustive" in first_line

    md = _call(mcp, "kg_export_context", {"seed_node_id": "pkg/a.py"})
    assert isinstance(md, str)
    assert "ranked and truncated, not exhaustive" in md.splitlines()[0].lower()

    core_mcp, _ = create_server(
        db_path=tmp_path / "core.json", workspace_root=tmp_path, profile="core"
    )
    core_names = {t.name for t in asyncio.run(core_mcp.list_tools())}
    assert "kg_export_context" not in core_names
    assert "kg_rank" in core_names


def test_s5_schema_budgets_and_instructions_drift(tmp_path: Path) -> None:
    db_path = tmp_path / "budget.json"
    _seed_fixture(tmp_path)

    for profile, src, max_budget in (
        ("core", True, 10_500),
        ("core", False, 10_500),
        ("full", True, 13_500),
        ("full", False, 13_500),
    ):
        mcp, _ = create_server(
            db_path=db_path,
            workspace_root=tmp_path,
            read_only=True,
            profile=profile,
            source_tools=src,
        )
        total = schema_chars(mcp) + len(mcp.instructions or "")
        assert total <= max_budget, (profile, src, total)
        problems = drift_problems(mcp.instructions or "", tool_params(mcp))
        assert problems == [], (profile, src, problems)
        instr = build_instructions(source_tools=src, profile=profile)
        assert len(instr) <= MAX_INSTRUCTIONS_CHARS


def test_median_result_size_reduction_and_warm_noop_sync(tmp_path: Path) -> None:
    mcp, ctx = _seed_fixture(tmp_path)

    # Compare v0.3.6 compact outputs against v0.3.5 verbose equivalents on the fixture graph:
    # 1. kg_list_schema() vs kg_list_schema(detail=True)
    s_new = len(json.dumps(_call(mcp, "kg_list_schema", {}), separators=(",", ":")))
    s_old = len(json.dumps(_call(mcp, "kg_list_schema", {"detail": True}), separators=(",", ":")))

    # 2. kg_get_node(node_ids=[...]) vs 4x kg_get_node(node_id=...)
    g_new = len(
        json.dumps(
            _call(mcp, "kg_get_node", {"node_ids": ["pkg/a.py", "pkg/b.py", "pkg/c.py", "pkg/d.py"]}),
            separators=(",", ":"),
        )
    )
    g_old = sum(
        len(json.dumps(_call(mcp, "kg_get_node", {"node_id": nid}), separators=(",", ":")))
        for nid in ("pkg/a.py", "pkg/b.py", "pkg/c.py", "pkg/d.py")
    )

    # 3. kg_search_nodes (no description, no degree_scope) vs engine search_nodes(include_description=True)
    q_new = len(
        json.dumps(
            _call(mcp, "kg_search_nodes", {"node_type": "file", "within": "pkg/"}),
            separators=(",", ":"),
        )
    )
    q_old = len(
        json.dumps(
            {
                "ok": True,
                **ctx.graph.search_nodes(
                    node_type="file", within="pkg/", include_description=True
                ),
            },
            separators=(",", ":"),
        )
    )

    reductions = [1.0 - (s_new / s_old), 1.0 - (g_new / g_old), 1.0 - (q_new / q_old)]
    assert statistics.median(reductions) >= 0.30, reductions

    # Acceptance gate #4: warm no-op sync does zero clone and zero save
    sync_python_project(ctx.graph, ctx.storage, tmp_path / "pkg")
    rev_before = ctx.graph.revision
    orig_clone = ctx.graph.clone
    orig_save = ctx.storage.save
    calls = {"clone": 0, "save": 0}

    def count_clone() -> Any:
        calls["clone"] += 1
        return orig_clone()

    def count_save(g: Any) -> Any:
        calls["save"] += 1
        return orig_save(g)

    ctx.graph.clone = count_clone  # type: ignore[method-assign]
    ctx.storage.save = count_save  # type: ignore[method-assign]
    try:
        res = sync_python_project(ctx.graph, ctx.storage, tmp_path / "pkg")
    finally:
        ctx.graph.clone = orig_clone  # type: ignore[method-assign]
        ctx.storage.save = orig_save  # type: ignore[method-assign]

    assert res["changed"] is False
    assert calls == {"clone": 0, "save": 0}
    assert ctx.graph.revision == rev_before
