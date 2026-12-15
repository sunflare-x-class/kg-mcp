"""v0.3.3-a: cycle-fallback traversal parity, neighbor scoping, query precision, self-correction."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
from mcp.server.mcpserver.exceptions import ToolError

from kg_mcp.engine import LayeredKnowledgeGraph
from kg_mcp.models import GraphValidationError, RelationNotFoundError
from kg_mcp.registry import LayerRegistry, relation_suggestion
from kg_mcp.server import create_server
from tests._v033_golden_cases import (
    CYCLE_CASES,
    CYCLE_FREE_CASES,
    build_cycle_free_graph,
    build_cycle_graph,
    canonical,
    case_key,
)

GOLDEN = Path(__file__).parent / "fixtures" / "v032_golden_responses.json"
FB_META = {"managed_by": "ast_sync", "reason": "cycle_fallback", "original_relation": "depends_on"}


def _payload(raw: Any) -> Any:
    structured = getattr(raw, "structuredContent", None)
    if structured is None:
        structured = getattr(raw, "structured_content", None)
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


def _call(mcp: Any, name: str, arguments: dict[str, Any] | None = None) -> Any:
    async def _run() -> Any:
        return _payload(await mcp.call_tool(name, arguments or {}))

    return asyncio.run(_run())


def _server(tmp_path: Path, **kwargs: Any) -> tuple[Any, Any]:
    return create_server(db_path=tmp_path / "g.json", workspace_root=tmp_path, **kwargs)


def _match(result: dict[str, Any], node_id: str) -> dict[str, Any]:
    return next(m for m in result["matches"] if m["id"] == node_id)


# ---------------------------------------------------------------------------
# Synthetic A -> B -> A cycle recorded by kg_sync_python_ast
# ---------------------------------------------------------------------------


@pytest.fixture()
def synced_cycle(tmp_path: Path) -> tuple[Any, Any, str, str]:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "a.py").write_text("import b\n", encoding="utf-8")
    (repo / "b.py").write_text("import a\n", encoding="utf-8")
    mcp, ctx = _server(repo)
    sync = _call(mcp, "kg_sync_python_ast", {"record_cycle_fallbacks": True})
    assert sync["ok"] is True
    fallback = [
        e
        for e in ctx.graph.list_edges()
        if e.relation == "related_to" and e.metadata.get("reason") == "cycle_fallback"
    ]
    assert len(fallback) == 1
    return mcp, ctx, fallback[0].source, fallback[0].target


def test_default_includes_fallback_in_every_traversal(synced_cycle: Any) -> None:
    mcp, ctx, fb_src, fb_tgt = synced_cycle

    search = ctx.graph.search_nodes(relations=["depends_on"], sort_by="in_degree")
    tgt = _match(search, fb_tgt)
    assert tgt["in_degree"] == 1 and tgt["cycle_fallback_in_degree"] == 1
    src = _match(search, fb_src)
    assert src["out_degree"] == 1 and src["cycle_fallback_out_degree"] == 1
    assert "cycle_fallback_in_degree" not in src

    imp = _call(mcp, "kg_importers", {"node_id": fb_tgt, "transitive": True})
    assert fb_src in imp["by_depth"]["1"] and imp["via_cycle_fallback"] == [fb_src]

    imps = _call(mcp, "kg_imports", {"node_id": fb_src, "transitive": True})
    assert imps["by_depth"] == {"1": [fb_tgt]} and imps["via_cycle_fallback"] == [fb_tgt]

    blast = _call(mcp, "kg_analyze_blast_radius", {"node_id": fb_tgt})
    assert blast["direct_impacts"] == [fb_src]
    assert blast["cycle_fallback_edges_used"] == 1

    path = _call(
        mcp, "kg_find_path", {"source": fb_src, "target": fb_tgt, "relations": ["depends_on"]}
    )
    assert path["found"] is True and path["cycle_fallback_edges_used"] == 1
    assert path["paths"][0]["edges"][0]["cycle_fallback"] is True

    node = _call(mcp, "kg_get_node", {"node_id": fb_tgt, "include_edges": "summary"})
    assert node["degree_summary"]["cycle_fallback_by_original_relation"] == {
        "depends_on": {"in": 1, "out": 0}
    }
    # The fallback edge is already counted under related_to; totals are not inflated.
    assert node["degree_summary"]["in"]["related_to"] == 1


def test_include_cycle_fallback_false_reproduces_v032(synced_cycle: Any) -> None:
    mcp, ctx, fb_src, fb_tgt = synced_cycle
    off = {"include_cycle_fallback": False}

    search = ctx.graph.search_nodes(
        relations=["depends_on"], sort_by="in_degree", **off
    )
    tgt = _match(search, fb_tgt)
    assert tgt["in_degree"] == 0 and "cycle_fallback_in_degree" not in tgt

    anc = ctx.graph.get_lineage(fb_tgt, "depends_on", "ancestors", include_cycle_fallback=False)
    assert anc["nodes"] == [] and "via_cycle_fallback" not in anc

    blast = _call(mcp, "kg_analyze_blast_radius", {"node_id": fb_tgt, **off})
    assert blast["total_affected"] == 0 and "cycle_fallback_edges_used" not in blast

    path = _call(
        mcp,
        "kg_find_path",
        {"source": fb_src, "target": fb_tgt, "relations": ["depends_on"], **off},
    )
    assert path["found"] is False
    assert path["cycle_fallback_edges_in_scope"] == 1  # v0.3.2 retry diagnostic kept


def test_no_double_counting_when_related_to_selected(synced_cycle: Any) -> None:
    mcp, ctx, _fb_src, fb_tgt = synced_cycle
    for relations in (None, ["depends_on", "related_to"]):
        args: dict[str, Any] = {"sort_by": "in_degree"}
        if relations is not None:
            args["relations"] = relations
        tgt = _match(ctx.graph.search_nodes(**args), fb_tgt)
        assert tgt["in_degree"] == 1  # counted once, as related_to
        assert "cycle_fallback_in_degree" not in tgt

    path = _call(
        mcp,
        "kg_find_path",
        {"source": _fb_src, "target": fb_tgt, "relations": ["depends_on", "related_to"]},
    )
    assert path["found"] is True and "cycle_fallback_edges_used" not in path
    assert path["paths"][0]["edges"][0]["relation"] == "related_to"


def test_topological_sort_keeps_strict_dag_view(synced_cycle: Any) -> None:
    mcp, _ctx, fb_src, fb_tgt = synced_cycle
    topo = _call(mcp, "kg_topological_sort", {"relation": "depends_on"})
    assert topo["recorded_cycles_detected"] is True
    assert topo["cycle_fallback_edges"] == [
        {"source": fb_src, "target": fb_tgt, "original_relation": "depends_on"}
    ]


def test_fallback_ignored_when_related_to_pack_inactive() -> None:
    graph = LayeredKnowledgeGraph(LayerRegistry(enabled_packs=["structural", "dependency"]))
    graph.add_node("a.py", "file")
    graph.add_node("b.py", "file")
    graph.add_edge("a.py", "b.py", "depends_on")
    # Dormant related_to edge (pack disabled) must never be traversed.
    graph._load_edge(0, {"source": "b.py", "target": "a.py", "relation": "related_to", "metadata": FB_META})
    assert graph.get_ancestors("a.py", "depends_on") == []
    res = graph.search_nodes(relations=["depends_on"], sort_by="in_degree")
    assert all("cycle_fallback_in_degree" not in m for m in res["matches"])


def test_fallback_index_tracks_mutation_and_undo() -> None:
    graph = LayeredKnowledgeGraph()
    for nid in ("a.py", "b.py"):
        graph.add_node(nid, "file")
    graph.add_edge("a.py", "b.py", "depends_on")
    assert graph.get_ancestors("a.py", "depends_on") == []

    edge = graph.add_edge("b.py", "a.py", "related_to", metadata=FB_META)
    assert graph.get_ancestors("a.py", "depends_on") == ["b.py"]

    epoch = graph._edge_epoch
    graph.remove_edge("b.py", "a.py", "related_to")
    assert graph._edge_epoch > epoch
    assert graph.get_ancestors("a.py", "depends_on") == []

    revision = graph.revision
    graph._restore_edge(edge)  # undo path: revision untouched, epoch still advances
    graph.revision = revision
    assert graph.get_ancestors("a.py", "depends_on") == ["b.py"]

    staged = graph.clone()
    staged._unlink_edge("b.py", "a.py", "related_to")
    graph.commit_staged(staged)
    assert graph.get_ancestors("a.py", "depends_on") == []


def test_fallback_index_built_once_per_epoch() -> None:
    graph = LayeredKnowledgeGraph()
    build_cycle_graph(graph)
    index = graph._fallback_index()
    assert set(index) == {"depends_on"}
    for _ in range(3):
        graph.get_ancestors("pkg/__init__.py", "depends_on")
        graph.search_nodes(relations=["depends_on"], sort_by="in_degree")
        graph.analyze_blast_radius("pkg/__init__.py")
        assert graph._fallback_index() is index  # no rebuild while the epoch is unchanged
    graph.add_node("pkg/new.py", "file")  # node-only change: index still valid
    assert graph._fallback_index() is index
    graph.add_edge("pkg/new.py", "pkg/util.py", "depends_on")
    assert graph._fallback_index() is not index


# ---------------------------------------------------------------------------
# Golden byte-identity with v0.3.2 (9157cec)
# ---------------------------------------------------------------------------


def _golden() -> dict[str, dict[str, str]]:
    return json.loads(GOLDEN.read_text(encoding="utf-8"))


#: Self-correcting advisory fields (§A.3 scope_hint, §A.4 direction hint) that v0.3.3 appends,
#: by design, to pre-existing calls. They are always the LAST keys; stripping them must leave the
#: v0.3.2 bytes exactly.
ADVISORY_KEYS = {"kg_search_nodes": "scope_hint", "kg_get_ancestors": "hint", "kg_get_descendants": "hint"}
#: v0.3.4 additive lineage fields (direct = depth-1 nodes, max_depth), also trailing-only.
#: v0.4.0: kg_analyze_blast_radius ends with ``complete`` (added by the tool layer only).
ADDITIVE_KEYS = {
    "kg_get_ancestors": ("direct", "max_depth"),
    "kg_get_descendants": ("direct", "max_depth"),
    "kg_analyze_blast_radius": ("complete",),
}


def _strip_advisory(tool: str, payload: Any) -> tuple[Any, bool]:
    if not isinstance(payload, dict):
        return payload, False
    key = ADVISORY_KEYS.get(tool)
    trailing = [k for k in (*ADDITIVE_KEYS.get(tool, ()), key) if k is not None and k in payload]
    assert list(payload)[len(payload) - len(trailing):] == trailing, (tool, list(payload))
    stripped = {k: v for k, v in payload.items() if k not in trailing}
    return stripped, key is not None and key in payload


def _call_golden(mcp: Any, ctx: Any, tool: str, args: dict[str, Any]) -> Any:
    if tool in ("kg_get_ancestors", "kg_get_descendants"):
        kind = "ancestors" if tool == "kg_get_ancestors" else "descendants"
        inc = args.get("include_cycle_fallback", True)
        lineage = ctx.graph.get_lineage(args["node_id"], args["relation"], kind, include_cycle_fallback=inc)
        nodes = lineage["nodes"]
        if tool == "kg_get_ancestors":
            type_counts: dict[str, int] = {}
            for nid in nodes:
                tval = ctx.graph.get_node(nid).type.value
                type_counts[tval] = type_counts.get(tval, 0) + 1
            payload: dict[str, Any] = {
                "ok": True,
                "node_id": args["node_id"],
                "relation": args["relation"],
                "ancestors": nodes,
                "count": len(nodes),
                "types_summary": dict(sorted(type_counts.items())),
            }
        else:
            payload = {
                "ok": True,
                "node_id": args["node_id"],
                "relation": args["relation"],
                "descendants": nodes,
                "count": len(nodes),
            }
        for key in ("direct", "max_depth", "via_cycle_fallback", "hint"):
            if key in lineage:
                payload[key] = lineage[key]
        return payload
    if tool == "kg_search_nodes":
        call_args = dict(args)
        if "query" in call_args and "query_fields" not in call_args:
            call_args["query_fields"] = "all"
        res = {"ok": True, **ctx.graph.search_nodes(**call_args)}
        for added in ("complete", "omitted", "has_more"):
            res.pop(added, None)
        return res
    if tool == "kg_analyze_blast_radius" and "id_prefix" in args:
        return {"ok": True, **ctx.graph.analyze_blast_radius(**args)}
    return _call(mcp, tool, args)


_NEW_LINEAGE_TOOL = {
    ("kg_get_ancestors", "depends_on"): "kg_importers",
    ("kg_get_descendants", "depends_on"): "kg_imports",
    ("kg_get_ancestors", "inherits_from"): "kg_subclasses",
    ("kg_get_descendants", "inherits_from"): "kg_bases",
}


def _assert_new_lineage_parity(mcp: Any, tool: str, args: dict[str, Any], engine_payload: dict[str, Any]) -> None:
    new_tool = _NEW_LINEAGE_TOOL.get((tool, args.get("relation", "")))
    if new_tool is None:
        return
    list_key = "ancestors" if tool == "kg_get_ancestors" else "descendants"
    trans_res = _call(mcp, new_tool, {"node_id": args["node_id"], "transitive": True})
    trans_ids = [nid for depth_list in trans_res["by_depth"].values() for nid in depth_list]
    assert trans_ids == engine_payload[list_key], (new_tool, args)
    direct_res = _call(mcp, new_tool, {"node_id": args["node_id"], "transitive": False})
    assert direct_res["results"] == engine_payload.get("direct", []), (new_tool, args)


def test_cycle_free_graph_byte_identical_to_v032(tmp_path: Path) -> None:
    golden = _golden()["cycle_free"]
    mcp, ctx = _server(tmp_path)
    build_cycle_free_graph(ctx.graph)
    assert len(golden) == len(CYCLE_FREE_CASES)
    advised = []
    for tool, args in CYCLE_FREE_CASES:
        call_args = {"detail": True} if tool == "kg_list_schema" and not args else args
        raw_payload = _call_golden(mcp, ctx, tool, call_args)
        if tool in ("kg_get_ancestors", "kg_get_descendants"):
            _assert_new_lineage_parity(mcp, tool, args, raw_payload)
        payload, had_advice = _strip_advisory(tool, raw_payload)
        expected_raw = golden[case_key(tool, args)]
        if tool == "kg_search_nodes":
            exp = json.loads(expected_raw)
            exp.pop("degree_scope", None)
            assert canonical(payload) == canonical(exp), (tool, args)
        elif tool == "kg_export_context":
            expected_md = expected_raw.replace(
                "# Context Subgraph: ",
                "# Context Subgraph (ranked and truncated, not exhaustive): ",
                1,
            )
            assert canonical(payload) == expected_md, (tool, args)
        else:
            assert canonical(payload) == expected_raw, (tool, args)
        if had_advice:
            advised.append(tool)
    # No prose advice (scope_hint removed in v0.3.6 S1/S2).
    assert advised == []


def test_cycle_graph_with_fallback_off_byte_identical_to_v032(tmp_path: Path) -> None:
    golden = _golden()["cycle"]
    mcp, ctx = _server(tmp_path)
    build_cycle_graph(ctx.graph)
    assert len(golden) == len(CYCLE_CASES)
    changed = 0
    for tool, args in CYCLE_CASES:
        raw = _call_golden(mcp, ctx, tool, {**args, "include_cycle_fallback": False})
        payload, _had_advice = _strip_advisory(tool, raw)
        expected_raw = golden[case_key(tool, args)]
        if tool == "kg_search_nodes":
            exp = json.loads(expected_raw)
            exp.pop("degree_scope", None)
            assert canonical(payload) == canonical(exp), (tool, args)
        elif tool == "kg_export_context":
            expected_md = expected_raw.replace(
                "# Context Subgraph: ",
                "# Context Subgraph (ranked and truncated, not exhaustive): ",
                1,
            )
            assert canonical(payload) == expected_md, (tool, args)
        else:
            assert canonical(payload) == expected_raw, (tool, args)
        fb_on = _call_golden(mcp, ctx, tool, args)
        if tool in ("kg_get_ancestors", "kg_get_descendants"):
            _assert_new_lineage_parity(mcp, tool, args, fb_on)
        if canonical(fb_on) != canonical(raw):
            changed += 1
    assert changed > 0  # the default really is a behavior change on cycle graphs


# ---------------------------------------------------------------------------
# A.3 neighbor scoping
# ---------------------------------------------------------------------------


def test_scope_prefix_equals_id_and_neighbor_prefix(tmp_path: Path) -> None:
    mcp, ctx = _server(tmp_path)
    build_cycle_graph(ctx.graph)
    base = {"relations": ["depends_on"], "sort_by": "in_degree", "limit": 3}
    within_call = ctx.graph.search_nodes(**base, within="pkg/")
    init = _match(within_call, "pkg/__init__.py")
    # core, util, io + platform (fallback); tests/ and examples/ importers excluded.
    assert init["in_degree"] == 4 and init["cycle_fallback_in_degree"] == 1

    # Engine-level legacy scope_prefix parity
    scoped = ctx.graph.search_nodes(**base, scope_prefix="pkg/")
    explicit = ctx.graph.search_nodes(**base, id_prefix="pkg/", neighbor_prefix="pkg/")
    assert scoped == explicit
    for clash in ({"id_prefix": "tests/"}, {"neighbor_prefix": "pkg/sub/"}):
        with pytest.raises(GraphValidationError, match="scope_prefix"):
            ctx.graph.search_nodes(**base, scope_prefix="pkg/", **clash)


def test_scope_hint_only_when_out_of_scope_neighbors_counted(tmp_path: Path) -> None:
    _mcp, ctx = _server(tmp_path)
    build_cycle_graph(ctx.graph)
    base: dict[str, Any] = {"relations": ["depends_on"], "sort_by": "in_degree", "limit": 1}
    outside = ctx.graph.search_nodes(**base, within="pkg/", count_outside=True)
    assert _match(outside, "pkg/__init__.py")["in_degree"] == 6
    scoped = ctx.graph.search_nodes(**base, within="pkg/", count_outside=False)
    assert _match(scoped, "pkg/__init__.py")["in_degree"] == 4


# ---------------------------------------------------------------------------
# A.5 query precision
# ---------------------------------------------------------------------------


def test_query_fields_name_and_case_sensitivity(tmp_path: Path) -> None:
    mcp, ctx = _server(tmp_path)
    build_cycle_free_graph(ctx.graph)
    base = {"query": "Metadata", "node_type": "class", "within": "pkg/"}
    broad = _call(mcp, "kg_search_nodes", {**base, "query_fields": "all"})
    assert broad["total_matches"] == 2  # Child (description) + ModelMetadata
    name_only = _call(mcp, "kg_search_nodes", base)
    assert [m["id"] for m in name_only["matches"]] == ["pkg/models.py:ModelMetadata"]
    assert name_only["description_only_matches"] == 1
    lower = _call(mcp, "kg_search_nodes", {**base, "query": "metadata", "query_fields": "name"})
    assert lower["total_matches"] == 1
    strict = _call(
        mcp,
        "kg_search_nodes",
        {**base, "query": "metadata", "query_fields": "name", "case_sensitive": True},
    )
    assert strict["total_matches"] == 0
    files = _call(mcp, "kg_search_nodes", {"query": "pkg/", "node_type": "file", "query_fields": "name"})
    assert files["total_matches"] == 5

    with pytest.raises(GraphValidationError, match="query_fields"):
        ctx.graph.search_nodes(query="x", query_fields="id")  # type: ignore[arg-type]

    async def _bad_literal() -> None:
        with pytest.raises(ToolError, match="query_fields"):
            await mcp.call_tool("kg_search_nodes", {"query": "x", "query_fields": "id"})

    asyncio.run(_bad_literal())


# ---------------------------------------------------------------------------
# A.4 self-correcting errors and empty results
# ---------------------------------------------------------------------------


def test_relation_suggestions(tmp_path: Path) -> None:
    mcp, ctx = _server(tmp_path)
    build_cycle_free_graph(ctx.graph)
    sub = _call(
        mcp,
        "kg_add_edge",
        {"source": "pkg/models.py:Base", "target": "pkg/models.py:Base", "relation": "subclass_of"},
    )
    assert sub["error_type"] == "RelationNotFoundError"
    assert "Did you mean 'inherits_from'?" in sub["error"]
    assert "Note: edges point Sub -> Base" in sub["error"]

    imports = _call(
        mcp,
        "kg_add_edge",
        {"source": "pkg/util.py", "target": "pkg/core.py", "relation": "imports"},
    )
    assert "Did you mean 'depends_on'?" in imports["error"] and "Note:" not in imports["error"]

    typo = _call(
        mcp, "kg_analyze_blast_radius", {"node_id": "pkg/util.py", "relations": ["depend_on"]}
    )
    assert "Did you mean 'depends_on'?" in typo["error"]

    excl = _call(
        mcp,
        "kg_find_path",
        {"source": "pkg/io.py", "target": "pkg/core.py", "exclude_relations": ["contains"]},
    )
    assert excl["ok"] is False and "Did you mean 'part_of'?" in excl["error"]
    with pytest.raises(RelationNotFoundError, match="Did you mean 'part_of'"):
        ctx.graph._resolve_selected_relations(None, ["contains"])

    assert relation_suggestion("zzzz", ["depends_on"]) == ""
    assert relation_suggestion("subclass_of", ["depends_on"]) == ""  # alias target inactive
    # Suggestions never remap: the call still fails.
    with pytest.raises(RelationNotFoundError):
        ctx.graph.get_ancestors("pkg/util.py", "imports")


def test_direction_hints_on_empty_traversals(tmp_path: Path) -> None:
    mcp, ctx = _server(tmp_path)
    build_cycle_free_graph(ctx.graph)
    base = "pkg/models.py:Base"
    desc = ctx.graph.get_lineage(base, "inherits_from", "descendants")
    assert desc["nodes"] == []
    assert desc["next_call"] == {"tool": "kg_subclasses", "args": {"node_id": base}}
    leaf = "pkg/models.py:GrandChild"
    anc = ctx.graph.get_lineage(leaf, "inherits_from", "ancestors")
    assert anc["nodes"] == []
    assert anc["next_call"] == {"tool": "kg_bases", "args": {"node_id": leaf}}
    # No hint when both directions are empty, nor when the result is non-empty.
    meta = "pkg/models.py:ModelMetadata"
    for kind in ("ancestors", "descendants"):
        res = ctx.graph.get_lineage(meta, "inherits_from", kind)  # type: ignore[arg-type]
        assert res["nodes"] == [] and "hint" not in res
    full = _call(mcp, "kg_subclasses", {"node_id": base, "transitive": True})
    assert full["count"] == 2 and "hint" not in full
