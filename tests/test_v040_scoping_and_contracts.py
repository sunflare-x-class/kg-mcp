"""v0.4.0-a: lineage ``within`` (filter-after), completeness contracts, schema compaction."""

from __future__ import annotations

import asyncio
import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
from mcp.server.mcpserver.exceptions import ToolError

from kg_mcp.engine import LayeredKnowledgeGraph
from kg_mcp.guidance import MAX_INSTRUCTIONS_CHARS
from kg_mcp.server import create_server
from kg_mcp.tools import SCHEMA_NULLABLE_ENV, _compact_input_schema
from tests._v033_drift import drift_problems, schema_chars, tool_params

FB_META = {"reason": "cycle_fallback", "original_relation": "depends_on"}
LINEAGE_TOOLS = ("kg_importers", "kg_imports", "kg_subclasses", "kg_bases")

#: sha256[:16] of the published ``core`` input schemas; update deliberately with the tool surface.
CORE_SCHEMA_HASH = "3988d1cbb4cd981e"


def _payload(raw: Any) -> Any:
    structured = getattr(raw, "structuredContent", None)
    if structured is None:
        structured = getattr(raw, "structured_content", None)
    if structured is not None:
        if isinstance(structured, dict) and set(structured) == {"result"}:
            return structured["result"]
        return structured
    return json.loads("\n".join(b.text for b in raw.content if getattr(b, "type", None) == "text"))


def _call(mcp: Any, name: str, args: dict[str, Any]) -> dict[str, Any]:
    async def _run() -> Any:
        return _payload(await mcp.call_tool(name, args))

    return asyncio.run(_run())


def _server(tmp_path: Path, **kwargs: Any) -> tuple[Any, Any]:
    return create_server(db_path=tmp_path / "g.json", workspace_root=tmp_path, **kwargs)


def _files(graph: LayeredKnowledgeGraph, edges: list[tuple[str, str]]) -> None:
    for fid in sorted({fid for edge in edges for fid in edge}):
        graph.add_node(fid, "file")
    for src, tgt in edges:
        graph.add_edge(src, tgt, "depends_on")


@pytest.fixture()
def bridged(tmp_path: Path) -> tuple[Any, Any]:
    """pkg/b.py reaches pkg/a.py only through tests/t.py; pkg/c.py imports pkg/a.py directly."""
    mcp, ctx = _server(tmp_path)
    _files(
        ctx.graph,
        [("tests/t.py", "pkg/a.py"), ("pkg/b.py", "tests/t.py"), ("pkg/c.py", "pkg/a.py")],
    )
    return mcp, ctx


# ---------------------------------------------------------------------------
# Lineage within = filter-after
# ---------------------------------------------------------------------------


def test_lineage_within_follows_out_of_scope_bridges(bridged: Any) -> None:
    mcp, _ctx = bridged
    res = _call(
        mcp, "kg_importers", {"node_id": "pkg/a.py", "transitive": True, "within": "pkg/"}
    )
    assert res["by_depth"] == {"1": ["pkg/c.py"], "2": ["pkg/b.py"]}
    assert res["count"] == 2 and res["complete"] is True
    assert res["answer"] == "files that import pkg/a.py in pkg/"
    assert list(res)[-1] == "within" and res["within"] == "pkg/"

    # Blast radius keeps its induced traversal and says so.
    blast = _call(
        mcp,
        "kg_analyze_blast_radius",
        {"node_id": "pkg/a.py", "relations": ["depends_on"], "within": "pkg/"},
    )
    assert blast["direct_impacts"] == ["pkg/c.py"] and blast["total_affected"] == 1
    assert blast["traversal"] == "inside_only"
    assert list(blast)[-2:] == ["complete", "traversal"]


def test_lineage_depth_keys_are_true_hop_distances(tmp_path: Path) -> None:
    mcp, ctx = _server(tmp_path)
    _files(
        ctx.graph,
        [("pkg/one.py", "pkg/a.py"), ("lib/two.py", "pkg/one.py"), ("pkg/three.py", "lib/two.py")],
    )
    res = _call(
        mcp, "kg_importers", {"node_id": "pkg/a.py", "transitive": True, "within": "pkg/"}
    )
    assert res["by_depth"] == {"1": ["pkg/one.py"], "3": ["pkg/three.py"]}
    assert res["count"] == 2


def test_lineage_within_equals_blast_radius_without_bridges(tmp_path: Path) -> None:
    mcp, ctx = _server(tmp_path)
    _files(
        ctx.graph,
        [
            ("pkg/b.py", "pkg/a.py"),
            ("pkg/c.py", "pkg/b.py"),
            ("pkg/d.py", "pkg/a.py"),
            ("tests/t.py", "pkg/c.py"),
        ],
    )
    args = {"node_id": "pkg/a.py", "within": "pkg/"}
    lineage = _call(mcp, "kg_importers", {**args, "transitive": True})
    blast = _call(mcp, "kg_analyze_blast_radius", {**args, "relations": ["depends_on"]})
    assert lineage["count"] == blast["total_affected"] == 3
    assert lineage["by_depth"] == {
        hop: [item["id"] for item in items] for hop, items in blast["affected_by_hop"].items()
    }


def test_sub_package_scope_diverges_from_induced_traversal(tmp_path: Path) -> None:
    """Miniature of a large repo: sub-package files reach the hub only via sibling packages."""
    mcp, ctx = _server(tmp_path)
    edges = [("pkg/core.py", "pkg/hub.py"), ("pkg/sub/near.py", "pkg/hub.py")]
    edges += [(f"pkg/sub/far{i}.py", "pkg/core.py") for i in range(4)]
    _files(ctx.graph, edges)
    args = {"node_id": "pkg/hub.py", "within": "pkg/sub/"}
    assert _call(mcp, "kg_importers", {**args, "transitive": True})["count"] == 5
    assert (
        _call(mcp, "kg_analyze_blast_radius", {**args, "relations": ["depends_on"]})[
            "total_affected"
        ]
        == 1
    )


def test_seed_may_lie_outside_within(bridged: Any) -> None:
    mcp, _ctx = bridged
    direct = _call(mcp, "kg_importers", {"node_id": "tests/t.py", "within": "pkg/"})
    assert direct["results"] == ["pkg/b.py"] and direct["count"] == 1
    down = _call(
        mcp, "kg_imports", {"node_id": "pkg/b.py", "within": "tests/", "transitive": True}
    )
    assert down["by_depth"] == {"1": ["tests/t.py"]}


def test_empty_scope_is_not_reported_as_wrong_direction(bridged: Any) -> None:
    mcp, _ctx = bridged
    res = _call(mcp, "kg_importers", {"node_id": "pkg/a.py", "within": "docs/"})
    assert res["count"] == 0 and res["results"] == [] and res["total_all_depths"] == 0
    assert "next_call" not in res  # importers exist, just not under docs/
    none = _call(mcp, "kg_importers", {"node_id": "pkg/b.py", "within": "pkg/"})
    assert none["next_call"] == {"tool": "kg_imports", "args": {"node_id": "pkg/b.py"}}


def test_batch_each_and_all_use_filtered_sets(bridged: Any) -> None:
    mcp, ctx = bridged
    ctx.graph.add_edge("pkg/b.py", "pkg/c.py", "depends_on")
    ctx.graph.add_node("ext/x.py", "file")
    ctx.graph.add_edge("pkg/b.py", "ext/x.py", "depends_on")
    ctx.graph.add_edge("tests/t.py", "ext/x.py", "depends_on")

    ids = ["pkg/a.py", "ext/x.py"]  # one seed outside the scope
    unscoped = _call(mcp, "kg_importers", {"node_ids": ids, "combine": "all", "transitive": True})
    assert unscoped["results"] == ["pkg/b.py", "tests/t.py"]
    scoped = _call(
        mcp,
        "kg_importers",
        {"node_ids": ids, "combine": "all", "transitive": True, "within": "pkg/"},
    )
    assert scoped["results"] == ["pkg/b.py"] and scoped["count"] == 1
    assert scoped["within"] == "pkg/" and scoped["answer"].endswith(" in pkg/")

    each = _call(mcp, "kg_importers", {"node_ids": ids, "within": "pkg/"})
    assert [item["results"] for item in each["results"]] == [["pkg/c.py"], ["pkg/b.py"]]
    assert each["within"] == "pkg/"


def test_class_lineage_within(tmp_path: Path) -> None:
    mcp, ctx = _server(tmp_path)
    for cid in ("pkg/a.py:Base", "lib/m.py:Mid", "pkg/b.py:Leaf", "pkg/b.py:Kid"):
        ctx.graph.add_node(cid, "class")
    ctx.graph.add_edge("lib/m.py:Mid", "pkg/a.py:Base", "inherits_from")
    ctx.graph.add_edge("pkg/b.py:Leaf", "lib/m.py:Mid", "inherits_from")
    ctx.graph.add_edge("pkg/b.py:Kid", "pkg/a.py:Base", "inherits_from")
    subs = _call(
        mcp, "kg_subclasses", {"node_id": "pkg/a.py:Base", "transitive": True, "within": "pkg/"}
    )
    assert subs["by_depth"] == {"1": ["pkg/b.py:Kid"], "2": ["pkg/b.py:Leaf"]}
    bases = _call(mcp, "kg_bases", {"node_id": "pkg/b.py:Leaf", "within": "pkg/"})
    assert bases["results"] == [] and "next_call" not in bases


def test_rank_count_equals_scoped_importers_including_fallback(tmp_path: Path) -> None:
    mcp, ctx = _server(tmp_path)
    _files(
        ctx.graph,
        [("pkg/b.py", "pkg/a.py"), ("pkg/c.py", "pkg/b.py"), ("tests/t.py", "pkg/c.py"),
         ("tests/u.py", "pkg/a.py")],
    )
    # Recorded cycle-closing imports, one inside and one outside the scope.
    ctx.graph.add_edge("pkg/b.py", "pkg/c.py", "related_to", metadata=FB_META)
    ctx.graph.add_edge("pkg/c.py", "tests/t.py", "related_to", metadata=FB_META)

    for scope in ("pkg/", "tests/"):
        rows = _call(mcp, "kg_rank", {"by": "importers", "within": scope, "top": 50})["results"]
        assert rows
        for row in rows:
            direct = _call(mcp, "kg_importers", {"node_id": row["id"], "within": scope})
            assert direct["count"] == row["n"] == len(direct["results"]), row

    scoped = _call(mcp, "kg_importers", {"node_id": "pkg/c.py", "within": "pkg/"})
    assert scoped["results"] == scoped["via_cycle_fallback"] == ["pkg/b.py"]
    outside = _call(mcp, "kg_importers", {"node_id": "pkg/c.py", "within": "tests/"})
    assert outside["results"] == ["tests/t.py"] and "via_cycle_fallback" not in outside
    deep = _call(
        mcp, "kg_importers", {"node_id": "tests/t.py", "within": "pkg/", "transitive": True}
    )
    flat = {nid for ids in deep["by_depth"].values() for nid in ids}
    assert set(deep["via_cycle_fallback"]) <= flat == {"pkg/c.py", "pkg/b.py"}


# ---------------------------------------------------------------------------
# Directory-style scope correction
# ---------------------------------------------------------------------------


def test_directory_scope_without_slash_is_corrected_everywhere(tmp_path: Path) -> None:
    mcp, ctx = _server(tmp_path)
    _files(
        ctx.graph,
        [("pkg/b.py", "pkg/a.py"), ("pkg_utils/x.py", "pkg/a.py"), ("pkg_utils/y.py", "pkg/b.py")],
    )
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg_utils").mkdir()
    (tmp_path / "pkg" / "b.py").write_text("def f():\n    return 1\n", encoding="utf-8")
    (tmp_path / "pkg_utils" / "x.py").write_text("def f():\n    return 2\n", encoding="utf-8")
    fixed = ["within 'pkg' → 'pkg/'"]

    imp = _call(mcp, "kg_importers", {"node_id": "pkg/a.py", "within": "pkg"})
    assert imp["results"] == ["pkg/b.py"] and imp["within"] == "pkg/"
    rank = _call(mcp, "kg_rank", {"by": "importers", "within": "pkg"})
    assert {row["id"] for row in rank["results"]} == {"pkg/a.py", "pkg/b.py"}
    blast = _call(mcp, "kg_analyze_blast_radius", {"node_id": "pkg/a.py", "within": "pkg"})
    assert blast["total_affected"] == 1 and blast["id_prefix"] == "pkg/"
    search = _call(mcp, "kg_search_nodes", {"node_type": "file", "within": "pkg"})
    assert search["total_matches"] == 2
    symbol = _call(mcp, "kg_read_symbol", {"symbol": "f", "within": "pkg"})
    assert symbol["file"] == "pkg/b.py"
    for res in (imp, rank, blast, search, symbol):
        assert res["input_corrections"] == fixed

    for raw in ("pkg/", "pkg/b.py", "pkg_ut"):  # explicit dir, file, and true partial prefix
        assert "input_corrections" not in _call(
            mcp, "kg_search_nodes", {"node_type": "file", "within": raw}
        )


# ---------------------------------------------------------------------------
# Completeness contracts
# ---------------------------------------------------------------------------


def test_rank_contract(tmp_path: Path) -> None:
    mcp, ctx = _server(tmp_path, max_response_chars=4_000)
    _files(ctx.graph, [(f"pkg/{'m' * 40}{i:03d}.py", "pkg/hub.py") for i in range(150)])

    top = _call(mcp, "kg_rank", {"by": "imports", "top": 3})
    assert top["count"] == 3 and top["complete"] is True and top["has_more"] is True
    cut = _call(mcp, "kg_rank", {"by": "imports", "top": 3, "at_least": 1})
    assert cut["complete"] is False and cut["has_more"] is True
    whole = _call(mcp, "kg_rank", {"by": "importers", "at_least": 1})
    assert whole["complete"] is True and whole["has_more"] is False
    trimmed = _call(mcp, "kg_rank", {"by": "imports", "top": 150})
    assert trimmed["truncated"] is True and trimmed["complete"] is False


def test_blast_radius_complete_tracks_max_hops(bridged: Any) -> None:
    mcp, _ctx = bridged
    full = _call(mcp, "kg_analyze_blast_radius", {"node_id": "pkg/a.py"})
    assert full["complete"] is True and "traversal" not in full
    capped = _call(mcp, "kg_analyze_blast_radius", {"node_id": "pkg/a.py", "max_hops": 1})
    assert capped["max_hops_reached"] is True and capped["complete"] is False
    enough = _call(mcp, "kg_analyze_blast_radius", {"node_id": "pkg/a.py", "max_hops": 5})
    assert enough["complete"] is True


@pytest.mark.parametrize(
    ("tool", "args"),
    [
        ("kg_importers", {"node_id": "pkg/a.py", "offset": 1}),
        ("kg_rank", {"by": "importers", "summary_only": True}),
        ("kg_importers", {"node_id": "pkg/a.py", "id_prefix": "pkg/"}),
    ],
)
def test_unsupported_names_are_errors_not_unfiltered_answers(
    bridged: Any, tool: str, args: dict[str, Any]
) -> None:
    mcp, _ctx = bridged
    with pytest.raises(ToolError, match="Unknown argument"):
        _call(mcp, tool, args)


# ---------------------------------------------------------------------------
# Published-schema compaction
# ---------------------------------------------------------------------------


def _walk(schema: Any) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    if isinstance(schema, dict):
        found.append(schema)
        for key, value in schema.items():
            children = value.values() if key == "properties" else [value]
            for child in children:
                found.extend(_walk(child))
    elif isinstance(schema, list):
        for value in schema:
            found.extend(_walk(value))
    return found


@pytest.mark.parametrize("nullable", ["", "array"])
def test_published_schemas_are_compact_and_validation_is_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, nullable: str
) -> None:
    monkeypatch.setenv(SCHEMA_NULLABLE_ENV, nullable)
    mcp, _ctx = _server(tmp_path)
    optional_checked = 0
    for info in mcp._tool_manager.list_tools():
        schema = info.parameters
        required = set(schema.get("required", ()))
        for node in _walk(schema):
            assert "maxLength" not in node and "minLength" not in node, info.name
            assert not ("default" in node and node["default"] is None), info.name
            if nullable == "array":
                assert {"type": "null"} not in node.get("anyOf", []), info.name
        model = info.fn_metadata.arg_model
        filler = {name: _minimal(schema["properties"][name]) for name in required}
        assert model.model_validate(filler) is not None
        for name, prop in schema["properties"].items():
            types = prop.get("type")
            accepts_null = {"type": "null"} in prop.get("anyOf", []) or (
                isinstance(types, list) and "null" in types
            )
            if name in required or not accepts_null:
                continue
            assert getattr(model.model_validate({**filler, name: None}), name) is None
            optional_checked += 1
    assert optional_checked >= 30


def _minimal(prop: dict[str, Any]) -> Any:
    return {"string": "x", "integer": 1, "boolean": True, "array": [], "object": {}}[prop["type"]]


def test_compaction_keeps_parameters_named_like_keywords() -> None:
    schema = {
        "properties": {
            "maxLength": {"type": "integer", "default": None},
            "kept": {"type": "string", "default": None, "maxLength": 3},
            "tags": {"anyOf": [{"type": "array", "items": {"type": "string", "minLength": 1}},
                               {"type": "null"}], "default": None},
        },
        "required": ["kept"],
        "type": "object",
    }
    _compact_input_schema(schema, nullable_array=True)
    assert schema == {
        "properties": {
            "maxLength": {"type": "integer"},
            "kept": {"type": "string", "default": None},
            "tags": {"type": ["array", "null"], "items": {"type": "string"}},
        },
        "required": ["kept"],
        "type": "object",
    }


def test_nullable_array_is_opt_in(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(SCHEMA_NULLABLE_ENV, raising=False)
    default_mcp, _ = _server(tmp_path, profile="core")
    assert any(
        "anyOf" in node
        for info in default_mcp._tool_manager.list_tools()
        for node in _walk(info.parameters)
    )
    monkeypatch.setenv(SCHEMA_NULLABLE_ENV, "array")
    array_mcp, ctx = _server(tmp_path, profile="core")
    assert schema_chars(array_mcp) < schema_chars(default_mcp)
    ctx.graph.add_node("pkg/a.py", "file")
    res = _call(array_mcp, "kg_importers", {"node_id": "pkg/a.py", "within": None})
    assert res["ok"] is True and "within" not in res


def test_core_schema_hash_and_budget(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(SCHEMA_NULLABLE_ENV, raising=False)
    mcp, _ctx = _server(tmp_path, profile="core")
    tools = asyncio.run(mcp.list_tools())
    published = json.dumps({t.name: t.input_schema for t in tools}, sort_keys=True)
    assert hashlib.sha256(published.encode()).hexdigest()[:16] == CORE_SCHEMA_HASH
    instructions = mcp.instructions or ""
    assert schema_chars(mcp) + len(instructions) <= 9_800
    assert len(instructions) <= MAX_INSTRUCTIONS_CHARS
    params = tool_params(mcp)
    assert drift_problems(instructions, params) == []
    assert all("within" in params[name] for name in LINEAGE_TOOLS)
