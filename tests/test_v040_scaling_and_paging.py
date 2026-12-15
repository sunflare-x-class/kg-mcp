"""v0.4.0-b: rollups, summary_only, offset paging, trim order, executable next_call."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from kg_mcp.ast_sync import sync_python_project
from kg_mcp.engine import LayeredKnowledgeGraph
from kg_mcp.models import GraphValidationError
from kg_mcp.server import create_server
from kg_mcp.tools._budget import payload_size
from tests._v040_helpers import REPOS_DIR, add_files, call, follow, server

HUB = "src/app/core/hub.py"
CORE_CAP = 12_000


def _hub_edges() -> list[tuple[str, str]]:
    """2,500 dependents of HUB: 1,000 at hop 1 (widgets 600, css 400) and 1,500 at hop 2 (tests)."""
    edges = [(f"src/app/widgets/w{i:04d}.py", HUB) for i in range(600)]
    edges += [(f"src/app/css/c{i:04d}.py", HUB) for i in range(400)]
    edges += [(f"tests/unit/t{i:04d}.py", f"src/app/css/c{i % 400:04d}.py") for i in range(1500)]
    return edges


@pytest.fixture(scope="module")
def hub(tmp_path_factory: pytest.TempPathFactory) -> tuple[Any, Any]:
    mcp, ctx = server(tmp_path_factory.mktemp("hub"), profile="core")
    add_files(ctx.graph, _hub_edges())
    assert ctx.max_response_chars == CORE_CAP
    return mcp, ctx


# ---------------------------------------------------------------------------
# Buckets and rollups
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("node_id", "depth", "base", "expected"),
    [
        ("src/app/widgets/a.py", 1, "", "src/app/"),
        ("src/app/widgets/a.py", 2, "", "src/app/widgets/"),
        ("src/app/widgets/a.py:Cls", 9, "", "src/app/widgets/"),
        ("src/setup.py", 2, "", "src/"),
        ("lib/rich/a.py", 1, "", "lib/rich/"),
        ("docs/examples/x/a.py", 2, "", "docs/examples/"),
        ("setup.py", 2, "", "."),
        ("src/app/widgets/deep/a.py", 1, "src/app/", "src/app/widgets/"),
        ("src/app/main.py", 1, "src/app/", "src/app/"),
        ("src/app/widgets/a.py", 1, "src/app/wid", "src/app/widgets/"),
    ],
)
def test_package_bucket(node_id: str, depth: int, base: str, expected: str) -> None:
    assert LayeredKnowledgeGraph._package_bucket(node_id, depth, base) == expected


def test_counts_by_package_order_tail_and_non_files(tmp_path: Path) -> None:
    graph = LayeredKnowledgeGraph()
    ids = [f"p{i:02d}/a.py" for i in range(30)] + ["p05/b.py", "p05/c.py", "p09/b.py"]
    for nid in ids:
        graph.add_node(nid, "file")
    graph.add_node("REQ-1", "requirement")
    graph.add_node("Bare", "class")
    counts = graph._counts_by_package([*ids, "REQ-1", "Bare"], 2, max_buckets=4)
    assert list(counts.items()) == [
        ("p05/", 3), ("p09/", 2), ("(class)", 1), ("(requirement)", 1), ("_other", 28),
    ]
    assert sum(counts.values()) == len(ids) + 2


def test_hub_blast_radius_keeps_exact_counts_and_nearest_hops(hub: Any) -> None:
    mcp, _ctx = hub
    res = call(mcp, "kg_analyze_blast_radius", {"node_id": HUB})
    assert payload_size(res) <= CORE_CAP
    assert res["truncated"] is True and res["complete"] is False
    assert res["total_affected"] == 2500
    assert res["counts_by_hop"] == {"1": 1000, "2": 1500}
    assert res["counts_by_package"] == {
        "tests/unit/": 1500, "src/app/widgets/": 600, "src/app/css/": 400,
    }
    assert len(res["affected_by_hop"]["1"]) > 50 and "2" not in res["affected_by_hop"]
    assert "direct_impacts" not in res and "transitive_impacts" not in res  # never shown as []


def test_rollups_count_below_within(hub: Any) -> None:
    mcp, _ctx = hub
    res = call(mcp, "kg_analyze_blast_radius", {"node_id": HUB, "within": "src/app/"})
    assert res["total_affected"] == 1000 and res["traversal"] == "inside_only"
    assert res["counts_by_package"] == {"src/app/widgets/": 600, "src/app/css/": 400}


def test_summary_only_is_small_and_list_free(hub: Any, tmp_path: Path) -> None:
    mcp, _ctx = hub
    res = call(mcp, "kg_analyze_blast_radius", {"node_id": HUB, "summary_only": True})
    assert payload_size(res) < 1_000
    for key in ("direct_impacts", "transitive_impacts", "affected_by_hop", "affected_nodes"):
        assert key not in res
    assert res["total_affected"] == 2500 and res["counts_by_hop"] == {"1": 1000, "2": 1500}
    assert res["complete"] is True and "truncated" not in res and "next_call" not in res

    small_mcp, ctx = server(tmp_path)
    add_files(ctx.graph, [("b.py", "a.py"), ("c.py", "b.py")])
    small = call(small_mcp, "kg_analyze_blast_radius", {"node_id": "a.py", "summary_only": True})
    assert small["counts_by_hop"] == {"1": 1, "2": 1} and small["counts_by_package"] == {".": 2}


def test_rollup_keys_absent_for_small_results(tmp_path: Path) -> None:
    mcp, ctx = server(tmp_path)
    add_files(ctx.graph, [(f"pkg/m{i:02d}.py", "pkg/hub.py") for i in range(25)])
    blast = call(mcp, "kg_analyze_blast_radius", {"node_id": "pkg/hub.py"})
    lineage = call(mcp, "kg_importers", {"node_id": "pkg/hub.py", "transitive": True})
    assert blast["total_affected"] == lineage["count"] == 25
    assert "counts_by_package" not in blast and "counts_by_hop" not in blast
    assert "counts_by_package" not in lineage and lineage["counts_by_depth"] == {"1": 25}

    ctx.graph.add_node("pkg/m25.py", "file")
    ctx.graph.add_edge("pkg/m25.py", "pkg/hub.py", "depends_on")
    blast = call(mcp, "kg_analyze_blast_radius", {"node_id": "pkg/hub.py"})
    lineage = call(mcp, "kg_importers", {"node_id": "pkg/hub.py", "transitive": True})
    assert blast["counts_by_package"] == lineage["counts_by_package"] == {"pkg/": 26}
    # The engine default stays rollup-free for library callers.
    assert "counts_by_hop" not in ctx.graph.analyze_blast_radius("pkg/hub.py")
    direct = call(mcp, "kg_importers", {"node_id": "pkg/hub.py"})
    assert "counts_by_depth" not in direct


# ---------------------------------------------------------------------------
# Paging
# ---------------------------------------------------------------------------


def _walk(mcp: Any, tool: str, args: dict[str, Any], field: str) -> tuple[list[str], int]:
    """Follow next_call to the end; return every ID seen and the number of calls."""
    res = call(mcp, tool, args)
    seen = [item["id"] for item in res[field]]
    calls = 1
    while "next_call" in res:
        assert res["has_more"] is True
        assert res["next_call"]["tool"] == tool
        res = follow(mcp, res)
        seen += [item["id"] for item in res[field]]
        calls += 1
        assert calls < 200
    assert res["has_more"] is False
    return seen, calls


def test_search_pages_cover_everything_once(hub: Any) -> None:
    mcp, _ctx = hub
    args = {"node_type": "file", "within": "src/app/css/", "limit": 70}
    seen, calls = _walk(mcp, "kg_search_nodes", args, "matches")
    assert seen == [f"src/app/css/c{i:04d}.py" for i in range(400)]
    assert calls >= 6

    # Pages larger than the budget are trimmed; next_call resumes at the first missing item.
    trimmed = call(mcp, "kg_search_nodes", {**args, "limit": 200})
    assert trimmed["truncated"] is True and trimmed["has_more"] is True
    assert trimmed["next_call"]["args"]["offset"] == len(trimmed["matches"])
    assert _walk(mcp, "kg_search_nodes", {**args, "limit": 200}, "matches")[0] == seen


def test_rank_pages_cover_everything_once(hub: Any) -> None:
    mcp, ctx = hub
    seen, _calls = _walk(mcp, "kg_rank", {"by": "importers", "at_least": 1, "top": 60}, "results")
    expected = ctx.graph.rank_nodes("importers", at_least=1, top=10_000)
    assert seen == [row["id"] for row in expected["results"]] and len(seen) == 401

    # A finished top-K answer does not invite further calls; offset still works when asked for.
    first = call(mcp, "kg_rank", {"by": "importers"})
    assert first["complete"] is True and first["has_more"] is True and "next_call" not in first
    second = call(mcp, "kg_rank", {"by": "importers", "offset": 10})
    assert second["offset"] == 10
    assert [*first["results"], *second["results"]] == expected["results"][:20]


def test_trimmed_top_k_resumes_within_the_requested_k(hub: Any, tmp_path: Path) -> None:
    mcp, ctx = server(tmp_path, max_response_chars=4_000)
    add_files(ctx.graph, [(f"pkg/{'x' * 40}{i:03d}.py", "pkg/hub.py") for i in range(160)])
    res = call(mcp, "kg_rank", {"by": "imports", "top": 120})
    assert res["truncated"] is True
    kept = len(res["results"])
    assert res["next_call"]["args"] == {"by": "imports", "top": 120 - kept, "offset": kept}
    rows = list(res["results"])
    while len(rows) < 120:
        res = follow(mcp, res)
        rows += res["results"]
    assert rows == ctx.graph.rank_nodes("imports", top=120)["results"]
    assert res["complete"] is True and "next_call" not in res  # stops at K


def test_trimmed_set_pages_keep_their_size(tmp_path: Path) -> None:
    """A trimmed at_least page must not shrink the pages after it to its leftover."""
    mcp, ctx = server(tmp_path, max_response_chars=4_000)
    add_files(ctx.graph, [(f"pkg/{'x' * 40}{i:03d}.py", "pkg/hub.py") for i in range(600)])
    args = {"by": "imports", "at_least": 1, "top": 60}
    kept = len(call(mcp, "kg_rank", args)["results"])
    assert kept < 60
    seen, calls = _walk(mcp, "kg_rank", args, "results")
    assert len(seen) == len(set(seen)) == 600 and calls <= 600 // kept + 2


def test_package_keys_match_their_scope(tmp_path: Path) -> None:
    """A counts_by_package key ending in '/' equals the count of the same query scoped to it."""
    mcp, ctx = server(tmp_path)
    files = [f"tests/t{i}.py" for i in range(20)] + [f"tests/ui/t{i}.py" for i in range(9)]
    files += [f"docs/d{i}.py" for i in range(5)]
    add_files(ctx.graph, [(fid, "src/app/hub.py") for fid in files])
    args = {"node_id": "src/app/hub.py", "transitive": True}
    counts = call(mcp, "kg_importers", args)["counts_by_package"]
    assert counts == {"tests/*": 20, "tests/ui/": 9, "docs/": 5}
    for key in ("tests/ui/", "docs/"):
        assert call(mcp, "kg_importers", {**args, "within": key})["count"] == counts[key]


def test_next_call_carries_the_corrected_scope(hub: Any) -> None:
    mcp, _ctx = hub
    first = call(
        mcp, "kg_rank", {"by": "importers", "within": "src/app", "at_least": 0, "top": 2}
    )
    assert first["input_corrections"]
    assert first["next_call"]["args"]["within"] == "src/app/"
    assert "input_corrections" not in follow(mcp, first)


def test_offset_edges(tmp_path: Path) -> None:
    mcp, ctx = server(tmp_path)
    add_files(ctx.graph, [("b.py", "a.py"), ("c.py", "a.py")])
    beyond = call(mcp, "kg_search_nodes", {"node_type": "file", "offset": 9})
    assert beyond["matches"] == [] and beyond["total_matches"] == 3
    assert beyond["offset"] == 9 and beyond["has_more"] is False and "next_call" not in beyond
    last = call(mcp, "kg_search_nodes", {"node_type": "file", "limit": 2, "offset": "2"})
    assert [m["id"] for m in last["matches"]] == ["c.py"] and last["complete"] is True
    whole = call(mcp, "kg_rank", {"by": "importers"})
    assert "offset" not in whole and "next_call" not in whole
    for bad in (-1, True, 1.5):
        with pytest.raises(GraphValidationError):
            ctx.graph.search_nodes(offset=bad)  # type: ignore[arg-type]
        with pytest.raises(GraphValidationError):
            ctx.graph.rank_nodes("importers", offset=bad)  # type: ignore[arg-type]


def test_class_rows_omit_redundant_parent(tmp_path: Path) -> None:
    mcp, ctx = server(tmp_path)
    ctx.graph.add_node("pkg/a.py", "file")
    ctx.graph.add_node("pkg/a.py:A", "class")
    ctx.graph.add_edge("pkg/a.py:A", "pkg/a.py", "part_of")
    ctx.graph.add_node("Bare", "class")
    ctx.graph.add_edge("Bare", "pkg/a.py", "part_of")
    rows = {m["id"]: m for m in call(mcp, "kg_search_nodes", {"node_type": "class"})["matches"]}
    assert "parent_id" not in rows["pkg/a.py:A"]
    assert rows["Bare"]["parent_id"] == "pkg/a.py"
    every = {m["id"]: m for m in call(mcp, "kg_search_nodes", {})["matches"]}
    assert every["pkg/a.py:A"]["parent_id"] == "pkg/a.py"


# ---------------------------------------------------------------------------
# next_call on trimmed traversals
# ---------------------------------------------------------------------------


def test_blast_next_call_never_changes_the_numbers(hub: Any) -> None:
    mcp, _ctx = hub
    # Mixed relations: only the complete counts are a safe continuation.
    default = call(mcp, "kg_analyze_blast_radius", {"node_id": HUB})
    assert default["next_call"] == {
        "tool": "kg_analyze_blast_radius", "args": {"node_id": HUB, "summary_only": True},
    }
    assert follow(mcp, default)["counts_by_package"] == default["counts_by_package"]

    # Import-only: the lineage tool lists exactly the bucket that was counted.
    imports = call(mcp, "kg_analyze_blast_radius", {"node_id": HUB, "relations": ["depends_on"]})
    assert imports["next_call"] == {
        "tool": "kg_importers",
        "args": {"node_id": HUB, "transitive": True, "within": "tests/unit/"},
    }
    assert follow(mcp, imports)["count"] == imports["counts_by_package"]["tests/unit/"] == 1500

    scoped = call(
        mcp,
        "kg_analyze_blast_radius",
        {"node_id": HUB, "relations": ["depends_on"], "within": "src/app/", "compact": False},
    )
    assert scoped["truncated"] is True
    assert scoped["next_call"]["args"] == {
        "node_id": HUB, "relations": ["depends_on"], "within": "src/app/", "summary_only": True,
    }
    assert follow(mcp, scoped)["total_affected"] == scoped["total_affected"] == 1000


def test_trimming_only_repeated_lists_stays_complete(tmp_path: Path) -> None:
    mcp, ctx = server(tmp_path, max_response_chars=4_000)
    add_files(ctx.graph, [(f"pkg/{'m' * 20}{i:02d}.py", "pkg/hub.py") for i in range(40)])
    res = call(mcp, "kg_analyze_blast_radius", {"node_id": "pkg/hub.py"})
    assert res["truncation"]["omitted"] == {"direct_impacts": 40}
    assert "direct_impacts" not in res and res["transitive_impacts"] == []  # truly none
    assert len(res["affected_by_hop"]["1"]) == res["total_affected"] == 40
    assert res["complete"] is True and "next_call" not in res
    assert "affected_by_hop" in res["truncation"]["hint"]


def test_lineage_next_call_narrows_until_it_fits(tmp_path: Path) -> None:
    mcp, ctx = server(tmp_path, max_response_chars=4_000)
    edges = [(f"src/app/ui/{d}/{'m' * 20}{i:02d}.py", HUB) for d in "abcdef" for i in range(40)]
    add_files(ctx.graph, edges)
    for transitive in (False, True):
        res = call(mcp, "kg_importers", {"node_id": HUB, "transitive": transitive})
        assert res["truncated"] is True and res["count"] == 240
        # Everything is below src/app/ui/, so the scope goes one level deeper at once.
        assert res["next_call"]["args"]["within"] == "src/app/ui/a/"
        assert res["next_call"]["args"].get("transitive", False) is transitive
        narrowed = follow(mcp, res)
        assert narrowed["count"] == 40 and "truncated" not in narrowed

    (tmp_path / "flat").mkdir()
    flat_mcp, flat_ctx = server(tmp_path / "flat", max_response_chars=4_000)
    add_files(flat_ctx.graph, [(f"pkg/{'m' * 40}{i:03d}.py", "pkg/hub.py") for i in range(150)])
    flat = call(flat_mcp, "kg_importers", {"node_id": "pkg/hub.py"})
    assert flat["truncated"] is True and "next_call" not in flat  # nothing narrower exists


def test_batch_next_call_resumes_with_the_omitted_nodes(tmp_path: Path) -> None:
    mcp, ctx = server(tmp_path, max_response_chars=4_000)
    hubs = [f"pkg/h{i}.py" for i in range(6)]
    add_files(
        ctx.graph, [(f"lib/{'u' * 30}{i:02d}.py", hub_id) for hub_id in hubs for i in range(25)]
    )
    res = call(mcp, "kg_importers", {"node_ids": hubs})
    seen = [item["node_id"] for item in res["results"]]
    assert res["truncated"] is True and 0 < len(seen) < 6
    while "next_call" in res:
        res = follow(mcp, res)
        seen += [item["node_id"] for item in res["results"]]
    assert seen == hubs

    add_files(ctx.graph, [(f"big/{'u' * 30}{i:03d}.py", "pkg/h0.py") for i in range(200)])
    oversized = call(mcp, "kg_importers", {"node_ids": hubs[:2]})
    assert oversized["results"] == []
    assert oversized["next_call"]["args"] == {"node_id": "pkg/h0.py"}
    assert follow(mcp, oversized)["results"]


def test_next_call_is_included_in_the_budget(hub: Any) -> None:
    mcp, _ctx = hub
    for tool, args in (
        ("kg_search_nodes", {"node_type": "file", "limit": 200}),
        ("kg_rank", {"by": "imports", "at_least": 0, "top": 200}),
        ("kg_importers", {"node_id": HUB, "transitive": True}),
        ("kg_analyze_blast_radius", {"node_id": HUB, "relations": ["depends_on"]}),
    ):
        res = call(mcp, tool, args)
        assert "next_call" in res, tool
        assert payload_size(res) <= CORE_CAP, tool
        follow(mcp, res)


@pytest.mark.skipif(not (REPOS_DIR / "fastapi").is_dir(), reason="benchmarks/repos not present")
def test_fastapi_hub_keeps_hops_and_counts_under_core_budget(tmp_path: Path) -> None:
    mcp, ctx = create_server(
        db_path=tmp_path / "f.json", workspace_root=REPOS_DIR / "fastapi", max_response_chars=12_000
    )
    sync_python_project(ctx.graph, ctx.storage, REPOS_DIR / "fastapi")
    top = ctx.graph.rank_nodes("importers", top=5)["results"]
    for row in top:
        res = call(mcp, "kg_analyze_blast_radius", {"node_id": row["id"]})
        assert payload_size(res) <= 12_000
        assert res["affected_by_hop"]["1"]
        assert sum(res["counts_by_hop"].values()) == res["total_affected"]
        assert sum(res["counts_by_package"].values()) == res["total_affected"]
        if "next_call" in res:
            follow(mcp, res)
