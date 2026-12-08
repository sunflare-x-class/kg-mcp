"""Layer 2: replay the exact v0.3.2 tool-call arguments of failing benchmark runs.

Skipped unless ``KG_MCP_BENCH_GRAPH`` points to the archived DeepInfer graph
(``resources/benchmarks_data/deepinfer_live_agents/v0.3.2_opensource_vastai/deepinfer_graph.json``,
git-ignored). It proves the
server now returns the corrective signal each failing run lacked, not that a model uses it.
The graph is copied into ``tmp_path`` so the archive is never written.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Any

import pytest

from kg_mcp.server import create_server

BENCH_SHA256 = "a3ae79753115e8aea91f42551a1b9b41100cf5eff44abc4dfa8b41cd794dfdcf"
INIT = "deepinfer/__init__.py"
INPUT_METADATA = "deepinfer/model_executor/input_metadata/input_metadata.py:InputMetadata"

_BENCH = os.environ.get("KG_MCP_BENCH_GRAPH")
pytestmark = pytest.mark.skipif(not _BENCH, reason="KG_MCP_BENCH_GRAPH not set")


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
    return json.loads(text)


@pytest.fixture(scope="module")
def bench(tmp_path_factory: pytest.TempPathFactory) -> Any:
    source = Path(_BENCH or "")
    assert hashlib.sha256(source.read_bytes()).hexdigest() == BENCH_SHA256
    work = tmp_path_factory.mktemp("bench")
    db = work / "deepinfer_graph.json"
    shutil.copyfile(source, db)
    mcp, _ctx = create_server(db_path=db, strict_types=True, workspace_root=work)

    def call(name: str, args: dict[str, Any]) -> Any:
        async def _run() -> Any:
            return _payload(await mcp.call_tool(name, args))

        return asyncio.run(_run())

    yield call
    assert hashlib.sha256(db.read_bytes()).hexdigest() == BENCH_SHA256


def _init(result: dict[str, Any]) -> dict[str, Any]:
    return next(m for m in result["matches"] if m["id"] == INIT)


def test_e4b_t4_missing_neighbor_scope_gets_scope_hint(bench: Any) -> None:
    # raw_streams/gemma4-e4b_A_T4.ndjson, call 1 (v0.3.2: 73, no hint)
    archived = {"id_prefix": "deepinfer/", "limit": 5, "relations": ["depends_on"], "sort_by": "in_degree"}
    res = bench("kg_search_nodes", archived)
    hint = res["scope_hint"]
    outside = int(hint.split(" ", 1)[0])
    assert outside >= 6  # includes the 6 tests/ + examples/ importers of __init__.py
    assert "scope_prefix='deepinfer/'" in hint
    scoped = bench("kg_search_nodes", {**{k: v for k, v in archived.items() if k != "id_prefix"}, "scope_prefix": "deepinfer/"})
    assert _init(scoped)["in_degree"] == 68
    assert "scope_hint" not in scoped


def test_t4_scoped_hub_count_includes_cycle_fallback_import(bench: Any) -> None:
    # raw_streams/qwen4-35b-a3b_A_T4 and gemma4-26b_A_T4 (v0.3.2: 67)
    archived = {
        "id_prefix": "deepinfer/",
        "limit": 5,
        "neighbor_prefix": "deepinfer/",
        "relations": ["depends_on"],
        "sort_by": "in_degree",
    }
    init = _init(bench("kg_search_nodes", archived))
    assert init["in_degree"] == 68 and init["cycle_fallback_in_degree"] == 1
    spec_call = {
        "node_type": "file",
        "relations": ["depends_on"],
        "scope_prefix": "deepinfer/",
        "sort_by": "in_degree",
        "limit": 5,
    }
    assert _init(bench("kg_search_nodes", spec_call))["in_degree"] == 68
    # kg_get_ancestors agrees with kg_search_nodes.
    anc = bench("kg_get_ancestors", {"node_id": INIT, "relation": "depends_on"})
    assert "deepinfer/platform.py" in anc["via_cycle_fallback"]
    assert "deepinfer/platform.py" in anc["ancestors"]


def test_e4b_t2_relation_suggestion_then_direction_hint(bench: Any) -> None:
    # raw_streams/gemma4-e4b_A_T2.ndjson calls 1 and 2
    first = bench("kg_get_descendants", {"node_id": INPUT_METADATA, "relation": "subclass_of"})
    assert first["ok"] is False and first["error_type"] == "RelationNotFoundError"
    assert "Did you mean 'inherits_from'?" in first["error"]
    assert "kg_get_ancestors(Base, 'inherits_from')" in first["error"]

    second = bench("kg_get_descendants", {"node_id": INPUT_METADATA, "relation": "inherits_from"})
    assert second["descendants"] == []
    assert "2 incoming 'inherits_from' edge(s)" in second["hint"]
    assert "kg_get_ancestors" in second["hint"]


def test_e4b_t6_query_total_and_name_precision(bench: Any) -> None:
    # raw_streams/gemma4-e4b_A_T6.ndjson (v0.3.2: total_matches 18 for an 11-class answer)
    archived = {"id_prefix": "deepinfer/", "node_type": "class", "query": "Metadata"}
    assert bench("kg_search_nodes", archived)["total_matches"] == 18
    precise = bench("kg_search_nodes", {**archived, "query_fields": "name", "case_sensitive": True})
    assert precise["total_matches"] == 11
    assert all("Metadata" in m["id"].rsplit(":", 1)[1] for m in precise["matches"])
