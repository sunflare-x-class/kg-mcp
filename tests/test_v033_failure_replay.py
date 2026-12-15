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
from mcp.server.mcpserver.exceptions import ToolError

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


def _importers(ranked: dict[str, Any]) -> int:
    return next(row["n"] for row in ranked["results"] if row["id"] == INIT)


def test_e4b_t4_removed_rank_params_redirect_to_kg_rank(bench: Any) -> None:
    # raw_streams/gemma4-e4b_A_T4.ndjson, call 1 (v0.3.2: 73, unscoped, no hint)
    with pytest.raises(ToolError) as excinfo:
        bench(
            "kg_search_nodes",
            {"within": "deepinfer/", "limit": 5, "relations": ["depends_on"], "sort_by": "in_degree"},
        )
    next_call = json.loads(str(excinfo.value).split("next_call=", 1)[1])
    assert next_call["tool"] == "kg_rank" and next_call["args"]["within"] == "deepinfer/"
    assert _importers(bench(next_call["tool"], next_call["args"])) == 68
    # The unscoped count also has the 6 tests/ + examples/ importers of __init__.py.
    assert _importers(bench("kg_rank", {"by": "importers", "top": 5})) >= 68 + 6


def test_t4_scoped_hub_count_includes_cycle_fallback_import(bench: Any) -> None:
    # raw_streams/qwen4-35b-a3b_A_T4 and gemma4-26b_A_T4 (v0.3.2: 67)
    ranked = bench("kg_rank", {"by": "importers", "within": "deepinfer/", "top": 5})
    assert _importers(ranked) == 68
    # kg_importers agrees with kg_rank, including the one import stored as cycle_fallback.
    imp = bench("kg_importers", {"node_id": INIT, "within": "deepinfer/"})
    assert imp["count"] == 68 and imp["via_cycle_fallback"] == ["deepinfer/platform.py"]


def test_e4b_t2_relation_suggestion_then_direction_hint(bench: Any) -> None:
    # raw_streams/gemma4-e4b_A_T2.ndjson: intent-named kg_subclasses returns subclasses directly
    sub = bench("kg_subclasses", {"node_id": INPUT_METADATA})
    assert sub["count"] >= 2
    bases = bench("kg_bases", {"node_id": INPUT_METADATA})
    assert bases["count"] == 0


def test_e4b_t6_query_total_and_name_precision(bench: Any) -> None:
    # raw_streams/gemma4-e4b_A_T6.ndjson (v0.3.2: total_matches 18 for an 11-class answer)
    base = {"within": "deepinfer/", "node_type": "class", "query": "Metadata"}
    assert bench("kg_search_nodes", {**base, "query_fields": "all"})["total_matches"] == 18
    precise = bench("kg_search_nodes", {**base, "query_fields": "name", "case_sensitive": True})
    assert precise["total_matches"] == 11
    assert all("Metadata" in m["id"].rsplit(":", 1)[1] for m in precise["matches"])
