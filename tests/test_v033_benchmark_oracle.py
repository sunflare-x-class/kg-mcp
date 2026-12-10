"""Layer 3 capability oracle: every benchmark task shape is answerable from the --read-only
tool set with minimal calls (a TOOL CAPABILITY check, not a model-behavior claim).

The fixture (tests/_v033_oracle_fixture.py) is DeepInfer-shaped but contains no DeepInfer code.
With KG_MCP_DEEPINFER_DIR pointing to a DeepInfer checkout, key tasks are repeated on it.
"""

from __future__ import annotations

import asyncio
import json
import os
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from kg_mcp.server import create_server
from tests._v033_oracle_fixture import write_fixture

IM = "toyinfer/model_executor/input_metadata/input_metadata.py"
LAYERS = "toyinfer/model_executor/layers"
PSTATE = "toyinfer/model_executor/parallel_utils/parallel_state.py"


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


class Oracle:
    """Read-only server over a synced graph, counting tool calls per task."""

    def __init__(self, repo: Path, db: Path) -> None:
        writer, _ = create_server(db_path=db, workspace_root=repo, strict_types=True)
        sync = _payload(asyncio.run(writer.call_tool("kg_sync_python_ast", {})))
        assert sync["ok"] is True
        self.mcp, self.ctx = create_server(
            db_path=db, workspace_root=repo, strict_types=True, read_only=True
        )
        self.calls: Counter[str] = Counter()
        self.task = ""

    def __call__(self, tool: str, **args: Any) -> Any:
        self.calls[self.task] += 1
        result = _payload(asyncio.run(self.mcp.call_tool(tool, args)))
        assert not (isinstance(result, dict) and result.get("ok") is False), (tool, result)
        return result


@pytest.fixture(scope="module")
def oracle(tmp_path_factory: pytest.TempPathFactory) -> Oracle:
    base = tmp_path_factory.mktemp("oracle")
    repo = base / "repo"
    write_fixture(repo)
    return Oracle(repo, base / "graph.json")


def _by_hop(report: dict[str, Any]) -> dict[str, list[str]]:
    return {hop: [item["id"] for item in items] for hop, items in report["affected_by_hop"].items()}


def test_t1_transitive_dependents_by_hop(oracle: Oracle) -> None:
    oracle.task = "T1"
    r = oracle("kg_analyze_blast_radius", node_id="toyinfer/sequence.py",
               relations=["depends_on"], id_prefix="toyinfer/")
    assert _by_hop(r) == {
        "1": ["toyinfer/engine/llm_engine.py", f"{LAYERS}/sampler.py"],
        "2": ["toyinfer/entrypoints/llm.py", f"{LAYERS}/tile_sampler.py"],  # via cycle_fallback
        "3": [f"{LAYERS}/target_sampling.py"],
    }
    assert r["total_affected"] == 5 and r["cycle_fallback_edges_used"] == 1
    assert oracle.calls["T1"] == 1


def test_t2_subclass_tree_with_depth(oracle: Oracle) -> None:
    oracle.task = "T2"
    r = oracle("kg_analyze_blast_radius", node_id=f"{IM}:InputMetadata", relations=["inherits_from"])
    assert _by_hop(r) == {
        "1": [f"{IM}:InputMetadataV4", f"{IM}:InputMetadataVL"],
        "2": [f"{IM}:InputMetadataV4VL"],
    }
    assert oracle.calls["T2"] == 1


def test_t3_and_mt3_shortest_paths(oracle: Oracle) -> None:
    oracle.task = "T3"
    r = oracle("kg_find_path", source="toyinfer/entrypoints/llm.py",
               target="toyinfer/sequence.py", relations=["depends_on"])
    assert r["paths"][0]["nodes"] == [
        "toyinfer/entrypoints/llm.py", "toyinfer/engine/llm_engine.py", "toyinfer/sequence.py"
    ]
    oracle.task = "MT3"
    r = oracle("kg_find_path", source="toyinfer/entrypoints/llm.py", target=PSTATE,
               relations=["depends_on"])
    assert r["shortest_hops"] == 3
    assert oracle.calls["T3"] == 1 and oracle.calls["MT3"] == 1


def test_t4_scoped_hubs_in_two_calls(oracle: Oracle) -> None:
    oracle.task = "T4"
    common = {"node_type": "file", "relations": ["depends_on"], "scope_prefix": "toyinfer/", "limit": 5}
    top_in = oracle("kg_search_nodes", sort_by="in_degree", **common)
    top_out = oracle("kg_search_nodes", sort_by="out_degree", **common)
    first = top_in["matches"][0]
    assert first["id"] == "toyinfer/__init__.py"
    assert first["in_degree"] == 7 and first["cycle_fallback_in_degree"] == 1  # 6 + platform.py
    assert top_out["matches"][0]["out_degree"] >= top_out["matches"][-1]["out_degree"]
    assert oracle.calls["T4"] == 2


def test_t5_and_mt4_topological_order(oracle: Oracle) -> None:
    oracle.task = "T5"
    subset = [f"{LAYERS}/sampler.py", f"{LAYERS}/target_sampling.py", f"{LAYERS}/tile_sampler.py",
              "toyinfer/model_executor/utils.py", PSTATE]
    r = oracle("kg_topological_sort", relation="depends_on", subset_nodes=subset)
    order = r["order"]
    assert order.index(PSTATE) < order.index("toyinfer/model_executor/utils.py")
    assert order.index("toyinfer/model_executor/utils.py") < order.index(f"{LAYERS}/target_sampling.py")
    assert r["recorded_cycles_detected"] is True
    assert r["cycle_groups"] == [sorted(subset[:3])]

    oracle.task = "MT4"
    subset = ["toyinfer/entrypoints/llm.py", "toyinfer/engine/llm_engine.py",
              "toyinfer/worker/worker.py", "toyinfer/worker/base.py", PSTATE]
    order = oracle("kg_topological_sort", relation="depends_on", subset_nodes=subset)["order"]
    assert order[0] == PSTATE and order[1] == "toyinfer/worker/worker.py"
    assert order.index("toyinfer/engine/llm_engine.py") < order.index("toyinfer/entrypoints/llm.py")
    assert oracle.calls["T5"] == 1 and oracle.calls["MT4"] == 1


def test_t6_case_sensitive_class_name_count(oracle: Oracle) -> None:
    oracle.task = "T6"
    r = oracle("kg_search_nodes", query="Metadata", node_type="class", id_prefix="toyinfer/",
               query_fields="name", case_sensitive=True)
    names = sorted(m["id"].rsplit(":", 1)[1] for m in r["matches"])
    assert names == ["InputMetadata", "InputMetadataV4", "InputMetadataV4VL", "InputMetadataVL",
                     "MetadataZOS", "ModelMetadata"]
    assert r["total_matches"] == 6
    assert oracle.calls["T6"] == 1
    broad = oracle.mcp  # the v0.3.2-style query over-counts (docstring + lowercase hits)
    loose = _payload(asyncio.run(broad.call_tool(
        "kg_search_nodes", {"query": "Metadata", "node_type": "class", "id_prefix": "toyinfer/"}
    )))
    assert loose["total_matches"] == 8


def test_t7_function_body_in_one_call(oracle: Oracle) -> None:
    oracle.task = "T7"
    r = oracle("kg_read_symbol", symbol="_get_runtime_max_model_len")
    assert r["found"] is True and r["file"] == "toyinfer/config.py" and r["in_graph"] is True
    assert "return max_model_len + 2 * (nextn + 1)" in r["source"]
    assert oracle.calls["T7"] == 1


def test_mt1_mt2_multi_turn(oracle: Oracle) -> None:
    oracle.task = "MT1"
    r = oracle("kg_search_nodes", node_type="file", relations=["depends_on"],
               id_prefix="toyinfer/model_executor/", neighbor_prefix="toyinfer/",
               sort_by="in_degree", limit=3)
    assert [m["id"] for m in r["matches"][:2]] == [PSTATE, "toyinfer/model_executor/utils.py"]
    assert "scope_hint" not in r
    oracle.task = "MT2"
    r = oracle("kg_analyze_blast_radius", node_id=PSTATE, relations=["depends_on"],
               id_prefix="toyinfer/")
    hops = {nid: int(h) for h, ids in _by_hop(r).items() for nid in ids}
    picked = {n: h for n, h in hops.items() if n.startswith(("toyinfer/engine/", "toyinfer/worker/"))}
    assert picked == {
        "toyinfer/worker/worker.py": 1,
        "toyinfer/engine/llm_engine.py": 2,
        "toyinfer/worker/base.py": 2,
    }
    assert oracle.calls["MT1"] == 1 and oracle.calls["MT2"] == 1


def test_mutation_tools_unavailable(oracle: Oracle) -> None:
    names = {t.name for t in asyncio.run(oracle.mcp.list_tools())}
    assert "kg_sync_python_ast" not in names and "kg_read_symbol" in names and len(names) == 14


@pytest.mark.skipif(not os.environ.get("KG_MCP_DEEPINFER_DIR"), reason="KG_MCP_DEEPINFER_DIR not set")
def test_real_deepinfer_checkout(tmp_path: Path) -> None:
    oracle = Oracle(Path(os.environ["KG_MCP_DEEPINFER_DIR"]).resolve(), tmp_path / "di.json")
    top = oracle("kg_search_nodes", node_type="file", relations=["depends_on"],
                 scope_prefix="deepinfer/", sort_by="in_degree", limit=5)
    assert top["matches"][0]["id"] == "deepinfer/__init__.py"
    assert top["matches"][0]["in_degree"] == 68
    metadata = oracle("kg_search_nodes", query="Metadata", node_type="class", id_prefix="deepinfer/",
                      query_fields="name", case_sensitive=True)
    assert metadata["total_matches"] == 11
    body = oracle("kg_read_symbol", symbol="_get_runtime_max_model_len")
    assert body["found"] is True and body["file"] == "deepinfer/config.py"
