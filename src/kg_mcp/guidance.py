"""Server-level MCP ``instructions`` for kg-mcp (sent once at initialize, not per tool call).

Rules (test-enforced in ``tests/test_v033_guidance.py``):
* at most ``MAX_INSTRUCTIONS_CHARS`` characters;
* every ``kg_*`` tool and every ``param=`` named here exists in the live tool schemas;
* no benchmark task names or answers.
"""

from __future__ import annotations

MAX_INSTRUCTIONS_CHARS = 1_200

_HEAD = """\
kg-mcp: code knowledge graph of files and classes. One question, one call:
- Most/least linked (>=N direct): kg_rank(by="importers"|"imports"|"subclasses"|"bases", within="pkg/", at_least=2, top=10).
- File importers/imports: kg_importers(F, within="pkg/") / kg_imports(F). Batch: node_ids=[...] + combine="all".
- Subclasses/bases: kg_subclasses(C) / kg_bases(C). All depths: transitive=True.
- Find by name: kg_search_nodes(query="...", node_type="file"|"class", within="pkg/").
- Inspect <=50 nodes: kg_get_node(node_id=...) or kg_get_node(node_ids=[...]).
- Blast radius: kg_analyze_blast_radius(node_id, relations=[...], within="pkg/").
- Package map: kg_packages(within="pkg/", depth=2).
- Shortest path: kg_find_path(source, target, relations=["depends_on"]).
- Build order/cycles: kg_topological_sort(relation="depends_on", subset_nodes=[...]).
"""

_SOURCE_LINE = '- Function/method body (no function nodes in graph): kg_read_symbol(symbol="Class.method", match="substring").\n'

_TAIL = (
    "Edges = static imports/bases in .py files incl. function-local; not TYPE_CHECKING, "
    "dynamic imports or non-.py. cycle_fallback edges are real imports. "
    "complete:true = nothing omitted; has_more:true = page with next_call. Report counts."
)


def build_instructions(*, source_tools: bool, profile: str = "full") -> str:
    """Return the instructions text; only names tools registered in the active profile."""
    _ = profile  # All tools named in _HEAD exist in both 'core' and 'full'.
    return _HEAD + (_SOURCE_LINE if source_tools else "") + _TAIL


SERVER_INSTRUCTIONS = build_instructions(source_tools=True)

__all__ = ["MAX_INSTRUCTIONS_CHARS", "SERVER_INSTRUCTIONS", "build_instructions"]
