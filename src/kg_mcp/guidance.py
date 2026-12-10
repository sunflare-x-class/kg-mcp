"""Server-level MCP ``instructions`` for kg-mcp (sent once at initialize, not per tool call).

Rules (test-enforced in ``tests/test_v033_guidance.py``):
* at most ``MAX_INSTRUCTIONS_CHARS`` characters;
* every ``kg_*`` tool and every ``param=`` named here exists in the live tool schemas;
* no benchmark task names or answers.
"""

from __future__ import annotations

MAX_INSTRUCTIONS_CHARS = 1_200

_HEAD = """\
kg-mcp: code knowledge graph of files and classes.
Lineage (direct by default; pass transitive=True for all depths):
- Files that import F: kg_importers(F). Files F imports: kg_imports(F).
- Classes that inherit from C: kg_subclasses(C). Bases of C: kg_bases(C).
One call per question:
- Hubs: kg_search_nodes(node_type="file", relations=["depends_on"], within="pkg/", sort_by="in_degree", limit=5). within limits ranked nodes AND counted neighbors.
- Per-node depth (impact, class tree): kg_analyze_blast_radius(node_id, relations=[...]) groups by hop.
- Shortest path: kg_find_path(source, target, relations=["depends_on"]).
- Build order / cycles: kg_topological_sort(relation="depends_on", subset_nodes=[...]).
"""

_SOURCE_LINE = '- Function or method body: kg_read_symbol(symbol="Class.method").\n'

_TAIL = (
    "Counts: report the number of items you list; a tool total may cover a broader query "
    "than your question."
)


def build_instructions(*, source_tools: bool, profile: str = "full") -> str:
    """Return the instructions text; only names tools registered in the active profile."""
    _ = profile  # All tools named in _HEAD exist in both 'core' and 'full'.
    return _HEAD + (_SOURCE_LINE if source_tools else "") + _TAIL


SERVER_INSTRUCTIONS = build_instructions(source_tools=True)

__all__ = ["MAX_INSTRUCTIONS_CHARS", "SERVER_INSTRUCTIONS", "build_instructions"]
