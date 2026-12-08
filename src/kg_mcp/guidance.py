"""Server-level MCP ``instructions`` for kg-mcp (sent once at initialize, not per tool call).

Rules (test-enforced in ``tests/test_v033_guidance.py``):
* at most ``MAX_INSTRUCTIONS_CHARS`` characters;
* every ``kg_*`` tool and every ``param=`` named here exists in the live tool schemas;
* no benchmark task names or answers.
"""

from __future__ import annotations

MAX_INSTRUCTIONS_CHARS = 1_200

_HEAD = """\
kg-mcp: code knowledge graph of files and classes. Edges point source -> target.
Directions:
- A depends_on B = A imports B. Importers of B: kg_get_ancestors(B, "depends_on"). Imports of A: kg_get_descendants(A, "depends_on").
- Sub inherits_from Base. Subclasses of Base: kg_get_ancestors(Base, "inherits_from"). Bases of Sub: kg_get_descendants(Sub, "inherits_from").
- file.py:Class part_of file.py.
Ancestors/descendants list ALL hops; "direct" = depth-1 only.
Use exact relation names from kg_list_schema (there is no subclass_of).
One call per question:
- Hubs: kg_search_nodes(node_type="file", relations=["depends_on"], scope_prefix="pkg/", sort_by="in_degree", limit=5). scope_prefix limits ranked nodes AND counted neighbors.
- Per-node depth (impact, class tree): kg_analyze_blast_radius(node_id, relations=[...]) groups by hop.
- Shortest path: kg_find_path(source, target, relations=["depends_on"]).
- Build order / cycles: kg_topological_sort(relation="depends_on", subset_nodes=[...]).
"""

_SOURCE_LINE = '- Function or method body: kg_read_symbol(symbol="Class.method").\n'

_TAIL = (
    "Counts: report the number of items you list; a tool total may cover a broader query "
    "than your question."
)


def build_instructions(*, source_tools: bool) -> str:
    """Return the instructions text; the kg_read_symbol line only when that tool is registered."""
    return _HEAD + (_SOURCE_LINE if source_tools else "") + _TAIL


SERVER_INSTRUCTIONS = build_instructions(source_tools=True)

__all__ = ["MAX_INSTRUCTIONS_CHARS", "SERVER_INSTRUCTIONS", "build_instructions"]
