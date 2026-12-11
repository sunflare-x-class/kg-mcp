"""Intent-named lineage MCP tools: kg_importers, kg_imports, kg_subclasses, kg_bases."""

from __future__ import annotations

from typing import Any, Literal

from kg_mcp.models import GraphValidationError, NodeType
from kg_mcp.tools import (
    MCPServer,
    NodeIdParam,
    ToolContext,
    guarded_tool,
    instrument_tool,
)


def _file_classes(ctx: ToolContext, file_id: str) -> list[str]:
    """Return sorted class node IDs belonging to ``file_id``."""
    prefix = f"{file_id}:"
    classes = {
        nid
        for nid, node in ctx.graph._nodes.items()
        if node.type == NodeType.CLASS and nid.startswith(prefix)
    }
    for src in ctx.graph._incoming.get("part_of", {}).get(file_id, ()):
        node = ctx.graph._nodes.get(src)
        if node is not None and node.type == NodeType.CLASS:
            classes.add(src)
    return sorted(classes)


def _class_file_hint(ctx: ToolContext, class_id: str) -> str | None:
    """Return the enclosing file ID for a class node, if any."""
    if ":" in class_id:
        candidate = class_id.split(":", 1)[0]
        node = ctx.graph._nodes.get(candidate)
        if node is not None and node.type == NodeType.FILE:
            return candidate
    for tgt in sorted(ctx.graph._outgoing.get("part_of", {}).get(class_id, ())):
        node = ctx.graph._nodes.get(tgt)
        if node is not None and node.type == NodeType.FILE:
            return tgt
    return None


def _run_lineage_query(
    ctx: ToolContext,
    *,
    node_id: str,
    expected_type: NodeType,
    relation: str,
    kind: Literal["ancestors", "descendants"],
    answer_template: str,
    transitive: bool,
) -> dict[str, Any]:
    resolved_id, resolved_from = ctx.graph.resolve_read_node_id(node_id)
    node = ctx.graph.get_node(resolved_id)

    if node.type != expected_type:
        if expected_type == NodeType.FILE:
            if node.type == NodeType.CLASS:
                file_hint = _class_file_hint(ctx, resolved_id)
                file_msg = (
                    f" or call kg_importers/kg_imports on its file '{file_hint}'"
                    if file_hint
                    else ""
                )
                raise GraphValidationError(
                    f"'{resolved_id}' is a class, not a file. "
                    f"Use kg_subclasses/kg_bases for classes{file_msg}."
                )
            raise GraphValidationError(
                f"'{resolved_id}' has type '{node.type.value}', expected 'file'. "
                "Use kg_subclasses/kg_bases for classes or kg_get_node for other nodes."
            )

        # expected_type == NodeType.CLASS
        if node.type == NodeType.FILE:
            classes = _file_classes(ctx, resolved_id)
            if classes:
                shown = ", ".join(classes[:10])
                raise GraphValidationError(
                    f"'{resolved_id}' is a file, not a class. "
                    f"Use kg_importers/kg_imports for files, or call kg_subclasses/kg_bases "
                    f"on one of its classes: [{shown}]."
                )
            raise GraphValidationError(
                f"'{resolved_id}' is a file with no classes, not a class. "
                "Use kg_importers/kg_imports for files."
            )
        raise GraphValidationError(
            f"'{resolved_id}' has type '{node.type.value}', expected 'class'. "
            "Use kg_importers/kg_imports for files or kg_get_node for other nodes."
        )

    lineage = ctx.graph.get_lineage_by_depth(
        resolved_id, relation, kind, include_cycle_fallback=True
    )
    answer = answer_template.format(node_id=resolved_id)
    payload: dict[str, Any] = {
        "ok": True,
        "node_id": resolved_id,
        "answer": answer,
    }
    if transitive:
        by_depth = lineage["by_depth"]
        total = lineage["total_all_depths"]
        payload["depth"] = "all"
        payload["count"] = total
        payload["by_depth"] = by_depth
    else:
        direct = lineage["direct"]
        payload["depth"] = "direct"
        payload["count"] = len(direct)
        payload["results"] = direct
        payload["total_all_depths"] = lineage["total_all_depths"]

    payload["complete"] = True
    via_fb = (
        lineage["via_cycle_fallback"]
        if transitive
        else lineage["direct_via_cycle_fallback"]
    )
    if via_fb:
        payload["via_cycle_fallback"] = via_fb
    if resolved_from is not None:
        payload["resolved_from"] = resolved_from
    return payload


def register_lineage_tools(mcp: MCPServer, ctx: ToolContext) -> None:
    """Register the four intent-named lineage tools on the server instance."""

    @mcp.tool()
    @instrument_tool(ctx)
    @guarded_tool(ctx)
    def kg_importers(
        node_id: NodeIdParam,
        transitive: bool = False,
    ) -> dict[str, Any]:
        """Files that import this file (direct by default; transitive=True groups by_depth)."""
        return _run_lineage_query(
            ctx,
            node_id=node_id,
            expected_type=NodeType.FILE,
            relation="depends_on",
            kind="ancestors",
            answer_template="files that import {node_id}",
            transitive=transitive,
        )

    @mcp.tool()
    @instrument_tool(ctx)
    @guarded_tool(ctx)
    def kg_imports(
        node_id: NodeIdParam,
        transitive: bool = False,
    ) -> dict[str, Any]:
        """Files this file imports (direct by default; transitive=True groups by_depth)."""
        return _run_lineage_query(
            ctx,
            node_id=node_id,
            expected_type=NodeType.FILE,
            relation="depends_on",
            kind="descendants",
            answer_template="files that {node_id} imports",
            transitive=transitive,
        )

    @mcp.tool()
    @instrument_tool(ctx)
    @guarded_tool(ctx)
    def kg_subclasses(
        node_id: NodeIdParam,
        transitive: bool = False,
    ) -> dict[str, Any]:
        """Classes that inherit from this class (direct by default; transitive=True groups by_depth)."""
        return _run_lineage_query(
            ctx,
            node_id=node_id,
            expected_type=NodeType.CLASS,
            relation="inherits_from",
            kind="ancestors",
            answer_template="classes that inherit from {node_id}",
            transitive=transitive,
        )

    @mcp.tool()
    @instrument_tool(ctx)
    @guarded_tool(ctx)
    def kg_bases(
        node_id: NodeIdParam,
        transitive: bool = False,
    ) -> dict[str, Any]:
        """Classes this class inherits from (direct by default; transitive=True groups by_depth)."""
        return _run_lineage_query(
            ctx,
            node_id=node_id,
            expected_type=NodeType.CLASS,
            relation="inherits_from",
            kind="descendants",
            answer_template="classes that {node_id} inherits from",
            transitive=transitive,
        )
