"""CRUD and schema inspection MCP tools for kg-mcp."""

from __future__ import annotations

from typing import Any

from kg_mcp.models import KGError
from kg_mcp.tools import MCPServer, ToolContext, format_error, instrument_tool


def register_crud_tools(mcp: MCPServer, ctx: ToolContext) -> None:
    """Register node, edge, and schema MCP tools on the server instance."""

    @mcp.tool()
    @instrument_tool(ctx)
    def kg_add_node(
        node_id: str,
        node_type: str,
        description: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Add a typed node to the layered knowledge graph and persist state."""
        try:
            node = ctx.graph.add_node(
                node_id=node_id,
                node_type=node_type,
                description=description,
                metadata=metadata,
            )
            ctx.persist()
            return {"ok": True, "node": node.model_dump(mode="json")}
        except KGError as exc:
            return format_error(exc)

    @mcp.tool()
    @instrument_tool(ctx)
    def kg_remove_node(node_id: str) -> dict[str, Any]:
        """Remove a node and all of its incident edges across all layers, then persist."""
        try:
            summary = ctx.graph.remove_node(node_id)
            ctx.persist()
            return {"ok": True, **summary}
        except KGError as exc:
            return format_error(exc)

    @mcp.tool()
    @instrument_tool(ctx)
    def kg_add_edge(
        source: str,
        target: str,
        relation: str,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Add a directed edge in a relationship layer with real-time acyclicity validation."""
        try:
            edge = ctx.graph.add_edge(
                source=source,
                target=target,
                relation=relation,
                metadata=metadata,
            )
            ctx.persist()
            return {"ok": True, "edge": edge.model_dump(mode="json")}
        except KGError as exc:
            return format_error(exc)

    @mcp.tool()
    @instrument_tool(ctx)
    def kg_remove_edge(source: str, target: str, relation: str) -> dict[str, Any]:
        """Remove a directed edge from a relationship layer and persist state."""
        try:
            edge = ctx.graph.remove_edge(source=source, target=target, relation=relation)
            ctx.persist()
            return {"ok": True, "removed_edge": edge.model_dump(mode="json")}
        except KGError as exc:
            return format_error(exc)

    @mcp.tool()
    @instrument_tool(ctx)
    def kg_list_schema() -> dict[str, Any]:
        """List active layer packs, supported node types, and relation acyclicity rules."""
        schema = ctx.graph.registry.describe_schema()
        return {"ok": True, "strict_types": ctx.graph.strict_types, **schema}

    @mcp.tool()
    @instrument_tool(ctx)
    def kg_upsert_batch(
        nodes: list[dict[str, Any]] | None = None,
        edges: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Transactionally upsert nodes and edges in one batch and persist once on success."""
        try:
            counts = ctx.graph.upsert_batch(nodes=nodes or [], edges=edges or [])
            ctx.persist()
            return {"ok": True, **counts}
        except KGError as exc:
            return format_error(exc)

    @mcp.tool()
    @instrument_tool(ctx)
    def kg_get_node(
        node_id: str,
        include_edges: str = "limited",
        edge_limit: int = 20,
        relations: list[str] | None = None,
    ) -> dict[str, Any]:
        """Inspect a node's details, parent_id, degree_summary, and incident edges.

        Directly resolves and normalizes node_id (no pre-search with kg_search_nodes needed when the node_id is already known).
        include_edges: 'summary' (counts only), 'limited' (default, up to edge_limit per direction,
        omits boilerplate ast_sync metadata), or 'full'. Pass relations=[...] (e.g. ['depends_on'])
        and/or raise edge_limit to inspect targeted edges compactly without full boilerplate dumps.
        """
        try:
            details = ctx.graph.get_node_details(
                node_id,
                include_edges=include_edges,  # type: ignore[arg-type]
                edge_limit=edge_limit,
                relations=relations,
            )
            return {"ok": True, **details}
        except KGError as exc:
            return format_error(exc)

    @mcp.tool()
    @instrument_tool(ctx)
    def kg_update_node(
        node_id: str,
        description: str | None = None,
        metadata: dict[str, Any] | None = None,
        merge_metadata: bool = True,
    ) -> dict[str, Any]:
        """Update a node's description and/or metadata in place without altering edges, then persist."""
        try:
            node = ctx.graph.update_node(
                node_id=node_id,
                description=description,
                metadata=metadata,
                merge_metadata=merge_metadata,
            )
            ctx.persist()
            return {"ok": True, "node": node.model_dump(mode="json")}
        except KGError as exc:
            return format_error(exc)

    @mcp.tool()
    @instrument_tool(ctx)
    def kg_search_nodes(
        query: str | None = None,
        node_type: str | None = None,
        has_relation: str | None = None,
        missing_relation: str | None = None,
        min_degree: int | None = None,
        max_degree: int | None = None,
        sort_by: str = "id",
        include_parent: bool = True,
        limit: int = 25,
    ) -> dict[str, Any]:
        """Search nodes by text and structural predicates, returning compact summaries with parent_id and total_degree.

        query matches against the FULL untruncated id, description, and metadata of every node
        (only the returned description preview is truncated to 120 chars). include_parent=True
        (default) returns each match's outgoing part_of parent_id directly. When count == total_matches,
        all matching nodes are already returned—no query=None full scan or follow-up kg_get_node needed.
        sort_by: 'id' (default) or 'degree'.
        """
        try:
            results = ctx.graph.search_nodes(
                query=query,
                node_type=node_type,
                has_relation=has_relation,
                missing_relation=missing_relation,
                min_degree=min_degree,
                max_degree=max_degree,
                sort_by=sort_by,  # type: ignore[arg-type]
                include_parent=include_parent,
                limit=limit,
            )
            return {"ok": True, **results}
        except KGError as exc:
            return format_error(exc)
