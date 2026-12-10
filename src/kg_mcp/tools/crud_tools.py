"""CRUD and schema inspection MCP tools for kg-mcp."""

from __future__ import annotations

from collections.abc import Callable
from typing import Annotated, Any, Literal

from pydantic import Field

from kg_mcp.limits import (
    MAX_BATCH_EDGES,
    MAX_BATCH_NODES,
    MAX_DESCRIPTION_CHARS,
    MAX_QUERY_CHARS,
)
from kg_mcp.tools import (
    ForgivingHasRelationParam,
    ForgivingMissingRelationParam,
    ForgivingNodeTypeParam,
    ForgivingRelationsParam,
    ForgivingSortByParam,
    MCPServer,
    NodeIdParam,
    PrefixParam,
    RelationListParam,
    ToolContext,
    check_metadata_size,
    forgiving_int,
    guarded_tool,
    instrument_tool,
)


#: Tools registered in --read-only mode (all others in this module mutate the graph).
READ_ONLY_CRUD_TOOLS: tuple[str, ...] = ("kg_list_schema", "kg_get_node", "kg_search_nodes")


def register_crud_tools(mcp: MCPServer, ctx: ToolContext, *, read_only: bool = False) -> None:
    """Register node, edge, and schema MCP tools on the server instance.

    With ``read_only=True`` only ``READ_ONLY_CRUD_TOOLS`` are registered.
    """

    def _write_tool() -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        if read_only:
            return lambda fn: fn
        return mcp.tool()

    @_write_tool()
    @instrument_tool(ctx)
    @guarded_tool(ctx)
    def kg_add_node(
        node_id: NodeIdParam,
        node_type: str,
        description: Annotated[str, Field(max_length=MAX_DESCRIPTION_CHARS)] = "",
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Add a typed node to the layered knowledge graph and persist state."""
        check_metadata_size(metadata)
        graph = ctx.graph

        def apply() -> tuple[dict[str, Any], Callable[[], None]]:
            node = graph.add_node(
                node_id=node_id,
                node_type=node_type,
                description=description,
                metadata=metadata,
            )
            return (
                {"ok": True, "node": node.model_dump(mode="json")},
                lambda: graph._discard_node(node.id),
            )

        return ctx.commit_in_place(apply)

    @_write_tool()
    @instrument_tool(ctx)
    @guarded_tool(ctx)
    def kg_remove_node(node_id: NodeIdParam) -> dict[str, Any]:
        """Remove a node and all of its incident edges across all layers, then persist."""
        graph = ctx.graph
        snapshot = graph._capture_node(node_id)

        def apply() -> tuple[dict[str, Any], Callable[[], None]]:
            summary = graph.remove_node(snapshot.node.id)
            return {"ok": True, **summary}, lambda: graph._restore_node(snapshot)

        return ctx.commit_in_place(apply)

    @_write_tool()
    @instrument_tool(ctx)
    @guarded_tool(ctx)
    def kg_add_edge(
        source: NodeIdParam,
        target: NodeIdParam,
        relation: str,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Add a directed edge in a relationship layer with real-time acyclicity validation."""
        check_metadata_size(metadata)
        graph = ctx.graph

        def apply() -> tuple[dict[str, Any], Callable[[], None]]:
            edge = graph.add_edge(
                source=source,
                target=target,
                relation=relation,
                metadata=metadata,
            )
            return (
                {"ok": True, "edge": edge.model_dump(mode="json")},
                lambda: graph._unlink_edge(edge.source, edge.target, edge.relation),
            )

        return ctx.commit_in_place(apply)

    @_write_tool()
    @instrument_tool(ctx)
    @guarded_tool(ctx)
    def kg_remove_edge(
        source: NodeIdParam, target: NodeIdParam, relation: str
    ) -> dict[str, Any]:
        """Remove a directed edge from a relationship layer and persist state."""
        graph = ctx.graph

        def apply() -> tuple[dict[str, Any], Callable[[], None]]:
            key = (graph._resolve_node_id(source), graph._resolve_node_id(target), relation)
            violation = graph._strict_violations.get(key)
            edge = graph.remove_edge(source=source, target=target, relation=relation)
            return (
                {"ok": True, "removed_edge": edge.model_dump(mode="json")},
                lambda: graph._restore_edge(edge, violation=violation),
            )

        return ctx.commit_in_place(apply)

    @_write_tool()
    @instrument_tool(ctx)
    @guarded_tool(ctx)
    def kg_relink_node(
        old_node_id: NodeIdParam,
        new_node_id: NodeIdParam,
        remove_old: bool = True,
    ) -> dict[str, Any]:
        """Move a node's manual (non-AST) edges onto another node in one atomic, persisted step.

        Use it to re-attach requirements/tests after a rename, e.g. from a tombstoned
        (status='missing_on_disk') file to its new path. Live edges are re-validated
        (acyclicity, strict types); edges that would become self-loops stay on old_node_id and
        are listed in edges_skipped. remove_old=True (default) then deletes old_node_id.
        """
        staged, summary = ctx.graph.stage_relink_node(old_node_id, new_node_id, remove_old)
        ctx.commit_staged(staged)
        return {"ok": True, **summary}

    @mcp.tool()
    @instrument_tool(ctx)
    @guarded_tool(ctx)
    def kg_list_schema() -> dict[str, Any]:
        """List active layer packs, supported node types, and relation acyclicity rules."""
        schema = ctx.graph.registry.describe_schema()
        return {"ok": True, "strict_types": ctx.graph.strict_types, **schema}

    @_write_tool()
    @instrument_tool(ctx)
    @guarded_tool(ctx)
    def kg_upsert_batch(
        nodes: Annotated[list[dict[str, Any]], Field(max_length=MAX_BATCH_NODES)] | None = None,
        edges: Annotated[list[dict[str, Any]], Field(max_length=MAX_BATCH_EDGES)] | None = None,
    ) -> dict[str, Any]:
        """Transactionally upsert nodes and edges in one batch and persist once on success."""
        staged, counts = ctx.graph.stage_upsert_batch(nodes=nodes or [], edges=edges or [])
        ctx.commit_staged(staged)
        return {"ok": True, **counts}

    @mcp.tool()
    @instrument_tool(ctx)
    @guarded_tool(ctx)
    def kg_get_node(
        node_id: NodeIdParam,
        include_edges: str = "limited",
        edge_limit: Annotated[
            int, *forgiving_int(field_name="edge_limit", ge=0, le=1000, clamp_max=False)
        ] = 20,
        relations: ForgivingRelationsParam = None,
    ) -> dict[str, Any]:
        """Inspect a node: fields, parent_id, degree_summary and incident edges (node_id is normalized).

        include_edges: one of 'summary', 'limited' (default), 'full'.
        'summary' returns counts only; 'limited' returns up to edge_limit edges per direction
        without ast_sync boilerplate. relations=[...] restricts the listed edges.
        """
        resolved_id, resolved_from = ctx.graph.resolve_read_node_id(node_id)
        details = ctx.graph.get_node_details(
            resolved_id,
            include_edges=include_edges,  # type: ignore[arg-type]
            edge_limit=edge_limit,
            relations=relations,
        )
        payload: dict[str, Any] = {"ok": True, **details}
        if resolved_from is not None:
            payload["resolved_from"] = resolved_from
        return payload

    @_write_tool()
    @instrument_tool(ctx)
    @guarded_tool(ctx)
    def kg_update_node(
        node_id: NodeIdParam,
        description: Annotated[str, Field(max_length=MAX_DESCRIPTION_CHARS)] | None = None,
        metadata: dict[str, Any] | None = None,
        merge_metadata: bool = True,
    ) -> dict[str, Any]:
        """Update a node's description and/or metadata in place without altering edges, then persist."""
        check_metadata_size(metadata)
        graph = ctx.graph
        previous = graph.get_node(node_id)

        def apply() -> tuple[dict[str, Any], Callable[[], None]]:
            node = graph.update_node(
                node_id=previous.id,
                description=description,
                metadata=metadata,
                merge_metadata=merge_metadata,
            )
            return (
                {"ok": True, "node": node.model_dump(mode="json")},
                lambda: graph._replace_node(previous),
            )

        return ctx.commit_in_place(apply)

    @mcp.tool()
    @instrument_tool(ctx)
    @guarded_tool(ctx)
    def kg_search_nodes(
        query: Annotated[str, Field(max_length=MAX_QUERY_CHARS)] | None = None,
        node_type: ForgivingNodeTypeParam = None,
        has_relation: ForgivingHasRelationParam = None,
        missing_relation: ForgivingMissingRelationParam = None,
        min_degree: Annotated[int, *forgiving_int(field_name="min_degree", ge=0)] | None = None,
        max_degree: Annotated[int, *forgiving_int(field_name="max_degree", ge=0)] | None = None,
        sort_by: ForgivingSortByParam = "id",
        include_parent: bool = True,
        limit: Annotated[int, *forgiving_int(field_name="limit", ge=1, le=200)] = 25,
        relations: ForgivingRelationsParam = None,
        id_prefix: PrefixParam = None,
        neighbor_prefix: PrefixParam = None,
        include_description: bool = True,
        scope_prefix: PrefixParam = None,
        query_fields: Literal["all", "name"] = "all",
        case_sensitive: bool = False,
        include_cycle_fallback: bool = True,
    ) -> dict[str, Any]:
        """Search nodes by substring and structure; returns compact matches with parent_id and degrees.

        query_fields: one of 'all' (default), 'name'.
        'all' matches id, description and metadata values; 'name' only the class name after ':'
        (the path for files). case_sensitive=False ignores case. total_matches counts this
        query's matches, not your question's. count == total_matches means nothing was cut.
        sort_by: one of 'id' (default), 'degree', 'in_degree', 'out_degree'.
        relations=[...] scopes degrees to those relations; neighbor_prefix counts only neighbors
        under it; scope_prefix sets id_prefix AND neighbor_prefix. min_degree/max_degree filter
        the sort_by degree. Top-K hubs in one call: relations=['depends_on'], scope_prefix='pkg/',
        sort_by='in_degree', limit=5. include_cycle_fallback=True counts import-cycle edges stored
        as related_to (cycle_fallback_in_degree/out_degree).
        """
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
            relations=relations,
            id_prefix=id_prefix,
            neighbor_prefix=neighbor_prefix,
            include_description=include_description,
            scope_prefix=scope_prefix,
            query_fields=query_fields,
            case_sensitive=case_sensitive,
            include_cycle_fallback=include_cycle_fallback,
        )
        return {"ok": True, **results}
