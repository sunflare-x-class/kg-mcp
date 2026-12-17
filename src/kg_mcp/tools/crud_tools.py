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
from kg_mcp.engine import is_tombstone
from kg_mcp.models import (
    SCOPE_PYTHON_ONLY,
    KGError,
    NodeNotFoundError,
    NodeType,
    is_non_python_filename,
)
from kg_mcp.symbol_reader import (
    CONTINUATION_MAX_MATCHES,
    SymbolEntry,
    SymbolReader,
    answer_symbols,
    is_nested,
    is_symbol_name,
    not_found_note,
    similar_names,
    symbol_matcher,
)
from kg_mcp.tools import (
    ForgivingHasRelationParam,
    ForgivingMissingRelationParam,
    ForgivingNodeTypeParam,
    ForgivingRelationsParam,
    MCPServer,
    NodeIdParam,
    NodeIdsParam,
    PrefixParam,
    RelationListParam,
    ToolContext,
    check_metadata_size,
    format_error,
    forgiving_int,
    guarded_tool,
    instrument_tool,
    resolve_within,
)
from kg_mcp.tools._missing import explain_failed_items, explain_missing, is_plain_missing


#: Tools registered in --read-only mode (all others in this module mutate the graph).
READ_ONLY_CRUD_TOOLS: tuple[str, ...] = ("kg_list_schema", "kg_get_node", "kg_search_nodes")


def register_crud_tools(
    mcp: MCPServer,
    ctx: ToolContext,
    *,
    read_only: bool = False,
    core_only: bool = False,
) -> None:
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

    if not core_only:
        @mcp.tool()
        @instrument_tool(ctx)
        @guarded_tool(ctx)
        def kg_list_schema(detail: bool = False) -> dict[str, Any]:
            """What node types and relations exist? Ex: kg_list_schema() or kg_list_schema(detail=True)."""
            schema = ctx.graph.registry.describe_schema(detail=detail)
            if detail:
                return {"ok": True, "strict_types": ctx.graph.strict_types, **schema}
            return {"ok": True, **schema}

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
    @guarded_tool(ctx, hold_lock=False)  # missing names are explained from files, after the lock
    def kg_get_node(
        node_id: NodeIdParam | None = None,
        include_edges: str = "limited",
        edge_limit: Annotated[
            int, *forgiving_int(field_name="edge_limit", ge=0, le=1000, clamp_max=False)
        ] = 20,
        relations: ForgivingRelationsParam = None,
        node_ids: NodeIdsParam = None,
    ) -> dict[str, Any]:
        """Inspect a node (or batch of up to 50 via node_ids). Ex: kg_get_node(node_id='pkg/a.py') or kg_get_node(node_ids=['pkg/a.py', 'pkg/b.py']).

        include_edges: 'summary', 'limited' (default), 'full'. Batch node_ids returns type, parent_id, and degree counts without edge lists.
        """
        from kg_mcp.models import GraphValidationError

        if (node_id is None) == (node_ids is None):
            raise GraphValidationError("Pass either node_id or node_ids (not both).")

        if node_ids is not None:
            results: list[dict[str, Any]] = []
            errors_count = 0
            with ctx.graph.lock:
                for raw_id in dict.fromkeys(node_ids):
                    try:
                        resolved_id, resolved_from = ctx.graph.resolve_read_node_id(raw_id)
                        summary = ctx.graph.get_node_summary(resolved_id)
                        if resolved_from is not None:
                            summary["resolved_from"] = resolved_from
                        results.append(summary)
                    except KGError as exc:
                        errors_count += 1
                        err = format_error(exc)
                        err["id"] = raw_id
                        results.append(err)
            payload: dict[str, Any] = {
                "ok": True,
                "count": len(results),
                "results": results,
                "complete": errors_count == 0,
            }
            if errors_count:
                payload["errors_count"] = errors_count
                explain_failed_items(ctx, "kg_get_node", payload, "id")
            return payload

        assert node_id is not None
        try:
            with ctx.graph.lock:
                resolved_id, resolved_from = ctx.graph.resolve_read_node_id(node_id)
                details = ctx.graph.get_node_details(
                    resolved_id,
                    include_edges=include_edges,  # type: ignore[arg-type]
                    edge_limit=edge_limit,
                    relations=relations,
                )
        except NodeNotFoundError as exc:
            if is_plain_missing(exc):
                explained = explain_missing(ctx, "kg_get_node", [node_id])
                if node_id in explained:
                    message, next_call = explained[node_id]
                    raise GraphValidationError(message, next_call=next_call) from exc
            raise
        payload = {"ok": True, **details}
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
    @guarded_tool(ctx, hold_lock=False)  # the source files are read after the lock is released
    def kg_search_nodes(
        query: Annotated[str, Field(max_length=MAX_QUERY_CHARS)] | None = None,
        node_type: ForgivingNodeTypeParam = None,
        within: PrefixParam = None,
        has_relation: ForgivingHasRelationParam = None,
        missing_relation: ForgivingMissingRelationParam = None,
        limit: Annotated[int, *forgiving_int(field_name="limit", ge=1, le=200)] = 25,
        query_fields: Literal["all", "name"] | None = None,
        case_sensitive: bool = False,
        offset: Annotated[int, *forgiving_int(field_name="offset", ge=0)] = 0,
    ) -> dict[str, Any]:
        """Find nodes by name or structure (for degree ranking use kg_rank). Ex: kg_search_nodes(query='Graph', node_type='class', within='pkg/').

        query_fields: 'all' or 'name' (auto 'name' for file/class). within='pkg/' scopes IDs.
        """
        return search_nodes(
            ctx,
            query=query,
            node_type=node_type,
            within=within,
            has_relation=has_relation,
            missing_relation=missing_relation,
            limit=limit,
            query_fields=query_fields,
            case_sensitive=case_sensitive,
            offset=offset,
        )


#: Answer text when the symbol index cannot be read (``--no-source-tools``): says what the graph
#: holds, so that "no node matches" is not read as "no such function or constant".
ONLY_FILES_AND_CLASSES = (
    "Only files and classes are indexed here. Functions, methods, constants, and classes "
    "inside functions or if/try blocks are not."
)


def search_nodes(
    ctx: ToolContext,
    *,
    query: str | None,
    node_type: str | None,
    within: str | None,
    has_relation: str | None,
    missing_relation: str | None,
    limit: int,
    query_fields: Literal["all", "name"] | None,
    case_sensitive: bool,
    offset: int,
) -> dict[str, Any]:
    """Implementation of kg_search_nodes: graph nodes first, then the name lookup in the source.

    ``complete``, ``has_more`` and paging describe graph nodes only; symbols have their own
    counts. The graph lock is held for the graph work and released before any file is read.
    """
    name = query.strip() if isinstance(query, str) and query.strip() else None
    is_name = name is not None and is_symbol_name(name)
    plain = has_relation is None and missing_relation is None and offset == 0
    function_type = node_type in ("function", "method")
    results: dict[str, Any]
    with ctx.graph.lock:
        if function_type and not (is_name and plain):
            results = {
                "matches": [],
                "count": 0,
                "total_matches": 0,
                "complete": True,
                "note": "No function/method nodes in the graph; use kg_read_symbol.",
            }
            if not ctx.source_tools:
                results["note"] = ONLY_FILES_AND_CLASSES
            else:
                args: dict[str, Any] = {"match": "substring"}
                if name:
                    args["symbol"] = name
                else:
                    args["symbol"] = "_"
                    if within:
                        args["within"] = within
                results["next_call"] = {"tool": "kg_read_symbol", "args": args}
            return {"ok": True, **results}
        scope = resolve_within(ctx, within)
        if function_type:  # no graph node is a function: the answer comes from the lookup
            results = {"matches": [], "count": 0, "total_matches": 0, "complete": True}
        else:
            results = ctx.graph.search_nodes(
                query=query,
                node_type=node_type,
                has_relation=has_relation,
                missing_relation=missing_relation,
                limit=limit,
                within=scope,
                include_description=False,
                query_fields=query_fields,
                case_sensitive=case_sensitive,
                offset=offset,
            )
        if node_type == "class":
            for item in results["matches"]:
                if item.get("parent_id") == item["id"].split(":")[0]:
                    del item["parent_id"]  # repeats the ID's file part
        nodes_found = bool(results["total_matches"])
        if not nodes_found and query and is_non_python_filename(query):
            results["scope_boundary"] = SCOPE_PYTHON_ONLY
        lookup = (
            ctx.source_tools
            and is_name
            and plain
            and (node_type in (None, "class", "function", "method") or (node_type == "file" and not nodes_found))
        )
        active: list[str] = []
        if lookup:
            active = [
                n.id
                for n in ctx.graph.list_nodes()
                if n.type == NodeType.FILE and not is_tombstone(n)
            ]
        elif (
            not ctx.source_tools
            and is_name
            and plain
            and node_type in (None, "class", "function", "method")
            and not nodes_found
            and not results.get("description_only_matches")
        ):
            results["note"] = f"No node matches. {ONLY_FILES_AND_CLASSES}"
    if lookup:
        assert name is not None
        _add_symbols(
            ctx, results, name, active, scope, case_sensitive=case_sensitive,
            dedupe_classes=node_type in (None, "class"),
            files_checked=node_type in (None, "file"),
            any_type=node_type is None,
            # "settings.cfg" parses as a dotted name, but it is a file name: no "no such name" note
            file_name=is_non_python_filename(name),
        )
    return {"ok": True, **results}


def _not_listed(entries: list[SymbolEntry], matches: list[dict[str, Any]]) -> list[SymbolEntry]:
    """The entries that are not classes already shown in ``matches``."""
    listed = {item["id"] for item in matches}
    return [
        e for e in entries if not (e.kind == "class" and f"{e.file}:{e.qualified_name}" in listed)
    ]


def _named(results: dict[str, Any]) -> set[str]:
    """Names (``file:qualified_name``) that the answer gives: symbols, more_symbols, class nodes."""
    names = {f"{s['file']}:{s['name']}" for s in results.get("symbols", ())}
    names.update(results.get("more_symbols", ()))
    names.update(item["id"] for item in results.get("matches", ()))
    return names


def _add_symbol_continuation(
    results: dict[str, Any],
    matches: list[SymbolEntry],
    name: str,
    *,
    listed_names: set[str],
    call_args: dict[str, Any],
    case_sensitive: bool,
) -> None:
    """Offer ``kg_read_symbol`` for the omitted symbols if it really names new ones.

    The search ignores case by default and kg_read_symbol does not, and kg_read_symbol lists
    definitions inside functions only when nothing else matches: the call is replayed on the
    same matches here, and offered only if it would name something the answer did not.
    """
    def reach(spelling: str) -> set[str]:
        exact = symbol_matcher(spelling, "exact")
        same_case = [e for e in matches if exact(e)]
        outside = [e for e in same_case if not is_nested(e)]
        return {
            f"{e.file}:{e.qualified_name}"
            for e in (outside or same_case)[:CONTINUATION_MAX_MATCHES]
        }

    best, best_new = name, len(reach(name) - listed_names)
    if best_new == 0 and not case_sensitive:
        # The omitted symbols may be spelled with other case than the query: try each spelling
        # (the part of their name that the query matched) and keep the one naming most new ones.
        folded = symbol_matcher(name, "exact", case_sensitive=False)
        spellings: list[str] = []
        for e in matches:
            if f"{e.file}:{e.qualified_name}" in listed_names or not folded(e):
                continue
            spelling = e.qualified_name.replace("<locals>.", "")[-len(name):]
            if spelling != name and spelling not in spellings and is_symbol_name(spelling):
                spellings.append(spelling)
        for spelling in spellings:
            gained = len(reach(spelling) - listed_names)
            if gained > best_new:
                best, best_new = spelling, gained
    if best_new:
        args = {**call_args, "symbol": best}
        results["next_call"] = {"tool": "kg_read_symbol", "args": args}


def _add_symbols(
    ctx: ToolContext,
    results: dict[str, Any],
    name: str,
    active_files: list[str],
    scope: str | None,
    *,
    case_sensitive: bool,
    dedupe_classes: bool,
    files_checked: bool,
    any_type: bool,
    file_name: bool,
) -> None:
    """Add what the source holds under ``name``: ``symbols``, else ``similar_symbols`` or a note.

    Runs without the graph lock. The note appears only when no graph node matches either. Similar
    names appear then too, and with ``any_type`` also next to nodes that merely contain the name:
    those nodes must not look like everything there is.
    """
    file_scope = scope.split(":", 1)[0] if scope else None
    reader = SymbolReader(ctx.workspace_root, ctx.symbol_cache)
    candidates, unresolved = reader.candidate_files_counted(active_files, file_scope)
    # One pass serves both questions: every exact match is also a substring match, and the two
    # modes share one file pre-filter, so no file is read twice.
    scan = reader.lookup(candidates, name, "substring")
    exact = symbol_matcher(name, "exact", case_sensitive=case_sensitive)
    entries = [e for e in scan.matches if exact(e)]
    named = bool(entries)
    if dedupe_classes:  # only classes on this page: one on a later page would go unmentioned
        entries = _not_listed(entries, results["matches"])
    if entries:
        # As in kg_read_symbol, definitions inside functions are a fallback: with any other match
        # only their number is given, so both tools report the same total for a name.
        outside = [e for e in entries if not is_nested(e)]
        hidden = len(entries) - len(outside) if outside else 0
        listed = outside or entries
        call_args = {
            "symbol": name, **({"within": scope} if scope else {}),
            "max_matches": CONTINUATION_MAX_MATCHES,
        }
        answer = answer_symbols(
            listed, file_scope, hidden, {"tool": "kg_read_symbol", "args": call_args}
        )
        results.update(answer)
        if "symbols_omitted" in answer and ":" not in (scope or ""):
            _add_symbol_continuation(
                results, scan.matches, name, listed_names=_named(results), call_args=call_args,
                case_sensitive=case_sensitive,
            )
        return
    if named or file_name:
        return
    nodes_found = bool(results["total_matches"])
    if scan.matches:  # no exact name, so every substring match is a similar one
        if any_type or not nodes_found:
            if similar := _not_listed(scan.matches, results["matches"]):
                results["similar_symbols"] = similar_names(similar)
    elif not nodes_found and not results.get("description_only_matches"):
        searched = max(0, len(candidates) - scan.files_not_read)
        results["note"] = not_found_note(
            searched, scan.files_not_read + unresolved, files_checked=files_checked,
            scope=file_scope,
        )
