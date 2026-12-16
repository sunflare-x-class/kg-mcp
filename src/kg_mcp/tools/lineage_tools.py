"""Intent-named lineage MCP tools: kg_importers, kg_imports, kg_subclasses, kg_bases."""

from __future__ import annotations

from typing import Any, Literal

from kg_mcp.engine import is_tombstone
from kg_mcp.models import GraphValidationError, KGError, NodeNotFoundError, NodeType
from kg_mcp.symbol_reader import (
    SymbolEntry,
    SymbolReader,
    is_symbol_name,
    normalize_file_id,
)
from kg_mcp.tools import (
    ForgivingCombineParam,
    MCPServer,
    NodeIdParam,
    NodeIdsParam,
    PrefixParam,
    ToolContext,
    format_error,
    guarded_tool,
    instrument_tool,
    resolve_within,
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


def _resolve_lineage_node(
    ctx: ToolContext,
    node_id: str,
    expected_type: NodeType,
    tool_name: str,
) -> tuple[str, str | None]:
    resolved_id, resolved_from = ctx.graph.resolve_read_node_id(node_id)
    node = ctx.graph.get_node(resolved_id)

    if node.type != expected_type:
        if expected_type == NodeType.FILE:
            if node.type == NodeType.CLASS:
                file_hint = _class_file_hint(ctx, resolved_id)
                next_call = (
                    {"tool": tool_name, "args": {"node_id": file_hint}}
                    if file_hint
                    else {
                        "tool": "kg_subclasses" if tool_name == "kg_importers" else "kg_bases",
                        "args": {"node_id": resolved_id},
                    }
                )
                raise GraphValidationError(
                    f"'{resolved_id}' is a class, not a file.",
                    next_call=next_call,
                )
            raise GraphValidationError(
                f"'{resolved_id}' has type '{node.type.value}', expected 'file'.",
                next_call={"tool": "kg_get_node", "args": {"node_id": resolved_id}},
            )

        # expected_type == NodeType.CLASS
        if node.type == NodeType.FILE:
            classes = _file_classes(ctx, resolved_id)
            if classes:
                raise GraphValidationError(
                    f"'{resolved_id}' is a file, not a class. Classes in file: [{', '.join(classes[:10])}].",
                    next_call={"tool": tool_name, "args": {"node_id": classes[0]}},
                )
            raise GraphValidationError(
                f"'{resolved_id}' is a file with no classes, not a class.",
                next_call={
                    "tool": "kg_importers" if tool_name == "kg_subclasses" else "kg_imports",
                    "args": {"node_id": resolved_id},
                },
            )
        raise GraphValidationError(
            f"'{resolved_id}' has type '{node.type.value}', expected 'class'.",
            next_call={"tool": "kg_get_node", "args": {"node_id": resolved_id}},
        )
    return resolved_id, resolved_from


def _run_lineage_query(
    ctx: ToolContext,
    *,
    node_id: str | None,
    node_ids: list[str] | None,
    combine: str,
    expected_type: NodeType,
    relation: str,
    kind: Literal["ancestors", "descendants"],
    answer_template: str,
    plural_label: str,
    transitive: bool,
    within: str | None,
) -> dict[str, Any]:
    """Run a lineage query and echo the normalized ``within`` scope as the last key.

    The graph lock covers the graph work only. A name that is not a node but is a function or
    constant in the source is explained after the lock is released, since that reads files.
    """
    tool_name = _tool_name(expected_type, kind)
    try:
        with ctx.graph.lock:
            payload = _locked_lineage(
                ctx, node_id=node_id, node_ids=node_ids, combine=combine,
                expected_type=expected_type, relation=relation, kind=kind,
                answer_template=answer_template, plural_label=plural_label,
                transitive=transitive, within=within,
            )
    except NodeNotFoundError as exc:
        if node_id is not None and _is_plain_missing(exc):
            explained = _explain_missing(ctx, tool_name, [node_id])
            if node_id in explained:
                message, next_call = explained[node_id]
                raise GraphValidationError(message, next_call=next_call) from exc
        raise
    if node_ids is not None:
        _explain_failed_items(ctx, tool_name, payload)
    return payload


def _tool_name(expected_type: NodeType, kind: Literal["ancestors", "descendants"]) -> str:
    if expected_type == NodeType.FILE:
        return "kg_importers" if kind == "ancestors" else "kg_imports"
    return "kg_subclasses" if kind == "ancestors" else "kg_bases"


def _locked_lineage(
    ctx: ToolContext,
    *,
    node_id: str | None,
    node_ids: list[str] | None,
    combine: str,
    expected_type: NodeType,
    relation: str,
    kind: Literal["ancestors", "descendants"],
    answer_template: str,
    plural_label: str,
    transitive: bool,
    within: str | None,
) -> dict[str, Any]:
    scope = resolve_within(ctx, within)
    payload = _lineage_payload(
        ctx,
        node_id=node_id,
        node_ids=node_ids,
        combine=combine,
        expected_type=expected_type,
        relation=relation,
        kind=kind,
        answer_template=answer_template,
        plural_label=plural_label,
        transitive=transitive,
        within=scope,
    )
    if transitive:
        for item in payload["results"] if payload.get("combine") == "each" else [payload]:
            _add_counts(ctx, item, scope)
    if scope is not None:
        payload["within"] = scope
    return payload


# -- a function or constant given where a file or class is needed -------------------------------

_KIND_LABELS = {
    "function": "a function",
    "async_function": "an async function",
    "method": "a method",
    "async_method": "an async method",
    "class": "a class that is not a graph node",
    "constant": "a module-level constant",
    "attribute": "a class attribute",
}
MAX_LISTED_DEFINITIONS = 5


def _is_plain_missing(exc: NodeNotFoundError) -> bool:
    """A plain "does not exist" (not ambiguous, not a scope, not a non-Python file)."""
    return (
        type(exc) is NodeNotFoundError
        and not exc.candidates
        and exc.scope_boundary is None
        and str(exc).endswith("does not exist.")
    )


def _symbol_target(raw: Any) -> tuple[str | None, str] | None:
    """``(file or None, name)`` when ``raw`` looks like ``name``, ``Class.name`` or ``f.py:name``."""
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    file_part = None
    if ":" in text:
        left, right = text.rsplit(":", 1)
        if not left.endswith(".py") or not right:
            return None
        file_part, text = normalize_file_id(left), right
    return (file_part, text) if is_symbol_name(text) else None


def _explain_missing(
    ctx: ToolContext, tool_name: str, raw_ids: list[str]
) -> dict[str, tuple[str, dict[str, Any] | None]]:
    """For each id that names a function or constant: ``(message, next_call)``.

    Runs after a "not found" error, without the graph lock, and never with ``--no-source-tools``.
    All ids share one scan of the files.
    """
    targets = {raw: t for raw in raw_ids if (t := _symbol_target(raw)) is not None}
    if not targets or not ctx.source_tools:
        return {}
    with ctx.graph.lock:
        active = [
            n.id for n in ctx.graph.list_nodes() if n.type == NodeType.FILE and not is_tombstone(n)
        ]
    reader = SymbolReader(ctx.workspace_root, ctx.symbol_cache)
    candidates, _unresolved = reader.candidate_files_counted(active, None)
    found = reader.lookup_many(candidates, [name for _file, name in targets.values()])
    explained: dict[str, tuple[str, dict[str, Any] | None]] = {}
    for raw, (file_part, name) in targets.items():
        entries = [e for e in found.get(name, []) if file_part is None or e.file == file_part]
        if entries:
            explained[raw] = _describe(ctx, tool_name, raw, entries)
    return explained


def _describe(
    ctx: ToolContext, tool_name: str, raw: str, entries: list[SymbolEntry]
) -> tuple[str, dict[str, Any] | None]:
    file_tool = tool_name in ("kg_importers", "kg_imports")
    needs = "a file" if file_tool else "a class"
    if len(entries) > 1:
        shown = ", ".join(
            f"{e.file}:{e.start_line} ({e.kind})" for e in entries[:MAX_LISTED_DEFINITIONS]
        )
        more = len(entries) - MAX_LISTED_DEFINITIONS
        return (
            f"'{raw}' is not a node: {tool_name} takes {needs}, and this name is defined "
            f"{len(entries)} times in the source: {shown}"
            f"{f' and {more} more' if more > 0 else ''}.",
            None,
        )
    entry = entries[0]
    name = entry.qualified_name.replace("<locals>.", "")
    message = (
        f"'{raw}' is {_KIND_LABELS.get(entry.kind, entry.kind)} defined at "
        f"{entry.file}:{entry.start_line}, not a node: {tool_name} takes {needs}."
    )
    if not file_tool:
        return message, None
    with ctx.graph.lock:
        file_node = ctx.graph._nodes.get(entry.file)
        is_file = file_node is not None and file_node.type == NodeType.FILE
    if not is_file:
        return message, None
    shows = (
        f"which files import {entry.file}, not who uses '{name}'"
        if tool_name == "kg_importers"
        else f"which files {entry.file} imports, not what '{name}' uses"
    )
    return (
        f"{message} The next call shows {shows}: it answers for the whole file.",
        {"tool": tool_name, "args": {"node_id": entry.file}},
    )


def _explain_failed_items(ctx: ToolContext, tool_name: str, payload: dict[str, Any]) -> None:
    """Replace "does not exist" in the failed items of a ``node_ids`` answer (one shared scan)."""
    failed = [
        item
        for item in (*(payload.get("results") or ()), *(payload.get("errors") or ()))
        if isinstance(item, dict)
        and item.get("ok") is False
        and item.get("error_type") == "NodeNotFoundError"
        and not item.get("candidates")
        and "scope_boundary" not in item
        and str(item.get("error", "")).endswith("does not exist.")
        and isinstance(item.get("node_id"), str)
    ]
    if not failed:
        return
    explained = _explain_missing(ctx, tool_name, [item["node_id"] for item in failed])
    for item in failed:
        if item["node_id"] in explained:
            message, next_call = explained[item["node_id"]]
            item["error_type"] = "GraphValidationError"
            item["error"] = message
            if next_call is not None:
                item["next_call"] = next_call


def _add_counts(ctx: ToolContext, item: dict[str, Any], scope: str | None) -> None:
    """Append counts_by_depth and, for large results, counts_by_package to a transitive result."""
    by_depth = item.get("by_depth")
    if by_depth is not None:
        item["counts_by_depth"] = {depth: len(ids) for depth, ids in by_depth.items()}
        ids = [nid for group in by_depth.values() for nid in group]
    else:
        ids = item.get("results") or []
    if len(ids) > ctx.graph.ROLLUP_MIN_ITEMS:
        item["counts_by_package"] = ctx.graph.package_rollup(ids, scope)


def _lineage_payload(
    ctx: ToolContext,
    *,
    node_id: str | None,
    node_ids: list[str] | None,
    combine: str,
    expected_type: NodeType,
    relation: str,
    kind: Literal["ancestors", "descendants"],
    answer_template: str,
    plural_label: str,
    transitive: bool,
    within: str | None,
) -> dict[str, Any]:
    if combine not in ("each", "all"):
        raise GraphValidationError(
            f"Invalid combine '{combine}'. Must be one of: each, all."
        )
    if (node_id is None) == (node_ids is None):
        raise GraphValidationError("Pass either node_id or node_ids (not both).")

    scope_suffix = f" in {within}" if within is not None else ""
    tool_name = (
        ("kg_importers" if kind == "ancestors" else "kg_imports")
        if expected_type == NodeType.FILE
        else ("kg_subclasses" if kind == "ancestors" else "kg_bases")
    )

    if node_id is not None:
        resolved_id, resolved_from = _resolve_lineage_node(ctx, node_id, expected_type, tool_name)
        lineage = ctx.graph.get_lineage_by_depth(
            resolved_id, relation, kind, include_cycle_fallback=True, within=within
        )
        answer = answer_template.format(node_id=resolved_id) + scope_suffix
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
        # NF-05: a finished answer, even an empty one, offers no next_call. The opposite
        # question (kg_imports for an empty kg_importers) is a different question, and the
        # instructions say next_call means "there is more".
        return payload

    assert node_ids is not None
    unique_raw = list(dict.fromkeys(node_ids))
    per_item: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    valid_lineages: list[tuple[str, dict[str, Any]]] = []
    resolved_from_list: list[str] = []

    for raw_id in unique_raw:
        try:
            resolved_id, resolved_from = _resolve_lineage_node(ctx, raw_id, expected_type, tool_name)
            lineage = ctx.graph.get_lineage_by_depth(
                resolved_id, relation, kind, include_cycle_fallback=True, within=within
            )
        except KGError as exc:
            err = format_error(exc)
            err["node_id"] = raw_id
            errors.append(err)
            per_item.append(err)
            continue

        if resolved_from is not None:
            resolved_from_list.append(resolved_from)
        valid_lineages.append((resolved_id, lineage))
        item: dict[str, Any] = {"ok": True, "node_id": resolved_id}
        if transitive:
            item["count"] = lineage["total_all_depths"]
            item["by_depth"] = lineage["by_depth"]
        else:
            item["count"] = len(lineage["direct"])
            item["results"] = lineage["direct"]
            item["total_all_depths"] = lineage["total_all_depths"]
        via_fb = (
            lineage["via_cycle_fallback"]
            if transitive
            else lineage["direct_via_cycle_fallback"]
        )
        if via_fb:
            item["via_cycle_fallback"] = via_fb
        if resolved_from is not None:
            item["resolved_from"] = resolved_from
        per_item.append(item)

    if combine == "each":
        payload = {
            "ok": True,
            "combine": "each",
            "depth": "all" if transitive else "direct",
            "count": len(per_item),
            "results": per_item,
            "complete": len(errors) == 0,
        }
        if errors:
            payload["errors_count"] = len(errors)
        return payload

    # combine == "all" (intersection)
    if errors:
        return {
            "ok": True,
            "combine": "all",
            "depth": "all" if transitive else "direct",
            "count": 0,
            "results": [],
            "errors": errors,
            "complete": False,
        }

    sets: list[set[str]] = []
    fb_union: set[str] = set()
    resolved_ids: list[str] = []
    for resolved_id, lineage in valid_lineages:
        resolved_ids.append(resolved_id)
        if transitive:
            nodes = {nid for ids in lineage["by_depth"].values() for nid in ids}
            fb_union.update(lineage["via_cycle_fallback"])
        else:
            nodes = set(lineage["direct"])
            fb_union.update(lineage["direct_via_cycle_fallback"])
        sets.append(nodes)

    common = sorted(set.intersection(*sets)) if sets else []
    payload = {
        "ok": True,
        "node_ids": resolved_ids,
        "combine": "all",
        "depth": "all" if transitive else "direct",
        "answer": f"common {plural_label} of {', '.join(resolved_ids)}{scope_suffix}",
        "count": len(common),
        "results": common,
        "complete": True,
    }
    common_fb = sorted(fb_union & set(common))
    if common_fb:
        payload["via_cycle_fallback"] = common_fb
    if resolved_from_list:
        payload["resolved_from"] = ", ".join(resolved_from_list)
    return payload


def register_lineage_tools(mcp: MCPServer, ctx: ToolContext) -> None:
    """Register the four intent-named lineage tools on the server instance."""

    @mcp.tool()
    @instrument_tool(ctx)
    @guarded_tool(ctx, hold_lock=False)  # _run_lineage_query takes the lock itself
    def kg_importers(
        node_id: NodeIdParam | None = None,
        transitive: bool = False,
        node_ids: NodeIdsParam = None,
        combine: ForgivingCombineParam = "each",
        within: PrefixParam = None,
    ) -> dict[str, Any]:
        """Files that import this file (or node_ids with combine='each'|'all'). Ex: kg_importers(node_id='pkg/a.py')."""
        return _run_lineage_query(
            ctx,
            node_id=node_id,
            node_ids=node_ids,
            combine=combine,
            expected_type=NodeType.FILE,
            relation="depends_on",
            kind="ancestors",
            answer_template="files that import {node_id}",
            plural_label="importers",
            transitive=transitive,
            within=within,
        )

    @mcp.tool()
    @instrument_tool(ctx)
    @guarded_tool(ctx, hold_lock=False)
    def kg_imports(
        node_id: NodeIdParam | None = None,
        transitive: bool = False,
        node_ids: NodeIdsParam = None,
        combine: ForgivingCombineParam = "each",
        within: PrefixParam = None,
    ) -> dict[str, Any]:
        """Files this file imports (or node_ids with combine='each'|'all'). Ex: kg_imports(node_id='pkg/a.py')."""
        return _run_lineage_query(
            ctx,
            node_id=node_id,
            node_ids=node_ids,
            combine=combine,
            expected_type=NodeType.FILE,
            relation="depends_on",
            kind="descendants",
            answer_template="files that {node_id} imports",
            plural_label="imports",
            transitive=transitive,
            within=within,
        )

    @mcp.tool()
    @instrument_tool(ctx)
    @guarded_tool(ctx, hold_lock=False)
    def kg_subclasses(
        node_id: NodeIdParam | None = None,
        transitive: bool = False,
        node_ids: NodeIdsParam = None,
        combine: ForgivingCombineParam = "each",
        within: PrefixParam = None,
    ) -> dict[str, Any]:
        """Classes that inherit from this class (or node_ids with combine='each'|'all'). Ex: kg_subclasses(node_id='pkg/a.py:Base')."""
        return _run_lineage_query(
            ctx,
            node_id=node_id,
            node_ids=node_ids,
            combine=combine,
            expected_type=NodeType.CLASS,
            relation="inherits_from",
            kind="ancestors",
            answer_template="classes that inherit from {node_id}",
            plural_label="subclasses",
            transitive=transitive,
            within=within,
        )

    @mcp.tool()
    @instrument_tool(ctx)
    @guarded_tool(ctx, hold_lock=False)
    def kg_bases(
        node_id: NodeIdParam | None = None,
        transitive: bool = False,
        node_ids: NodeIdsParam = None,
        combine: ForgivingCombineParam = "each",
        within: PrefixParam = None,
    ) -> dict[str, Any]:
        """Classes this class inherits from (or node_ids with combine='each'|'all'). Ex: kg_bases(node_id='pkg/b.py:Sub')."""
        return _run_lineage_query(
            ctx,
            node_id=node_id,
            node_ids=node_ids,
            combine=combine,
            expected_type=NodeType.CLASS,
            relation="inherits_from",
            kind="descendants",
            answer_template="classes that {node_id} inherits from",
            plural_label="bases",
            transitive=transitive,
            within=within,
        )
