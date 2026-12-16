"""A name that is not a graph node but is defined in the source (a function, constant, ...).

Shared by the lineage tools and ``kg_get_node``: after a plain "does not exist" error, the name
is looked up in the source and the error says what it is and where it is defined. The files are
read without the graph lock, and never with ``--no-source-tools``.
"""

from __future__ import annotations

from typing import Any

from kg_mcp.engine import is_tombstone
from kg_mcp.models import NodeNotFoundError, NodeType
from kg_mcp.symbol_reader import (
    SymbolEntry,
    SymbolReader,
    is_symbol_name,
    normalize_file_id,
)
from kg_mcp.tools import ToolContext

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


def is_plain_missing(exc: NodeNotFoundError) -> bool:
    """A plain "does not exist" (not ambiguous, not a scope, not a non-Python file)."""
    return (
        type(exc) is NodeNotFoundError
        and not exc.candidates
        and exc.scope_boundary is None
        and str(exc).endswith("does not exist.")
    )


def symbol_target(raw: Any) -> tuple[str | None, str] | None:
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


def explain_missing(
    ctx: ToolContext, tool_name: str, raw_ids: list[str]
) -> dict[str, tuple[str, dict[str, Any] | None]]:
    """For each id that names a function or constant: ``(message, next_call)``.

    Runs after a "not found" error, without the graph lock, and never with ``--no-source-tools``.
    All ids share one scan of the files.
    """
    targets = {raw: t for raw in raw_ids if (t := symbol_target(raw)) is not None}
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
            explained[raw] = describe(ctx, tool_name, raw, entries)
    return explained


def describe(
    ctx: ToolContext, tool_name: str, raw: str, entries: list[SymbolEntry]
) -> tuple[str, dict[str, Any] | None]:
    file_tool = tool_name in ("kg_importers", "kg_imports")
    needs = "a file" if file_tool else "a class"
    if tool_name == "kg_get_node":
        needs = "a file or a class that is a graph node"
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
    if tool_name == "kg_get_node":  # the one definition, as kg_read_symbol returns it
        return (
            f"{message} The next call reads this definition.",
            {
                "tool": "kg_read_symbol",
                "args": {"symbol": entry.qualified_name, "file_path": entry.file},
            },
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


def explain_failed_items(
    ctx: ToolContext, tool_name: str, payload: dict[str, Any], id_key: str = "node_id"
) -> None:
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
        and isinstance(item.get(id_key), str)
    ]
    if not failed:
        return
    explained = explain_missing(ctx, tool_name, [item[id_key] for item in failed])
    for item in failed:
        if item[id_key] in explained:
            message, next_call = explained[item[id_key]]
            item["error_type"] = "GraphValidationError"
            item["error"] = message
            if next_call is not None:
                item["next_call"] = next_call
