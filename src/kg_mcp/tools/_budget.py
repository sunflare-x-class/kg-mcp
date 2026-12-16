"""Response-size budget and continuation calls for MCP tool payloads (compact-JSON characters).

Oversized list fields are trimmed in a fixed per-tool order (nearest/most relevant items are
kept first), and a ``truncation`` block records exactly how many items each path lost. Count and
total fields are never rewritten, so they always describe the untruncated result.

``add_next_call`` is the single place that turns "there is more" (engine paging or trimming) into
an executable ``next_call``; the returned payload, including that call, fits the budget.
"""

from __future__ import annotations

import copy
import json
from typing import Any

from kg_mcp.engine import LayeredKnowledgeGraph
from kg_mcp.models import ResponseTooLargeError

TRIM_SPECS: dict[str, tuple[str, ...]] = {
    "kg_rank": ("results", "counting_links_from_anywhere.*"),
    "kg_packages": ("edges", "packages"),
    "kg_importers": ("results", "by_depth.*"),
    "kg_imports": ("results", "by_depth.*"),
    "kg_subclasses": ("results", "by_depth.*"),
    "kg_bases": ("results", "by_depth.*"),
    "kg_topological_sort": ("order", "cycle_fallback_edges", "cycle_groups"),
    "kg_analyze_blast_radius": (
        # The first two repeat affected_by_hop, so the nearest hops survive.
        "transitive_impacts",
        "direct_impacts",
        "affected_nodes",
        "affected_by_hop.*",
    ),
    "kg_graph_stats": ("orphan_nodes", "tombstoned_nodes"),
    "kg_search_nodes": ("matches", "more_symbols", "symbols"),
    "kg_get_node": ("results", "incoming.*", "outgoing.*"),
    "kg_find_path": ("paths",),
    "kg_trace_requirement_coverage": (
        "requirements",
        "covered_requirements",
        "leaf_requirements",
        "untested_gaps",
        "unimplemented_gaps",
        "tombstoned_gaps",
        "uncovered_gaps",
    ),
    "kg_sync_python_ast": ("warnings", "semantic_edges_at_risk"),
    "kg_relink_node": ("edges_skipped",),
    "kg_read_symbol": ("matches", "symbols"),
}

HINTS: dict[str, str] = {
    "kg_rank": "Follow next_call for the rest, or pass within='pkg/'.",
    "kg_packages": "Pass within='pkg/' or a lower depth; edges_total is complete.",
    "kg_importers": "Use transitive=False for direct importers or kg_analyze_blast_radius for counts.",
    "kg_imports": "Use transitive=False for direct imports.",
    "kg_subclasses": "Use transitive=False for direct subclasses.",
    "kg_bases": "Use transitive=False for direct bases.",
    "kg_topological_sort": "Pass subset_nodes to scope the order.",
    "kg_analyze_blast_radius": (
        "Nearest hops are kept; total_affected, counts_by_hop and counts_by_package are complete."
    ),
    "kg_graph_stats": "Use kg_search_nodes(node_type='file') to list files.",
    "kg_search_nodes": "Follow next_call for the rest, or refine query/within.",
    "kg_get_node": "Pass relations=[...] or include_edges='limited' with a smaller edge_limit.",
    "kg_find_path": "Lower max_paths or restrict relations.",
    "kg_trace_requirement_coverage": "Trace a narrower sub-requirement.",
    "kg_sync_python_ast": "warnings_by_kind holds complete counts.",
    "kg_relink_node": "",
    "kg_read_symbol": "Pass file_path, within or a qualified name to narrow.",
}


def payload_size(payload: Any) -> int:
    """Size of a payload in compact-JSON characters (the unit of max_response_chars)."""
    return len(json.dumps(payload, ensure_ascii=False, separators=(",", ":"), default=str))


def _sorted_keys(mapping: dict[str, Any]) -> list[str]:
    digit_keys = sorted((k for k in mapping if str(k).isdigit()), key=lambda k: int(k))
    other_keys = sorted(k for k in mapping if not str(k).isdigit())
    return [*digit_keys, *other_keys]


def _path_length(payload: dict[str, Any], path: str) -> int:
    if path.endswith(".*"):
        value = payload.get(path[:-2])
        if not isinstance(value, dict):
            return 0
        return sum(len(v) for v in value.values() if isinstance(v, list))
    value = payload.get(path)
    return len(value) if isinstance(value, list) else 0


def _trim_path(result: dict[str, Any], path: str, keep: int) -> None:
    """Keep the first ``keep`` items of path in result (replacing, never mutating, containers)."""
    if path.endswith(".*"):
        field = path[:-2]
        value = result.get(field)
        if not isinstance(value, dict):
            return
        trimmed: dict[str, Any] = {}
        remaining = keep
        for key in _sorted_keys(value):
            items = value[key]
            if not isinstance(items, list):
                trimmed[key] = items
                continue
            if remaining <= 0:
                continue
            trimmed[key] = items[:remaining]
            remaining -= len(trimmed[key])
        result[field] = trimmed
        return
    value = result.get(path)
    if isinstance(value, list):
        result[path] = value[:keep]


#: Lists that only repeat another field: {tool: (repeated lists, fields that hold every item)}.
#: They are dropped whole instead of trimmed (an empty "direct_impacts" would read as "none"), and
#: dropping only these loses nothing, so the result stays as complete as it was.
_REPEATED_LISTS: dict[str, tuple[frozenset[str], tuple[str, ...]]] = {
    "kg_analyze_blast_radius": (
        frozenset({"transitive_impacts", "direct_impacts"}),
        ("affected_by_hop", "affected_nodes"),
    ),
}

#: Paged tools: (list field, page-size parameter).
_PAGED_TOOLS: dict[str, tuple[str, str]] = {
    "kg_rank": ("results", "top"),
    "kg_search_nodes": ("matches", "limit"),
}
_LINEAGE_TOOLS = ("kg_importers", "kg_imports", "kg_subclasses", "kg_bases")


def _narrower_scope(ids: list[str], within: str) -> str | None:
    """Largest directory holding some but not all ``ids``, below ``within`` (None if none)."""
    base = within
    while True:
        counts: dict[str, int] = {}
        for nid in ids:
            bucket = LayeredKnowledgeGraph._package_bucket(nid, 1 if base else 2, base)
            if bucket.endswith("/") and bucket != base and bucket.startswith(base):
                counts[bucket] = counts.get(bucket, 0) + 1
        if not counts:
            return None
        bucket = min(counts, key=lambda key: (-counts[key], key))
        if counts[bucket] < len(ids):
            return bucket
        base = bucket  # everything lives below this directory: look one level deeper


def _page_next_call(
    tool: str, result: dict[str, Any], args: dict[str, Any], original: dict[str, Any]
) -> dict[str, Any] | None:
    field, size_param = _PAGED_TOOLS[tool]
    kept, page = len(result.get(field) or ()), len(original.get(field) or ())
    trimmed = kept < page
    if kept == 0 or not (trimmed or result.get("has_more")):
        return None
    next_args = {**args, "offset": args.get("offset", 0) + kept}
    if tool == "kg_rank" and "at_least" not in args:
        # A top-K question: finish the requested K, then stop. Rows past K were not asked for.
        if not trimmed:
            return None
        next_args[size_param] = page - kept
    return next_args


def _lineage_next_call(
    result: dict[str, Any], args: dict[str, Any], original: dict[str, Any]
) -> dict[str, Any] | None:
    if original.get("combine") == "each":
        kept = len(result["results"])
        rest = [item["node_id"] for item in original["results"][kept:]]
        if kept:
            return {**args, "node_ids": rest}
        # Not even one item fits: the single-node form trims inside the item instead.
        single = {k: v for k, v in args.items() if k not in ("node_ids", "combine")}
        return {**single, "node_id": rest[0]}
    by_depth = original.get("by_depth")
    ids = (
        [nid for group in by_depth.values() for nid in group]
        if isinstance(by_depth, dict)
        else list(original.get("results") or ())
    )
    scope = _narrower_scope(ids, original.get("within", ""))
    return {**args, "within": scope} if scope is not None else None


def _blast_next_call(
    result: dict[str, Any], args: dict[str, Any], original: dict[str, Any]
) -> tuple[str, dict[str, Any]]:
    """Continuation of a trimmed blast radius.

    Narrowing ``within`` here would switch to inside-only traversal and silently change the
    numbers, so a single-relation import/inheritance query continues on the lineage tool, whose
    ``within`` filters the same set. Anything else falls back to the complete counts.
    """
    target = original["target_node"]
    lineage = {"depends_on": "kg_importers", "inherits_from": "kg_subclasses"}
    relations = original.get("active_impact_relations") or []
    if (
        len(relations) == 1
        and relations[0] in lineage
        and not {"within", "max_hops", "include_cycle_fallback"} & set(args)
        and target.endswith(".py") == (relations[0] == "depends_on")
    ):
        key = "affected_nodes" if "affected_nodes" in original else "affected_by_hop"
        items = original[key]
        if isinstance(items, dict):
            items = [item for group in items.values() for item in group]
        scope = _narrower_scope([item["id"] for item in items], "")
        if scope is not None:
            return lineage[relations[0]], {
                "node_id": target, "transitive": True, "within": scope,
            }
    return "kg_analyze_blast_radius", {
        **{k: v for k, v in args.items() if k != "compact"}, "summary_only": True,
    }


def add_next_call(
    tool: str,
    result: dict[str, Any],
    call_args: dict[str, Any] | None,
    original: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Append an executable ``next_call`` when ``result`` is a page or a trimmed ``original``.

    ``call_args`` are the arguments the tool ran with (defaults omitted). A tool that already set
    its own ``next_call`` keeps it.
    """
    if call_args is None or "next_call" in result or result.get("ok") is False:
        return result
    original = original if original is not None else result
    trimmed = bool(result.get("truncated"))
    next_tool, next_args = tool, None
    if tool in _PAGED_TOOLS:
        next_args = _page_next_call(tool, result, call_args, original)
    elif trimmed and tool in _LINEAGE_TOOLS:
        next_args = _lineage_next_call(result, call_args, original)
    elif trimmed and tool == "kg_analyze_blast_radius":
        next_tool, next_args = _blast_next_call(result, call_args, original)
    if next_args is not None:
        result["next_call"] = {"tool": next_tool, "args": next_args}
    return result


def apply_response_budget(
    tool: str,
    payload: dict[str, Any],
    max_chars: int,
    call_args: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return payload trimmed so its compact-JSON size is <= max_chars (see module docstring).

    With ``call_args``, a partial result also carries the ``next_call`` that continues it.
    """
    if payload.get("ok") is False:
        return payload
    original = payload
    symbol_call = None
    if tool == "kg_search_nodes" and "symbols_total" in payload and "next_call" in payload:
        # The call that continues the symbols: the graph nodes' own paging call comes first.
        original = {k: v for k, v in payload.items() if k != "next_call"}
        symbol_call = payload["next_call"]

    def with_symbol_call(result: dict[str, Any]) -> dict[str, Any]:
        if symbol_call is not None:
            result["symbols_next_call" if "next_call" in result else "next_call"] = symbol_call
        return result

    payload = with_symbol_call(add_next_call(tool, dict(original), call_args))
    size = payload_size(payload)
    if size <= max_chars:
        return payload

    specs = TRIM_SPECS.get(tool)
    if specs is None:
        return payload
    hint = HINTS.get(tool, "")
    original_lengths = {path: _path_length(payload, path) for path in specs}
    repeated, holders = _REPEATED_LISTS.get(tool, (frozenset(), ()))
    full_field = next((name for name in holders if name in original), None)

    def candidate(trims: dict[str, int]) -> dict[str, Any]:
        result = copy.copy(original)
        omitted: dict[str, int] = {}
        for path, keep in trims.items():
            lost = original_lengths[path] - keep
            if lost > 0 and path in repeated:
                del result[path]
                lost = original_lengths[path]
            else:
                _trim_path(result, path, keep)
            if lost > 0:
                omitted[path] = lost
        if tool == "kg_search_nodes" and {"symbols", "more_symbols"} & set(omitted):
            # Symbols are not graph nodes: cutting them is reported by symbols_omitted and
            # leaves complete, has_more and paging about nodes only.
            result["symbols_omitted"] = (
                original.get("symbols_omitted", 0)
                + omitted.pop("symbols", 0)
                + omitted.pop("more_symbols", 0)
            )
            if not result.get("more_symbols") and "more_symbols" in result:
                del result["more_symbols"]
            if not omitted:
                return with_symbol_call(result)
        result["truncated"] = True
        result["complete"] = False
        result["truncation"] = {
            "max_chars": max_chars,
            "omitted": omitted,
            "omitted_total": sum(omitted.values()),
            "hint": hint,
        }
        if full_field is not None and repeated.issuperset(omitted):
            result["complete"] = original.get("complete", True)
            result["truncation"]["hint"] = f"Nothing is missing: {full_field} lists every item."
            return result
        if tool in _PAGED_TOOLS:
            result["has_more"] = True
        return with_symbol_call(add_next_call(tool, result, call_args, original))

    def fits(trims: dict[str, int]) -> bool:
        return payload_size(candidate(trims)) <= max_chars

    trims: dict[str, int] = {}
    for path in specs:
        total = original_lengths[path]
        if total == 0:
            continue
        if not fits({**trims, path: 0}):
            trims[path] = 0
            continue
        lo, hi = 0, total  # invariant: fits(lo)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if fits({**trims, path: mid}):
                lo = mid
            else:
                hi = mid - 1
        trims[path] = lo
        return candidate(trims)

    from kg_mcp.tools import format_error  # local import: tools/__init__ imports this module

    error = format_error(
        ResponseTooLargeError(
            f"Response of {size} chars exceeds max_response_chars={max_chars} even after "
            f"truncation; {hint}"
        )
    )
    error["size_chars"] = size
    return error


__all__ = ["HINTS", "TRIM_SPECS", "add_next_call", "apply_response_budget", "payload_size"]
