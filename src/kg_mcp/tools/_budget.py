"""Response-size budget for MCP tool payloads (compact-JSON characters).

Oversized list fields are trimmed in a fixed per-tool order (nearest/most relevant items are
kept first), and a ``truncation`` block records exactly how many items each path lost. Count and
total fields are never rewritten, so they always describe the untruncated result.
"""

from __future__ import annotations

import copy
import json
from typing import Any

from kg_mcp.models import ResponseTooLargeError

TRIM_SPECS: dict[str, tuple[str, ...]] = {
    "kg_rank": ("results",),
    "kg_importers": ("results", "by_depth.*"),
    "kg_imports": ("results", "by_depth.*"),
    "kg_subclasses": ("results", "by_depth.*"),
    "kg_bases": ("results", "by_depth.*"),
    "kg_topological_sort": ("order", "cycle_fallback_edges", "cycle_groups"),
    "kg_analyze_blast_radius": (
        "transitive_impacts",
        "affected_by_hop.*",
        "affected_nodes",
        "direct_impacts",
    ),
    "kg_graph_stats": ("orphan_nodes", "tombstoned_nodes"),
    "kg_search_nodes": ("matches",),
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
    "kg_rank": "Lower top, raise at_least, or pass within='pkg/'.",
    "kg_importers": "Use transitive=False for direct importers or kg_analyze_blast_radius for counts.",
    "kg_imports": "Use transitive=False for direct imports.",
    "kg_subclasses": "Use transitive=False for direct subclasses.",
    "kg_bases": "Use transitive=False for direct bases.",
    "kg_topological_sort": "Pass subset_nodes to scope the order.",
    "kg_analyze_blast_radius": (
        "Nearest hops are kept; counts_by_relation and total_affected are complete."
    ),
    "kg_graph_stats": "Use kg_search_nodes(node_type='file') to list files.",
    "kg_search_nodes": "Refine query/node_type or lower limit.",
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


def apply_response_budget(tool: str, payload: dict[str, Any], max_chars: int) -> dict[str, Any]:
    """Return payload trimmed so its compact-JSON size is <= max_chars (see module docstring)."""
    if payload.get("ok") is False:
        return payload
    size = payload_size(payload)
    if size <= max_chars:
        return payload

    specs = TRIM_SPECS.get(tool)
    if specs is None:
        return payload
    hint = HINTS.get(tool, "")
    original_lengths = {path: _path_length(payload, path) for path in specs}

    def candidate(trims: dict[str, int]) -> dict[str, Any]:
        result = copy.copy(payload)
        omitted: dict[str, int] = {}
        for path, keep in trims.items():
            _trim_path(result, path, keep)
            lost = original_lengths[path] - keep
            if lost > 0:
                omitted[path] = lost
        result["truncated"] = True
        result["complete"] = False
        result["truncation"] = {
            "max_chars": max_chars,
            "omitted": omitted,
            "omitted_total": sum(omitted.values()),
            "hint": hint,
        }
        return result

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


__all__ = ["HINTS", "TRIM_SPECS", "apply_response_budget", "payload_size"]
