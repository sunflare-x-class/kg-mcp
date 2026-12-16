"""Search, degree ranking and per-package summaries of the graph (read-only)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Literal

from kg_mcp import _engine_text
from kg_mcp.limits import DESC_PREVIEW_CHARS
from kg_mcp.models import GraphValidationError, Node, NodeType

if TYPE_CHECKING:
    from kg_mcp.engine import LayeredKnowledgeGraph


def search_nodes(
    graph: LayeredKnowledgeGraph,
    query: str | None = None,
    node_type: NodeType | str | None = None,
    has_relation: str | None = None,
    missing_relation: str | None = None,
    min_degree: int | None = None,
    max_degree: int | None = None,
    sort_by: Literal["id", "degree", "in_degree", "out_degree"] = "id",
    include_parent: bool = True,
    limit: int = 25,
    *,
    relations: list[str] | None = None,
    id_prefix: str | None = None,
    neighbor_prefix: str | None = None,
    include_description: bool = True,
    scope_prefix: str | None = None,
    within: str | None = None,
    count_outside: bool = False,
    query_fields: Literal["all", "name"] | None = None,
    case_sensitive: bool = False,
    include_cycle_fallback: bool = True,
    offset: int = 0,
) -> dict[str, Any]:
    """Search nodes with text matching, structural predicates, and scoped directional ranking.

    ``scope_prefix`` sets both ``id_prefix`` and ``neighbor_prefix``. With
    ``include_cycle_fallback`` (default), degrees over an acyclic relation also count its
    ``related_to`` cycle_fallback edges (never twice when ``related_to`` is selected).
    Results are fully ordered, so ``offset`` pages are stable while the graph is unchanged.
    """
    if limit < 1:
        raise GraphValidationError("limit must be >= 1.")
    _engine_text.validate_offset(offset)
    if sort_by not in ("id", "degree", "in_degree", "out_degree"):
        raise GraphValidationError(
            f"Invalid sort_by '{sort_by}'. Must be one of: id, degree, in_degree, out_degree."
        )
    if query_fields is not None and query_fields not in ("all", "name"):
        raise GraphValidationError(
            f"Invalid query_fields '{query_fields}'. Must be one of: all, name."
        )
    if min_degree is not None and min_degree < 0:
        raise GraphValidationError("min_degree must be >= 0.")
    if max_degree is not None and max_degree < 0:
        raise GraphValidationError("max_degree must be >= 0.")
    if min_degree is not None and max_degree is not None and min_degree > max_degree:
        raise GraphValidationError("min_degree must be <= max_degree.")

    has_rel_name = (
        graph.registry.get_relation(has_relation).name
        if has_relation is not None
        else None
    )
    missing_rel_name = (
        graph.registry.get_relation(missing_relation).name
        if missing_relation is not None
        else None
    )

    if relations is None:
        degree_rels = [spec.name for spec in graph.registry.active_relations()]
    else:
        if not relations:
            raise GraphValidationError("relations cannot be empty when specified.")
        degree_rels = list(
            dict.fromkeys(graph.registry.get_relation(rel).name for rel in relations)
        )
    fallback_rels: list[str] = (
        [rel for rel in degree_rels if graph.registry.get_relation(rel).acyclic]
        if graph._fallback_enabled(include_cycle_fallback, degree_rels)
        else []
    )

    norm_id_prefix = (
        _engine_text.normalize_prefix(id_prefix, "id_prefix") if id_prefix is not None else None
    )
    norm_neighbor_prefix = (
        _engine_text.normalize_prefix(neighbor_prefix, "neighbor_prefix")
        if neighbor_prefix is not None
        else None
    )
    if within is not None:
        norm_within = _engine_text.normalize_prefix(within, "within")
        norm_id_prefix = norm_within
        norm_neighbor_prefix = None if count_outside else norm_within
    if scope_prefix is not None:
        norm_scope = _engine_text.normalize_prefix(scope_prefix, "scope_prefix")
        for name, value in (
            ("id_prefix", norm_id_prefix),
            ("neighbor_prefix", norm_neighbor_prefix),
        ):
            if value is not None and value != norm_scope:
                raise GraphValidationError(
                    f"scope_prefix '{norm_scope}' conflicts with {name} '{value}'; "
                    f"scope_prefix sets both id_prefix and neighbor_prefix."
                )
        norm_id_prefix = norm_scope
        norm_neighbor_prefix = norm_scope

    resolved_type = graph._parse_node_type(node_type) if node_type is not None else None
    raw_query = query.strip() if query is not None else ""
    needle = raw_query if case_sensitive else raw_query.lower()
    auto_name_mode = (
        query_fields is None
        and bool(needle)
        and resolved_type in (NodeType.FILE, NodeType.CLASS)
    )
    effective_query_fields: Literal["all", "name"] = (
        query_fields if query_fields is not None else ("name" if auto_name_mode else "all")
    )
    description_only_matches = 0
    part_of_out = graph._outgoing.get("part_of", {})

    matched: list[tuple[Node, int, int, int, int, int]] = []
    for node in graph.list_nodes():
        if resolved_type is not None and node.type != resolved_type:
            continue
        if norm_id_prefix is not None and not node.id.startswith(norm_id_prefix):
            continue
        if has_rel_name is not None:
            if not (
                graph._outgoing.get(has_rel_name, {}).get(node.id)
                or graph._incoming.get(has_rel_name, {}).get(node.id)
            ):
                continue
        if missing_rel_name is not None:
            if (
                graph._outgoing.get(missing_rel_name, {}).get(node.id)
                or graph._incoming.get(missing_rel_name, {}).get(node.id)
            ):
                continue

        in_deg, out_deg, fb_in, fb_out = scoped_node_degrees(
            graph,
            node.id, degree_rels, norm_neighbor_prefix, fallback_rels
        )
        total_deg = in_deg + out_deg
        metric_deg = (
            in_deg
            if sort_by == "in_degree"
            else (out_deg if sort_by == "out_degree" else total_deg)
        )
        if min_degree is not None and metric_deg < min_degree:
            continue
        if max_degree is not None and metric_deg > max_degree:
            continue

        if needle:
            if effective_query_fields == "name":
                name_hay = _engine_text.local_name(node)
                name_text = name_hay if case_sensitive else name_hay.lower()
                if needle not in name_text:
                    if auto_name_mode:
                        all_hays = [
                            node.id,
                            node.description,
                            *_engine_text.flatten_metadata_values(node.metadata),
                        ]
                        if not case_sensitive:
                            all_hays = [text.lower() for text in all_hays]
                        if any(needle in text for text in all_hays):
                            description_only_matches += 1
                    continue
            else:
                haystacks = [
                    node.id,
                    node.description,
                    *_engine_text.flatten_metadata_values(node.metadata),
                ]
                if not case_sensitive:
                    haystacks = [text.lower() for text in haystacks]
                if not any(needle in text for text in haystacks):
                    continue
        matched.append((node, total_deg, in_deg, out_deg, fb_in, fb_out))

    if sort_by == "degree":
        matched.sort(key=lambda item: (-item[1], item[0].id))
    elif sort_by == "in_degree":
        matched.sort(key=lambda item: (-item[2], item[0].id))
    elif sort_by == "out_degree":
        matched.sort(key=lambda item: (-item[3], item[0].id))

    include_directional = (
        sort_by in ("in_degree", "out_degree")
        or relations is not None
        or norm_neighbor_prefix is not None
    )

    capped = matched[offset : offset + limit]
    remaining = max(0, len(matched) - offset - len(capped))
    compact_matches: list[dict[str, Any]] = []
    for node, total_deg, in_deg, out_deg, fb_in, fb_out in capped:
        item: dict[str, Any] = {
            "id": node.id,
            "type": node.type.value,
            "total_degree": total_deg,
        }
        if include_directional:
            item["in_degree"] = in_deg
            item["out_degree"] = out_deg
        if fb_in:
            item["cycle_fallback_in_degree"] = fb_in
        if fb_out:
            item["cycle_fallback_out_degree"] = fb_out
        if include_description:
            item["description"] = _engine_text.md_single_line(node.description, DESC_PREVIEW_CHARS)
        if include_parent:
            item["parent_id"] = min(part_of_out.get(node.id, ()), default=None)
        compact_matches.append(item)

    result: dict[str, Any] = {
        "matches": compact_matches,
        "count": len(compact_matches),
        "total_matches": len(matched),
        "complete": remaining == 0,
        "has_more": remaining > 0,
    }
    if remaining:
        result["omitted"] = remaining
    if offset:
        result["offset"] = offset
    if auto_name_mode:
        result["description_only_matches"] = description_only_matches
    return result


def rank_nodes(
    graph: LayeredKnowledgeGraph,
    by: str,
    *,
    within: str | None = None,
    at_least: int | None = None,
    top: int = 10,
    offset: int = 0,
) -> dict[str, Any]:
    """Rank files or classes by direct link count (including cycle-fallback edges).

    ``within`` requires both endpoints of a counted link to lie under the prefix. When counting
    links from anywhere would rank the same nodes differently, up to the last row returned, or
    qualify others for ``at_least``, ``counting_links_from_anywhere`` holds that second ranking.
    """
    spec = graph._RANK_BY_SPEC.get(by)
    if spec is None:
        valid = ", ".join(graph._RANK_BY_SPEC)
        raise GraphValidationError(f"Invalid by '{by}'. Must be one of: {valid}.")
    if at_least is not None and at_least < 0:
        raise GraphValidationError("at_least must be >= 0.")
    if top < 1:
        raise GraphValidationError("top must be >= 1.")
    _engine_text.validate_offset(offset)

    expected_type, rel, direction, noun, label = spec
    norm_within = (
        _engine_text.normalize_prefix(within, "within") if within is not None else None
    )
    fallback_rels = [rel] if graph._fallback_enabled(True, [rel]) else []

    ranked_ids = [
        node.id
        for node in graph.list_nodes()
        if node.type == expected_type
        and (norm_within is None or node.id.startswith(norm_within))
    ]

    def ranking(link_scope: str | None) -> list[tuple[int, str]]:
        """(n, id) rows of the ranked nodes, counting links whose other end is in link_scope."""
        rows: list[tuple[int, str]] = []
        for nid in ranked_ids:
            in_deg, out_deg, _fb_in, _fb_out = scoped_node_degrees(
                graph,
                nid, [rel], link_scope, fallback_rels
            )
            n = in_deg if direction == "in" else out_deg
            if at_least is None or n >= at_least:
                rows.append((n, nid))
        rows.sort(key=lambda item: (-item[0], item[1]))
        return rows

    rows = ranking(norm_within)
    capped = rows[offset : offset + top]
    answer = (
        f"{noun} with at least {at_least} {label}"
        if at_least is not None
        else f"{noun} by {label}"
    )
    if norm_within is not None:
        answer = f"{answer} in {norm_within} (both endpoints)"
    has_more = offset + len(capped) < len(rows)

    result: dict[str, Any] = {
        "answer": answer,
        "total_qualifying": len(rows),
        "count": len(capped),
        "results": [{"id": nid, "n": n} for n, nid in capped],
        # A top-K list is complete by definition; an at_least=N set is not when cut by top.
        "complete": at_least is None or not has_more,
        "has_more": has_more,
    }
    if offset:
        result["offset"] = offset
    if norm_within is not None:
        anywhere = ranking(None)
        end = offset + top
        if len(anywhere) != len(rows) or any(
            row[1] != other[1] for row, other in zip(rows[:end], anywhere[:end], strict=True)
        ):
            result["counting_links_from_anywhere"] = {
                "total_qualifying": len(anywhere),
                "results": [
                    {"id": nid, "n": n} for n, nid in anywhere[: graph.MAX_ANYWHERE_ROWS]
                ],
            }
    return result


def summarize_packages(graph: LayeredKnowledgeGraph, within: str | None = None, depth: int = 1) -> dict[str, Any]:
    """Files, classes and import counts per directory, plus the edges between directories.

    Directories are ``depth`` levels below ``within`` (or below the repo root, after one
    leading ``src/``/``lib/``). Counts are file-to-file imports including cycle-fallback ones:
    ``internal`` stays inside the directory, ``in``/``out`` cross it. Files outside ``within``
    appear only as ``"<outside>"``. A directory shown next to its subdirectories is named
    ``dir/*`` (only the files directly in it).
    """
    if isinstance(depth, bool) or not isinstance(depth, int) or depth < 1:
        raise GraphValidationError("depth must be an integer >= 1.")
    scope = _engine_text.normalize_prefix(within, "within") if within is not None else ""

    def bucket_of(nid: str) -> str:
        if not nid.startswith(scope):
            return "<outside>"
        return _engine_text.package_bucket(nid, depth, scope)

    packages: dict[str, dict[str, int]] = {}
    for node in graph._nodes.values():
        is_file = node.type == NodeType.FILE
        if not is_file and not (node.type == NodeType.CLASS and ":" in node.id):
            continue
        if node.id.startswith(scope):
            row = packages.setdefault(
                bucket_of(node.id),
                {"files": 0, "classes": 0, "internal": 0, "in": 0, "out": 0},
            )
            row["files" if is_file else "classes"] += 1

    edges: dict[tuple[str, str], list[int]] = {}
    use_fb = graph._fallback_enabled(True, ["depends_on"])
    for src, targets in graph._adjacency("depends_on", "out", use_fb).items():
        if graph._nodes[src].type != NodeType.FILE:
            continue
        for tgt in targets:
            if graph._nodes[tgt].type != NodeType.FILE:
                continue
            pair = (bucket_of(src), bucket_of(tgt))
            if pair[0] == pair[1]:
                if pair[0] in packages:
                    packages[pair[0]]["internal"] += 1
                continue
            counts = edges.setdefault(pair, [0, 0])
            counts[0] += 1
            counts[1] += use_fb and graph._is_fallback_only(src, tgt, "depends_on")
            for side, bucket in (("out", pair[0]), ("in", pair[1])):
                if bucket in packages:
                    packages[bucket][side] += 1

    ranked = sorted(edges.items(), key=lambda item: (-item[1][0], item[0]))
    shown = ranked[: graph.MAX_PACKAGE_EDGES]
    rows = sorted(packages.items(), key=lambda item: (-item[1]["files"], item[0]))
    labels = {"<outside>": "<outside>", **_engine_text.bucket_labels(packages)}
    result: dict[str, Any] = {
        "depth": depth,
        "count": len(rows),
        "packages": [{"package": labels[name], **row} for name, row in rows],
        "edges": [
            {
                "from": labels[src], "to": labels[tgt], "n": n,
                **({"fallback": fb} if fb else {}),
            }
            for (src, tgt), (n, fb) in shown
        ],
        "edges_total": len(ranked),
        "edges_omitted": len(ranked) - len(shown),
        "complete": len(shown) == len(ranked),
    }
    if within is not None:
        result["within"] = scope
    return result


def scoped_node_degrees(
    graph: LayeredKnowledgeGraph,
    node_id: str,
    degree_rels: list[str],
    neighbor_prefix: str | None,
    fallback_rels: Sequence[str] = (),
) -> tuple[int, int, int, int]:
    """Return (in, out, fallback_in, fallback_out) across degree_rels, optionally prefix-filtered.

    ``in``/``out`` include the cycle-fallback edges of ``fallback_rels``; the fallback share
    is also reported separately.
    """
    in_deg = 0
    out_deg = 0
    for rel in degree_rels:
        inc = graph._incoming.get(rel, {}).get(node_id, ())
        out = graph._outgoing.get(rel, {}).get(node_id, ())
        if neighbor_prefix is None:
            in_deg += len(inc)
            out_deg += len(out)
        else:
            if inc:
                in_deg += sum(1 for nbr in inc if nbr.startswith(neighbor_prefix))
            if out:
                out_deg += sum(1 for nbr in out if nbr.startswith(neighbor_prefix))
    fb_in = 0
    fb_out = 0
    for rel in fallback_rels:
        inc = graph._fallback_adjacency(rel, "in").get(node_id, ())
        out = graph._fallback_adjacency(rel, "out").get(node_id, ())
        if neighbor_prefix is None:
            fb_in += len(inc)
            fb_out += len(out)
        else:
            fb_in += sum(1 for nbr in inc if nbr.startswith(neighbor_prefix))
            fb_out += sum(1 for nbr in out if nbr.startswith(neighbor_prefix))
    return in_deg + fb_in, out_deg + fb_out, fb_in, fb_out
