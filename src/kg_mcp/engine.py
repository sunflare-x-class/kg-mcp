"""Core LayeredKnowledgeGraph engine with per-layer acyclicity and multi-hop queries."""

from __future__ import annotations

import copy
import functools
import threading
from collections import defaultdict, deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, TypeVar

from kg_mcp import _engine_export, _engine_search, _engine_text, _engine_traversal
from kg_mcp.limits import DESC_PREVIEW_CHARS
from kg_mcp.models import (
    CONTROL_CHAR_RE,
    # MANAGED_BY_*, STATUS_*, is_ast_managed and is_tombstone are re-exported: callers import them from here.
    MANAGED_BY_AST,
    MANAGED_BY_KEY,
    SCOPE_PYTHON_ONLY,
    STATUS_KEY,
    STATUS_MISSING_ON_DISK,
    BatchValidationError,
    CycleDetectedError,
    Edge,
    GraphValidationError,
    KGError,
    Node,
    NodeNotFoundError,
    NodeType,
    RelationSpec,
    ScopeNotFoundError,
    is_ast_managed,
    is_non_python_filename,
    is_tombstone,
    normalize_node_id,
)
from kg_mcp.registry import LayerRegistry

_M = TypeVar("_M", bound=Callable[..., Any])


def _synchronized(method: _M) -> _M:
    """Run a public graph method while holding the graph's re-entrant lock."""

    @functools.wraps(method)
    def wrapper(self: LayeredKnowledgeGraph, *a: Any, **kw: Any) -> Any:
        with self._lock:
            return method(self, *a, **kw)

    return wrapper  # type: ignore[return-value]


@dataclass(frozen=True)
class NodeSnapshot:
    """Exact pre-removal state of a node and its incident edges, used for undo."""

    node: Node
    edges: tuple[Edge, ...]
    dormant: tuple[Edge, ...] = ()
    violations: tuple[tuple[tuple[str, str, str], str], ...] = ()


CYCLE_FALLBACK_REASON = "cycle_fallback"
_EMPTY: frozenset[str] = frozenset()


class LayeredKnowledgeGraph:
    """Persistent-ready, schema-validated knowledge graph with per-layer acyclicity."""

    IMPACT_RELATIONS: tuple[str, ...] = ("depends_on", "calls", "inherits_from")
    #: Result size above which per-package counts are worth their characters.
    ROLLUP_MIN_ITEMS = 25

    DEFAULT_RELATION_WEIGHTS: dict[str, float] = {
        "calls": 1.0,
        "implements": 1.0,
        "blocks": 1.0,
        "causes": 0.9,
        "conflicts_with": 0.9,
        "inherits_from": 0.8,
        "supports": 0.8,
        "supersedes": 0.7,
        "depends_on": 0.5,
        "notifies": 0.5,
        "part_of": 0.4,
        "related_to": 0.3,
    }

    FOCUS_RELATION_WEIGHTS: dict[str, dict[str, float]] = {
        "default": dict(DEFAULT_RELATION_WEIGHTS),
        "runtime": {
            **DEFAULT_RELATION_WEIGHTS,
            "calls": 1.0,
            "notifies": 0.9,
            "causes": 0.9,
            "depends_on": 0.6,
            "blocks": 0.6,
            "part_of": 0.2,
            "implements": 0.3,
            "supports": 0.3,
        },
        "requirements": {
            **DEFAULT_RELATION_WEIGHTS,
            "implements": 1.0,
            "supports": 1.0,
            "part_of": 0.85,
            "supersedes": 0.8,
            "conflicts_with": 0.8,
            "depends_on": 0.3,
            "calls": 0.3,
        },
        "impact": {
            **DEFAULT_RELATION_WEIGHTS,
            "depends_on": 1.0,
            "calls": 1.0,
            "inherits_from": 1.0,
            "blocks": 1.0,
        },
    }

    def __init__(
        self,
        registry: LayerRegistry | None = None,
        strict_types: bool = False,
    ) -> None:
        self.registry = registry if registry is not None else LayerRegistry()
        self.strict_types = strict_types
        self._nodes: dict[str, Node] = {}
        self._edges: dict[tuple[str, str, str], Edge] = {}
        self._outgoing: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
        self._incoming: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
        # Edges whose relation is inactive (disabled pack) or unknown: preserved verbatim
        # and written back on save, never traversed.
        self._dormant_edges: dict[tuple[str, str, str], Edge] = {}
        # Pre-existing live edges that violate strict endpoint types (grandfathered on load).
        self._strict_violations: dict[tuple[str, str, str], str] = {}
        self._lock = threading.RLock()
        self.revision: int = 0
        # Monotonic edge-change counter (never restored by undo) keying the cycle-fallback index.
        self._edge_epoch: int = 0
        self._fallback_index_cache: tuple[int, dict[str, tuple[dict[str, set[str]], dict[str, set[str]]]]] | None = None

    #: Mutable state swapped atomically by ``commit_staged``.
    _STATE_FIELDS: tuple[str, ...] = (
        "_nodes",
        "_edges",
        "_outgoing",
        "_incoming",
        "_dormant_edges",
        "_strict_violations",
    )

    @property
    def lock(self) -> threading.RLock:
        """The graph's single re-entrant lock guarding all reads, mutations, and swaps."""
        return self._lock

    # ------------------------------------------------------------------
    # Node & Edge CRUD
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_node_type(node_type: NodeType | str) -> NodeType:
        if isinstance(node_type, NodeType):
            return node_type
        if not isinstance(node_type, str):
            valid = ", ".join(nt.value for nt in NodeType)
            raise GraphValidationError(
                f"Invalid node_type '{node_type}'. Valid types: {valid}."
            )
        try:
            return NodeType(node_type.strip())
        except ValueError as exc:
            valid = ", ".join(nt.value for nt in NodeType)
            raise GraphValidationError(
                f"Invalid node_type '{node_type}'. Valid types: {valid}."
            ) from exc

    def _resolve_node_id(self, node_id: str) -> str:
        """Resolve a node ID, normalizing file and file-qualified class IDs on lookup."""
        if not isinstance(node_id, str):
            return ""
        trimmed = node_id.strip()
        if trimmed in self._nodes:
            return trimmed
        file_candidate = normalize_node_id(trimmed, NodeType.FILE)
        if (
            file_candidate
            and file_candidate in self._nodes
            and self._nodes[file_candidate].type == NodeType.FILE
        ):
            return file_candidate
        if ":" in trimmed:
            class_candidate = normalize_node_id(trimmed, NodeType.CLASS)
            if (
                class_candidate
                and class_candidate in self._nodes
                and self._nodes[class_candidate].type == NodeType.CLASS
            ):
                return class_candidate
        return trimmed

    @_synchronized
    def resolve_read_node_id(self, node_id: str) -> tuple[str, str | None]:
        """Resolve a node ID for read-only tools.

        Order: exact -> normalised -> unique path suffix on a '/' boundary -> unique class name.
        Returns ``(resolved_id, resolved_from)`` where ``resolved_from`` is ``None`` for exact
        matches and the original ``node_id`` when resolved. Raises ``NodeNotFoundError`` (with up
        to 10 ``candidates``) when ambiguous or missing.
        """
        if not isinstance(node_id, str) or not node_id.strip():
            raise NodeNotFoundError(f"Node '{node_id}' does not exist.")
        trimmed = node_id.strip()

        # 1. Exact
        if trimmed in self._nodes:
            return trimmed, (None if trimmed == node_id else node_id)

        # 2. Normalised
        file_candidate = normalize_node_id(trimmed, NodeType.FILE)
        if (
            file_candidate
            and file_candidate in self._nodes
            and self._nodes[file_candidate].type == NodeType.FILE
        ):
            return file_candidate, node_id
        if ":" in trimmed:
            class_candidate = normalize_node_id(trimmed, NodeType.CLASS)
            if (
                class_candidate
                and class_candidate in self._nodes
                and self._nodes[class_candidate].type == NodeType.CLASS
            ):
                return class_candidate, node_id

        # 3. Unique path suffix on a '/' boundary
        suffix = trimmed.replace("\\", "/")
        while suffix.startswith("./"):
            suffix = suffix[2:]
        suffix = suffix.lstrip("/")
        if suffix:
            boundary = f"/{suffix}"
            suffix_matches = sorted(nid for nid in self._nodes if nid.endswith(boundary))
            if len(suffix_matches) == 1:
                return suffix_matches[0], node_id
            if len(suffix_matches) > 1:
                shown = suffix_matches[:10]
                raise NodeNotFoundError(
                    f"Node '{node_id}' is ambiguous ({len(suffix_matches)} matches): "
                    f"{', '.join(shown)}.",
                    candidates=shown,
                )

        # 4. Unique class name
        if ":" not in trimmed and "/" not in trimmed and "\\" not in trimmed:
            class_matches = sorted(
                nid
                for nid, node in self._nodes.items()
                if node.type == NodeType.CLASS
                and (nid.rsplit(":", 1)[-1] if ":" in nid else nid) == trimmed
            )
            if len(class_matches) == 1:
                return class_matches[0], node_id
            if len(class_matches) > 1:
                shown = class_matches[:10]
                raise NodeNotFoundError(
                    f"Class '{node_id}' is ambiguous ({len(class_matches)} matches): "
                    f"{', '.join(shown)}.",
                    candidates=shown,
                )

        if is_non_python_filename(trimmed):
            kind = "stubs" if trimmed.lower().endswith(".pyi") else "non-Python files"
            raise NodeNotFoundError(
                f"Node '{node_id}' does not exist: the AST index excludes {kind}.",
                scope_boundary=SCOPE_PYTHON_ONLY,
            )
        raise NodeNotFoundError(f"Node '{node_id}' does not exist.")

    @_synchronized
    def clone(self) -> LayeredKnowledgeGraph:
        """Return an isolated deep copy (with its own new lock) sharing the same LayerRegistry."""
        cloned = LayeredKnowledgeGraph(registry=self.registry, strict_types=self.strict_types)
        cloned.revision = self.revision
        cloned._nodes = {nid: node.model_copy(deep=True) for nid, node in self._nodes.items()}
        cloned._edges = {key: edge.model_copy(deep=True) for key, edge in self._edges.items()}
        for rel, adj in self._outgoing.items():
            for src, targets in adj.items():
                cloned._outgoing[rel][src] = set(targets)
        for rel, adj in self._incoming.items():
            for tgt, sources in adj.items():
                cloned._incoming[rel][tgt] = set(sources)
        cloned._dormant_edges = {
            key: edge.model_copy(deep=True) for key, edge in self._dormant_edges.items()
        }
        cloned._strict_violations = dict(self._strict_violations)
        return cloned

    @_synchronized
    def add_node(
        self,
        node_id: str,
        node_type: NodeType | str,
        description: str = "",
        metadata: dict[str, Any] | None = None,
        *,
        _from_storage: bool = False,
    ) -> Node:
        """Validate and add a new node to the graph, normalizing FILE node IDs.

        New IDs must not contain control characters; IDs loaded from storage
        (``_from_storage=True``) are grandfathered and escaped on export instead.
        """
        if not isinstance(node_id, str) or not node_id.strip():
            raise GraphValidationError("node_id must be a non-empty string.")
        if not _from_storage and CONTROL_CHAR_RE.search(node_id):
            raise GraphValidationError(
                "node_id must not contain control characters (newline, tab, etc.)."
            )

        resolved_type = self._parse_node_type(node_type)
        clean_id = normalize_node_id(node_id, resolved_type)
        if not clean_id:
            raise GraphValidationError("node_id must be a non-empty string.")
        if clean_id in self._nodes:
            raise GraphValidationError(f"Node '{clean_id}' already exists.")

        node = Node(
            id=clean_id,
            type=resolved_type,
            description=description,
            metadata=copy.deepcopy(metadata) if metadata is not None else {},
        )
        self._nodes[node.id] = node
        self.revision += 1
        return node

    @_synchronized
    def get_node(self, node_id: str) -> Node:
        """Return an existing node or raise NodeNotFoundError."""
        resolved_id = self._resolve_node_id(node_id)
        node = self._nodes.get(resolved_id)
        if node is None:
            raise NodeNotFoundError(f"Node '{node_id}' does not exist.")
        return node

    @staticmethod
    def _is_boilerplate_edge_meta(metadata: dict[str, Any]) -> bool:
        return not metadata or metadata == {"managed_by": "ast_sync"}

    @_synchronized
    def _build_degree_summary(self, node_id: str, active_rel_names: list[str]) -> dict[str, Any]:
        in_counts: dict[str, int] = {}
        out_counts: dict[str, int] = {}
        for rel in sorted(set(active_rel_names) | set(self._incoming) | set(self._outgoing)):
            cnt_in = len(self._incoming.get(rel, {}).get(node_id, ()))
            if cnt_in:
                in_counts[rel] = cnt_in
            cnt_out = len(self._outgoing.get(rel, {}).get(node_id, ()))
            if cnt_out:
                out_counts[rel] = cnt_out
        degree_summary: dict[str, Any] = {
            "in": in_counts,
            "out": out_counts,
            "total": sum(in_counts.values()) + sum(out_counts.values()),
        }
        fallback_counts: dict[str, dict[str, int]] = {}
        for orig_rel, (fb_out, fb_in) in sorted(self._fallback_index().items()):
            cnt_in = len(fb_in.get(node_id, ()))
            cnt_out = len(fb_out.get(node_id, ()))
            if cnt_in or cnt_out:
                fallback_counts[orig_rel] = {"in": cnt_in, "out": cnt_out}
        if fallback_counts:
            # These edges are already counted under related_to in "in"/"out" above.
            degree_summary["cycle_fallback_by_original_relation"] = fallback_counts
        return degree_summary

    def get_node_summary(self, node_id: str) -> dict[str, Any]:
        """Return compact node summary (type, parent_id, degree counts; no edge lists)."""
        node = self.get_node(node_id)
        active_rel_names = [spec.name for spec in self.registry.active_relations()]
        parent_id = min(self._outgoing.get("part_of", {}).get(node.id, ()), default=None)
        return {
            "id": node.id,
            "node_type": node.type.value,
            "parent_id": parent_id,
            "degree_summary": self._build_degree_summary(node.id, active_rel_names),
        }

    def get_node_details(
        self,
        node_id: str,
        include_edges: Literal["summary", "limited", "full"] = "limited",
        edge_limit: int = 20,
        relations: list[str] | None = None,
    ) -> dict[str, Any]:
        """Return node fields, parent/degree summary, and incident edges with configurable verbosity."""
        if include_edges not in ("summary", "limited", "full"):
            raise GraphValidationError(
                f"Invalid include_edges '{include_edges}'. Must be one of: summary, limited, full."
            )
        if edge_limit < 0:
            raise GraphValidationError("edge_limit must be >= 0.")

        node = self.get_node(node_id)
        active_rel_names = [spec.name for spec in self.registry.active_relations()]
        if relations is None:
            selected_rels = active_rel_names
        else:
            selected_rels = list(
                dict.fromkeys(self.registry.get_relation(rel).name for rel in relations)
            )

        parent_id = min(self._outgoing.get("part_of", {}).get(node.id, ()), default=None)
        degree_summary = self._build_degree_summary(node.id, active_rel_names)

        in_pairs: list[tuple[str, str]] = []
        out_pairs: list[tuple[str, str]] = []
        for rel in sorted(selected_rels):
            for src in sorted(self._incoming.get(rel, {}).get(node.id, ())):
                in_pairs.append((rel, src))
            for tgt in sorted(self._outgoing.get(rel, {}).get(node.id, ())):
                out_pairs.append((rel, tgt))

        incoming_grouped: dict[str, list[dict[str, Any]]] = {}
        outgoing_grouped: dict[str, list[dict[str, Any]]] = {}

        if include_edges == "summary":
            omitted_in = len(in_pairs)
            omitted_out = len(out_pairs)
        else:
            if include_edges == "limited":
                kept_in = in_pairs[:edge_limit]
                kept_out = out_pairs[:edge_limit]
            else:
                kept_in = in_pairs
                kept_out = out_pairs
            omitted_in = len(in_pairs) - len(kept_in)
            omitted_out = len(out_pairs) - len(kept_out)
            omit_boilerplate = include_edges == "limited"

            for rel, src in kept_in:
                edge = self._edges[(src, node.id, rel)]
                entry: dict[str, Any] = {"source": src}
                if not (omit_boilerplate and self._is_boilerplate_edge_meta(edge.metadata)):
                    entry["metadata"] = copy.deepcopy(edge.metadata)
                incoming_grouped.setdefault(rel, []).append(entry)

            for rel, tgt in kept_out:
                edge = self._edges[(node.id, tgt, rel)]
                entry = {"target": tgt}
                if not (omit_boilerplate and self._is_boilerplate_edge_meta(edge.metadata)):
                    entry["metadata"] = copy.deepcopy(edge.metadata)
                outgoing_grouped.setdefault(rel, []).append(entry)

        return {
            "id": node.id,
            "node_type": node.type.value,
            "description": node.description,
            "metadata": copy.deepcopy(node.metadata),
            "parent_id": parent_id,
            "degree_summary": degree_summary,
            "incoming": incoming_grouped,
            "outgoing": outgoing_grouped,
            "edges_omitted": {
                "incoming": omitted_in,
                "outgoing": omitted_out,
                "total": omitted_in + omitted_out,
            },
        }

    @_synchronized
    def update_node(
        self,
        node_id: str,
        description: str | None = None,
        metadata: dict[str, Any] | None = None,
        merge_metadata: bool = True,
    ) -> Node:
        """Update a node's description and/or metadata in place without altering edges."""
        existing = self.get_node(node_id)
        new_description = existing.description if description is None else description

        if metadata is None:
            new_metadata = copy.deepcopy(existing.metadata)
        elif merge_metadata:
            new_metadata = {**copy.deepcopy(existing.metadata), **copy.deepcopy(metadata)}
        else:
            new_metadata = copy.deepcopy(metadata)

        updated = Node(
            id=existing.id,
            type=existing.type,
            description=new_description,
            metadata=new_metadata,
        )
        self._nodes[existing.id] = updated
        self.revision += 1
        return updated

    @_synchronized
    def normalize_within(self, raw: str) -> tuple[str, str | None]:
        """Normalize a ``within`` scope; returns ``(prefix, correction or None)``.

        ``within="pkg"`` would also match ``pkg_utils/...``: when nodes exist under ``pkg/`` and
        the value is not a ``.py`` path, it is taken as that directory. A trailing ``/*`` or
        ``/**`` is dropped: prefixes always include subdirectories.
        """
        norm = _engine_text.normalize_prefix(raw, "within")
        if norm.endswith(("/*", "/**")):
            directory = norm.rstrip("*")
            return directory, f"within {raw!r} → {directory!r} (includes subdirectories)"
        if norm.endswith(("/", ".py")):
            return norm, None
        directory = f"{norm}/"
        if any(nid.startswith(directory) for nid in self._nodes):
            return directory, f"within {raw!r} → {directory!r}"
        return norm, None

    @_synchronized
    def has_scope(self, prefix: str) -> bool:
        """Whether any node ID starts with ``prefix``."""
        return any(nid.startswith(prefix) for nid in self._nodes)

    @_synchronized
    def require_scope(self, prefix: str) -> None:
        """Raise ``ScopeNotFoundError`` when no node ID starts with ``prefix``."""
        if not self.has_scope(prefix):
            raise self.scope_error(prefix)

    @_synchronized
    def scope_error(self, prefix: str) -> ScopeNotFoundError:
        """Error for a ``within`` prefix that matches nothing, with the prefixes it may mean."""
        wanted = prefix.strip("/")
        if "/" not in wanted and not wanted.endswith(".py"):
            wanted = wanted.replace(".", "/").strip("/")  # dotted module path
        segments = [segment for segment in wanted.lower().split("/") if segment]
        paths = {nid.split(":", 1)[0] for nid in self._nodes if "/" in nid or ".py" in nid}
        candidates: list[str] = []
        dropped = 0
        # "textual/" for "src/textual/" first, then "lib/textual/" by its shorter tails.
        for dropped in range(len(segments)):
            needle = "/" + "/".join(segments[dropped:]) + "/"
            counts: dict[str, int] = defaultdict(int)
            for path in paths:
                at = f"/{path}/".lower().find(needle)
                if at >= 0:
                    counts[path[: at + len(needle) - 1]] += 1
            if counts:
                candidates = sorted(counts, key=lambda key: (-counts[key], key))
                break
        message = f"No indexed node is under within={prefix!r}; this is not an empty result."
        if candidates:
            message += f" Did you mean {', '.join(repr(c) for c in candidates[:3])}?"
        else:
            message += " Call kg_packages() to list the directories."
        error = ScopeNotFoundError(message, candidates=candidates or None)
        if len(candidates) == 1 and dropped == 0:
            error.suggested_within = candidates[0]
        return error

    _package_bucket = staticmethod(_engine_text.package_bucket)

    def _counts_by_package(
        self, ids: Iterable[str], depth: int, base: str = "", max_buckets: int = 25
    ) -> dict[str, int]:
        """``{bucket: n}`` by count desc, then path; buckets past ``max_buckets`` go to ``_other``.

        Nodes without a file path (requirements, modules, bare class names) are counted under
        their type, e.g. ``(requirement)``.
        """
        counts: dict[str, int] = defaultdict(int)
        for nid in ids:
            node_type = self._nodes[nid].type
            if node_type == NodeType.FILE or (node_type == NodeType.CLASS and ":" in nid):
                counts[_engine_text.package_bucket(nid, depth, base)] += 1
            else:
                counts[f"({node_type.value})"] += 1
        labels = _engine_text.bucket_labels(counts)
        ranked = sorted(
            ((labels[bucket], n) for bucket, n in counts.items()),
            key=lambda item: (-item[1], item[0]),
        )
        result = dict(ranked[:max_buckets])
        tail = sum(n for _bucket, n in ranked[max_buckets:])
        if tail:
            result["_other"] = tail
        return result

    @_synchronized
    def package_rollup(self, ids: Iterable[str], within: str | None = None) -> dict[str, int]:
        """Counts per package: one level below ``within``, else two levels from the repo root."""
        return self._counts_by_package(ids, 1 if within else 2, within or "")

    def _count_out_of_scope_edges(
        self, node_id: str, degree_rels: list[str], fallback_rels: Sequence[str], prefix: str
    ) -> int:
        """Count counted edges (both directions, fallback included) whose neighbor is outside prefix."""
        count = 0
        for rel in degree_rels:
            for adj in (self._incoming.get(rel, {}), self._outgoing.get(rel, {})):
                count += sum(1 for nbr in adj.get(node_id, ()) if not nbr.startswith(prefix))
        for rel in fallback_rels:
            for direction in ("in", "out"):
                adj = self._fallback_adjacency(rel, direction)  # type: ignore[arg-type]
                count += sum(1 for nbr in adj.get(node_id, ()) if not nbr.startswith(prefix))
        return count

    search_nodes = _synchronized(_engine_search.search_nodes)

    _RANK_BY_SPEC: dict[str, tuple[NodeType, str, Literal["in", "out"], str, str]] = {
        "importers": (NodeType.FILE, "depends_on", "in", "files", "direct importers"),
        "imports": (NodeType.FILE, "depends_on", "out", "files", "direct imports"),
        "subclasses": (NodeType.CLASS, "inherits_from", "in", "classes", "direct subclasses"),
        "bases": (NodeType.CLASS, "inherits_from", "out", "classes", "direct bases"),
    }

    rank_nodes = _synchronized(_engine_search.rank_nodes)

    #: Rows of the second ranking that ``rank_nodes`` adds to a scoped one.
    MAX_ANYWHERE_ROWS = 5

    #: Package-to-package edges listed by ``summarize_packages``.
    MAX_PACKAGE_EDGES = 40

    summarize_packages = _synchronized(_engine_search.summarize_packages)

    @_synchronized
    def remove_node(self, node_id: str) -> dict[str, Any]:
        """Remove a node and cleanly delete all of its incident edges across all layers."""
        target_id = self.get_node(node_id).id

        incident_keys = [
            key
            for key in self._edges
            if key[0] == target_id or key[1] == target_id
        ]
        for source, target, relation in incident_keys:
            self._unlink_edge(source, target, relation)

        dormant_keys = [
            key
            for key in self._dormant_edges
            if key[0] == target_id or key[1] == target_id
        ]
        for key in dormant_keys:
            del self._dormant_edges[key]

        del self._nodes[target_id]
        self.revision += 1
        return {
            "removed_node": target_id,
            "removed_edges_count": len(incident_keys),
            "removed_dormant_edges_count": len(dormant_keys),
        }

    @_synchronized
    def add_edge(
        self,
        source: str,
        target: str,
        relation: str,
        metadata: dict[str, Any] | None = None,
    ) -> Edge:
        """Validate and add a directed edge, enforcing per-layer acyclicity in real time."""
        source_node = self.get_node(source)
        target_node = self.get_node(target)
        spec = self.registry.get_relation(relation)

        edge_key = (source_node.id, target_node.id, spec.name)
        if edge_key in self._edges:
            raise GraphValidationError(
                f"Edge '{source_node.id} --[{spec.name}]--> {target_node.id}' already exists."
            )

        if self.strict_types:
            self._validate_endpoint_types(source_node, target_node, spec)

        if spec.acyclic:
            self._check_acyclic_constraint(source_node.id, target_node.id, spec.name)

        edge = Edge(
            source=source_node.id,
            target=target_node.id,
            relation=spec.name,
            metadata=copy.deepcopy(metadata) if metadata is not None else {},
        )
        self._edges[edge_key] = edge
        self._outgoing[spec.name][source_node.id].add(target_node.id)
        self._incoming[spec.name][target_node.id].add(source_node.id)
        self._edge_epoch += 1
        self.revision += 1
        return edge

    @_synchronized
    def remove_edge(self, source: str, target: str, relation: str) -> Edge:
        """Remove an existing directed edge and clean up partitioned adjacency indices."""
        resolved_source = self._resolve_node_id(source)
        resolved_target = self._resolve_node_id(target)
        edge_key = (resolved_source, resolved_target, relation)
        edge = self._edges.get(edge_key)
        if edge is None:
            raise GraphValidationError(
                f"Edge '{resolved_source} --[{relation}]--> {resolved_target}' does not exist."
            )
        self._unlink_edge(resolved_source, resolved_target, relation)
        self.revision += 1
        return edge

    @_synchronized
    def upsert_batch(
        self,
        nodes: Sequence[dict[str, Any]] = (),
        edges: Sequence[dict[str, Any]] = (),
    ) -> dict[str, int]:
        """Atomically upsert nodes and edges in one transaction; rolls back on any error."""
        staged, counts = self.stage_upsert_batch(nodes, edges)
        self.commit_staged(staged)
        return counts

    @_synchronized
    def commit_staged(self, staged: LayeredKnowledgeGraph) -> None:
        """Swap a fully validated staged graph's state into this graph in one step."""
        for field_name in self._STATE_FIELDS:
            setattr(self, field_name, getattr(staged, field_name))
        self._edge_epoch += 1
        self.revision += 1

    @_synchronized
    def stage_upsert_batch(
        self,
        nodes: Sequence[dict[str, Any]] = (),
        edges: Sequence[dict[str, Any]] = (),
    ) -> tuple[LayeredKnowledgeGraph, dict[str, int]]:
        """Validate and apply a batch to a cloned staged graph; the live graph is untouched."""
        staged = self.clone()
        nodes_created = 0
        nodes_updated = 0
        edges_created = 0
        edges_updated = 0

        for idx, item in enumerate(nodes):
            try:
                if not isinstance(item, dict):
                    raise GraphValidationError("Node entry must be a JSON object.")
                raw_id = item.get("node_id", item.get("id"))
                raw_type = item.get("node_type", item.get("type"))
                if not isinstance(raw_id, str) or not raw_id.strip():
                    raise GraphValidationError("Node entry requires a non-empty 'node_id' (or 'id').")
                if raw_type is None:
                    raise GraphValidationError("Node entry requires 'node_type' (or 'type').")
                if CONTROL_CHAR_RE.search(raw_id):
                    raise GraphValidationError(
                        "node_id must not contain control characters (newline, tab, etc.)."
                    )

                resolved_type = staged._parse_node_type(raw_type)
                canonical_id = normalize_node_id(raw_id, resolved_type)
                if not canonical_id:
                    raise GraphValidationError("node_id must be non-empty after normalization.")

                meta = item.get("metadata")
                if meta is not None and not isinstance(meta, dict):
                    raise GraphValidationError("Node 'metadata' must be a JSON object.")

                existing = staged._nodes.get(canonical_id)
                if existing is not None:
                    allow_type_change = bool(item.get("allow_type_change", False))
                    if existing.type != resolved_type and not allow_type_change:
                        raise GraphValidationError(
                            f"Node '{canonical_id}' already exists with type '{existing.type.value}', "
                            f"cannot change to '{resolved_type.value}' unless allow_type_change=True."
                        )
                    new_desc = (
                        item["description"]
                        if "description" in item and item["description"] is not None
                        else existing.description
                    )
                    new_meta = (
                        {**copy.deepcopy(existing.metadata), **copy.deepcopy(meta)}
                        if meta is not None
                        else copy.deepcopy(existing.metadata)
                    )
                    updated_node = Node(
                        id=canonical_id,
                        type=resolved_type,
                        description=new_desc,
                        metadata=new_meta,
                    )
                    staged._nodes[canonical_id] = updated_node
                    if staged.strict_types and existing.type != resolved_type:
                        revalidated: list[tuple[str, str, str]] = []
                        for edge_key in staged._edges:
                            if edge_key[0] == canonical_id or edge_key[1] == canonical_id:
                                src_n = staged._nodes[edge_key[0]]
                                tgt_n = staged._nodes[edge_key[1]]
                                spec = staged.registry.get_relation(edge_key[2])
                                staged._validate_endpoint_types(src_n, tgt_n, spec)
                                revalidated.append(edge_key)
                        # The retyped node may have resolved grandfathered violations.
                        for edge_key in revalidated:
                            staged._strict_violations.pop(edge_key, None)
                    nodes_updated += 1
                else:
                    desc = item.get("description")
                    staged.add_node(
                        node_id=canonical_id,
                        node_type=resolved_type,
                        description="" if desc is None else desc,
                        metadata=meta,
                    )
                    nodes_created += 1
            except (KGError, ValueError, KeyError, TypeError) as exc:
                raise BatchValidationError(
                    item_kind="node",
                    item_index=idx,
                    message=f"Batch failed at node[{idx}]: {exc}",
                    cause=exc,
                ) from exc

        for idx, item in enumerate(edges):
            try:
                if not isinstance(item, dict):
                    raise GraphValidationError("Edge entry must be a JSON object.")
                raw_source = item.get("source")
                raw_target = item.get("target")
                raw_relation = item.get("relation")
                if not isinstance(raw_source, str) or not isinstance(raw_target, str) or not isinstance(raw_relation, str):
                    raise GraphValidationError(
                        "Edge entry requires string 'source', 'target', and 'relation'."
                    )
                meta = item.get("metadata")
                if meta is not None and not isinstance(meta, dict):
                    raise GraphValidationError("Edge 'metadata' must be a JSON object.")

                src_node = staged.get_node(raw_source)
                tgt_node = staged.get_node(raw_target)
                spec = staged.registry.get_relation(raw_relation)
                edge_key = (src_node.id, tgt_node.id, spec.name)

                if edge_key in staged._edges:
                    existing_edge = staged._edges[edge_key]
                    if meta is not None:
                        merged_meta = {**copy.deepcopy(existing_edge.metadata), **copy.deepcopy(meta)}
                        staged._edges[edge_key] = Edge(
                            source=existing_edge.source,
                            target=existing_edge.target,
                            relation=existing_edge.relation,
                            metadata=merged_meta,
                        )
                    edges_updated += 1
                else:
                    staged.add_edge(
                        source=src_node.id,
                        target=tgt_node.id,
                        relation=spec.name,
                        metadata=meta,
                    )
                    edges_created += 1
            except (KGError, ValueError, KeyError, TypeError) as exc:
                raise BatchValidationError(
                    item_kind="edge",
                    item_index=idx,
                    message=f"Batch failed at edge[{idx}]: {exc}",
                    cause=exc,
                ) from exc

        return staged, {
            "nodes_created": nodes_created,
            "nodes_updated": nodes_updated,
            "edges_created": edges_created,
            "edges_updated": edges_updated,
        }

    @_synchronized
    def list_nodes(self) -> list[Node]:
        """Return all nodes sorted deterministically by node id."""
        return [self._nodes[nid] for nid in sorted(self._nodes)]

    @_synchronized
    def list_edges(self) -> list[Edge]:
        """Return all edges sorted deterministically by (relation, source, target)."""
        return [self._edges[key] for key in sorted(self._edges, key=lambda k: (k[2], k[0], k[1]))]

    # ------------------------------------------------------------------
    # Internal Validation & Adjacency Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _validate_endpoint_types(source_node: Node, target_node: Node, spec: RelationSpec) -> None:
        if spec.allowed_sources is not None and source_node.type not in spec.allowed_sources:
            allowed = ", ".join(sorted(nt.value for nt in spec.allowed_sources))
            raise GraphValidationError(
                f"Source node '{source_node.id}' has type '{source_node.type.value}', "
                f"which is not allowed for '{spec.name}'. Allowed source types: [{allowed}]."
            )
        if spec.allowed_targets is not None and target_node.type not in spec.allowed_targets:
            allowed = ", ".join(sorted(nt.value for nt in spec.allowed_targets))
            raise GraphValidationError(
                f"Target node '{target_node.id}' has type '{target_node.type.value}', "
                f"which is not allowed for '{spec.name}'. Allowed target types: [{allowed}]."
            )

    def _check_acyclic_constraint(self, source: str, target: str, relation: str) -> None:
        if source == target:
            cycle_path = [source, source]
            raise CycleDetectedError(
                relation=relation,
                cycle_path=cycle_path,
                message=(
                    f"Self-loop rejected in acyclic layer '{relation}': "
                    f"{' -> '.join(cycle_path)}."
                ),
            )

        path_to_source = self._find_directed_path(target, source, relation)
        if path_to_source is not None:
            cycle_path = [source, *path_to_source]
            raise CycleDetectedError(
                relation=relation,
                cycle_path=cycle_path,
                message=(
                    f"Cycle detected in acyclic layer '{relation}': adding "
                    f"'{source} --[{relation}]--> {target}' would create cycle "
                    f"{' -> '.join(cycle_path)}."
                ),
            )

    def _find_directed_path(self, start: str, goal: str, relation: str) -> list[str] | None:
        """Run deterministic BFS from start to goal strictly within one relation layer."""
        adj = self._outgoing.get(relation, {})
        queue: deque[str] = deque([start])
        parents: dict[str, str | None] = {start: None}

        while queue:
            current = queue.popleft()
            if current == goal:
                path: list[str] = []
                cursor: str | None = goal
                while cursor is not None:
                    path.append(cursor)
                    cursor = parents[cursor]
                path.reverse()
                return path

            for neighbor in sorted(adj.get(current, ())):
                if neighbor not in parents:
                    parents[neighbor] = current
                    queue.append(neighbor)

        return None

    def _unlink_edge(self, source: str, target: str, relation: str) -> None:
        del self._edges[(source, target, relation)]
        self._edge_epoch += 1
        self._strict_violations.pop((source, target, relation), None)
        out_map = self._outgoing.get(relation)
        if out_map is not None and source in out_map:
            out_map[source].discard(target)
            if not out_map[source]:
                del out_map[source]
            if not out_map:
                del self._outgoing[relation]

        in_map = self._incoming.get(relation)
        if in_map is not None and target in in_map:
            in_map[target].discard(source)
            if not in_map[target]:
                del in_map[target]
            if not in_map:
                del self._incoming[relation]

    # ------------------------------------------------------------------
    # Undo helpers (private; never bump ``revision``; caller holds the lock)
    # ------------------------------------------------------------------

    def _discard_node(self, node_id: str) -> None:
        """Delete a node that has no incident edges (undo of add_node)."""
        del self._nodes[node_id]

    def _restore_edge(self, edge: Edge, violation: str | None = None) -> None:
        """Reinsert a previously removed edge object (and its strict violation) without validation."""
        key = (edge.source, edge.target, edge.relation)
        self._edges[key] = edge
        self._outgoing[edge.relation][edge.source].add(edge.target)
        self._incoming[edge.relation][edge.target].add(edge.source)
        self._edge_epoch += 1
        if violation is not None:
            self._strict_violations[key] = violation

    def _replace_node(self, node: Node) -> None:
        """Put a previous Node object back in place (undo of update_node)."""
        self._nodes[node.id] = node

    def _capture_node(self, node_id: str) -> NodeSnapshot:
        """Capture a node and all incident live edges before removal."""
        with self._lock:
            node = self.get_node(node_id)
            edges = tuple(
                self._edges[key]
                for key in sorted(self._edges, key=lambda k: (k[2], k[0], k[1]))
                if key[0] == node.id or key[1] == node.id
            )
            dormant = tuple(
                self._dormant_edges[key]
                for key in sorted(self._dormant_edges, key=lambda k: (k[2], k[0], k[1]))
                if key[0] == node.id or key[1] == node.id
            )
            violations = tuple(
                ((e.source, e.target, e.relation), self._strict_violations[(e.source, e.target, e.relation)])
                for e in edges
                if (e.source, e.target, e.relation) in self._strict_violations
            )
            return NodeSnapshot(node=node, edges=edges, dormant=dormant, violations=violations)

    def _restore_node(self, snapshot: NodeSnapshot) -> None:
        """Restore a node, its incident live/dormant edges, and their violations exactly."""
        self._nodes[snapshot.node.id] = snapshot.node
        for edge in snapshot.edges:
            self._restore_edge(edge)
        for key, message in snapshot.violations:
            self._strict_violations[key] = message
        for edge in snapshot.dormant:
            self._dormant_edges[(edge.source, edge.target, edge.relation)] = edge

    # ------------------------------------------------------------------
    # Semantic edges, tombstones & relinking
    # ------------------------------------------------------------------

    def _semantic_incident_edges(self, node_id: str) -> list[Edge]:
        """Return live and dormant non-AST (manual) edges incident to node_id, sorted."""
        found = [
            edge
            for key, edge in self._edges.items()
            if (key[0] == node_id or key[1] == node_id) and not is_ast_managed(edge.metadata)
        ]
        found.extend(
            edge
            for key, edge in self._dormant_edges.items()
            if (key[0] == node_id or key[1] == node_id) and not is_ast_managed(edge.metadata)
        )
        found.sort(key=lambda e: (e.relation, e.source, e.target))
        return found

    @_synchronized
    def stage_relink_node(
        self,
        old_node_id: str,
        new_node_id: str,
        remove_old: bool = True,
    ) -> tuple[LayeredKnowledgeGraph, dict[str, Any]]:
        """Move old's semantic (manual) edges onto new in a staged clone; live graph untouched.

        Live semantic edges are re-added through add_edge (acyclicity and strict types apply);
        dormant semantic edges are moved directly. Edges that would become self-loops stay on
        old and are reported in ``edges_skipped``. Any KGError aborts the whole operation.
        """
        old_id = self.get_node(old_node_id).id
        new_id = self.get_node(new_node_id).id
        if old_id == new_id:
            raise GraphValidationError(
                "old_node_id and new_node_id resolve to the same node; nothing to relink."
            )

        def _semantic(edges: dict[tuple[str, str, str], Edge]) -> list[Edge]:
            return sorted(
                (
                    edge
                    for key, edge in edges.items()
                    if (key[0] == old_id or key[1] == old_id) and not is_ast_managed(edge.metadata)
                ),
                key=lambda e: (e.relation, e.source, e.target),
            )

        live_sem = _semantic(self._edges)
        dormant_sem = _semantic(self._dormant_edges)
        staged = self.clone()

        edges_moved = 0
        edges_merged = 0
        dormant_moved = 0
        edges_skipped: list[dict[str, str]] = []

        def _rewrite(edge: Edge) -> tuple[str, str]:
            new_src = new_id if edge.source == old_id else edge.source
            new_tgt = new_id if edge.target == old_id else edge.target
            return new_src, new_tgt

        for edge in live_sem:
            new_src, new_tgt = _rewrite(edge)
            if new_src == new_tgt:
                edges_skipped.append(
                    {
                        "source": edge.source,
                        "relation": edge.relation,
                        "target": edge.target,
                        "reason": "self_loop",
                    }
                )
                continue
            staged._unlink_edge(edge.source, edge.target, edge.relation)
            new_key = (new_src, new_tgt, edge.relation)
            existing = staged._edges.get(new_key)
            if existing is not None:
                staged._edges[new_key] = Edge(
                    source=new_src,
                    target=new_tgt,
                    relation=edge.relation,
                    metadata={**copy.deepcopy(edge.metadata), **copy.deepcopy(existing.metadata)},
                )
                edges_merged += 1
            else:
                staged.add_edge(new_src, new_tgt, edge.relation, metadata=edge.metadata)
                edges_moved += 1

        for edge in dormant_sem:
            new_src, new_tgt = _rewrite(edge)
            if new_src == new_tgt:
                edges_skipped.append(
                    {
                        "source": edge.source,
                        "relation": edge.relation,
                        "target": edge.target,
                        "reason": "self_loop",
                    }
                )
                continue
            del staged._dormant_edges[(edge.source, edge.target, edge.relation)]
            new_key = (new_src, new_tgt, edge.relation)
            existing = staged._dormant_edges.get(new_key)
            if existing is not None:
                staged._dormant_edges[new_key] = Edge(
                    source=new_src,
                    target=new_tgt,
                    relation=edge.relation,
                    metadata={**copy.deepcopy(edge.metadata), **copy.deepcopy(existing.metadata)},
                )
                edges_merged += 1
            else:
                staged._dormant_edges[new_key] = Edge(
                    source=new_src,
                    target=new_tgt,
                    relation=edge.relation,
                    metadata=copy.deepcopy(edge.metadata),
                )
                edges_moved += 1
                dormant_moved += 1

        if remove_old:
            staged.remove_node(old_id)

        return staged, {
            "old_node_id": old_id,
            "new_node_id": new_id,
            "edges_moved": edges_moved,
            "edges_merged": edges_merged,
            "dormant_edges_moved": dormant_moved,
            "edges_skipped": edges_skipped,
            "old_removed": bool(remove_old),
        }

    @_synchronized
    def relink_node(
        self,
        old_node_id: str,
        new_node_id: str,
        remove_old: bool = True,
    ) -> dict[str, Any]:
        """Atomically move old's semantic edges onto new (see stage_relink_node)."""
        staged, summary = self.stage_relink_node(old_node_id, new_node_id, remove_old)
        self.commit_staged(staged)
        return summary

    # ------------------------------------------------------------------
    # Storage loading (validated, dormant-aware)
    # ------------------------------------------------------------------

    def _load_node(self, entry_index: int, raw: Any) -> Node:
        """Validate a raw JSON node entry and add it to the graph."""
        if not isinstance(raw, dict):
            raise GraphValidationError(
                f"Invalid node entry at index {entry_index}: expected a JSON object."
            )
        raw_id = raw.get("id")
        raw_type = raw.get("type")
        if not isinstance(raw_id, str) or not isinstance(raw_type, str):
            raise GraphValidationError(
                f"Invalid node entry at index {entry_index}: 'id' and 'type' must be strings."
            )
        description = raw.get("description", "")
        metadata = raw.get("metadata", {})
        if description is None:
            description = ""
        if not isinstance(description, str):
            raise GraphValidationError(
                f"Invalid node entry at index {entry_index}: 'description' must be a string."
            )
        if metadata is None:
            metadata = {}
        if not isinstance(metadata, dict):
            raise GraphValidationError(
                f"Invalid node entry at index {entry_index}: 'metadata' must be an object."
            )
        try:
            return self.add_node(
                node_id=raw_id,
                node_type=raw_type,
                description=description,
                metadata=metadata,
                _from_storage=True,
            )
        except KGError as exc:
            raise GraphValidationError(
                f"Invalid node entry at index {entry_index}: {exc}"
            ) from exc
        except (ValueError, TypeError) as exc:
            raise GraphValidationError(
                f"Invalid node entry at index {entry_index}: {exc}"
            ) from exc

    def _load_edge(self, entry_index: int, raw: Any) -> str:
        """Validate a raw JSON edge entry and insert it live, or preserve it as dormant.

        Returns ``"live"``, ``"dormant"`` (inactive pack), or ``"unknown"`` (relation not
        defined in any pack; also preserved as dormant). Cycles in active acyclic layers still
        raise CycleDetectedError. Under strict_types, endpoint-type violations are
        grandfathered: the edge is inserted and the violation recorded.
        """
        if not isinstance(raw, dict):
            raise GraphValidationError(
                f"Invalid edge entry at index {entry_index}: expected a JSON object."
            )
        raw_source = raw.get("source")
        raw_target = raw.get("target")
        relation = raw.get("relation")
        if (
            not isinstance(raw_source, str)
            or not isinstance(raw_target, str)
            or not isinstance(relation, str)
            or not relation.strip()
        ):
            raise GraphValidationError(
                f"Invalid edge entry at index {entry_index}: 'source', 'target' and "
                "'relation' must be non-empty strings."
            )
        metadata = raw.get("metadata", {})
        if metadata is None:
            metadata = {}
        if not isinstance(metadata, dict):
            raise GraphValidationError(
                f"Invalid edge entry at index {entry_index}: 'metadata' must be an object."
            )
        relation = relation.strip()

        endpoints: list[Node] = []
        for raw_id in (raw_source, raw_target):
            node = self._nodes.get(self._resolve_node_id(raw_id))
            if node is None:
                raise GraphValidationError(
                    f"Edge at index {entry_index} references missing node '{raw_id}'"
                )
            endpoints.append(node)
        source_node, target_node = endpoints
        key = (source_node.id, target_node.id, relation)
        if key in self._edges or key in self._dormant_edges:
            raise GraphValidationError(
                f"Edge at index {entry_index} '{source_node.id} --[{relation}]--> "
                f"{target_node.id}' is duplicated."
            )

        if not self.registry.is_relation_active(relation):
            self._dormant_edges[key] = Edge(
                source=source_node.id,
                target=target_node.id,
                relation=relation,
                metadata=copy.deepcopy(metadata),
            )
            return "dormant" if self.registry.is_known_relation(relation) else "unknown"

        spec = self.registry.get_relation(relation)
        violation: str | None = None
        if self.strict_types:
            try:
                self._validate_endpoint_types(source_node, target_node, spec)
            except GraphValidationError as exc:
                violation = str(exc)
        if spec.acyclic:
            self._check_acyclic_constraint(source_node.id, target_node.id, spec.name)

        edge = Edge(
            source=source_node.id,
            target=target_node.id,
            relation=spec.name,
            metadata=copy.deepcopy(metadata),
        )
        self._edges[key] = edge
        self._outgoing[spec.name][source_node.id].add(target_node.id)
        self._incoming[spec.name][target_node.id].add(source_node.id)
        self._edge_epoch += 1
        if violation is not None:
            self._strict_violations[key] = violation
        return "live"

    @_synchronized
    def list_dormant_edges(self) -> list[Edge]:
        """Return preserved dormant edges sorted by (relation, source, target)."""
        return [
            self._dormant_edges[key]
            for key in sorted(self._dormant_edges, key=lambda k: (k[2], k[0], k[1]))
        ]

    # ------------------------------------------------------------------
    # Cycle-fallback parity (v0.3.3)
    # ------------------------------------------------------------------

    def _fallback_index(self) -> dict[str, tuple[dict[str, set[str]], dict[str, set[str]]]]:
        """Return {original_relation: (outgoing, incoming)} for related_to cycle_fallback edges.

        Built once per edge epoch (caller holds the lock) and rebuilt lazily after any edge
        mutation, so traversals never rescan every related_to edge per call.
        """
        cached = self._fallback_index_cache
        if cached is not None and cached[0] == self._edge_epoch:
            return cached[1]
        index: dict[str, tuple[dict[str, set[str]], dict[str, set[str]]]] = {}
        for src, targets in self._outgoing.get("related_to", {}).items():
            for tgt in targets:
                meta = self._edges[(src, tgt, "related_to")].metadata
                orig = meta.get("original_relation")
                if meta.get("reason") != CYCLE_FALLBACK_REASON or not isinstance(orig, str):
                    continue
                out_map, in_map = index.setdefault(orig, ({}, {}))
                out_map.setdefault(src, set()).add(tgt)
                in_map.setdefault(tgt, set()).add(src)
        self._fallback_index_cache = (self._edge_epoch, index)
        return index

    def _fallback_enabled(self, include_cycle_fallback: bool, selected: Sequence[str]) -> bool:
        """Whether fallback edges join the selected relations (never when related_to is selected)."""
        return (
            include_cycle_fallback
            and "related_to" not in selected
            and self.registry.is_relation_active("related_to")
        )

    def _fallback_adjacency(
        self, rel: str, direction: Literal["out", "in"]
    ) -> Mapping[str, set[str]]:
        """Fallback-only adjacency for an acyclic relation (empty mapping otherwise)."""
        if rel == "related_to" or not self.registry.is_known_relation(rel):
            return {}
        if not self.registry.get_relation(rel).acyclic:
            return {}
        entry = self._fallback_index().get(rel)
        if entry is None:
            return {}
        return entry[0] if direction == "out" else entry[1]

    def _adjacency(
        self,
        rel: str,
        direction: Literal["out", "in"],
        include_cycle_fallback: bool,
    ) -> Mapping[str, Any]:
        """Adjacency of ``rel`` in ``direction``, plus its cycle-fallback edges when requested.

        Callers decide double counting: pass ``include_cycle_fallback=False`` when the selected
        relation set already contains ``related_to`` (see ``_fallback_enabled``).
        """
        base = (self._outgoing if direction == "out" else self._incoming).get(rel, {})
        if not include_cycle_fallback or not self.registry.is_relation_active("related_to"):
            return base
        extra = self._fallback_adjacency(rel, direction)
        if not extra:
            return base
        return _engine_traversal._UnionAdjacency(base, extra)

    def _is_fallback_only(self, source: str, target: str, rel: str) -> bool:
        """True when source -> target exists only as a cycle_fallback edge for rel."""
        if target in self._outgoing.get(rel, {}).get(source, ()):
            return False
        return target in self._fallback_adjacency(rel, "out").get(source, ())

    # ------------------------------------------------------------------
    # Analytical & Multi-Hop Reasoning Queries
    # ------------------------------------------------------------------

    topological_sort = _synchronized(_engine_traversal.topological_sort)

    get_cycle_fallback_analysis = _synchronized(_engine_traversal.get_cycle_fallback_analysis)

    @_synchronized
    def get_ancestors(
        self, node_id: str, relation: str, include_cycle_fallback: bool = True
    ) -> list[str]:
        """Return all nodes with a directed path into node_id within relation."""
        return self.get_lineage(node_id, relation, "ancestors", include_cycle_fallback)["nodes"]

    @_synchronized
    def get_descendants(
        self, node_id: str, relation: str, include_cycle_fallback: bool = True
    ) -> list[str]:
        """Return all nodes reachable from node_id within relation."""
        return self.get_lineage(node_id, relation, "descendants", include_cycle_fallback)["nodes"]

    get_lineage = _synchronized(_engine_traversal.get_lineage)

    get_lineage_by_depth = _synchronized(_engine_traversal.get_lineage_by_depth)

    _resolve_selected_relations = _engine_traversal.resolve_selected_relations

    find_path = _synchronized(_engine_traversal.find_path)

    @_synchronized
    def trace_requirement_coverage(
        self,
        requirement_id: str,
        require_tests: bool = False,
    ) -> dict[str, Any]:
        """Trace sub-requirements (part_of) and implementations (implements), flagging gaps."""
        root = self.get_node(requirement_id)
        self.registry.get_relation("part_of")
        self.registry.get_relation("implements")
        if require_tests:
            self.registry.get_relation("supports")
            supports_active = True
        else:
            supports_active = self.registry.is_relation_active("supports")

        part_of_in = self._incoming.get("part_of", {})
        implements_in = self._incoming.get("implements", {})
        supports_in = self._incoming.get("supports", {}) if supports_active else {}

        # Discover requirement hierarchy starting from root via incoming part_of edges.
        tree_ids: list[str] = [root.id]
        children_map: dict[str, list[str]] = defaultdict(list)
        visited: set[str] = {root.id}
        queue: deque[str] = deque([root.id])

        while queue:
            current = queue.popleft()
            child_reqs = [
                nid
                for nid in sorted(part_of_in.get(current, ()))
                if self._nodes[nid].type == NodeType.REQUIREMENT
            ]
            children_map[current] = child_reqs
            for child_id in child_reqs:
                if child_id not in visited:
                    visited.add(child_id)
                    tree_ids.append(child_id)
                    queue.append(child_id)

        def _split_sources(sources: Any) -> tuple[list[str], list[str]]:
            live: list[str] = []
            tombstoned: list[str] = []
            for src in sorted(sources):
                if is_tombstone(self._nodes[src]):
                    tombstoned.append(src)
                else:
                    live.append(src)
            return live, tombstoned

        impl_split: dict[str, tuple[list[str], list[str]]] = {
            req_id: _split_sources(implements_in.get(req_id, ())) for req_id in tree_ids
        }
        supp_split: dict[str, tuple[list[str], list[str]]] = {
            req_id: _split_sources(supports_in.get(req_id, ())) for req_id in tree_ids
        }

        def _is_directly_covered(req_id: str) -> bool:
            # Tombstoned (missing-on-disk) sources never count as coverage.
            has_impl = bool(impl_split[req_id][0])
            if not require_tests:
                return has_impl
            has_tests = bool(supp_split[req_id][0])
            return has_impl and has_tests

        def _would_be_covered_with_tombstones(req_id: str) -> bool:
            live_impl, tomb_impl = impl_split[req_id]
            has_impl = bool(live_impl or tomb_impl)
            if not require_tests:
                return has_impl
            live_supp, tomb_supp = supp_split[req_id]
            return has_impl and bool(live_supp or tomb_supp)

        def _compute_coverage(
            tree_ids: list[str],
            children_map: dict[str, list[str]],
            is_direct: Any,
        ) -> dict[str, bool]:
            """Iterative post-order coverage over the requirement DAG in O(V + E)."""
            covered: dict[str, bool] = {}
            state: dict[str, int] = {}  # 0/absent=new, 1=on stack, 2=done
            for start in tree_ids:
                if state.get(start) == 2:
                    continue
                stack: list[tuple[str, int]] = [(start, 0)]  # (node, next-child-index)
                state[start] = 1
                while stack:
                    node, idx = stack[-1]
                    kids = children_map.get(node, [])
                    if idx < len(kids):
                        stack[-1] = (node, idx + 1)
                        child = kids[idx]
                        st = state.get(child, 0)
                        if st == 0:
                            state[child] = 1
                            stack.append((child, 0))
                        # st == 1 (cycle; impossible while part_of is acyclic) -> uncovered below
                        continue
                    stack.pop()
                    if is_direct(node):
                        covered[node] = True
                    elif kids:
                        covered[node] = all(covered.get(k, False) for k in kids)
                    else:
                        covered[node] = False
                    state[node] = 2
            return covered

        coverage = _compute_coverage(tree_ids, children_map, _is_directly_covered)

        breakdown: list[dict[str, Any]] = []
        leaf_ids: list[str] = []
        covered_leaves: list[str] = []
        uncovered_gaps: list[str] = []
        unimplemented_gaps: list[str] = []
        untested_gaps: list[str] = []
        tombstoned_gaps: list[str] = []

        for req_id in tree_ids:
            node = self._nodes[req_id]
            sub_reqs = children_map.get(req_id, [])
            direct_impls, tombstoned_impls = impl_split[req_id]
            direct_supports, tombstoned_supports = supp_split[req_id]
            has_impl = len(direct_impls) > 0
            has_tests = len(direct_supports) > 0
            covered = coverage[req_id]

            is_leaf = len(sub_reqs) == 0
            if is_leaf:
                leaf_ids.append(req_id)
                if not has_impl:
                    unimplemented_gaps.append(req_id)
                if not has_tests:
                    untested_gaps.append(req_id)
                if covered:
                    covered_leaves.append(req_id)
                else:
                    uncovered_gaps.append(req_id)
                    if _would_be_covered_with_tombstones(req_id):
                        tombstoned_gaps.append(req_id)

            breakdown.append(
                {
                    "id": req_id,
                    "description": _engine_text.md_single_line(node.description, DESC_PREVIEW_CHARS),
                    "sub_requirements": sub_reqs,
                    "implemented_by": direct_impls,
                    "supported_by": direct_supports,
                    "has_implementation": has_impl,
                    "has_tests": has_tests,
                    "is_leaf": is_leaf,
                    "covered": covered,
                    "tombstoned_implementers": tombstoned_impls,
                    "tombstoned_supporters": tombstoned_supports,
                }
            )

        total_leaves = len(leaf_ids)
        coverage_pct = round((len(covered_leaves) / total_leaves) * 100.0, 2) if total_leaves else 0.0

        return {
            "root_requirement": root.id,
            "require_tests": require_tests,
            "total_requirements_in_tree": len(tree_ids),
            "leaf_requirements": leaf_ids,
            "covered_requirements": covered_leaves,
            "uncovered_gaps": uncovered_gaps,
            "unimplemented_gaps": unimplemented_gaps,
            "untested_gaps": untested_gaps,
            "tombstoned_gaps": tombstoned_gaps,
            "coverage_percent": coverage_pct,
            "is_fully_covered": len(uncovered_gaps) == 0 and total_leaves > 0,
            "requirements": breakdown,
        }

    @_synchronized
    def analyze_blast_radius(
        self,
        node_id: str,
        compact: bool = True,
        *,
        relations: list[str] | None = None,
        id_prefix: str | None = None,
        max_hops: int | None = None,
        include_cycle_fallback: bool = True,
        rollups: bool = False,
        summary_only: bool = False,
    ) -> dict[str, Any]:
        """Find all nodes impacted if node_id changes, optionally scoped by relations, id_prefix, and max_hops.

        With ``include_cycle_fallback`` (default) and ``related_to`` not selected, hop distances
        also follow the cycle_fallback edges of the selected acyclic relations
        (``cycle_fallback_edges_used`` counts the ones traversed).

        ``rollups`` appends ``counts_by_hop`` and ``counts_by_package`` when more than
        ``ROLLUP_MIN_ITEMS`` nodes are affected. ``summary_only`` always appends them and omits
        every node list.
        """
        resolved_id = self.get_node(node_id).id
        if relations is None:
            active_impact = [
                rel for rel in self.IMPACT_RELATIONS if self.registry.is_relation_active(rel)
            ]
        else:
            if not relations:
                raise GraphValidationError("relations cannot be empty when specified.")
            active_impact = list(
                dict.fromkeys(self.registry.get_relation(rel).name for rel in relations)
            )

        norm_id_prefix = (
            _engine_text.normalize_prefix(id_prefix, "id_prefix") if id_prefix is not None else None
        )
        if max_hops is not None and (
            isinstance(max_hops, bool) or not isinstance(max_hops, int) or max_hops < 1
        ):
            raise GraphValidationError("max_hops must be an integer >= 1 when specified.")

        use_fb = self._fallback_enabled(include_cycle_fallback, active_impact)
        incoming = {rel: self._adjacency(rel, "in", use_fb) for rel in active_impact}
        fallback_used: set[tuple[str, str, str]] = set()
        distances: dict[str, int] = {resolved_id: 0}
        via_edges: dict[str, list[dict[str, str]]] = defaultdict(list)
        counts_by_relation: dict[str, int] = {rel: 0 for rel in active_impact}
        queue: deque[str] = deque([resolved_id])

        while queue:
            current = queue.popleft()
            if max_hops is not None and distances[current] >= max_hops:
                continue
            next_hop = distances[current] + 1
            for rel in active_impact:
                for caller in sorted(incoming[rel].get(current, ())):
                    if caller == resolved_id:
                        continue
                    if norm_id_prefix is not None and not caller.startswith(norm_id_prefix):
                        continue
                    if use_fb and self._is_fallback_only(caller, current, rel):
                        fallback_used.add((caller, current, rel))
                    via_edges[caller].append({"relation": rel, "via": current})
                    counts_by_relation[rel] += 1
                    if caller not in distances:
                        distances[caller] = next_hop
                        queue.append(caller)

        max_hops_reached = False
        if max_hops is not None:
            for current, hop in distances.items():
                if hop != max_hops:
                    continue
                for rel in active_impact:
                    for caller in incoming[rel].get(current, ()):
                        if caller == resolved_id:
                            continue
                        if norm_id_prefix is not None and not caller.startswith(norm_id_prefix):
                            continue
                        if caller not in distances:
                            max_hops_reached = True
                            break
                    if max_hops_reached:
                        break
                if max_hops_reached:
                    break

        affected_ids = sorted(
            (nid for nid in distances if nid != resolved_id),
            key=lambda nid: (distances[nid], nid),
        )

        result: dict[str, Any] = {
            "target_node": resolved_id,
            "active_impact_relations": active_impact,
            "total_affected": len(affected_ids),
            "direct_impacts": [nid for nid in affected_ids if distances[nid] == 1],
            "transitive_impacts": [nid for nid in affected_ids if distances[nid] >= 2],
            "counts_by_relation": counts_by_relation,
        }
        if fallback_used:
            result["cycle_fallback_edges_used"] = len(fallback_used)
        if norm_id_prefix is not None:
            result["id_prefix"] = norm_id_prefix
        if max_hops is not None:
            result["max_hops"] = max_hops
            result["max_hops_reached"] = max_hops_reached
        if summary_only:
            del result["direct_impacts"], result["transitive_impacts"]
        elif compact:
            affected_by_hop: dict[str, list[dict[str, Any]]] = {}
            for nid in affected_ids:
                hop_key = str(distances[nid])
                affected_by_hop.setdefault(hop_key, []).append(
                    {
                        "id": nid,
                        "type": self._nodes[nid].type.value,
                        "relations": sorted({item["relation"] for item in via_edges[nid]}),
                    }
                )
            result["affected_by_hop"] = affected_by_hop
        else:
            result["affected_nodes"] = [
                {
                    "id": nid,
                    "type": self._nodes[nid].type.value,
                    "description": _engine_text.md_single_line(
                        self._nodes[nid].description, DESC_PREVIEW_CHARS
                    ),
                    "hop": distances[nid],
                    "via": sorted(
                        via_edges[nid], key=lambda item: (item["relation"], item["via"])
                    ),
                }
                for nid in affected_ids
            ]
        if summary_only or (rollups and len(affected_ids) > self.ROLLUP_MIN_ITEMS):
            counts_by_hop: dict[str, int] = {}
            for nid in affected_ids:
                hop_key = str(distances[nid])
                counts_by_hop[hop_key] = counts_by_hop.get(hop_key, 0) + 1
            result["counts_by_hop"] = counts_by_hop
            result["counts_by_package"] = self.package_rollup(affected_ids, norm_id_prefix)
        return result

    def _directed_neighbors(
        self,
        node_id: str,
        selected_relations: list[str],
        direction: Literal["both", "outgoing", "incoming"],
    ) -> set[str]:
        """Return direct neighbors of node_id across selected_relations respecting direction."""
        neighbors: set[str] = set()
        for rel in selected_relations:
            if direction in ("both", "outgoing"):
                neighbors.update(self._outgoing.get(rel, {}).get(node_id, ()))
            if direction in ("both", "incoming"):
                neighbors.update(self._incoming.get(rel, {}).get(node_id, ()))
        return neighbors

    def _active_layer_degree(
        self,
        node_id: str,
        selected_relations: list[str],
    ) -> int:
        """Return total incoming + outgoing edge count for node_id across active relations."""
        degree = 0
        for rel in selected_relations:
            degree += len(self._outgoing.get(rel, {}).get(node_id, ()))
            degree += len(self._incoming.get(rel, {}).get(node_id, ()))
        return degree

    export_llm_context = _synchronized(_engine_export.export_llm_context)

    @_synchronized
    def graph_stats(self) -> dict[str, Any]:
        """Return summary statistics of nodes, edges, orphans, and active schema."""
        nodes_by_type: dict[str, int] = {}
        connected_nodes: set[str] = set()

        for node in self.list_nodes():
            type_key = node.type.value
            nodes_by_type[type_key] = nodes_by_type.get(type_key, 0) + 1

        edges_by_relation: dict[str, int] = {}
        for edge in self.list_edges():
            edges_by_relation[edge.relation] = edges_by_relation.get(edge.relation, 0) + 1
            connected_nodes.add(edge.source)
            connected_nodes.add(edge.target)

        orphan_nodes = sorted(nid for nid in self._nodes if nid not in connected_nodes)

        stats: dict[str, Any] = {
            "total_nodes": len(self._nodes),
            "total_edges": len(self._edges),
            "nodes_by_type": nodes_by_type,
            "edges_by_relation": edges_by_relation,
            "orphan_nodes": orphan_nodes,
            "active_packs": self.registry.active_pack_names(),
            "active_relations": [spec.name for spec in self.registry.active_relations()],
        }
        tombstoned_nodes = sorted(nid for nid, node in self._nodes.items() if is_tombstone(node))
        if tombstoned_nodes:
            stats["tombstoned_nodes"] = tombstoned_nodes
        if self._dormant_edges:
            dormant_by_relation: dict[str, int] = {}
            for _src, _tgt, rel in self._dormant_edges:
                dormant_by_relation[rel] = dormant_by_relation.get(rel, 0) + 1
            stats["dormant_edges_by_relation"] = dict(sorted(dormant_by_relation.items()))
        if self._strict_violations:
            examples = [
                {"source": src, "target": tgt, "relation": rel, "error": message}
                for (src, tgt, rel), message in sorted(self._strict_violations.items())[:20]
            ]
            stats["strict_type_violations"] = {
                "count": len(self._strict_violations),
                "examples": examples,
            }
        if self.registry.is_relation_active("related_to"):
            cycle_fb_by_rel: dict[str, int] = {}
            for src, targets in self._outgoing.get("related_to", {}).items():
                for tgt in targets:
                    edge = self._edges[(src, tgt, "related_to")]
                    if edge.metadata.get("reason") == "cycle_fallback":
                        raw_orig = edge.metadata.get("original_relation")
                        orig_rel = (
                            raw_orig if isinstance(raw_orig, str) and raw_orig else "unknown"
                        )
                        cycle_fb_by_rel[orig_rel] = cycle_fb_by_rel.get(orig_rel, 0) + 1
            if cycle_fb_by_rel:
                stats["cycle_fallback_edges_by_relation"] = dict(sorted(cycle_fb_by_rel.items()))
        return stats
