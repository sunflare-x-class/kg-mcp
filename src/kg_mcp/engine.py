"""Core LayeredKnowledgeGraph engine with per-layer acyclicity and multi-hop queries."""

from __future__ import annotations

import copy
import functools
import heapq
import json
import math
import re
import threading
from collections import defaultdict, deque
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, TypeVar

from kg_mcp.limits import DESC_PREVIEW_CHARS, EXPORT_DESC_CHARS
from kg_mcp.models import (
    CONTROL_CHAR_RE,
    SCOPE_PYTHON_ONLY,
    BatchValidationError,
    CycleDetectedError,
    Edge,
    GraphValidationError,
    KGError,
    Node,
    NodeNotFoundError,
    NodeType,
    RelationNotFoundError,
    RelationSpec,
    ResponseTooLargeError,
    ScopeNotFoundError,
    TopologicalDirection,
    is_non_python_filename,
    normalize_node_id,
)
from kg_mcp.registry import LayerRegistry, relation_suggestion

_M = TypeVar("_M", bound=Callable[..., Any])


def _synchronized(method: _M) -> _M:
    """Run a public graph method while holding the graph's re-entrant lock."""

    @functools.wraps(method)
    def wrapper(self: LayeredKnowledgeGraph, *a: Any, **kw: Any) -> Any:
        with self._lock:
            return method(self, *a, **kw)

    return wrapper  # type: ignore[return-value]


#: Any whitespace other than a single inner space (what " ".join(text.split()) would change).
_NEEDS_FLATTEN_RE = re.compile(r"[^\S ]|  |^ | $")


def _escape_controls(text: str) -> str:
    """Render control characters visibly (\\n, \\t, \\uXXXX) so they cannot break lines."""
    if CONTROL_CHAR_RE.search(text) is None:
        return text
    out = []
    for ch in text:
        if ch == "\n":
            out.append("\\n")
        elif ch == "\r":
            out.append("\\r")
        elif ch == "\t":
            out.append("\\t")
        elif CONTROL_CHAR_RE.match(ch):
            out.append(f"\\u{ord(ch):04x}")
        else:
            out.append(ch)
    return "".join(out)


def _md_code_span(text: str) -> str:
    """Render text as a valid Markdown code span, whatever backticks it contains."""
    text = _escape_controls(text)
    if "`" not in text:
        return f"`{text}`"
    longest = max((len(m) for m in re.findall(r"`+", text)), default=0)
    fence = "`" * (longest + 1)
    pad = " " if text.startswith("`") or text.endswith("`") else ""
    return f"{fence}{pad}{text}{pad}{fence}"


def _md_single_line(text: str, limit: int) -> str:
    """Collapse text to one whitespace-normalized line of at most ``limit`` characters."""
    if (
        len(text) <= limit
        and _NEEDS_FLATTEN_RE.search(text) is None
        and CONTROL_CHAR_RE.search(text) is None
    ):
        return text  # already a single, normalized line
    flat = " ".join(CONTROL_CHAR_RE.sub(" ", text).split())
    return flat if len(flat) <= limit else flat[: limit - 3] + "..."


MANAGED_BY_KEY = "managed_by"
MANAGED_BY_AST = "ast_sync"
STATUS_KEY = "status"
STATUS_MISSING_ON_DISK = "missing_on_disk"


def is_ast_managed(metadata: dict[str, Any]) -> bool:
    """Return whether an entity's metadata marks it as created/owned by AST sync."""
    return metadata.get(MANAGED_BY_KEY) == MANAGED_BY_AST


def is_tombstone(node: Node) -> bool:
    """Return whether node is an AST-managed tombstone (missing on disk, kept for manual edges)."""
    return is_ast_managed(node.metadata) and node.metadata.get(STATUS_KEY) == STATUS_MISSING_ON_DISK


@dataclass(frozen=True)
class NodeSnapshot:
    """Exact pre-removal state of a node and its incident edges, used for undo."""

    node: Node
    edges: tuple[Edge, ...]
    dormant: tuple[Edge, ...] = ()
    violations: tuple[tuple[tuple[str, str, str], str], ...] = ()


CYCLE_FALLBACK_REASON = "cycle_fallback"
_EMPTY: frozenset[str] = frozenset()


class _UnionAdjacency(Mapping[str, "frozenset[str] | set[str]"]):
    """Read-only adjacency view merging a relation layer with its cycle-fallback edges."""

    __slots__ = ("_base", "_extra")

    def __init__(self, base: Mapping[str, set[str]], extra: Mapping[str, set[str]]) -> None:
        self._base = base
        self._extra = extra

    def __getitem__(self, key: str) -> frozenset[str] | set[str]:
        base = self._base.get(key)
        extra = self._extra.get(key)
        if not extra:
            if base is None:
                raise KeyError(key)
            return base
        if not base:
            return extra
        return base | extra

    def get(self, key: str, default: Any = None) -> Any:  # type: ignore[override]
        try:
            return self[key]
        except KeyError:
            return default

    def __iter__(self) -> Iterator[str]:
        yield from self._base
        for key in self._extra:
            if key not in self._base:
                yield key

    def __len__(self) -> int:
        return len(self._base) + sum(1 for key in self._extra if key not in self._base)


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

    @staticmethod
    def _validate_no_control_chars(value: str, field_name: str = "node_id") -> None:
        if CONTROL_CHAR_RE.search(value):
            raise GraphValidationError(
                f"{field_name} must not contain control characters (newline, tab, etc.)."
            )

    @classmethod
    def _normalize_prefix(cls, raw: str, field_name: str = "prefix") -> str:
        """Normalize a path/ID prefix while preserving an explicit trailing '/'."""
        if not isinstance(raw, str):
            raise GraphValidationError(f"{field_name} must be a non-empty string.")
        cls._validate_no_control_chars(raw, field_name)
        norm = re.sub(r"/+", "/", raw.strip().replace("\\", "/"))
        while norm.startswith("./"):
            norm = norm[2:]
        if not norm:
            raise GraphValidationError(f"{field_name} must be a non-empty string.")
        return norm

    @_synchronized
    def normalize_within(self, raw: str) -> tuple[str, str | None]:
        """Normalize a ``within`` scope; returns ``(prefix, correction or None)``.

        ``within="pkg"`` would also match ``pkg_utils/...``: when nodes exist under ``pkg/`` and
        the value is not a ``.py`` path, it is taken as that directory. A trailing ``/*`` or
        ``/**`` is dropped: prefixes always include subdirectories.
        """
        norm = self._normalize_prefix(raw, "within")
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

    @staticmethod
    def _package_bucket(node_id: str, depth: int, base: str = "") -> str:
        """Directory bucket of a file/class ID: ``depth`` levels below ``base``.

        Without ``base``, one leading ``src/`` or ``lib/`` is skipped when counting levels but kept
        in the result, so a bucket is always a valid ``within`` prefix. Files directly in ``base``
        map to ``base``; repo-root files map to ``"."``. See ``_bucket_labels`` for display.
        """
        path = node_id.rsplit(":", 1)[0] if ":" in node_id else node_id
        directory = path[: path.rfind("/") + 1]
        root = base[: base.rfind("/") + 1]
        if root and directory.startswith(root):
            head, segments = root, directory[len(root):].split("/")[:-1]
        else:
            head, segments = "", directory.split("/")[:-1]
            if segments and segments[0] in ("src", "lib"):
                head, segments = f"{segments[0]}/", segments[1:]
        bucket = head + "".join(f"{segment}/" for segment in segments[:depth])
        return bucket or "."

    @staticmethod
    def _bucket_labels(buckets: Iterable[str]) -> dict[str, str]:
        """Display name per bucket, so that a name ending in ``/`` always covers its whole tree.

        A directory listed next to its own subdirectories holds only the files directly in it and
        is shown as ``dir/*``; ``within="dir/"`` would return more than that row counts.
        """
        names = set(buckets)
        parents = {
            name[: end + 1]
            for name in names
            for end in range(len(name) - 1)
            if name[end] == "/"
        }
        return {name: f"{name}*" if name in parents else name for name in names}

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
                counts[self._package_bucket(nid, depth, base)] += 1
            else:
                counts[f"({node_type.value})"] += 1
        labels = self._bucket_labels(counts)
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

    @staticmethod
    def _validate_offset(offset: int) -> None:
        if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
            raise GraphValidationError("offset must be an integer >= 0.")

    @staticmethod
    def _flatten_metadata_values(value: Any) -> list[str]:
        if isinstance(value, dict):
            parts: list[str] = []
            for item in value.values():
                parts.extend(LayeredKnowledgeGraph._flatten_metadata_values(item))
            return parts
        if isinstance(value, (list, tuple, set)):
            parts = []
            for item in value:
                parts.extend(LayeredKnowledgeGraph._flatten_metadata_values(item))
            return parts
        if value is None:
            return []
        return [str(value)]

    def _scoped_node_degrees(
        self,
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
            inc = self._incoming.get(rel, {}).get(node_id, ())
            out = self._outgoing.get(rel, {}).get(node_id, ())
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
            inc = self._fallback_adjacency(rel, "in").get(node_id, ())
            out = self._fallback_adjacency(rel, "out").get(node_id, ())
            if neighbor_prefix is None:
                fb_in += len(inc)
                fb_out += len(out)
            else:
                fb_in += sum(1 for nbr in inc if nbr.startswith(neighbor_prefix))
                fb_out += sum(1 for nbr in out if nbr.startswith(neighbor_prefix))
        return in_deg + fb_in, out_deg + fb_out, fb_in, fb_out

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

    @staticmethod
    def _local_name(node: Node) -> str:
        """The name a query_fields='name' search matches: file path, or the part after ':'."""
        if node.type == NodeType.FILE:
            return node.id
        return node.id.rsplit(":", 1)[-1]

    @_synchronized
    def search_nodes(
        self,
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
        self._validate_offset(offset)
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
            self.registry.get_relation(has_relation).name
            if has_relation is not None
            else None
        )
        missing_rel_name = (
            self.registry.get_relation(missing_relation).name
            if missing_relation is not None
            else None
        )

        if relations is None:
            degree_rels = [spec.name for spec in self.registry.active_relations()]
        else:
            if not relations:
                raise GraphValidationError("relations cannot be empty when specified.")
            degree_rels = list(
                dict.fromkeys(self.registry.get_relation(rel).name for rel in relations)
            )
        fallback_rels: list[str] = (
            [rel for rel in degree_rels if self.registry.get_relation(rel).acyclic]
            if self._fallback_enabled(include_cycle_fallback, degree_rels)
            else []
        )

        norm_id_prefix = (
            self._normalize_prefix(id_prefix, "id_prefix") if id_prefix is not None else None
        )
        norm_neighbor_prefix = (
            self._normalize_prefix(neighbor_prefix, "neighbor_prefix")
            if neighbor_prefix is not None
            else None
        )
        if within is not None:
            norm_within = self._normalize_prefix(within, "within")
            norm_id_prefix = norm_within
            norm_neighbor_prefix = None if count_outside else norm_within
        if scope_prefix is not None:
            norm_scope = self._normalize_prefix(scope_prefix, "scope_prefix")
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

        resolved_type = self._parse_node_type(node_type) if node_type is not None else None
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
        part_of_out = self._outgoing.get("part_of", {})

        matched: list[tuple[Node, int, int, int, int, int]] = []
        for node in self.list_nodes():
            if resolved_type is not None and node.type != resolved_type:
                continue
            if norm_id_prefix is not None and not node.id.startswith(norm_id_prefix):
                continue
            if has_rel_name is not None:
                if not (
                    self._outgoing.get(has_rel_name, {}).get(node.id)
                    or self._incoming.get(has_rel_name, {}).get(node.id)
                ):
                    continue
            if missing_rel_name is not None:
                if (
                    self._outgoing.get(missing_rel_name, {}).get(node.id)
                    or self._incoming.get(missing_rel_name, {}).get(node.id)
                ):
                    continue

            in_deg, out_deg, fb_in, fb_out = self._scoped_node_degrees(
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
                    name_hay = self._local_name(node)
                    name_text = name_hay if case_sensitive else name_hay.lower()
                    if needle not in name_text:
                        if auto_name_mode:
                            all_hays = [
                                node.id,
                                node.description,
                                *self._flatten_metadata_values(node.metadata),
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
                        *self._flatten_metadata_values(node.metadata),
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
                item["description"] = _md_single_line(node.description, DESC_PREVIEW_CHARS)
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

    _RANK_BY_SPEC: dict[str, tuple[NodeType, str, Literal["in", "out"], str, str]] = {
        "importers": (NodeType.FILE, "depends_on", "in", "files", "direct importers"),
        "imports": (NodeType.FILE, "depends_on", "out", "files", "direct imports"),
        "subclasses": (NodeType.CLASS, "inherits_from", "in", "classes", "direct subclasses"),
        "bases": (NodeType.CLASS, "inherits_from", "out", "classes", "direct bases"),
    }

    @_synchronized
    def rank_nodes(
        self,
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
        spec = self._RANK_BY_SPEC.get(by)
        if spec is None:
            valid = ", ".join(self._RANK_BY_SPEC)
            raise GraphValidationError(f"Invalid by '{by}'. Must be one of: {valid}.")
        if at_least is not None and at_least < 0:
            raise GraphValidationError("at_least must be >= 0.")
        if top < 1:
            raise GraphValidationError("top must be >= 1.")
        self._validate_offset(offset)

        expected_type, rel, direction, noun, label = spec
        norm_within = (
            self._normalize_prefix(within, "within") if within is not None else None
        )
        fallback_rels = [rel] if self._fallback_enabled(True, [rel]) else []

        ranked_ids = [
            node.id
            for node in self.list_nodes()
            if node.type == expected_type
            and (norm_within is None or node.id.startswith(norm_within))
        ]

        def ranking(link_scope: str | None) -> list[tuple[int, str]]:
            """(n, id) rows of the ranked nodes, counting links whose other end is in link_scope."""
            rows: list[tuple[int, str]] = []
            for nid in ranked_ids:
                in_deg, out_deg, _fb_in, _fb_out = self._scoped_node_degrees(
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
                        {"id": nid, "n": n} for n, nid in anywhere[: self.MAX_ANYWHERE_ROWS]
                    ],
                }
        return result

    #: Rows of the second ranking that ``rank_nodes`` adds to a scoped one.
    MAX_ANYWHERE_ROWS = 5

    #: Package-to-package edges listed by ``summarize_packages``.
    MAX_PACKAGE_EDGES = 40

    @_synchronized
    def summarize_packages(self, within: str | None = None, depth: int = 1) -> dict[str, Any]:
        """Files, classes and import counts per directory, plus the edges between directories.

        Directories are ``depth`` levels below ``within`` (or below the repo root, after one
        leading ``src/``/``lib/``). Counts are file-to-file imports including cycle-fallback ones:
        ``internal`` stays inside the directory, ``in``/``out`` cross it. Files outside ``within``
        appear only as ``"<outside>"``. A directory shown next to its subdirectories is named
        ``dir/*`` (only the files directly in it).
        """
        if isinstance(depth, bool) or not isinstance(depth, int) or depth < 1:
            raise GraphValidationError("depth must be an integer >= 1.")
        scope = self._normalize_prefix(within, "within") if within is not None else ""

        def bucket_of(nid: str) -> str:
            if not nid.startswith(scope):
                return "<outside>"
            return self._package_bucket(nid, depth, scope)

        packages: dict[str, dict[str, int]] = {}
        for node in self._nodes.values():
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
        use_fb = self._fallback_enabled(True, ["depends_on"])
        for src, targets in self._adjacency("depends_on", "out", use_fb).items():
            if self._nodes[src].type != NodeType.FILE:
                continue
            for tgt in targets:
                if self._nodes[tgt].type != NodeType.FILE:
                    continue
                pair = (bucket_of(src), bucket_of(tgt))
                if pair[0] == pair[1]:
                    if pair[0] in packages:
                        packages[pair[0]]["internal"] += 1
                    continue
                counts = edges.setdefault(pair, [0, 0])
                counts[0] += 1
                counts[1] += use_fb and self._is_fallback_only(src, tgt, "depends_on")
                for side, bucket in (("out", pair[0]), ("in", pair[1])):
                    if bucket in packages:
                        packages[bucket][side] += 1

        ranked = sorted(edges.items(), key=lambda item: (-item[1][0], item[0]))
        shown = ranked[: self.MAX_PACKAGE_EDGES]
        rows = sorted(packages.items(), key=lambda item: (-item[1]["files"], item[0]))
        labels = {"<outside>": "<outside>", **self._bucket_labels(packages)}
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

    def _bfs_layer(self, start: str, adjacency: dict[str, set[str]]) -> list[str]:
        """Traverse a single-layer adjacency map deterministically without revisiting nodes."""
        return list(self._bfs_depths(start, adjacency))

    @staticmethod
    def _bfs_depths(start: str, adjacency: Mapping[str, set[str]]) -> dict[str, int]:
        """BFS from start: {node: shortest hop count}, in deterministic BFS order (start excluded)."""
        depths: dict[str, int] = {}
        visited: set[str] = {start}
        queue: deque[tuple[str, int]] = deque([(start, 0)])
        while queue:
            current, depth = queue.popleft()
            for neighbor in sorted(adjacency.get(current, ())):
                if neighbor not in visited:
                    visited.add(neighbor)
                    depths[neighbor] = depth + 1
                    queue.append((neighbor, depth + 1))
        return depths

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
        return _UnionAdjacency(base, extra)

    def _is_fallback_only(self, source: str, target: str, rel: str) -> bool:
        """True when source -> target exists only as a cycle_fallback edge for rel."""
        if target in self._outgoing.get(rel, {}).get(source, ()):
            return False
        return target in self._fallback_adjacency(rel, "out").get(source, ())

    # ------------------------------------------------------------------
    # Analytical & Multi-Hop Reasoning Queries
    # ------------------------------------------------------------------

    @_synchronized
    def topological_sort(
        self,
        relation: str,
        subset_nodes: list[str] | None = None,
    ) -> list[str]:
        """Run Kahn's algorithm with deterministic lexicographical tie-breaking, optionally scoped."""
        spec = self.registry.get_relation(relation)
        if not spec.acyclic:
            raise GraphValidationError(
                f"Topological sort is only defined for acyclic relations; '{relation}' is cyclic."
            )

        subset_ids: set[str] | None = None
        if subset_nodes is not None:
            subset_ids = {self.get_node(nid).id for nid in subset_nodes}
            if not subset_ids:
                return []

        out_map = self._outgoing.get(relation, {})
        in_map = self._incoming.get(relation, {})

        active_nodes: set[str] = set(out_map.keys()) | set(in_map.keys())
        for targets in out_map.values():
            active_nodes.update(targets)

        if not active_nodes:
            return sorted(subset_ids) if subset_ids is not None else []

        # Build directed edges in output order: u -> v means u must appear before v.
        forward_adj: dict[str, list[str]] = {nid: [] for nid in active_nodes}
        in_degree: dict[str, int] = {nid: 0 for nid in active_nodes}

        for src, targets in out_map.items():
            for tgt in sorted(targets):
                if spec.topological_direction == TopologicalDirection.SOURCE_FIRST:
                    u, v = src, tgt
                else:
                    u, v = tgt, src
                forward_adj[u].append(v)
                in_degree[v] += 1

        heap: list[str] = [nid for nid, deg in in_degree.items() if deg == 0]
        heapq.heapify(heap)

        ordered: list[str] = []
        while heap:
            current = heapq.heappop(heap)
            ordered.append(current)
            for nxt in sorted(forward_adj[current]):
                in_degree[nxt] -= 1
                if in_degree[nxt] == 0:
                    heapq.heappush(heap, nxt)

        if len(ordered) != len(active_nodes):
            raise CycleDetectedError(
                relation=relation,
                cycle_path=[],
                message=f"Topological sort failed: cycle detected in relation '{relation}'.",
            )

        if subset_ids is None:
            return ordered

        scoped = [nid for nid in ordered if nid in subset_ids]
        missing_isolated = sorted(subset_ids - set(scoped))
        return [*scoped, *missing_isolated]

    @_synchronized
    def get_cycle_fallback_analysis(
        self,
        relation: str,
        subset_nodes: list[str] | None = None,
    ) -> dict[str, Any]:
        """Detect strongly connected cycles combining ``relation`` and its ``cycle_fallback`` edges."""
        spec = self.registry.get_relation(relation)
        subset_ids: set[str] | None = None
        if subset_nodes is not None:
            subset_ids = {self.get_node(nid).id for nid in subset_nodes}
            if not subset_ids:
                return {"cycle_fallback_edges": [], "cycle_groups": []}

        if not self.registry.is_relation_active("related_to"):
            return {"cycle_fallback_edges": [], "cycle_groups": []}

        fallback_pairs: list[tuple[str, str]] = []
        for src, targets in self._outgoing.get("related_to", {}).items():
            for tgt in targets:
                edge = self._edges[(src, tgt, "related_to")]
                if (
                    edge.metadata.get("reason") == "cycle_fallback"
                    and edge.metadata.get("original_relation") == spec.name
                ):
                    fallback_pairs.append((src, tgt))

        if not fallback_pairs:
            return {"cycle_fallback_edges": [], "cycle_groups": []}

        adj_sets: dict[str, set[str]] = defaultdict(set)
        for src, targets in self._outgoing.get(spec.name, {}).items():
            if targets:
                adj_sets[src].update(targets)
        for src, tgt in fallback_pairs:
            adj_sets[src].add(tgt)

        all_nodes = sorted(set(adj_sets.keys()) | {t for tgts in adj_sets.values() for t in tgts})
        adj = {u: sorted(tgts) for u, tgts in adj_sets.items()}

        # Iterative Tarjan's SCC over the combined graph (RecursionError-proof on deep graphs).
        index_counter = 0
        indices: dict[str, int] = {}
        lowlink: dict[str, int] = {}
        on_stack: set[str] = set()
        tarjan_stack: list[str] = []
        sccs: list[list[str]] = []

        for start in all_nodes:
            if start in indices:
                continue
            indices[start] = lowlink[start] = index_counter
            index_counter += 1
            tarjan_stack.append(start)
            on_stack.add(start)
            call_stack: list[list[Any]] = [[start, 0]]

            while call_stack:
                frame = call_stack[-1]
                v: str = frame[0]
                idx: int = frame[1]
                nbrs = adj.get(v, ())
                if idx < len(nbrs):
                    frame[1] = idx + 1
                    w = nbrs[idx]
                    if w not in indices:
                        indices[w] = lowlink[w] = index_counter
                        index_counter += 1
                        tarjan_stack.append(w)
                        on_stack.add(w)
                        call_stack.append([w, 0])
                    elif w in on_stack and indices[w] < lowlink[v]:
                        lowlink[v] = indices[w]
                else:
                    call_stack.pop()
                    if lowlink[v] == indices[v]:
                        comp: list[str] = []
                        while True:
                            w = tarjan_stack.pop()
                            on_stack.remove(w)
                            comp.append(w)
                            if w == v:
                                break
                        if len(comp) >= 2 or (len(comp) == 1 and v in adj_sets.get(v, ())):
                            comp.sort()
                            sccs.append(comp)
                    if call_stack:
                        parent: str = call_stack[-1][0]
                        if lowlink[v] < lowlink[parent]:
                            lowlink[parent] = lowlink[v]

        sccs.sort(key=lambda comp: (comp[0], len(comp)))
        if subset_ids is not None:
            matched_sccs = [
                comp
                for comp in sccs
                if (len(comp) >= 2 and len(set(comp) & subset_ids) >= 2)
                or (len(comp) == 1 and comp[0] in subset_ids)
            ]
        else:
            matched_sccs = sccs

        node_to_scc_idx = {nid: idx for idx, comp in enumerate(matched_sccs) for nid in comp}
        matched_fb_edges: list[dict[str, str]] = []
        fallback_scc_indices: set[int] = set()
        for src, tgt in sorted(fallback_pairs):
            scc_idx = node_to_scc_idx.get(src)
            if scc_idx is not None and scc_idx == node_to_scc_idx.get(tgt):
                fallback_scc_indices.add(scc_idx)
                matched_fb_edges.append(
                    {"source": src, "target": tgt, "original_relation": spec.name}
                )
        cycle_groups = [
            comp for idx, comp in enumerate(matched_sccs) if idx in fallback_scc_indices
        ]
        return {
            "cycle_fallback_edges": matched_fb_edges,
            "cycle_groups": cycle_groups,
        }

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

    @_synchronized
    def get_lineage(
        self,
        node_id: str,
        relation: str,
        kind: Literal["ancestors", "descendants"],
        include_cycle_fallback: bool = True,
    ) -> dict[str, Any]:
        """BFS ancestors (incoming) or descendants (outgoing) of node_id within relation.

        Returns ``{"nodes": [...]}`` (all hops, BFS order) plus, when non-empty, ``direct`` (the
        depth-1 nodes), ``max_depth`` (the deepest shortest-hop distance) and
        ``via_cycle_fallback`` (nodes reachable only through a cycle_fallback edge); for an empty
        result whose node has edges of the same relation in the opposite direction, a direction
        ``hint``.
        """
        if kind not in ("ancestors", "descendants"):
            raise GraphValidationError(f"Invalid lineage kind '{kind}'.")
        resolved_id = self.get_node(node_id).id
        spec = self.registry.get_relation(relation)
        direction: Literal["out", "in"] = "in" if kind == "ancestors" else "out"
        use_fb = self._fallback_enabled(include_cycle_fallback, [spec.name])
        adjacency = self._adjacency(spec.name, direction, use_fb)
        depths = self._bfs_depths(resolved_id, adjacency)
        nodes = list(depths)
        result: dict[str, Any] = {"nodes": nodes}
        if nodes:
            result["direct"] = [nid for nid in nodes if depths[nid] == 1]
            result["max_depth"] = max(depths.values())
        if isinstance(adjacency, _UnionAdjacency) and nodes:
            strict = set(self._bfs_layer(resolved_id, self._adjacency(spec.name, direction, False)))  # type: ignore[arg-type]
            via = [nid for nid in nodes if nid not in strict]
            if via:
                result["via_cycle_fallback"] = via
        if not nodes:
            other: Literal["out", "in"] = "out" if direction == "in" else "in"
            opposite = len(self._adjacency(spec.name, other, use_fb).get(resolved_id, ()))
            if opposite:
                _new_tool_map = {
                    ("depends_on", "in"): "kg_importers",
                    ("depends_on", "out"): "kg_imports",
                    ("inherits_from", "in"): "kg_subclasses",
                    ("inherits_from", "out"): "kg_bases",
                }
                suggested = _new_tool_map.get(
                    (spec.name, other),
                    "kg_analyze_blast_radius" if other == "in" else "kg_get_node",
                )
                result["next_call"] = {
                    "tool": suggested,
                    "args": {"node_id": resolved_id},
                }
        return result

    @_synchronized
    def get_lineage_by_depth(
        self,
        node_id: str,
        relation: str,
        kind: Literal["ancestors", "descendants"],
        include_cycle_fallback: bool = True,
        *,
        within: str | None = None,
    ) -> dict[str, Any]:
        """Compute direct and per-depth lineage for the intent-named lineage tools.

        ``within`` filters *after* the traversal: paths through nodes outside the prefix are
        followed, only nodes under it are returned, and depth keys stay true hop distances (so
        they may have gaps). ``node_id`` itself may lie outside the prefix. Contrast with
        ``analyze_blast_radius(id_prefix=...)``, which never leaves the prefix.
        ``total_unscoped`` is the count before filtering.
        """
        if kind not in ("ancestors", "descendants"):
            raise GraphValidationError(f"Invalid lineage kind '{kind}'.")
        norm_within = (
            self._normalize_prefix(within, "within") if within is not None else None
        )
        resolved_id = self.get_node(node_id).id
        spec = self.registry.get_relation(relation)
        direction: Literal["out", "in"] = "in" if kind == "ancestors" else "out"
        use_fb = self._fallback_enabled(include_cycle_fallback, [spec.name])
        adjacency = self._adjacency(spec.name, direction, use_fb)
        depths = self._bfs_depths(resolved_id, adjacency)

        by_depth: dict[str, list[str]] = {}
        for nid, depth in depths.items():
            by_depth.setdefault(str(depth), []).append(nid)
        direct = list(by_depth.get("1", ()))

        via_cycle_fallback: list[str] = []
        direct_via_cycle_fallback: list[str] = []
        if isinstance(adjacency, _UnionAdjacency) and depths:
            strict = set(
                self._bfs_layer(resolved_id, self._adjacency(spec.name, direction, False))
            )
            via_cycle_fallback = [nid for nid in depths if nid not in strict]
            for nid in direct:
                src, tgt = (nid, resolved_id) if direction == "in" else (resolved_id, nid)
                if self._is_fallback_only(src, tgt, spec.name):
                    direct_via_cycle_fallback.append(nid)

        total_unscoped = len(depths)
        if norm_within is not None:
            direct = [nid for nid in direct if nid.startswith(norm_within)]
            via_cycle_fallback = [n for n in via_cycle_fallback if n.startswith(norm_within)]
            direct_via_cycle_fallback = [
                n for n in direct_via_cycle_fallback if n.startswith(norm_within)
            ]
            scoped = {
                depth: [nid for nid in ids if nid.startswith(norm_within)]
                for depth, ids in by_depth.items()
            }
            by_depth = {depth: ids for depth, ids in scoped.items() if ids}

        return {
            "node_id": resolved_id,
            "direct": direct,
            "by_depth": by_depth,
            "total_all_depths": sum(len(ids) for ids in by_depth.values()),
            "total_unscoped": total_unscoped,
            "via_cycle_fallback": via_cycle_fallback,
            "direct_via_cycle_fallback": direct_via_cycle_fallback,
        }

    def _resolve_selected_relations(
        self,
        relations: list[str] | None,
        exclude_relations: list[str] | None,
        *,
        strict_exclude: bool = False,
    ) -> list[str]:
        if relations is None:
            selected = [spec.name for spec in self.registry.active_relations()]
        else:
            selected = [self.registry.get_relation(rel).name for rel in relations]

        if exclude_relations:
            excluded_set: set[str] = set()
            for rel in exclude_relations:
                if strict_exclude:
                    excluded_set.add(self.registry.get_relation(rel).name)
                else:
                    if not self.registry.is_known_relation(rel):
                        active_names = [spec.name for spec in self.registry.active_relations()]
                        raise RelationNotFoundError(
                            f"Unknown relation '{rel}' in exclude_relations. Active relations: "
                            f"[{', '.join(active_names)}]."
                            f"{relation_suggestion(rel, active_names)}"
                        )
                    excluded_set.add(rel)
            selected = [rel for rel in selected if rel not in excluded_set]

        return list(dict.fromkeys(selected))

    @_synchronized
    def find_path(
        self,
        source: str,
        target: str,
        relations: list[str] | None = None,
        exclude_relations: list[str] | None = None,
        direction: Literal["outgoing", "incoming", "both"] = "outgoing",
        max_hops: int = 6,
        max_paths: int = 3,
        include_cycle_fallback: bool = True,
    ) -> dict[str, Any]:
        """Find deterministic shortest simple path(s) between source and target up to max_hops.

        With ``include_cycle_fallback`` (default) and ``related_to`` not selected, paths may use
        the cycle_fallback edges of selected acyclic relations; such path edges carry
        ``cycle_fallback: true`` and ``cycle_fallback_edges_used`` counts them.
        """
        src_id = self.get_node(source).id
        tgt_id = self.get_node(target).id
        if direction not in ("outgoing", "incoming", "both"):
            raise GraphValidationError(
                f"Invalid direction '{direction}'. Must be one of: outgoing, incoming, both."
            )
        if max_hops < 0:
            raise GraphValidationError("max_hops must be >= 0.")
        if max_paths < 1:
            raise GraphValidationError("max_paths must be >= 1.")

        selected_relations = self._resolve_selected_relations(
            relations=relations,
            exclude_relations=exclude_relations,
            strict_exclude=True,
        )
        use_fb = self._fallback_enabled(include_cycle_fallback, selected_relations)

        def _nbrs(rel: str, node: str, step: Literal["out", "in"]) -> Any:
            return self._adjacency(rel, step, use_fb).get(node, ())

        if src_id == tgt_id:
            return {
                "found": True,
                "source": src_id,
                "target": tgt_id,
                "direction": direction,
                "shortest_hops": 0,
                "paths": [{"length": 0, "nodes": [src_id], "edges": []}],
                "searched_max_hops": max_hops,
                "exhausted": False,
            }

        def _transitions(
            u: str, step_dir: Literal["outgoing", "incoming", "both"] = direction
        ) -> dict[str, list[tuple[str, str, str]]]:
            by_neighbor: dict[str, set[tuple[str, str, str]]] = defaultdict(set)
            for rel in selected_relations:
                if step_dir in ("outgoing", "both"):
                    for v in _nbrs(rel, u, "out"):
                        by_neighbor[v].add((rel, u, v))
                if step_dir in ("incoming", "both"):
                    for v in _nbrs(rel, u, "in"):
                        by_neighbor[v].add((rel, v, u))
            return {v: sorted(edges) for v, edges in by_neighbor.items()}

        def _directed_deg(node_id: str, deg_dir: Literal["outgoing", "incoming", "both"]) -> int:
            deg = 0
            for rel in selected_relations:
                if deg_dir in ("outgoing", "both"):
                    deg += len(_nbrs(rel, node_id, "out"))
                if deg_dir in ("incoming", "both"):
                    deg += len(_nbrs(rel, node_id, "in"))
            return deg

        def _check_reverse_reachable() -> tuple[bool, set[str]]:
            if direction not in ("outgoing", "incoming") or max_hops <= 0 or not selected_relations:
                return False, {src_id}
            rev_dir: Literal["outgoing", "incoming"] = (
                "incoming" if direction == "outgoing" else "outgoing"
            )
            seen: set[str] = {src_id}
            q: deque[tuple[str, int]] = deque([(src_id, 0)])
            while q:
                cur, d = q.popleft()
                if d >= max_hops:
                    continue
                for rel in selected_relations:
                    nbrs = _nbrs(rel, cur, "in" if rev_dir == "incoming" else "out")
                    for nxt in nbrs:
                        if nxt == tgt_id:
                            seen.add(nxt)
                            return True, seen
                        if nxt not in seen:
                            seen.add(nxt)
                            q.append((nxt, d + 1))
            return False, seen

        def _unreachable_payload(visited_nodes: set[str], exhausted: bool) -> dict[str, Any]:
            visited_count = len(visited_nodes)
            src_deg = _directed_deg(src_id, direction)
            tgt_dir: Literal["outgoing", "incoming", "both"] = (
                "incoming"
                if direction == "outgoing"
                else ("outgoing" if direction == "incoming" else "both")
            )
            tgt_deg = _directed_deg(tgt_id, tgt_dir)
            rev_ok, rev_visited = _check_reverse_reachable()
            if exhausted:
                diag = (
                    f"Both nodes exist; BFS exhausted {visited_count} reachable nodes (no path)."
                )
            else:
                diag = f"Both nodes exist; no path within max_hops={max_hops} (not exhausted)."
            if rev_ok:
                diag = f"{diag[:-1]}; reverse path exists."

            visited_scope = visited_nodes | rev_visited
            selected_set = set(selected_relations)
            fallback_in_scope = 0
            fallback_rels: set[str] = set()
            if (
                not use_fb
                and "related_to" not in selected_set
                and selected_set
                and self.registry.is_relation_active("related_to")
            ):
                for fb_src, targets in self._outgoing.get("related_to", {}).items():
                    for fb_tgt in targets:
                        if fb_src not in visited_scope and fb_tgt not in visited_scope:
                            continue
                        edge = self._edges[(fb_src, fb_tgt, "related_to")]
                        if edge.metadata.get("reason") != "cycle_fallback":
                            continue
                        orig_rel = edge.metadata.get("original_relation")
                        if orig_rel in selected_set:
                            fallback_in_scope += 1
                            fallback_rels.add(orig_rel)

            if fallback_in_scope > 0:
                diag = (
                    f"{diag} Note: {', '.join(sorted(fallback_rels))} is acyclic and "
                    f"{fallback_in_scope} cycle-closing edge(s) in scope are stored on "
                    f"related_to (reason='cycle_fallback'); retry with "
                    f"relations={json.dumps([*selected_relations, 'related_to'])}."
                )

            payload: dict[str, Any] = {
                "found": False,
                "source": src_id,
                "target": tgt_id,
                "direction": direction,
                "shortest_hops": None,
                "paths": [],
                "searched_max_hops": max_hops,
                "exhausted": exhausted,
                "visited_count": visited_count,
                "source_degree": src_deg,
                "target_degree": tgt_deg,
                "reverse_reachable": rev_ok,
                "diagnostic": diag,
            }
            if fallback_in_scope > 0:
                payload["cycle_fallback_edges_in_scope"] = fallback_in_scope
            return payload

        if not selected_relations:
            return _unreachable_payload(visited_nodes={src_id}, exhausted=True)

        if max_hops == 0:
            has_unvisited = any(v != src_id for v in _transitions(src_id))
            return _unreachable_payload(visited_nodes={src_id}, exhausted=not has_unvisited)

        dist: dict[str, int] = {src_id: 0}
        adj_cache: dict[str, dict[str, list[tuple[str, str, str]]]] = {}
        nodes_by_depth: dict[int, list[str]] = defaultdict(list)
        nodes_by_depth[0].append(src_id)
        queue: deque[str] = deque([src_id])
        shortest_hops: int | None = None

        while queue:
            u = queue.popleft()
            d = dist[u]
            if d >= max_hops or (shortest_hops is not None and d >= shortest_hops):
                continue

            trans = _transitions(u)
            adj_cache[u] = trans
            for v in sorted(trans):
                if v not in dist:
                    nd = d + 1
                    dist[v] = nd
                    nodes_by_depth[nd].append(v)
                    if v == tgt_id:
                        shortest_hops = nd
                    elif nd < max_hops and (shortest_hops is None or nd < shortest_hops):
                        queue.append(v)

        if shortest_hops is None:
            hit_boundary = any(
                any(v not in dist for v in _transitions(u))
                for u in nodes_by_depth.get(max_hops, ())
            )
            return _unreachable_payload(visited_nodes=set(dist.keys()), exhausted=not hit_boundary)

        # Prune backward from target so every DAG branch reaches tgt_id in shortest_hops.
        valid_nodes: set[str] = {tgt_id}
        dag_next: dict[str, list[str]] = {}
        for d in range(shortest_hops - 1, -1, -1):
            for u in nodes_by_depth[d]:
                trans = adj_cache.get(u)
                if trans is None:
                    continue
                nexts = sorted(
                    v for v in trans if dist.get(v) == d + 1 and v in valid_nodes
                )
                if nexts:
                    valid_nodes.add(u)
                    dag_next[u] = nexts

        collected: list[dict[str, Any]] = []
        fallback_used: set[tuple[str, str, str]] = set()
        node_stack: list[str] = [src_id]
        edge_stack: list[tuple[str, str, str]] = []

        def _flat_pairs(u: str) -> list[tuple[str, tuple[str, str, str]]]:
            trans_u = adj_cache.get(u, {})
            return [(v, e) for v in dag_next.get(u, ()) for e in trans_u[v]]

        # Iterative DFS over the shortest-path DAG; emits paths in exactly the order of
        # the former recursive implementation (dag_next order, then sorted edge tuples).
        frames: list[tuple[str, int, list[tuple[str, tuple[str, str, str]]], int]] = [
            (src_id, 0, _flat_pairs(src_id), 0)
        ]
        while frames and len(collected) < max_paths:
            u, depth, pairs, i = frames[-1]
            if i >= len(pairs):
                frames.pop()
                if frames:
                    node_stack.pop()
                    edge_stack.pop()
                continue
            frames[-1] = (u, depth, pairs, i + 1)
            v, edge_tuple = pairs[i]
            node_stack.append(v)
            edge_stack.append(edge_tuple)
            if depth + 1 == shortest_hops:
                path_edges: list[dict[str, Any]] = []
                for e_rel, e_src, e_tgt in edge_stack:
                    entry: dict[str, Any] = {"source": e_src, "relation": e_rel, "target": e_tgt}
                    if use_fb and self._is_fallback_only(e_src, e_tgt, e_rel):
                        entry["cycle_fallback"] = True
                        fallback_used.add((e_src, e_tgt, e_rel))
                    path_edges.append(entry)
                collected.append(
                    {
                        "length": shortest_hops,
                        "nodes": list(node_stack),
                        "edges": path_edges,
                    }
                )
                node_stack.pop()
                edge_stack.pop()
            else:
                frames.append((v, depth + 1, _flat_pairs(v), 0))

        found_payload: dict[str, Any] = {
            "found": True,
            "source": src_id,
            "target": tgt_id,
            "direction": direction,
            "shortest_hops": shortest_hops,
            "paths": collected,
            "searched_max_hops": max_hops,
            "exhausted": False,
        }
        if fallback_used:
            found_payload["cycle_fallback_edges_used"] = len(fallback_used)
        return found_payload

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
                    "description": _md_single_line(node.description, DESC_PREVIEW_CHARS),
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
            self._normalize_prefix(id_prefix, "id_prefix") if id_prefix is not None else None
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
                    "description": _md_single_line(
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

    def _collect_weighted_neighbors(
        self,
        node_id: str,
        rel_entries: list[tuple[str, float, dict[str, set[str]], dict[str, set[str]]]],
        use_out: bool,
        use_in: bool,
        excluded: dict[str, int],
        cycle_fallback_weight: float | None,
    ) -> dict[str, float]:
        """Collect unvisited direct neighbors mapped to their highest active relation weight."""
        best_weights: dict[str, float] = {}
        for rel, w_rel, out_m, in_m in rel_entries:
            check_cf = cycle_fallback_weight is not None and rel == "related_to"
            if use_out and out_m:
                for nxt in out_m.get(node_id, ()):
                    if nxt in excluded:
                        continue
                    w = w_rel
                    if check_cf:
                        edge_obj = self._edges.get((node_id, nxt, rel))
                        if (
                            edge_obj is not None
                            and edge_obj.metadata.get("reason") == "cycle_fallback"
                        ):
                            w = cycle_fallback_weight  # type: ignore[assignment]
                    prev = best_weights.get(nxt)
                    if prev is None or w > prev:
                        best_weights[nxt] = w
            if use_in and in_m:
                for nxt in in_m.get(node_id, ()):
                    if nxt in excluded:
                        continue
                    w = w_rel
                    if check_cf:
                        edge_obj = self._edges.get((nxt, node_id, rel))
                        if (
                            edge_obj is not None
                            and edge_obj.metadata.get("reason") == "cycle_fallback"
                        ):
                            w = cycle_fallback_weight  # type: ignore[assignment]
                    prev = best_weights.get(nxt)
                    if prev is None or w > prev:
                        best_weights[nxt] = w
        return best_weights

    @_synchronized
    def export_llm_context(
        self,
        seed_node_id: str,
        max_hops: int = 2,
        relations: list[str] | None = None,
        exclude_relations: list[str] | None = None,
        direction: Literal["both", "outgoing", "incoming"] = "both",
        max_nodes: int | None = 25,
        ranking_mode: Literal["bfs", "dampened", "multipath", "affinity"] = "bfs",
        focus: Literal["default", "runtime", "requirements", "impact"] = "default",
        target_dampening_alpha: float = 0.75,
        cycle_fallback_weight: float | None = None,
        max_chars: int | None = None,
        resolved_from: str | None = None,
    ) -> str:
        """Extract a compact, hub-safe k-hop Markdown subgraph around seed_node_id.

        IDs are rendered as escaped code spans and descriptions are collapsed to one line
        (at most EXPORT_DESC_CHARS), so node text cannot forge Markdown structure. With
        ``max_chars`` set (>= 1000), the result, footer included, never exceeds it: triples
        are dropped from the end first, then node lines (the seed is always kept).
        """
        seed_id = self.get_node(seed_node_id).id
        if max_chars is not None and (
            isinstance(max_chars, bool) or not isinstance(max_chars, int) or max_chars < 1000
        ):
            raise GraphValidationError("max_chars must be an integer >= 1000 when specified.")
        if max_hops < 0:
            raise GraphValidationError("max_hops must be >= 0.")
        if direction not in ("both", "outgoing", "incoming"):
            raise GraphValidationError(
                f"Invalid direction '{direction}'. Must be one of: both, outgoing, incoming."
            )
        if max_nodes is not None and max_nodes < 1:
            raise GraphValidationError("max_nodes must be >= 1 when specified.")
        if ranking_mode not in ("bfs", "dampened", "multipath", "affinity"):
            raise GraphValidationError(
                f"Invalid ranking_mode '{ranking_mode}'. "
                "Must be one of: bfs, dampened, multipath, affinity."
            )
        if focus not in self.FOCUS_RELATION_WEIGHTS:
            valid_focus = ", ".join(self.FOCUS_RELATION_WEIGHTS)
            raise GraphValidationError(
                f"Invalid focus '{focus}'. Must be one of: {valid_focus}."
            )
        if (
            isinstance(target_dampening_alpha, bool)
            or not math.isfinite(target_dampening_alpha)
            or target_dampening_alpha < 0.0
        ):
            raise GraphValidationError("target_dampening_alpha must be a finite number >= 0.0.")
        if cycle_fallback_weight is not None and (
            isinstance(cycle_fallback_weight, bool)
            or not math.isfinite(cycle_fallback_weight)
            or cycle_fallback_weight < 0.0
        ):
            raise GraphValidationError(
                "cycle_fallback_weight must be a finite number >= 0.0 when specified."
            )

        if relations is None:
            selected_relations = [spec.name for spec in self.registry.active_relations()]
        else:
            selected_relations = [self.registry.get_relation(rel).name for rel in relations]

        if exclude_relations:
            for rel in exclude_relations:
                if not self.registry.is_known_relation(rel):
                    active = ", ".join(spec.name for spec in self.registry.active_relations())
                    raise RelationNotFoundError(
                        f"Unknown relation '{rel}' in exclude_relations. Active relations: [{active}]."
                    )
            excluded_set = set(exclude_relations)
            selected_relations = [rel for rel in selected_relations if rel not in excluded_set]

        selected_relations = list(dict.fromkeys(selected_relations))
        use_out = direction in ("both", "outgoing")
        use_in = direction in ("both", "incoming")
        weights = self.FOCUS_RELATION_WEIGHTS[focus]
        rel_entries: list[tuple[str, float, dict[str, set[str]], dict[str, set[str]]]] = [
            (
                rel,
                weights.get(rel, 0.5),
                self._outgoing.get(rel, {}),
                self._incoming.get(rel, {}),
            )
            for rel in selected_relations
        ]

        all_distances: dict[str, int] = {seed_id: 0}
        all_ranked: list[str] = [seed_id]
        use_plain_bfs = ranking_mode == "bfs" and focus == "default"

        if use_plain_bfs:
            queue: deque[str] = deque([seed_id])
            while queue:
                current = queue.popleft()
                hop = all_distances[current]
                if hop >= max_hops:
                    continue

                neighbors: set[str] = set()
                for _rel, _w, out_m, in_m in rel_entries:
                    if use_out and out_m:
                        neighbors.update(out_m.get(current, ()))
                    if use_in and in_m:
                        neighbors.update(in_m.get(current, ()))
                for nxt in sorted(neighbors):
                    if nxt not in all_distances:
                        all_distances[nxt] = hop + 1
                        all_ranked.append(nxt)
                        queue.append(nxt)
        else:
            degree_cache: dict[str, int] = {}

            def get_degree(nid: str) -> int:
                cached = degree_cache.get(nid)
                if cached is not None:
                    return cached
                deg = 0
                for _rel, _w, out_m, in_m in rel_entries:
                    if out_m:
                        deg += len(out_m.get(nid, ()))
                    if in_m:
                        deg += len(in_m.get(nid, ()))
                degree_cache[nid] = deg
                return deg

            hop1_nodes: list[str] = []
            hop1_weights: dict[str, float] = {}
            if max_hops >= 1:
                hop1_weights = self._collect_weighted_neighbors(
                    seed_id,
                    rel_entries,
                    use_out,
                    use_in,
                    all_distances,
                    cycle_fallback_weight,
                )
                hop1_candidates = sorted(
                    hop1_weights,
                    key=lambda nid: (-round(hop1_weights[nid], 12), nid),
                )
                for nxt in hop1_candidates:
                    all_distances[nxt] = 1
                    all_ranked.append(nxt)
                    hop1_nodes.append(nxt)

            hop2_nodes: list[str] = []
            if max_hops >= 2 and hop1_nodes:
                hop2_raw: dict[str, float] = {}
                use_max = ranking_mode == "dampened"
                for u in hop1_nodes:
                    d_u = get_degree(u)
                    denom = math.log2(d_u + 2)
                    w1 = hop1_weights[u]
                    best_w2 = self._collect_weighted_neighbors(
                        u,
                        rel_entries,
                        use_out,
                        use_in,
                        all_distances,
                        cycle_fallback_weight,
                    )
                    for v, w2 in best_w2.items():
                        contrib = (w1 * w2) / denom
                        if use_max:
                            prev = hop2_raw.get(v)
                            if prev is None or contrib > prev:
                                hop2_raw[v] = contrib
                        else:
                            hop2_raw[v] = hop2_raw.get(v, 0.0) + contrib

                if ranking_mode == "affinity":
                    alpha = target_dampening_alpha
                    hop2_scores = {}
                    for v, raw in hop2_raw.items():
                        try:
                            denom = (get_degree(v) + 1) ** alpha
                        except OverflowError:
                            denom = math.inf
                        hop2_scores[v] = 0.0 if math.isinf(denom) else raw / denom
                else:
                    hop2_scores = hop2_raw

                hop2_candidates = sorted(
                    hop2_scores,
                    key=lambda nid: (-round(hop2_scores[nid], 12), nid),
                )
                for nxt in hop2_candidates:
                    all_distances[nxt] = 2
                    all_ranked.append(nxt)
                    hop2_nodes.append(nxt)

            frontier = hop2_nodes
            for hop in range(3, max_hops + 1):
                if not frontier:
                    break
                next_set: set[str] = set()
                for u in frontier:
                    for _rel, _w, out_m, in_m in rel_entries:
                        if use_out and out_m:
                            next_set.update(out_m.get(u, ()))
                        if use_in and in_m:
                            next_set.update(in_m.get(u, ()))
                next_candidates = sorted(nxt for nxt in next_set if nxt not in all_distances)
                next_frontier: list[str] = []
                for nxt in next_candidates:
                    all_distances[nxt] = hop
                    all_ranked.append(nxt)
                    next_frontier.append(nxt)
                frontier = next_frontier

        if max_nodes is not None and len(all_ranked) > max_nodes:
            truncated = True
            selected = all_ranked[:max_nodes]
            omitted_nodes = all_ranked[max_nodes:]
        else:
            truncated = False
            selected = all_ranked
            omitted_nodes = []

        visited_set = set(selected)
        if use_plain_bfs:
            ordered_nodes = sorted(visited_set, key=lambda nid: (all_distances[nid], nid))
        else:
            ordered_nodes = selected

        sorted_visited = sorted(visited_set)
        triples: list[tuple[str, str, str]] = []
        for rel in sorted(selected_relations):
            out_m = self._outgoing.get(rel)
            if not out_m:
                continue
            for src in sorted_visited:
                targets = out_m.get(src)
                if not targets:
                    continue
                for tgt in sorted(targets & visited_set):
                    triples.append((src, rel, tgt))

        relations_line = (
            f"Relations: {', '.join(selected_relations) if selected_relations else 'none'} "
            f"| Direction: {direction}"
        )
        if not use_plain_bfs:
            effective = ranking_mode if ranking_mode != "bfs" else f"weighted-sum(focus={focus})"
            relations_line += f" | Ranking: {effective}"
        header_lines = [
            f"# Context Subgraph (ranked and truncated, not exhaustive): {_escape_controls(seed_id)} (max_hops={max_hops})",
            relations_line,
        ]
        if resolved_from is not None:
            header_lines.append(f"Resolved from: {_md_code_span(resolved_from)}")
        header_lines.append("")

        node_lines: list[str] = []
        for nid in ordered_nodes:
            node = self._nodes[nid]
            d = _md_single_line(node.description, EXPORT_DESC_CHARS)
            desc = f": {d}" if d else ""
            node_lines.append(
                f"- {_md_code_span(node.id)} [{node.type.value}, hop={all_distances[nid]}]{desc}"
            )
        escaped_ids = {nid: _escape_controls(nid) for nid in visited_set}
        triple_lines = [
            f"- {escaped_ids[src]} --[{rel}]--> {escaped_ids[tgt]}" for src, rel, tgt in triples
        ]
        max_nodes_footer: str | None = None
        if truncated:
            top_omitted = ", ".join(_escape_controls(nid) for nid in omitted_nodes[:5])
            max_nodes_footer = (
                f"Truncated at max_nodes={max_nodes} "
                f"({len(omitted_nodes)} nodes omitted; top omitted: {top_omitted})"
            )

        def _render(kept_n: int, kept_t: int, char_footer: str | None) -> str:
            lines = [*header_lines, f"## Nodes ({kept_n})", *node_lines[:kept_n]]
            lines.append("")
            lines.append(f"## Triples ({kept_t})")
            if kept_t:
                lines.extend(triple_lines[:kept_t])
            else:
                lines.append("- (none)")
            if max_nodes_footer is not None:
                lines.append("")
                lines.append(max_nodes_footer)
            if char_footer is not None:
                lines.append("")
                lines.append(char_footer)
            return "\n".join(lines)

        total_n = len(node_lines)
        total_t = len(triple_lines)
        full = _render(total_n, total_t, None)
        if max_chars is None or len(full) <= max_chars:
            return full

        node_prefix = [0]
        for line in node_lines:
            node_prefix.append(node_prefix[-1] + len(line))
        triple_prefix = [0]
        for line in triple_lines:
            triple_prefix.append(triple_prefix[-1] + len(line))
        fixed_chars = sum(len(line) for line in header_lines)
        if max_nodes_footer is not None:
            fixed_chars += len(max_nodes_footer)
        fixed_line_count = len(header_lines) + 2 + 2 + (2 if max_nodes_footer is not None else 0)

        def _char_footer(kept_n: int, kept_t: int) -> str:
            return (
                f"Output truncated at max_chars={max_chars} "
                f"({total_t - kept_t} triples, {total_n - kept_n} nodes omitted)"
            )

        def _rendered_len(kept_n: int, kept_t: int) -> int:
            chars = (
                fixed_chars
                + len(f"## Nodes ({kept_n})")
                + len(f"## Triples ({kept_t})")
                + node_prefix[kept_n]
                + (triple_prefix[kept_t] if kept_t else len("- (none)"))
                + len(_char_footer(kept_n, kept_t))
            )
            line_count = fixed_line_count + kept_n + (kept_t if kept_t else 1) + 1
            return chars + line_count - 1

        kept_n, kept_t = total_n, total_t
        while kept_t > 0 and _rendered_len(kept_n, kept_t) > max_chars:
            kept_t -= 1
        while kept_n > 1 and _rendered_len(kept_n, kept_t) > max_chars:
            kept_n -= 1
        if _rendered_len(kept_n, kept_t) > max_chars:
            raise ResponseTooLargeError(
                f"Export cannot fit max_chars={max_chars}: the seed-only rendering needs "
                f"{_rendered_len(kept_n, kept_t)} chars. Restrict relations or raise the budget."
            )
        result = _render(kept_n, kept_t, _char_footer(kept_n, kept_t))
        assert len(result) <= max_chars
        return result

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
