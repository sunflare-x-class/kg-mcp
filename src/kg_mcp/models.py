"""Core data models, schema enums, and exceptions for kg-mcp."""

from __future__ import annotations

import posixpath
import re
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class NodeType(str, Enum):
    """Supported semantic types for knowledge graph nodes."""

    MODULE = "module"
    COMPONENT = "component"
    FILE = "file"
    CLASS = "class"
    CONCEPT = "concept"
    REQUIREMENT = "requirement"
    ARTIFACT = "artifact"
    DECISION = "decision"
    ISSUE = "issue"


class TopologicalDirection(str, Enum):
    """Ordering convention for Kahn's topological sort on an acyclic relation."""

    SOURCE_FIRST = "source_first"
    TARGET_FIRST = "target_first"


def normalize_node_id(node_id: str, node_type: NodeType) -> str:
    """Normalize a node identifier according to its semantic type.

    For ``NodeType.FILE``, backslashes are converted to POSIX ``/``, redundant
    slashes are collapsed, and leading ``./`` prefixes are normalized via
    ``posixpath.normpath``.

    For ``NodeType.CLASS`` containing ``":"`` (``<file_path>:<ClassName>``),
    the left-hand file path is normalized using the ``FILE`` rules while
    preserving bare class IDs without ``":"``. Other node types are stripped of
    surrounding whitespace only.
    """
    stripped = node_id.strip()
    if not stripped:
        return stripped

    if node_type == NodeType.FILE:
        posix_path = re.sub(r"/+", "/", stripped.replace("\\", "/"))
        normalized = posixpath.normpath(posix_path)
        return "" if normalized == "." else normalized

    if node_type == NodeType.CLASS and ":" in stripped:
        raw_file, raw_cls = stripped.rsplit(":", 1)
        norm_file = normalize_node_id(raw_file, NodeType.FILE)
        clean_cls = raw_cls.strip()
        if not norm_file or not clean_cls:
            return ""
        return f"{norm_file}:{clean_cls}"

    return stripped


class Node(BaseModel):
    """A typed entity stored in the layered knowledge graph."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(..., min_length=1, description="Unique identifier for the node.")
    type: NodeType = Field(..., description="Semantic type of the node.")
    description: str = Field(default="", description="Human-readable summary of the node.")
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Optional structured attributes for the node.",
    )

    @field_validator("id")
    @classmethod
    def _validate_id(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Node id must be a non-empty string.")
        return stripped

    @model_validator(mode="after")
    def _normalize_id(self) -> Node:
        normalized = normalize_node_id(self.id, self.type)
        if not normalized:
            raise ValueError("Node id must be a non-empty string after normalization.")
        self.id = normalized
        return self


class Edge(BaseModel):
    """A directed, layer-scoped relationship between two nodes."""

    model_config = ConfigDict(extra="forbid")

    source: str = Field(..., min_length=1, description="Source node id.")
    target: str = Field(..., min_length=1, description="Target node id.")
    relation: str = Field(..., min_length=1, description="Relationship layer name.")
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Optional structured attributes for the edge.",
    )

    @field_validator("source", "target", "relation")
    @classmethod
    def _validate_non_empty(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Edge endpoints and relation must be non-empty strings.")
        return stripped


class RelationSpec(BaseModel):
    """Schema specification for a single relationship layer."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    pack: str
    acyclic: bool
    symmetric: bool = False
    description: str
    topological_direction: TopologicalDirection = TopologicalDirection.SOURCE_FIRST
    allowed_sources: frozenset[NodeType] | None = None
    allowed_targets: frozenset[NodeType] | None = None


class LayerPack(BaseModel):
    """A named, toggleable bundle of related relationship specifications."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    description: str
    relations: tuple[RelationSpec, ...]


class KGError(Exception):
    """Base exception for all knowledge graph errors."""

    def __init__(self, message: str = "", *, next_call: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.next_call = next_call


class InternalToolError(KGError):
    """Typing marker for unexpected (non-KGError) tool failures.

    Clients see these as ``error_type == "InternalError"``; the original exception
    class name is reported separately as ``exception_type``.
    """


class PersistenceError(KGError):
    """Raised when persisting the graph fails; the in-memory change has been rolled back."""

    def __init__(self, path: str, cause: BaseException) -> None:
        super().__init__(
            f"Failed to persist graph to '{path}': {type(cause).__name__}: {cause}. "
            "In-memory change was rolled back."
        )
        self.path = path
        self.cause_type = type(cause).__name__


#: Characters forbidden in new node IDs and escaped in Markdown export: C0/C1 controls,
#: DEL, and the Unicode line/paragraph separators (U+2028, U+2029).
CONTROL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f-\x9f\u2028\u2029]")


class ResponseTooLargeError(KGError):
    """Raised when a tool response cannot be brought within the configured size budget."""


class WorkspaceViolationError(KGError):
    """Raised when a filesystem path argument resolves outside the server's workspace root."""


class GraphValidationError(KGError):
    """Raised when a graph mutation or query violates schema or integrity rules."""

    #: Set when the request falls outside what the index covers (see ``SCOPE_PYTHON_ONLY``).
    scope_boundary: str | None = None


#: ``scope_boundary`` value: the question is about a file kind the AST index does not cover.
SCOPE_PYTHON_ONLY = "python_only"
_NON_PYTHON_SUFFIXES = (
    ".txt", ".toml", ".yaml", ".yml", ".json", ".md", ".ini", ".cfg", ".rst", ".lock", ".sh",
    ".sql", ".css", ".tcss", ".pyi",
)
_NON_PYTHON_NAMES = frozenset({"dockerfile", "makefile"})


def is_non_python_filename(text: str) -> bool:
    """Whether text looks like the name or path of a file that AST sync never indexes."""
    name = text.strip().replace("\\", "/").rsplit("/", 1)[-1].lower()
    if not name or any(ch.isspace() for ch in name):
        return False
    return name in _NON_PYTHON_NAMES or name.endswith(_NON_PYTHON_SUFFIXES)


class NodeNotFoundError(GraphValidationError):
    """Raised when a referenced node id does not exist in the graph or is ambiguous."""

    def __init__(
        self,
        message: str,
        *,
        candidates: list[str] | None = None,
        scope_boundary: str | None = None,
    ) -> None:
        super().__init__(message)
        self.candidates = candidates
        self.scope_boundary = scope_boundary


class ScopeNotFoundError(NodeNotFoundError):
    """Raised when no node lies under a ``within`` prefix (an empty answer would look real)."""

    #: The one prefix that was clearly meant, when the given path is the tail of exactly one.
    suggested_within: str | None = None


class RelationNotFoundError(GraphValidationError):
    """Raised when a referenced relation is unknown or not currently active."""


class CycleDetectedError(GraphValidationError):
    """Raised when adding an edge would introduce a cycle in an acyclic layer."""

    def __init__(self, relation: str, cycle_path: list[str], message: str) -> None:
        super().__init__(message)
        self.relation = relation
        self.cycle_path = cycle_path


class BatchValidationError(GraphValidationError):
    """Raised when an item inside a transactional batch upsert fails validation."""

    def __init__(
        self,
        item_kind: Literal["node", "edge"],
        item_index: int,
        message: str,
        cause: Exception | None = None,
    ) -> None:
        super().__init__(message)
        self.item_kind = item_kind
        self.item_index = item_index
        self.cause = cause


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
