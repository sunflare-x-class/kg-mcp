"""Modular Layered Knowledge Graph MCP Server (kg-mcp)."""

from typing import Any

from kg_mcp.ast_sync import ScanResult, scan_python_project, sync_python_project
from kg_mcp.engine import LayeredKnowledgeGraph
from kg_mcp.models import (
    BatchValidationError,
    CycleDetectedError,
    Edge,
    GraphValidationError,
    InternalToolError,
    KGError,
    LayerPack,
    Node,
    NodeNotFoundError,
    NodeType,
    PersistenceError,
    ResponseTooLargeError,
    RelationNotFoundError,
    RelationSpec,
    TopologicalDirection,
    WorkspaceViolationError,
    normalize_node_id,
)
from kg_mcp.registry import LayerRegistry, parse_layers_spec
from kg_mcp.storage import GraphStorage

__version__ = "0.3.3"

__all__ = [
    "BatchValidationError",
    "CycleDetectedError",
    "Edge",
    "GraphStorage",
    "GraphValidationError",
    "InternalToolError",
    "KGError",
    "LayerPack",
    "LayerRegistry",
    "LayeredKnowledgeGraph",
    "Node",
    "NodeNotFoundError",
    "NodeType",
    "PersistenceError",
    "ResponseTooLargeError",
    "RelationNotFoundError",
    "RelationSpec",
    "ScanResult",
    "TelemetryLogger",
    "TopologicalDirection",
    "WorkspaceViolationError",
    "__version__",
    "normalize_node_id",
    "parse_layers_spec",
    "scan_python_project",
    "summarize_telemetry",
    "sync_python_project",
]


def __getattr__(name: str) -> Any:
    """Lazily expose telemetry symbols without eagerly importing `kg_mcp.telemetry`."""
    if name in {"TelemetryLogger", "summarize_telemetry"}:
        from kg_mcp import telemetry

        return getattr(telemetry, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
