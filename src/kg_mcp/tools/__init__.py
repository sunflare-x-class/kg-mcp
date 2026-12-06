"""Shared MCP tool context, compatibility alias, and error formatting."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    from mcp.server.mcpserver import MCPServer
except ImportError:  # pragma: no cover - compatibility with mcp<2
    from mcp.server.fastmcp import FastMCP as MCPServer  # type: ignore[no-redef]

from kg_mcp.engine import LayeredKnowledgeGraph
from kg_mcp.models import BatchValidationError, CycleDetectedError, KGError
from kg_mcp.storage import GraphStorage


@dataclass
class ToolContext:
    """Runtime container holding the active graph and storage backend."""

    graph: LayeredKnowledgeGraph
    storage: GraphStorage

    def persist(self) -> Path:
        """Atomically persist the current graph state to disk."""
        return self.storage.save(self.graph)


def format_error(exc: Exception) -> dict[str, Any]:
    """Convert an exception into a structured, actionable error payload without tracebacks."""
    payload: dict[str, Any] = {
        "ok": False,
        "error_type": type(exc).__name__,
        "error": str(exc),
    }
    if isinstance(exc, BatchValidationError):
        payload["batch_item_kind"] = exc.item_kind
        payload["batch_item_index"] = exc.item_index
        if exc.cause is not None:
            payload["cause_type"] = type(exc.cause).__name__
            if isinstance(exc.cause, CycleDetectedError):
                payload["error_type"] = "CycleDetectedError"
                payload["relation"] = exc.cause.relation
                payload["cycle_path"] = exc.cause.cycle_path
            elif isinstance(exc.cause, KGError):
                payload["error_type"] = type(exc.cause).__name__
    elif isinstance(exc, CycleDetectedError):
        payload["relation"] = exc.relation
        payload["cycle_path"] = exc.cycle_path
    return payload


__all__ = ["KGError", "MCPServer", "ToolContext", "format_error"]
