"""Shared MCP tool context, compatibility alias, telemetry instrumentation, and error formatting."""

from __future__ import annotations

import functools
import inspect
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypeVar

try:
    from mcp.server.mcpserver import MCPServer
except ImportError:  # pragma: no cover - compatibility with mcp<2
    from mcp.server.fastmcp import FastMCP as MCPServer  # type: ignore[no-redef]

from kg_mcp.engine import LayeredKnowledgeGraph
from kg_mcp.models import BatchValidationError, CycleDetectedError, KGError
from kg_mcp.storage import GraphStorage
from kg_mcp.telemetry import (
    TelemetryLogger,
    classify_tool_outcome,
    estimate_response_chars,
    extract_tool_summary,
)

_F = TypeVar("_F", bound=Callable[..., Any])


@dataclass
class ToolContext:
    """Runtime container holding the active graph, storage backend, and optional telemetry."""

    graph: LayeredKnowledgeGraph
    storage: GraphStorage
    telemetry: TelemetryLogger = field(default_factory=TelemetryLogger)

    def persist(self) -> Path:
        """Atomically persist the current graph state to disk."""
        return self.storage.save(self.graph)

    def record_tool_call(
        self,
        *,
        tool: str,
        duration_ms: float,
        ok: bool,
        error_type: str | None,
        response_chars: int,
        summary: dict[str, Any] | None = None,
        args: dict[str, Any] | None = None,
    ) -> None:
        """Safely forward a tool invocation metric to the configured telemetry logger."""
        try:
            self.telemetry.log_event(
                tool=tool,
                duration_ms=duration_ms,
                ok=ok,
                error_type=error_type,
                response_chars=response_chars,
                summary=summary,
                args=args,
            )
        except Exception:
            return


def instrument_tool(ctx: ToolContext) -> Callable[[_F], _F]:
    """Decorator that records timing, outcome, response size, and summary per MCP tool call."""

    def decorator(fn: _F) -> _F:
        sig = inspect.signature(fn)
        tool_name = fn.__name__

        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            if not ctx.telemetry.enabled:
                return fn(*args, **kwargs)

            try:
                bound = sig.bind_partial(*args, **kwargs)
                bound.apply_defaults()
                call_args: dict[str, Any] = dict(bound.arguments)
            except Exception:
                call_args = dict(kwargs)

            start = time.perf_counter()
            try:
                result = fn(*args, **kwargs)
            except Exception as exc:
                duration_ms = (time.perf_counter() - start) * 1000.0
                ctx.record_tool_call(
                    tool=tool_name,
                    duration_ms=duration_ms,
                    ok=False,
                    error_type=type(exc).__name__,
                    response_chars=len(str(exc)),
                    summary={},
                    args=call_args,
                )
                raise

            duration_ms = (time.perf_counter() - start) * 1000.0
            try:
                ok, error_type = classify_tool_outcome(result)
                response_chars = estimate_response_chars(result)
                summary = extract_tool_summary(tool_name, call_args, result)
                ctx.record_tool_call(
                    tool=tool_name,
                    duration_ms=duration_ms,
                    ok=ok,
                    error_type=error_type,
                    response_chars=response_chars,
                    summary=summary,
                    args=call_args,
                )
            except Exception:
                pass
            return result

        return wrapper  # type: ignore[return-value]

    return decorator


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


__all__ = ["KGError", "MCPServer", "ToolContext", "format_error", "instrument_tool"]
