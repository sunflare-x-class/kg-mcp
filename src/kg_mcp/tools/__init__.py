"""Shared MCP tool context, compatibility alias, telemetry instrumentation, and error formatting."""

from __future__ import annotations

import functools
import inspect
import json
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, TypeVar

try:
    from mcp.server.mcpserver import MCPServer
except ImportError:  # pragma: no cover - compatibility with mcp<2
    from mcp.server.fastmcp import FastMCP as MCPServer  # type: ignore[no-redef]

from kg_mcp.engine import LayeredKnowledgeGraph
from kg_mcp.limits import INTERNAL_ERROR_MESSAGE_CHARS
from kg_mcp.models import (
    BatchValidationError,
    CycleDetectedError,
    InternalToolError,
    KGError,
    PersistenceError,
)
from kg_mcp.storage import GraphStorage
from kg_mcp.telemetry import (
    TelemetryLogger,
    classify_tool_outcome,
    estimate_response_chars,
    extract_tool_summary,
)

_F = TypeVar("_F", bound=Callable[..., Any])
_T = TypeVar("_T")

logger = logging.getLogger("kg_mcp")


@dataclass
class ToolContext:
    """Runtime container holding the active graph, storage backend, and optional telemetry."""

    graph: LayeredKnowledgeGraph
    storage: GraphStorage
    telemetry: TelemetryLogger = field(default_factory=TelemetryLogger)
    workspace_root: Path = field(default_factory=lambda: Path.cwd().resolve())

    def commit_in_place(self, apply: Callable[[], tuple[_T, Callable[[], None]]]) -> _T:
        """Caller holds ctx.graph.lock. apply() mutates the live graph and returns (result, undo).

        The graph is persisted right after the mutation; if persisting fails, ``undo`` restores
        the exact previous in-memory state (including ``revision``) and PersistenceError is raised.
        """
        revision_before = self.graph.revision
        result, undo = apply()
        try:
            self.storage.save(self.graph)
        except Exception as exc:
            undo()
            self.graph.revision = revision_before
            raise PersistenceError(str(self.storage.path), exc) from exc
        return result

    def commit_staged(self, staged: LayeredKnowledgeGraph) -> None:
        """Caller holds ctx.graph.lock. Persist the staged graph first, then swap it in."""
        try:
            self.storage.save(staged)
        except Exception as exc:
            raise PersistenceError(str(self.storage.path), exc) from exc
        self.graph.commit_staged(staged)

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


def guarded_tool(
    ctx: ToolContext,
    *,
    output: Literal["json", "markdown"] = "json",
    hold_lock: bool = True,
) -> Callable[[_F], _F]:
    """Single JSON error contract for every MCP tool body.

    ``KGError`` subclasses become ``format_error`` payloads; any other ``Exception``
    (including ``MemoryError``, ``RecursionError``, ``OverflowError`` and ``OSError``)
    becomes a structured ``InternalError`` payload, logged to stderr only.
    ``BaseException`` subclasses that are not ``Exception`` propagate unchanged.
    For ``output="markdown"`` tools the error payload is returned as a compact JSON string.
    """

    def decorator(fn: _F) -> _F:
        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            try:
                if hold_lock:
                    with ctx.graph.lock:
                        return fn(*args, **kwargs)
                return fn(*args, **kwargs)
            except KGError as exc:
                payload = format_error(exc)
            except Exception as exc:  # noqa: BLE001
                logger.exception("kg-mcp tool %s raised an unexpected exception", fn.__name__)
                payload = {
                    "ok": False,
                    "error_type": "InternalError",
                    "exception_type": type(exc).__name__,
                    "error": f"{type(exc).__name__}: {str(exc)[:INTERNAL_ERROR_MESSAGE_CHARS]}",
                }
            if output == "json":
                return payload
            return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))

        return wrapper  # type: ignore[return-value]

    return decorator


def format_error(exc: Exception) -> dict[str, Any]:
    """Convert an exception into a structured, actionable error payload without tracebacks."""
    payload: dict[str, Any] = {
        "ok": False,
        "error_type": type(exc).__name__,
        "error": str(exc),
    }
    if isinstance(exc, InternalToolError):
        payload["error_type"] = "InternalError"
    elif isinstance(exc, PersistenceError):
        payload["persisted"] = False
        payload["rolled_back"] = True
        payload["path"] = exc.path
    elif isinstance(exc, BatchValidationError):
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


__all__ = [
    "KGError",
    "MCPServer",
    "ToolContext",
    "format_error",
    "guarded_tool",
    "instrument_tool",
]
