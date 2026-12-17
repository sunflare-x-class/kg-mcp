"""Shared MCP tool context, compatibility alias, telemetry instrumentation, and error formatting."""

from __future__ import annotations

import contextvars
import functools
import inspect
import json
import logging
import os
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any, Literal, TypeVar

from pydantic import BeforeValidator, Field

try:
    from mcp.server.mcpserver import MCPServer
    from mcp.server.mcpserver.exceptions import ToolError
except ImportError:  # pragma: no cover - compatibility with mcp<2
    from mcp.server.fastmcp import FastMCP as MCPServer  # type: ignore[no-redef]
    from mcp.server.fastmcp.exceptions import ToolError  # type: ignore[no-redef]

from kg_mcp.engine import LayeredKnowledgeGraph
from kg_mcp.limits import (
    DEFAULT_MAX_RESPONSE_CHARS,
    INTERNAL_ERROR_MESSAGE_CHARS,
    MAX_BATCH_GET_NODES,
    MAX_METADATA_JSON_CHARS,
    MAX_NODE_ID_CHARS,
    MAX_RELATION_LIST_ITEMS,
    MAX_SUBSET_NODES,
)
from kg_mcp.models import (
    BatchValidationError,
    CycleDetectedError,
    GraphValidationError,
    InternalToolError,
    KGError,
    NodeNotFoundError,
    PersistenceError,
    ScopeNotFoundError,
)
from kg_mcp.refresh import GraphRefresher, ReaderGate
from kg_mcp.storage import GraphStorage
from kg_mcp.symbol_reader import SymbolIndexCache
from kg_mcp.telemetry import (
    TelemetryLogger,
    classify_tool_outcome,
    estimate_response_chars,
    extract_tool_metrics,
    extract_tool_summary,
)
from kg_mcp.workspace import normalize_scope_argument

#: How many lists (tool and arguments without offset) remember the generation of their first page.
FIRST_PAGES_REMEMBERED = 100

_tool_call_logged: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "_tool_call_logged", default=False
)
_input_corrections: contextvars.ContextVar[list[str] | None] = contextvars.ContextVar(
    "_input_corrections", default=None
)

_RELATION_ALIASES: dict[str, str] = {
    "subclass_of": "inherits_from",
    "extends": "inherits_from",
    "imports": "depends_on",
}

#: Scope parameters normalised before validation (``id_prefix`` is the pre-v0.4.0 name).
_SCOPE_PARAMS = ("within", "id_prefix")

_MUTATING_TOOLS: frozenset[str] = frozenset(
    {
        "kg_add_node",
        "kg_update_node",
        "kg_remove_node",
        "kg_relink_node",
        "kg_add_edge",
        "kg_remove_edge",
        "kg_upsert_batch",
        "kg_sync_python_ast",
    }
)


def _record_correction(msg: str) -> None:
    buf = _input_corrections.get()
    if buf is not None:
        buf.append(msg)


def _coerce_lower(value: Any, *, field_name: str) -> Any:
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered != value:
            _record_correction(f"{field_name} {value!r} → {lowered!r}")
        return lowered
    return value


def _coerce_relation(value: Any, *, field_name: str) -> Any:
    if isinstance(value, str):
        stripped = value.strip()
        mapped = _RELATION_ALIASES.get(stripped.lower())
        if mapped is not None:
            _record_correction(f"{field_name} {value!r} → {mapped!r}")
            return mapped
        if stripped != value:
            return stripped
    return value


def _coerce_relation_list(value: Any, *, field_name: str) -> Any:
    if value is None:
        return None
    if isinstance(value, str):
        parts = [p.strip() for p in value.split(",") if p.strip()]
        _record_correction(f"{field_name} {value!r} → {parts!r}")
        value = parts
    if isinstance(value, list):
        return [
            _coerce_relation(item, field_name=field_name) if isinstance(item, str) else item
            for item in value
        ]
    return value


def _coerce_str_list(value: Any, *, field_name: str) -> Any:
    if value is None:
        return None
    if isinstance(value, str):
        parts = [p.strip() for p in value.split(",") if p.strip()]
        _record_correction(f"{field_name} {value!r} → {parts!r}")
        return parts
    return value


def _coerce_int(value: Any, *, field_name: str, max_value: int | None = None) -> Any:
    if value is None:
        return None
    val = value
    if isinstance(value, str):
        try:
            val = int(value.strip())
        except ValueError:
            return value
        _record_correction(f"{field_name} {value!r} → {val}")
    if isinstance(val, int) and not isinstance(val, bool) and max_value is not None and val > max_value:
        _record_correction(f"{field_name} {val} → {max_value}")
        val = max_value
    return val


def forgiving_int(
    *,
    field_name: str,
    ge: int = 0,
    le: int | None = None,
    clamp_max: bool = True,
) -> Any:
    """Return a Pydantic Annotated[int, ...] metadata tuple that coerces numeric strings and optionally clamps >le."""
    field_kwargs: dict[str, Any] = {"ge": ge}
    if le is not None:
        field_kwargs["le"] = le
    max_val = le if clamp_max else None
    return (
        Field(**field_kwargs),
        BeforeValidator(lambda v: _coerce_int(v, field_name=field_name, max_value=max_val)),
    )

_F = TypeVar("_F", bound=Callable[..., Any])
_T = TypeVar("_T")

logger = logging.getLogger("kg_mcp")

#: Node-ID tool parameter: non-empty, at most MAX_NODE_ID_CHARS characters.
NodeIdParam = Annotated[str, Field(min_length=1, max_length=MAX_NODE_ID_CHARS)]
#: Optional batch node-ID list parameter (at most MAX_BATCH_GET_NODES entries).
NodeIdsParam = (
    Annotated[list[NodeIdParam], Field(min_length=1, max_length=MAX_BATCH_GET_NODES)] | None
)
#: Optional path/ID prefix tool parameter, non-empty and at most MAX_NODE_ID_CHARS characters.
PrefixParam = Annotated[str, Field(min_length=1, max_length=MAX_NODE_ID_CHARS)] | None
#: Optional relation-name list tool parameter, at most MAX_RELATION_LIST_ITEMS entries.
RelationListParam = Annotated[list[str], Field(max_length=MAX_RELATION_LIST_ITEMS)] | None

#: Forgiving read-tool parameter types (S1).
ForgivingNodeTypeParam = (
    Annotated[str, BeforeValidator(lambda v: _coerce_lower(v, field_name="node_type"))] | None
)
ForgivingSortByParam = Annotated[
    str, BeforeValidator(lambda v: _coerce_lower(v, field_name="sort_by"))
]
ForgivingRankByParam = Annotated[
    str, BeforeValidator(lambda v: _coerce_lower(v, field_name="by"))
]
ForgivingCombineParam = Annotated[
    str, BeforeValidator(lambda v: _coerce_lower(v, field_name="combine"))
]
ForgivingDirectionParam = Annotated[
    str, BeforeValidator(lambda v: _coerce_lower(v, field_name="direction"))
]
ForgivingRelationParam = Annotated[
    str, BeforeValidator(lambda v: _coerce_relation(v, field_name="relation"))
]
ForgivingHasRelationParam = (
    Annotated[str, BeforeValidator(lambda v: _coerce_relation(v, field_name="has_relation"))] | None
)
ForgivingMissingRelationParam = (
    Annotated[str, BeforeValidator(lambda v: _coerce_relation(v, field_name="missing_relation"))]
    | None
)
ForgivingRelationsParam = (
    Annotated[
        list[str],
        Field(max_length=MAX_RELATION_LIST_ITEMS),
        BeforeValidator(lambda v: _coerce_relation_list(v, field_name="relations")),
    ]
    | None
)
ForgivingExcludeRelationsParam = (
    Annotated[
        list[str],
        Field(max_length=MAX_RELATION_LIST_ITEMS),
        BeforeValidator(lambda v: _coerce_relation_list(v, field_name="exclude_relations")),
    ]
    | None
)
ForgivingSubsetNodesParam = (
    Annotated[
        list[str],
        Field(max_length=MAX_SUBSET_NODES),
        BeforeValidator(lambda v: _coerce_str_list(v, field_name="subset_nodes")),
    ]
    | None
)


def resolve_within(
    ctx: ToolContext, within: str | None, *, must_exist: bool = True
) -> str | None:
    """Normalize a ``within`` prefix; a directory named without '/' is corrected and reported.

    A prefix that matches no node raises ``ScopeNotFoundError``: "0 results, complete" for a
    mistyped directory is a wrong answer that looks right.
    """
    if within is None:
        return None
    prefix, correction = ctx.graph.normalize_within(within)
    if correction is not None:
        _record_correction(correction)
    if must_exist:
        ctx.graph.require_scope(prefix)
    return prefix


def check_metadata_size(metadata: dict[str, Any] | None) -> None:
    """Reject metadata whose JSON encoding exceeds MAX_METADATA_JSON_CHARS."""
    if metadata is None:
        return
    size = len(json.dumps(metadata, default=str))
    if size > MAX_METADATA_JSON_CHARS:
        raise GraphValidationError(
            f"metadata is {size} JSON chars; the limit is {MAX_METADATA_JSON_CHARS}."
        )


@dataclass
class ToolContext:
    """Runtime container holding the active graph, storage backend, and optional telemetry."""

    graph: LayeredKnowledgeGraph
    storage: GraphStorage
    telemetry: TelemetryLogger = field(default_factory=TelemetryLogger)
    workspace_root: Path = field(default_factory=lambda: Path.cwd().resolve())
    max_response_chars: int = DEFAULT_MAX_RESPONSE_CHARS
    read_only: bool = False
    source_tools: bool = True
    symbol_cache: SymbolIndexCache = field(default_factory=SymbolIndexCache)
    #: Keeps the graph equal to the files (read-only servers only); None: answers are as stored.
    refresher: GraphRefresher | None = None
    #: One graph generation per answer: tool calls read inside it, a refresh swaps outside them.
    gate: ReaderGate = field(default_factory=ReaderGate)
    #: Generation each recent list's first page came from, by (tool, arguments without offset).
    first_pages: OrderedDict[tuple[str, str], int] = field(default_factory=OrderedDict)
    first_pages_lock: threading.Lock = field(default_factory=threading.Lock)

    def refresh_notice(self) -> dict[str, Any]:
        """Files the graph could not follow (see ``GraphRefresher.notice``); usually empty."""
        return self.refresher.notice() if self.refresher is not None else {}

    def refresh_notice_line(self) -> str:
        """The notice as the last line of a Markdown answer ("" when there is none)."""
        if not (notice := self.refresh_notice()):
            return ""
        return "\nnot_refreshed: " + json.dumps(notice, ensure_ascii=False, separators=(",", ":"))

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
        items_returned: int | None = None,
        empty: bool = False,
        truncated: bool = False,
        corrections: list[str] | None = None,
        resolved_from: str | None = None,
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
                items_returned=items_returned,
                empty=empty,
                truncated=truncated,
                corrections=corrections,
                resolved_from=resolved_from,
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
                _tool_call_logged.set(True)
                ctx_corrections = list(dict.fromkeys(_input_corrections.get() or ()))
                ctx.record_tool_call(
                    tool=tool_name,
                    duration_ms=duration_ms,
                    ok=False,
                    error_type=type(exc).__name__,
                    response_chars=len(str(exc)),
                    summary={},
                    args=call_args,
                    items_returned=0,
                    empty=False,
                    truncated=False,
                    corrections=ctx_corrections,
                    resolved_from=None,
                )
                raise

            duration_ms = (time.perf_counter() - start) * 1000.0
            try:
                ok, error_type = classify_tool_outcome(result)
                response_chars = estimate_response_chars(result)
                summary = extract_tool_summary(tool_name, call_args, result)
                metrics = extract_tool_metrics(result, ok=ok, summary=summary)
                ctx_corrections = list(
                    dict.fromkeys(
                        [*( _input_corrections.get() or () ), *metrics["corrections"]]
                    )
                )
                _tool_call_logged.set(True)
                ctx.record_tool_call(
                    tool=tool_name,
                    duration_ms=duration_ms,
                    ok=ok,
                    error_type=error_type,
                    response_chars=response_chars,
                    summary=summary,
                    args=call_args,
                    items_returned=metrics["items_returned"],
                    empty=metrics["empty"],
                    truncated=metrics["truncated"],
                    corrections=ctx_corrections,
                    resolved_from=metrics["resolved_from"],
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
    budget: bool = True,
) -> Callable[[_F], _F]:
    """Single JSON error contract for every MCP tool body.

    ``KGError`` subclasses become ``format_error`` payloads; any other ``Exception``
    (including ``MemoryError``, ``RecursionError``, ``OverflowError`` and ``OSError``)
    becomes a structured ``InternalError`` payload, logged to stderr only.
    ``BaseException`` subclasses that are not ``Exception`` propagate unchanged.
    For ``output="markdown"`` tools the error payload is returned as a compact JSON string.
    With ``budget=True``, successful dict results are passed through ``apply_response_budget``
    (after the graph lock is released) so they fit ``ctx.max_response_chars`` and partial ones
    carry an executable ``next_call``.
    """

    def decorator(fn: _F) -> _F:
        tool_name = fn.__name__
        sig = inspect.signature(fn)
        defaults = {name: param.default for name, param in sig.parameters.items()}

        def explicit_args(args: tuple[Any, ...], kwargs: dict[str, Any]) -> dict[str, Any]:
            """Arguments that differ from the tool's defaults (``None`` never appears)."""
            bound = sig.bind_partial(*args, **kwargs).arguments
            explicit = {
                name: value
                for name, value in bound.items()
                if value is not None and value != defaults[name]
            }
            if "within" in explicit:  # continue with the corrected scope, not the raw one
                explicit["within"] = ctx.graph.normalize_within(explicit["within"])[0]
            return explicit

        pages = "offset" in sig.parameters

        def attach_notice(payload: dict[str, Any]) -> None:
            """Name the files the graph could not follow, on every answer while that is so."""
            if "not_refreshed" not in payload and (notice := ctx.refresh_notice()):
                payload["not_refreshed"] = notice

        def first_page_key(args: tuple[Any, ...], kwargs: dict[str, Any]) -> tuple[str, str]:
            rest = {k: v for k, v in explicit_args(args, kwargs).items() if k != "offset"}
            return tool_name, json.dumps(rest, sort_keys=True, default=str)

        def answer(args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
            refresher = ctx.refresher
            offset = sig.bind_partial(*args, **kwargs).arguments.get("offset") if pages else None
            later_page = isinstance(offset, int) and offset > 0
            changed = False
            if pages and refresher is not None:
                key = first_page_key(args, kwargs)
                with ctx.first_pages_lock:
                    if later_page:
                        seen = ctx.first_pages.get(key)
                        changed = seen is not None and seen != refresher.generation
                    else:
                        ctx.first_pages[key] = refresher.generation
                        ctx.first_pages.move_to_end(key)
                        while len(ctx.first_pages) > FIRST_PAGES_REMEMBERED:
                            ctx.first_pages.popitem(last=False)
            try:
                if hold_lock:
                    with ctx.graph.lock:
                        result = fn(*args, **kwargs)
                else:
                    result = fn(*args, **kwargs)
                corrections = _input_corrections.get()
                if corrections and isinstance(result, dict) and result.get("ok") is not False:
                    result["input_corrections"] = list(dict.fromkeys(corrections))
                if isinstance(result, dict):
                    if changed:
                        result["changed_since_first_page"] = True
                    attach_notice(result)
                if budget and isinstance(result, dict):
                    result = apply_response_budget(
                        tool_name, result, ctx.max_response_chars, explicit_args(args, kwargs)
                    )
                    attach_notice(result)  # a "too large" error is a new payload
                if changed and isinstance(result, dict) and result.get("ok") is not False:
                    # The list changed under the pages: start it again, do not continue it.
                    rest = {k: v for k, v in explicit_args(args, kwargs).items() if k != "offset"}
                    result["next_call"] = {"tool": tool_name, "args": rest}
                elif isinstance(result, str):
                    result += ctx.refresh_notice_line()
                return result
            except KGError as exc:
                payload = format_error(exc)
                if isinstance(exc, ScopeNotFoundError) and exc.suggested_within is not None:
                    payload["next_call"] = {
                        "tool": tool_name,
                        "args": {**explicit_args(args, kwargs), "within": exc.suggested_within},
                    }
            except Exception as exc:  # noqa: BLE001
                logger.exception("kg-mcp tool %s raised an unexpected exception", fn.__name__)
                payload = {
                    "ok": False,
                    "error_type": "InternalError",
                    "exception_type": type(exc).__name__,
                    "error": f"{type(exc).__name__}: {str(exc)[:INTERNAL_ERROR_MESSAGE_CHARS]}",
                }
            attach_notice(payload)
            if output == "json":
                return payload
            return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))

        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            refresher = ctx.refresher
            if refresher is None:
                return answer(args, kwargs)
            if ctx.gate.reading_depth() == 0:  # a nested call must not wait for its own swapper
                try:
                    bound = sig.bind_partial(*args, **kwargs).arguments
                    offset = bound.get("offset") if pages else None
                except TypeError:
                    offset = None
                if not (isinstance(offset, int) and offset > 0):  # B1: a later page starts no refresh
                    refresher.refresh()
            with ctx.gate.reading():
                return answer(args, kwargs)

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
    elif isinstance(exc, NodeNotFoundError) and exc.candidates:
        payload["candidates"] = exc.candidates[:10]
    scope_boundary = getattr(exc, "scope_boundary", None)
    if scope_boundary is not None:
        payload["scope_boundary"] = scope_boundary
    next_call = getattr(exc, "next_call", None)
    if next_call is not None:
        payload["next_call"] = next_call
    return payload


def _strip_schema_titles(schema: Any) -> None:
    """Remove auto-generated ``title`` keywords from a JSON schema, in place.

    Only schema keywords are touched: names inside ``properties`` (even a parameter literally
    called ``title``) are kept.
    """
    if not isinstance(schema, dict):
        return
    if isinstance(schema.get("title"), str):
        del schema["title"]
    for key in ("properties", "$defs", "definitions", "patternProperties"):
        sub = schema.get(key)
        if isinstance(sub, dict):
            for value in sub.values():
                _strip_schema_titles(value)
    for key in ("items", "additionalProperties", "not"):
        _strip_schema_titles(schema.get(key))
    for key in ("anyOf", "oneOf", "allOf", "prefixItems"):
        sub = schema.get(key)
        if isinstance(sub, list):
            for value in sub:
                _strip_schema_titles(value)


#: Set to ``array`` to publish optional parameters as ``"type": [T, "null"]`` (default: plain ``T``).
SCHEMA_NULLABLE_ENV = "KG_MCP_SCHEMA_NULLABLE"
#: ``minLength`` is published on purpose: without it, DeepSeek via Sail Research writes arguments in
#: alphabetical order and loses those that sort earlier (Bench-0, tool_description_bench).
_UNPUBLISHED_KEYWORDS = ("maxLength", "minItems")


def _subschemas(schema: dict[str, Any]) -> list[dict[str, Any]]:
    """Direct child schemas of ``schema`` (property *names* are never mistaken for keywords)."""
    children: list[Any] = []
    for key in ("properties", "$defs", "definitions", "patternProperties"):
        sub = schema.get(key)
        if isinstance(sub, dict):
            children.extend(sub.values())
    for key in ("items", "additionalProperties", "not"):
        children.append(schema.get(key))
    for key in ("anyOf", "oneOf", "allOf", "prefixItems"):
        sub = schema.get(key)
        if isinstance(sub, list):
            children.extend(sub)
    return [child for child in children if isinstance(child, dict)]


def _compact_input_schema(schema: Any, *, nullable_array: bool = False) -> None:
    """Drop redundant input-schema keywords in place; runtime validation is unaffected.

    * ``"default": null`` on properties that are not required (absent already means optional);
    * ``maxLength`` / ``minItems`` (still enforced by the pydantic argument model);
    * ``anyOf: [T, null]`` becomes plain ``T`` when ``T`` is a single-type schema: the parameter is
      optional because it is not in ``required``, and an explicit ``null`` is still accepted. With
      ``nullable_array`` it becomes ``type: [T, "null"]`` instead.
    """
    if not isinstance(schema, dict):
        return
    props = schema.get("properties")
    if isinstance(props, dict):
        required = schema.get("required") or ()
        for name, prop in props.items():
            if (
                name not in required
                and isinstance(prop, dict)
                and "default" in prop
                and prop["default"] is None
            ):
                del prop["default"]
    for key in _UNPUBLISHED_KEYWORDS:
        if isinstance(schema.get(key), int):
            del schema[key]
    for child in _subschemas(schema):
        _compact_input_schema(child, nullable_array=nullable_array)
    null = {"type": "null"}
    branches = schema.get("anyOf")
    if isinstance(branches, list) and len(branches) == 2 and branches.count(null) == 1:
        other = branches[0] if branches[1] == null else branches[1]
        if isinstance(other, dict) and isinstance(other.get("type"), str):
            rest = {k: v for k, v in schema.items() if k != "anyOf"}
            schema.clear()
            schema.update({**other, **rest})
            if nullable_array:
                schema["type"] = [other["type"], "null"]


def compact_tool_schemas(mcp: Any) -> None:
    """Drop published-schema keywords that the model does not need.

    Removes pydantic's auto-generated titles ("Node Id", "kg_xArguments", ...) everywhere and, on
    input schemas, the keywords listed in ``_compact_input_schema``. Schemas are re-sent to the
    model with every request; validation uses the argument models, not these published dicts.
    Silently a no-op if the SDK's internals differ.
    """
    nullable_array = os.environ.get(SCHEMA_NULLABLE_ENV, "").strip().lower() == "array"
    manager = getattr(mcp, "_tool_manager", None)
    if manager is None:
        return
    try:
        tools = manager.list_tools()
    except Exception:  # pragma: no cover - defensive against SDK changes
        return
    for info in tools:
        parameters = getattr(info, "parameters", None)
        _strip_schema_titles(parameters)
        _compact_input_schema(parameters, nullable_array=nullable_array)
        try:
            _strip_schema_titles(info.output_schema)
        except Exception:  # pragma: no cover
            pass


_SEARCH_RANK_PARAMS: frozenset[str] = frozenset(
    {
        "min_degree",
        "max_degree",
        "sort_by",
        "relations",
        "count_outside",
        "include_cycle_fallback",
    }
)


#: A search query made only of these ("*", ".", ".*") means "everything"; it is not a name.
_WILDCARD_CHARS = " \t\r\n.*?%^$"


def _search_rank_next_call(call_args: dict[str, Any]) -> dict[str, Any]:
    sort_by = str(call_args.get("sort_by", "")).strip().lower()
    rels = call_args.get("relations")
    rel_str = str(rels[0]).lower() if isinstance(rels, list) and rels else str(rels or "").lower()
    nt = str(call_args.get("node_type", "")).strip().lower()
    if nt == "class" or "inherit" in rel_str:
        by = "bases" if sort_by == "out_degree" else "subclasses"
    else:
        by = "imports" if sort_by == "out_degree" else "importers"
    args: dict[str, Any] = {"by": by}
    within = call_args.get("within")
    if isinstance(within, str) and within.strip():
        args["within"] = within.strip()
    min_deg = call_args.get("min_degree")
    if isinstance(min_deg, int) and not isinstance(min_deg, bool) and min_deg >= 0:
        args["at_least"] = min_deg
    limit = call_args.get("limit")
    if isinstance(limit, int) and not isinstance(limit, bool) and 1 <= limit <= 200:
        args["top"] = limit
    return {"tool": "kg_rank", "args": args}


def _unknown_arg_replacements(unknown: list[str], accepted: set[str]) -> list[str]:
    hints: list[str] = []
    for key in unknown:
        if key in ("id_prefix", "scope_prefix") and "within" in accepted:
            hints.append(f"use 'within' instead of '{key}'")
        elif key == "neighbor_prefix" and "within" in accepted:
            if "count_outside" in accepted:
                hints.append("use 'within' + 'count_outside' instead of 'neighbor_prefix'")
            else:
                hints.append("use 'within' instead of 'neighbor_prefix'")
        elif key == "relation" and "relations" in accepted:
            hints.append("use 'relations=[...]' instead of 'relation'")
        elif key == "relation" and "has_relation" in accepted:
            hints.append("use 'has_relation' or kg_rank instead of 'relation'")
        elif key in _SEARCH_RANK_PARAMS and "has_relation" in accepted:
            hints.append(f"use 'kg_rank' instead of '{key}'")
        elif key == "depth" and "transitive" in accepted:
            hints.append("use 'transitive=True' instead of 'depth'")
    return hints


def install_tool_manager_telemetry(mcp: Any, ctx: ToolContext) -> None:
    """Wrap ToolManager.call_tool for argument-alias normalization, corrections, and telemetry.

    Silently a no-op if the SDK's internals differ.
    """
    manager = getattr(mcp, "_tool_manager", None)
    if manager is None:
        return
    orig_call_tool = getattr(manager, "call_tool", None)
    if not callable(orig_call_tool) or not inspect.iscoroutinefunction(orig_call_tool):
        return
    if getattr(orig_call_tool, "_kg_telemetry_wrapped", False):
        return

    @functools.wraps(orig_call_tool)
    async def wrapped_call_tool(
        name: str,
        arguments: dict[str, Any],
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        corr_buf: list[str] = []
        corr_token = _input_corrections.set(corr_buf)
        log_token = _tool_call_logged.set(False)
        start = time.perf_counter()

        call_args = arguments
        get_tool = getattr(manager, "get_tool", None)
        tool_info = None
        if callable(get_tool):
            try:
                tool_info = get_tool(name)
            except Exception:
                tool_info = None

        if (
            isinstance(arguments, dict)
            and name not in _MUTATING_TOOLS
            and tool_info is not None
        ):
            props = (getattr(tool_info, "parameters", None) or {}).get("properties", {})
            if (
                "node_id" in props
                and "node_id" not in arguments
                and "seed_node_id" in arguments
            ):
                call_args = dict(arguments)
                call_args["node_id"] = call_args.pop("seed_node_id")
                corr_buf.append("seed_node_id → node_id")
            elif (
                "seed_node_id" in props
                and "seed_node_id" not in arguments
                and "node_id" in arguments
            ):
                call_args = dict(arguments)
                call_args["seed_node_id"] = call_args.pop("node_id")
                corr_buf.append("node_id → seed_node_id")

        if isinstance(call_args, dict) and tool_info is not None:
            props = (getattr(tool_info, "parameters", None) or {}).get("properties", {})
            if isinstance(props, dict):
                # Here, not in the tools: the argument model rejects "" before a tool runs.
                for key in _SCOPE_PARAMS:
                    if key not in props or not isinstance(call_args.get(key), str):
                        continue
                    scope, correction = normalize_scope_argument(
                        call_args[key], ctx.workspace_root
                    )
                    if correction is not None:
                        call_args = {**call_args, key: scope}
                        if scope is None:
                            del call_args[key]
                        corr_buf.append(correction)
                query = call_args.get("query")
                if (
                    name == "kg_search_nodes"
                    and isinstance(query, str)
                    and query.strip()
                    and not query.strip(_WILDCARD_CHARS)
                ):
                    # Taken literally, "." finds no class name and reads as "there are none".
                    call_args = {k: v for k, v in call_args.items() if k != "query"}
                    corr_buf.append(f"query {query!r} ignored: it is not a name")
                accepted = set(props)
                unknown = sorted(k for k in call_args if k not in accepted)
                if unknown:
                    replacements = _unknown_arg_replacements(unknown, accepted)
                    accepted_str = ", ".join(sorted(accepted)) if accepted else "(none)"
                    parts = [f"Unknown argument(s) for {name}: {', '.join(unknown)}."]
                    if replacements:
                        parts.append(f"Replacements: {'; '.join(replacements)}.")
                    parts.append(f"Accepted arguments: {accepted_str}.")
                    if name == "kg_search_nodes" and any(k in _SEARCH_RANK_PARAMS for k in unknown):
                        nc = _search_rank_next_call(call_args)
                        parts.append(f"next_call={json.dumps(nc, separators=(',', ':'))}")
                    msg = " ".join(parts)
                    if ctx.telemetry.enabled:
                        duration_ms = (time.perf_counter() - start) * 1000.0
                        ctx.record_tool_call(
                            tool=str(name),
                            duration_ms=duration_ms,
                            ok=False,
                            error_type="UnknownArgumentError",
                            response_chars=len(msg),
                            summary={},
                            args=arguments if isinstance(arguments, dict) else {},
                            items_returned=0,
                            empty=False,
                            truncated=False,
                            corrections=list(corr_buf),
                            resolved_from=None,
                        )
                    _tool_call_logged.reset(log_token)
                    _input_corrections.reset(corr_token)
                    raise ToolError(msg)

        try:
            return await orig_call_tool(name, call_args, *args, **kwargs)
        except Exception as exc:
            if ctx.telemetry.enabled and not _tool_call_logged.get():
                duration_ms = (time.perf_counter() - start) * 1000.0
                msg = str(exc)
                is_unknown = tool_info is None and callable(get_tool)
                if is_unknown or msg.startswith("Unknown tool:"):
                    error_type = "UnknownToolError"
                elif "validation error" in msg.lower():
                    error_type = "ValidationError"
                else:
                    error_type = type(exc).__name__
                ctx.record_tool_call(
                    tool=str(name),
                    duration_ms=duration_ms,
                    ok=False,
                    error_type=error_type,
                    response_chars=len(msg),
                    summary={},
                    args=arguments if isinstance(arguments, dict) else {},
                    items_returned=0,
                    empty=False,
                    truncated=False,
                    corrections=list(corr_buf),
                    resolved_from=None,
                )
            raise
        finally:
            _tool_call_logged.reset(log_token)
            _input_corrections.reset(corr_token)

    wrapped_call_tool._kg_telemetry_wrapped = True  # type: ignore[attr-defined]
    try:
        manager.call_tool = wrapped_call_tool
    except Exception:  # pragma: no cover - defensive against frozen manager
        return


from kg_mcp.tools._budget import apply_response_budget  # noqa: E402

__all__ = [
    "KGError",
    "MCPServer",
    "NodeIdParam",
    "PrefixParam",
    "RelationListParam",
    "ToolContext",
    "apply_response_budget",
    "check_metadata_size",
    "compact_tool_schemas",
    "format_error",
    "guarded_tool",
    "install_tool_manager_telemetry",
    "instrument_tool",
    "resolve_within",
]
