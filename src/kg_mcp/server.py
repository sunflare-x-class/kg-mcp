"""MCP server entry point (stdio transport) and configuration loader for kg-mcp."""

from __future__ import annotations

import argparse
import logging
import os
import sys
import threading
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from kg_mcp.engine import LayeredKnowledgeGraph
from kg_mcp.limits import (
    CORE_DEFAULT_MAX_RESPONSE_CHARS,
    DEFAULT_MAX_RESPONSE_CHARS,
    MAX_MAX_RESPONSE_CHARS,
    MIN_MAX_RESPONSE_CHARS,
)
from kg_mcp.models import GraphValidationError, KGError
from kg_mcp.refresh import GraphRefresher
from kg_mcp.registry import LayerRegistry, parse_layers_spec
from kg_mcp.storage import GraphStorage
from kg_mcp.telemetry import (
    DEFAULT_LOG_BACKUP_COUNT,
    DEFAULT_LOG_MAX_BYTES,
    TelemetryLogger,
)
from kg_mcp.guidance import build_instructions
from kg_mcp.skill_cli import bundled_skill_text
from kg_mcp.tools import (
    MCPServer,
    ToolContext,
    compact_tool_schemas,
    install_tool_manager_telemetry,
)
from kg_mcp.tools.analysis_tools import register_analysis_tools
from kg_mcp.tools.context_tools import register_context_tools
from kg_mcp.tools.crud_tools import register_crud_tools
from kg_mcp.tools.lineage_tools import register_lineage_tools
from kg_mcp.tools.rank_tools import register_rank_tools
from kg_mcp.tools.source_tools import register_source_tools
from kg_mcp.tools.sync_tools import register_sync_tools

logger = logging.getLogger("kg_mcp")

DEFAULT_DB_PATH = "./kg_state.json"


def _parse_bool_env(raw: str | None) -> bool:
    if raw is None:
        return False
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _parse_int_env(raw: str | None, default: int) -> int:
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw.strip())
    except ValueError:
        return default


def create_server(
    db_path: str | Path | None = None,
    layers: Iterable[str] | None = None,
    strict_types: bool = False,
    *,
    log_path: str | Path | None = None,
    log_max_bytes: int = DEFAULT_LOG_MAX_BYTES,
    log_backup_count: int = DEFAULT_LOG_BACKUP_COUNT,
    log_verbose: bool = False,
    log_full_args: bool = False,
    run_id: str | None = None,
    workspace_root: str | Path | None = None,
    max_response_chars: int | None = None,
    read_only: bool = False,
    source_tools: bool = True,
    profile: str = "full",
    refresh: bool = True,
) -> tuple[MCPServer, ToolContext]:
    """Build and configure an MCPServer instance wired with LayeredKnowledgeGraph and storage.

    ``workspace_root`` confines ``kg_sync_python_ast``; it defaults to the current working
    directory and must be an existing directory. ``max_response_chars`` (clamped to
    [MIN_MAX_RESPONSE_CHARS, MAX_MAX_RESPONSE_CHARS]) bounds every tool response.
    ``profile='core'`` implies ``read_only=True`` and registers only the 12 core analysis tools.
    ``read_only=True`` registers no mutating tool and never creates or writes the DB file.
    ``source_tools=False`` omits ``kg_read_symbol`` (graph-only deployments).
    ``refresh=False`` (``--no-refresh``) never follows changes to the source files; otherwise a
    read-only server keeps its graph equal to the files (see ``kg_mcp.refresh``).
    """
    resolved_profile = profile.strip().lower() if isinstance(profile, str) else ""
    if resolved_profile not in ("core", "full"):
        raise GraphValidationError(
            f"Invalid profile '{profile}'. Must be 'core' or 'full'."
        )
    if resolved_profile == "core":
        read_only = True
    resolved_workspace = _resolve_workspace_root(workspace_root)
    effective_max_chars = (
        max_response_chars
        if max_response_chars is not None
        else (CORE_DEFAULT_MAX_RESPONSE_CHARS if resolved_profile == "core" else DEFAULT_MAX_RESPONSE_CHARS)
    )
    resolved_max_chars = _clamp_max_response_chars(effective_max_chars)
    resolved_db = Path(db_path) if db_path is not None else Path(DEFAULT_DB_PATH)
    registry = LayerRegistry(enabled_packs=layers)
    graph = LayeredKnowledgeGraph(registry=registry, strict_types=strict_types)
    storage = GraphStorage(path=resolved_db, read_only=read_only)

    if storage.load(graph):
        logger.info(
            "Loaded %d nodes and %d edges from %s",
            len(graph.list_nodes()),
            len(graph.list_edges()),
            resolved_db,
        )
    elif read_only:
        logger.warning(
            "Read-only mode: graph file %s does not exist; serving an empty graph "
            "(the file is not created).",
            resolved_db,
        )
    else:
        logger.info("Initialized empty knowledge graph (storage path: %s)", resolved_db)

    telemetry = TelemetryLogger(
        log_path=log_path,
        max_bytes=log_max_bytes,
        backup_count=log_backup_count,
        verbose=log_verbose,
        log_full_args=log_full_args,
        run_id=run_id,
        profile=resolved_profile,
    )
    if telemetry.enabled:
        logger.info(
            "Tool telemetry enabled (session_id=%s, path=%s, verbose=%s)",
            telemetry.session_id,
            telemetry.log_path,
            telemetry.verbose,
        )

    ctx = ToolContext(
        graph=graph,
        storage=storage,
        telemetry=telemetry,
        workspace_root=resolved_workspace,
        max_response_chars=resolved_max_chars,
        read_only=read_only,
        source_tools=source_tools,
    )
    mcp = MCPServer(
        "kg-mcp",
        instructions=build_instructions(source_tools=source_tools, profile=resolved_profile),
    )

    core_only = resolved_profile == "core"
    register_crud_tools(mcp, ctx, read_only=read_only, core_only=core_only)
    register_lineage_tools(mcp, ctx)
    register_rank_tools(mcp, ctx)
    register_analysis_tools(mcp, ctx, core_only=core_only)
    if not core_only:
        register_context_tools(mcp, ctx)
    if source_tools:
        register_source_tools(mcp, ctx)
    if not read_only:
        register_sync_tools(mcp, ctx)
    if read_only:
        logger.info("Read-only mode: mutating and sync tools are not registered.")
    compact_tool_schemas(mcp)
    install_tool_manager_telemetry(mcp, ctx)
    _start_refresh(ctx, refresh=refresh, read_only=read_only, source_tools=source_tools)
    _register_guide_prompt(mcp)
    return mcp, ctx


def _refresh_off_reason(*, refresh: bool, read_only: bool, source_tools: bool) -> str | None:
    if not refresh:
        return "started with --no-refresh"
    if not read_only:
        return "the server is writable"
    if not source_tools:
        return "started with --no-source-tools"
    return None


def _start_refresh(ctx: ToolContext, *, refresh: bool, read_only: bool, source_tools: bool) -> None:
    """Decide whether this server follows its source files, and warm up in the background.

    The state is reported once on stderr and in every telemetry event. The first start-up work
    (reading every file, once) runs in a daemon thread, so the server answers at once; a call
    that comes earlier waits for it. Nothing here writes to stdout.
    """
    reason = _refresh_off_reason(refresh=refresh, read_only=read_only, source_tools=source_tools)
    if reason is not None:
        logger.info("refresh: off, %s", reason)
        ctx.telemetry.refresh_info = lambda: {"state": "off", "reason": reason}
        return
    refresher = GraphRefresher(ctx.graph, ctx.workspace_root, gate=ctx.gate.exclusive)
    ctx.refresher = refresher

    def info() -> dict[str, Any]:
        last = refresher.last
        state: dict[str, Any] = {"state": "on" if refresher.enabled else "off"}
        if not refresher.enabled and refresher.reason:
            state["reason"] = refresher.reason
        state.update(
            generation=refresher.generation,
            ms=last.get("ms"),
            changed=last.get("changed"),
            broken=last.get("broken"),
        )
        return state

    ctx.telemetry.refresh_info = info

    def warm_up() -> None:
        try:
            refresher.prepare()
        except BaseException:  # never let the thread die loudly
            logger.exception("refresh warm-up failed")
        logger.info(refresher.describe())

    threading.Thread(target=warm_up, name="kg-mcp-refresh-warmup", daemon=True).start()


def _register_guide_prompt(mcp: MCPServer) -> None:
    """Expose the bundled SKILL.md as the ``kg_mcp_guide`` MCP prompt (no tool-schema cost)."""

    @mcp.prompt(
        "kg_mcp_guide",
        description="How to answer codebase-structure questions with the kg-mcp tools.",
    )
    def kg_mcp_guide() -> str:
        return bundled_skill_text()


def _clamp_max_response_chars(value: int) -> int:
    """Clamp the response budget to [MIN_MAX_RESPONSE_CHARS, MAX_MAX_RESPONSE_CHARS]."""
    clamped = min(MAX_MAX_RESPONSE_CHARS, max(MIN_MAX_RESPONSE_CHARS, int(value)))
    if clamped != value:
        logger.warning(
            "max_response_chars=%s is outside [%d, %d]; using %d.",
            value,
            MIN_MAX_RESPONSE_CHARS,
            MAX_MAX_RESPONSE_CHARS,
            clamped,
        )
    return clamped


def _resolve_workspace_root(workspace_root: str | Path | None) -> Path:
    """Resolve the workspace root strictly; it must be an existing directory."""
    raw = Path(workspace_root) if workspace_root is not None else Path.cwd()
    try:
        resolved = raw.resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise GraphValidationError(
            f"Workspace root '{raw}' does not exist or cannot be resolved: {exc}"
        ) from exc
    if not resolved.is_dir():
        raise GraphValidationError(f"Workspace root '{resolved}' is not a directory.")
    if resolved == Path(resolved.anchor):
        logger.warning(
            "Workspace root is the filesystem root '%s'; kg_sync_python_ast confinement is "
            "ineffective.",
            resolved,
        )
    return resolved


def _log_startup_warnings(graph: LayeredKnowledgeGraph) -> None:
    """Report preserved dormant edges and grandfathered strict-type violations on stderr."""
    if graph._dormant_edges:
        relations = sorted({rel for _src, _tgt, rel in graph._dormant_edges})
        logger.warning(
            "Preserved %d dormant edge(s) from inactive/unknown relations %s; they are written "
            "back on save. Enable the pack(s) to use them.",
            len(graph._dormant_edges),
            relations,
        )
    if graph._strict_violations:
        logger.warning(
            "%d pre-existing edge(s) violate strict endpoint types and were grandfathered; "
            "inspect kg_graph_stats.strict_type_violations. New edges are still validated.",
            len(graph._strict_violations),
        )


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kg-mcp",
        description="Modular Layered Knowledge Graph MCP server (stdio transport).",
        epilog=(
            "Agent skill: 'kg-mcp skill print|install|status|uninstall' manages the bundled "
            "SKILL.md (see 'kg-mcp skill --help'). It is also served as the kg_mcp_guide MCP prompt."
        ),
    )
    parser.add_argument(
        "--layers",
        default=None,
        help=(
            "Comma-separated list of layer packs to enable "
            "(structural,dependency,reasoning,associative). Overrides KG_MCP_LAYERS."
        ),
    )
    parser.add_argument(
        "--db-path",
        default=None,
        help="Path to the JSON graph state file. Overrides KG_MCP_DB_PATH (default: ./kg_state.json).",
    )
    parser.add_argument(
        "--strict-types",
        action="store_true",
        default=None,
        help="Enforce allowed_sources and allowed_targets NodeTypes on edges. Overrides KG_MCP_STRICT_TYPES.",
    )
    parser.add_argument(
        "--workspace-root",
        default=None,
        help=(
            "Directory that kg_sync_python_ast root_dir must resolve inside. Overrides "
            "KG_MCP_WORKSPACE_ROOT (default: the current working directory)."
        ),
    )
    parser.add_argument(
        "--log-path",
        default=None,
        help="Optional JSONL telemetry log path. Overrides KG_MCP_LOG_PATH (default: disabled).",
    )
    parser.add_argument(
        "--log-max-bytes",
        type=int,
        default=None,
        help=f"Maximum telemetry log bytes before rotation. Overrides KG_MCP_LOG_MAX_BYTES (default: {DEFAULT_LOG_MAX_BYTES}).",
    )
    parser.add_argument(
        "--log-backup-count",
        type=int,
        default=None,
        help=f"Number of rotated telemetry backup files to retain. Overrides KG_MCP_LOG_BACKUP_COUNT (default: {DEFAULT_LOG_BACKUP_COUNT}).",
    )
    parser.add_argument(
        "--max-response-chars",
        type=int,
        default=None,
        help=(
            "Maximum size of any tool response in compact-JSON characters, clamped to "
            f"[{MIN_MAX_RESPONSE_CHARS}, {MAX_MAX_RESPONSE_CHARS}]. Overrides "
            f"KG_MCP_MAX_RESPONSE_CHARS (default: {DEFAULT_MAX_RESPONSE_CHARS})."
        ),
    )
    parser.add_argument(
        "--log-verbose",
        action="store_true",
        default=None,
        help="Include truncated args_preview (max 256 chars) in telemetry events. Overrides KG_MCP_LOG_VERBOSE.",
    )
    parser.add_argument(
        "--log-full-args",
        action="store_true",
        default=None,
        help="Include unredacted tool arguments in telemetry events (benchmark runs only). Overrides KG_MCP_LOG_FULL_ARGS.",
    )
    parser.add_argument(
        "--read-only",
        action="store_true",
        default=None,
        help=(
            "Serve analysis tools only: no add/remove/update/upsert/relink/sync tools, and the "
            "graph file is never created or written. Overrides KG_MCP_READ_ONLY."
        ),
    )
    parser.add_argument(
        "--profile",
        choices=("core", "full"),
        default=None,
        help=(
            "Tool profile: 'full' (default, all tools) or 'core' (read-only 12-tool subset). "
            "Overrides KG_MCP_PROFILE."
        ),
    )
    parser.add_argument(
        "--no-refresh",
        action="store_true",
        default=None,
        help=(
            "Do not follow changes to the source files: answers are those of the loaded graph. "
            "Overrides KG_MCP_NO_REFRESH."
        ),
    )
    parser.add_argument(
        "--no-source-tools",
        action="store_true",
        default=None,
        help=(
            "Do not register kg_read_symbol (graph-only deployments). Overrides "
            "KG_MCP_NO_SOURCE_TOOLS."
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    """CLI entry point starting the kg-mcp server over stdio transport."""
    raw_argv = sys.argv[1:] if argv is None else list(argv)
    if raw_argv[:1] == ["skill"]:
        from kg_mcp import skill_cli

        raise SystemExit(skill_cli.main(raw_argv[1:]))

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        stream=sys.stderr,
    )

    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    raw_layers = args.layers if args.layers is not None else os.environ.get("KG_MCP_LAYERS")
    enabled_layers = parse_layers_spec(raw_layers)

    resolved_db_path = (
        args.db_path
        if args.db_path is not None
        else os.environ.get("KG_MCP_DB_PATH", DEFAULT_DB_PATH)
    )

    if args.strict_types is not None:
        strict_types = bool(args.strict_types)
    else:
        strict_types = _parse_bool_env(os.environ.get("KG_MCP_STRICT_TYPES"))

    resolved_log_path = (
        args.log_path
        if args.log_path is not None
        else os.environ.get("KG_MCP_LOG_PATH")
    )
    resolved_log_max_bytes = (
        args.log_max_bytes
        if args.log_max_bytes is not None
        else _parse_int_env(os.environ.get("KG_MCP_LOG_MAX_BYTES"), DEFAULT_LOG_MAX_BYTES)
    )
    resolved_log_backup_count = (
        args.log_backup_count
        if args.log_backup_count is not None
        else _parse_int_env(os.environ.get("KG_MCP_LOG_BACKUP_COUNT"), DEFAULT_LOG_BACKUP_COUNT)
    )
    if args.log_verbose is not None:
        resolved_log_verbose = bool(args.log_verbose)
    else:
        resolved_log_verbose = _parse_bool_env(os.environ.get("KG_MCP_LOG_VERBOSE"))
    if args.log_full_args is not None:
        resolved_log_full_args = bool(args.log_full_args)
    else:
        resolved_log_full_args = _parse_bool_env(os.environ.get("KG_MCP_LOG_FULL_ARGS"))
    resolved_run_id = os.environ.get("KG_MCP_RUN_ID") or None

    raw_max_env = os.environ.get("KG_MCP_MAX_RESPONSE_CHARS")
    if args.max_response_chars is not None:
        resolved_max_response_chars: int | None = args.max_response_chars
    elif raw_max_env is not None and raw_max_env.strip():
        resolved_max_response_chars = _parse_int_env(raw_max_env, DEFAULT_MAX_RESPONSE_CHARS)
    else:
        resolved_max_response_chars = None

    resolved_workspace_root = (
        args.workspace_root
        if args.workspace_root is not None
        else (os.environ.get("KG_MCP_WORKSPACE_ROOT") or None)
    )

    if args.read_only is not None:
        read_only = bool(args.read_only)
    else:
        read_only = _parse_bool_env(os.environ.get("KG_MCP_READ_ONLY"))
    if args.no_source_tools is not None:
        source_tools = not args.no_source_tools
    else:
        source_tools = not _parse_bool_env(os.environ.get("KG_MCP_NO_SOURCE_TOOLS"))
    if args.no_refresh is not None:
        refresh = not args.no_refresh
    else:
        refresh = not _parse_bool_env(os.environ.get("KG_MCP_NO_REFRESH"))
    resolved_profile = (
        args.profile
        if args.profile is not None
        else (os.environ.get("KG_MCP_PROFILE") or "full")
    )

    try:
        mcp, ctx = create_server(
            db_path=resolved_db_path,
            layers=enabled_layers,
            strict_types=strict_types,
            log_path=resolved_log_path,
            log_max_bytes=resolved_log_max_bytes,
            log_backup_count=resolved_log_backup_count,
            log_verbose=resolved_log_verbose,
            log_full_args=resolved_log_full_args,
            run_id=resolved_run_id,
            workspace_root=resolved_workspace_root,
            max_response_chars=resolved_max_response_chars,
            read_only=read_only,
            source_tools=source_tools,
            profile=resolved_profile,
            refresh=refresh,
        )
    except KGError as exc:
        logger.error("kg-mcp failed to start: %s", exc)
        sys.exit(2)
    _log_startup_warnings(ctx.graph)
    try:
        mcp.run(transport="stdio")
    finally:
        ctx.telemetry.close()


if __name__ == "__main__":
    main()
