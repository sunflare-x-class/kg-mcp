"""Python AST synchronization MCP tool for kg-mcp."""

from __future__ import annotations

from typing import Any

from kg_mcp.ast_sync import sync_python_project
from kg_mcp.models import KGError
from kg_mcp.tools import MCPServer, ToolContext, format_error, instrument_tool


def register_sync_tools(mcp: MCPServer, ctx: ToolContext) -> None:
    """Register AST auto-sync tools on the server instance."""

    @mcp.tool()
    @instrument_tool(ctx)
    def kg_sync_python_ast(
        root_dir: str = ".",
        prune: bool = False,
        dry_run: bool = False,
        include_type_checking: bool = False,
        record_cycle_fallbacks: bool = True,
    ) -> dict[str, Any]:
        """Scan a Python codebase via stdlib AST and sync code skeleton without clobbering semantic nodes."""
        try:
            return sync_python_project(
                graph=ctx.graph,
                storage=ctx.storage,
                root_dir=root_dir,
                prune=prune,
                dry_run=dry_run,
                include_type_checking=include_type_checking,
                record_cycle_fallbacks=record_cycle_fallbacks,
            )
        except KGError as exc:
            return format_error(exc)
