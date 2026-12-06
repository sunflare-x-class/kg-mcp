"""Python AST synchronization MCP tool for kg-mcp."""

from __future__ import annotations

from typing import Any

from kg_mcp.ast_sync import apply_sync_scan, scan_python_project
from kg_mcp.tools import MCPServer, ToolContext, guarded_tool, instrument_tool


def register_sync_tools(mcp: MCPServer, ctx: ToolContext) -> None:
    """Register AST auto-sync tools on the server instance."""

    @mcp.tool()
    @instrument_tool(ctx)
    @guarded_tool(ctx, hold_lock=False)
    def kg_sync_python_ast(
        root_dir: str = ".",
        prune: bool = False,
        dry_run: bool = False,
        include_type_checking: bool = False,
        record_cycle_fallbacks: bool = True,
    ) -> dict[str, Any]:
        """Scan a Python codebase via stdlib AST and sync code skeleton without clobbering semantic nodes."""
        # The filesystem scan runs without the graph lock; the diff/apply/persist/swap
        # phase runs under it inside apply_sync_scan.
        scan = scan_python_project(
            root_dir=root_dir,
            include_type_checking=include_type_checking,
        )
        return apply_sync_scan(
            ctx.graph,
            ctx.storage,
            scan,
            prune=prune,
            dry_run=dry_run,
            record_cycle_fallbacks=record_cycle_fallbacks,
            commit=ctx.commit_staged,
        )
