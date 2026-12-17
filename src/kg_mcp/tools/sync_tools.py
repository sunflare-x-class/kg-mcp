"""Python AST synchronization MCP tool for kg-mcp."""

from __future__ import annotations

from collections import Counter
from typing import Annotated, Any

from pydantic import Field

from kg_mcp.ast_sync import apply_sync_scan, scan_python_project
from kg_mcp.limits import MAX_ROOT_DIR_CHARS, MAX_SYNC_WARNINGS_RETURNED
from kg_mcp.tools import MCPServer, ToolContext, guarded_tool, instrument_tool
from kg_mcp.workspace import resolve_in_workspace  # re-exported for compatibility

__all__ = ["register_sync_tools", "resolve_in_workspace"]


def register_sync_tools(mcp: MCPServer, ctx: ToolContext) -> None:
    """Register AST auto-sync tools on the server instance."""

    @mcp.tool()
    @instrument_tool(ctx)
    @guarded_tool(ctx, hold_lock=False)
    def kg_sync_python_ast(
        root_dir: Annotated[str, Field(min_length=1, max_length=MAX_ROOT_DIR_CHARS)] = ".",
        prune: bool = False,
        dry_run: bool = False,
        include_type_checking: bool = False,
        record_cycle_fallbacks: bool = True,
    ) -> dict[str, Any]:
        """Scan a Python codebase via stdlib AST and sync code skeleton without clobbering semantic nodes.

        root_dir must resolve inside the server's --workspace-root (relative paths are resolved
        against it). With prune=True, a missing file/class that still has manual edges becomes a
        status='missing_on_disk' tombstone (see semantic_edges_at_risk) instead of being deleted.
        """
        resolved_root = resolve_in_workspace(root_dir, ctx.workspace_root)
        # The filesystem scan runs without the graph lock; the diff/apply/persist/swap
        # phase runs under it inside apply_sync_scan.
        scan = scan_python_project(
            root_dir=resolved_root,
            include_type_checking=include_type_checking,
        )
        result = apply_sync_scan(
            ctx.graph,
            ctx.storage,
            scan,
            prune=prune,
            dry_run=dry_run,
            record_cycle_fallbacks=record_cycle_fallbacks,
            commit=ctx.commit_staged,
            # The stored build settings carry no folder: they only fit the workspace root.
            record_scan_settings=resolved_root == ctx.workspace_root.resolve(),
        )
        warnings = result.get("warnings", [])
        result["warnings_total"] = len(warnings)
        result["warnings_by_kind"] = dict(
            sorted(Counter(str(w.get("kind")) for w in warnings).items())
        )
        result["warnings"] = warnings[:MAX_SYNC_WARNINGS_RETURNED]
        return result
