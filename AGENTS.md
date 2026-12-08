---
description: Project invariants, MCP SDK v2 compatibility, AST sync rules, and git conventions for kg-mcp.
---

# `kg-mcp` Project Rules

## Environment & Dependencies
- Use the native Python virtual environment at `.venv/` (`.venv/bin/python`, `.venv/bin/pytest -v`).
- Keep runtime dependencies minimal: Python standard library + `mcp` + `pydantic` (`pytest` for dev/tests). Never add third-party graph or AST libraries.

## MCP Server & SDK (`mcp>=2.0`) Compatibility
- Never write or `print()` to `stdout` inside `src/kg_mcp/server.py` or tool modules; `stdout` is strictly reserved for JSON-RPC frames (log to `sys.stderr`).
- Target `mcp.server.mcpserver.MCPServer` with a fallback import to `mcp.server.fastmcp.FastMCP` for `mcp<2` compatibility.
- Pass keyword-only arguments to `mcp.client.stdio.StdioServerParameters(command=..., args=..., cwd=...)`.
- When parsing `CallToolResult` in tests or client drivers, handle both `result.structuredContent` (unwrapping `{"result": ...}` if present) and text blocks in `result.content`.

## Knowledge Graph & AST Auto-Sync Invariants
- **Canonical Node IDs:**
  - `file` nodes use repo-root-relative POSIX paths (`src/kg_mcp/engine.py`).
  - AST-synced `class` nodes always use `<canonical_file_path>:<ClassName>` (`src/kg_mcp/engine.py:LayeredKnowledgeGraph`); manual bare class names without `:` are preserved.
- **Hybrid Ownership:** Tag AST-managed entities with `metadata={"managed_by": "ast_sync"}`. Never overwrite existing non-empty node descriptions and never prune non-`ast_sync` semantic nodes/edges (`requirement`, `implements`, `supports`, `calls`).
- **No-Op Diff Safety:** Preserve the in-memory pre-clone diff in `sync_python_project` so warm no-op syncs perform zero `graph.clone()` and zero `storage.save()` calls.
- **Locking & Persistence:** All graph mutation and persistence happen under `LayeredKnowledgeGraph.lock`; persist before swap; single-op CRUD must register an undo.
- **No Adoption / Tombstones:** AST sync never adopts or retypes manual nodes; missing AST nodes with manual edges become `status=missing_on_disk` tombstones and are never deleted by prune.
- **Workspace Confinement:** `kg_sync_python_ast` is confined to `--workspace-root`.
- **Stdlib AST Traversal:** Handle `ast.With` / `ast.AsyncWith` separately from `ast.For` / `ast.AsyncFor` / `ast.While` (with-blocks do not have `.orelse`).

## Git & Repository Hygiene
- Keep `resources/` ignored in `.gitignore` (do not force-add specification files unless explicitly requested).
- Specs, plans, audits and benchmark archives live in the main checkout's git-ignored `resources/` (`implementation_plans/v0.x/`, `audits/`, `benchmarks_data/`); start at `resources/NOTES.md`. Archive new benchmark runs there (not only in `/tmp`).
- Ensure `scripts/pre-commit` remains executable and enabled locally via `git config core.hooksPath scripts`.
- Keep tests isolated in `tmp_path`; never mutate `self_audit_graph.json` inside `pytest`.
- Benchmark reports (`BENCHMARK_V0*.md`) live under `resources/benchmarks_data/tier1_tier2_oss_repos/<version>/`, not the repo root. Their tables are GENERATED blocks: edit `benchmarks/report_manifest.json` and run `python -m benchmarks.render_reports --write` from the main checkout, never hand-edit. Targets are `"optional"`, so checkouts without `resources/` skip them.
