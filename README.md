# `kg-mcp` — Modular Layered Knowledge Graph MCP Server

A local-first, schema-validated **Model Context Protocol (MCP)** server in Python that gives reasoning AI agents a persistent **Layered Knowledge Graph** with **per-relationship-layer acyclicity**.

## Key Principles

- **Same-layer cycle blocking:** Cycles inside acyclic layers (e.g. `A --[calls]--> B --[calls]--> A`) are rejected in real time with the exact offending cycle path.
- **Cross-layer loop allowance:** Loops across different layers (e.g. `Frontend --[calls]--> Backend --[notifies]--> Frontend`) are valid.
- **Cyclic/symmetric layers:** Associative and conflict edges (`conflicts_with`, `related_to`, `notifies`) allow cycles freely.
- **Pluggable Layer Packs:** Enable all four built-in packs or select a subset via `--layers` or `KG_MCP_LAYERS`.
- **Atomic JSON Persistence:** Every mutating MCP call atomically persists state via temporary file + `fsync` + `os.replace`.

## Relationship Schema

| Pack | Relation | Acyclic | Topological Order |
| --- | --- | --- | --- |
| `structural` | `part_of` | Yes | Leaf-to-root (`source_first`) |
| `structural` | `inherits_from` | Yes | Base-to-subclass (`target_first`) |
| `structural` | `implements` | Yes | Target-to-implementer (`target_first`) |
| `dependency` | `depends_on` | Yes | Prerequisite-first (`target_first`) |
| `dependency` | `blocks` | Yes | Blocker-first (`source_first`) |
| `dependency` | `calls` | Yes | Callee-first (`target_first`) |
| `dependency` | `notifies` | No | — |
| `reasoning` | `causes` | Yes | Cause-to-effect (`source_first`) |
| `reasoning` | `supports` | Yes | Evidence-to-claim (`source_first`) |
| `reasoning` | `supersedes` | Yes | Older-to-newer (`target_first`) |
| `reasoning` | `conflicts_with` | No | — |
| `associative` | `related_to` | No | — |

Supported `NodeType` values: `module`, `component`, `file`, `class`, `concept`, `requirement`, `artifact`, `decision`, `issue`.

## Setup (Native Python `venv`)

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
```

## Running the MCP Server (stdio)

```bash
.venv/bin/kg-mcp --db-path ./kg_state.json --layers structural,dependency,reasoning,associative
```

Environment variables:

- `KG_MCP_DB_PATH`: Path to JSON graph state file (default `./kg_state.json`)
- `KG_MCP_LAYERS`: Comma-separated layer pack names (default: all packs)
- `KG_MCP_STRICT_TYPES`: Set `true` / `1` to enforce `allowed_sources` / `allowed_targets` node types

### Tool-Call Telemetry (Opt-In)

Enable stdio-safe JSONL tool-call logging (rotating logs, zero `stdout` output, fail-open on I/O errors) via CLI flags or environment variables:

```bash
.venv/bin/kg-mcp --db-path ./kg_state.json --log-path ./kg_telemetry.jsonl
```

- `--log-path` / `KG_MCP_LOG_PATH`: JSONL telemetry log file path (default: disabled).
- `--log-max-bytes` / `KG_MCP_LOG_MAX_BYTES`: Rotation size limit in bytes (default: `5242880` / 5 MB).
- `--log-backup-count` / `KG_MCP_LOG_BACKUP_COUNT`: Rotated backup files to retain (default: `3`).
- `--log-verbose` / `KG_MCP_LOG_VERBOSE=1`: Include truncated `args_preview` (max 256 chars) in each record.

Summarize a recorded telemetry session:

```bash
.venv/bin/python -m kg_mcp.telemetry --log-path ./kg_telemetry.jsonl
```

## MCP Tools

- **CRUD, Batch & Inspection:** `kg_add_node`, `kg_remove_node`, `kg_add_edge`, `kg_remove_edge`, `kg_upsert_batch`, `kg_get_node`, `kg_update_node`, `kg_search_nodes`, `kg_list_schema`
- **Analysis:** `kg_topological_sort`, `kg_get_ancestors`, `kg_get_descendants`, `kg_analyze_blast_radius`, `kg_graph_stats`
- **Traceability & Hub-Safe Context:**
  - `kg_trace_requirement_coverage(requirement_id, require_tests=False)`: optionally requires both `implements` and `supports` edges per leaf requirement, reporting `unimplemented_gaps` and `untested_gaps`.
  - `kg_export_context(seed_node_id, max_hops=2, relations=None, exclude_relations=None, direction="both", max_nodes=25)`: hub-safe neighborhood export with relation exclusion, traversal direction, and node budget cap.
- **Python AST Auto-Sync:**
  - `kg_sync_python_ast(root_dir=".", prune=False, dry_run=False, include_type_checking=False)`: deterministically syncs packages, files, classes, imports (`depends_on`), and internal class inheritance (`inherits_from`) while preserving all agent-authored semantic nodes and edges.
  - CLI / Git-hook mode: `.venv/bin/python -m kg_mcp.ast_sync --root . --db-path ./kg_state.json [--prune] [--dry-run]`

## Node ID Conventions

- `file` nodes use canonical repo-root-relative POSIX paths (e.g., `src/kg_mcp/engine.py`, `tests/test_engine.py`). Backslashes, leading `./`, and redundant slashes are normalized automatically.
- `class` nodes synced from AST use file-qualified canonical IDs `<canonical_file_path>:<ClassName>` (e.g., `src/kg_mcp/engine.py:LayeredKnowledgeGraph`) so duplicate class names in different files never collide or trigger renames. Manual bare class names without `:` are preserved.

## Git Pre-Commit Auto-Sync Hook

A tracked POSIX hook at [scripts/pre-commit](scripts/pre-commit) keeps `self_audit_graph.json` synchronized automatically whenever `.py` files are committed:

- **One-line setup:**
  ```bash
  git config core.hooksPath scripts
  ```
- **Bypass for a single commit:**
  ```bash
  git commit --no-verify
  ```
- **Behavior:** Skips immediately on non-Python commits, skips rewriting `self_audit_graph.json` on comment/formatting-only `.py` edits (no-op diff protection), and automatically stages `self_audit_graph.json` when structural changes occur.

## Running Tests

```bash
.venv/bin/pytest -v
```
