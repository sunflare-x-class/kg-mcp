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

## MCP Tools (18 Tools)

- **CRUD, Batch & Inspection:**
  - `kg_add_node`, `kg_remove_node`, `kg_add_edge`, `kg_remove_edge`, `kg_upsert_batch`, `kg_update_node`, `kg_list_schema`
  - `kg_get_node(node_id, include_edges="limited", edge_limit=20, relations=None)`: compact inspection with `parent_id`, `degree_summary`, `edges_omitted`, and boilerplate metadata omission in `"limited"` mode (`"summary"` / `"limited"` / `"full"`).
  - `kg_search_nodes(query="", node_type=None, limit=25, has_relation=None, missing_relation=None, min_degree=None, max_degree=None, sort_by="id", include_parent=True)`: text + structural predicate filtering and degree sorting.
- **Analysis:**
  - `kg_topological_sort(relation, subset_nodes=None)`: deterministic topological sort with optional transitivity-preserving `subset_nodes` projection.
  - `kg_get_ancestors(node_id, relation, max_depth=None)` (includes `types_summary`), `kg_get_descendants(node_id, relation, max_depth=None)`, `kg_graph_stats()`
  - `kg_analyze_blast_radius(node_id, compact=True)`: compact `affected_by_hop` summary by default (`compact=False` for full verbose `affected_nodes`).
  - `kg_find_path(source_id, target_id, relations=None, exclude_relations=None, direction="outgoing", max_hops=6, top_k=3)`: shortest/top-k path search with compact unreachable diagnostics (`visited_count`, `source_degree`, `target_degree`, `reverse_reachable`, `diagnostic`).
- **Traceability & Hub-Safe Context:**
  - `kg_trace_requirement_coverage(requirement_id, require_tests=False)`: optionally requires both `implements` and `supports` edges per leaf requirement, reporting `unimplemented_gaps` and `untested_gaps`.
  - `kg_export_context(seed_node_id, max_hops=2, relations=None, exclude_relations=None, direction="both", max_nodes=25, ranking_mode="bfs", focus="default", target_dampening_alpha=0.75)`: hub-safe neighborhood export supporting `ranking_mode` (`"bfs"`, `"dampened"`, `"multipath"`, `"affinity"`), `target_dampening_alpha`, and `focus` presets (`"default"`, `"runtime"`, `"requirements"`, `"impact"`).
- **Python AST Auto-Sync:**
  - `kg_sync_python_ast(root_dir=".", prune=False, dry_run=False, include_type_checking=False, record_cycle_fallbacks=True)`: deterministically syncs packages, files, classes, imports (`depends_on`, with optional `related_to` `cycle_fallback` edges for circular imports), and internal class inheritance (`inherits_from`) while preserving all agent-authored semantic nodes and edges.
  - CLI / Git-hook mode: `.venv/bin/python -m kg_mcp.ast_sync --root . --db-path ./kg_state.json [--prune] [--dry-run] [--no-cycle-fallbacks]`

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
