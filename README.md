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
- `--workspace-root` / `KG_MCP_WORKSPACE_ROOT`: Directory that `kg_sync_python_ast(root_dir=...)` must resolve inside (default: the current working directory). Paths outside it, `..` traversal, and symlinked escapes return `WorkspaceViolationError`.
- `--max-response-chars` / `KG_MCP_MAX_RESPONSE_CHARS`: Maximum size of any tool response in compact-JSON characters (default `60000` in `full`, `12000` in `core`, clamped to `[4000, 1000000]`).
- `--read-only` / `KG_MCP_READ_ONLY=1`: Serve the 16 analysis tools only (no add/remove/update/upsert/relink/sync tools). The graph file is never created or written; a missing file serves an empty graph with a warning on stderr.
- `--profile core|full` / `KG_MCP_PROFILE`: Select `full` (default, all 24 tools) or `core` (implies `--read-only`, registers 12 core analysis tools: `kg_rank`, `kg_packages`, the 4 lineage tools, `kg_search_nodes`, `kg_get_node`, `kg_analyze_blast_radius`, `kg_find_path`, `kg_topological_sort`, `kg_read_symbol`).
- `--log-full-args` / `KG_MCP_LOG_FULL_ARGS=1`: Include unredacted tool arguments in telemetry events (benchmark runs only; off by default).
- `--no-refresh` / `KG_MCP_NO_REFRESH=1`: Do not follow changes to the source files (see "Keeping the graph in step with the files"); answers are those of the loaded graph.
- `--no-source-tools` / `KG_MCP_NO_SOURCE_TOOLS=1`: Do not register `kg_read_symbol` (graph-only deployments: 23 tools, or 15 with `--read-only`).
- `KG_MCP_SCHEMA_NULLABLE=array`: Publish optional tool parameters as `"type": [T, "null"]` instead of the plain type `T` (off by default because not every client route accepts type arrays).

On `initialize` the server sends short usage `instructions` (≤ 1,200 chars: one call per question, what edges cover, completeness flags). Published tool schemas omit pydantic titles, `default: null`, the `null` branch of optional parameters, `maxLength` and `minItems` to keep the per-turn schema cost low (≈ 16.2k chars default, ≈ 12.0k read-only, ≈ 9.7k core, including instructions).

### Keeping the graph in step with the files

A read-only server (`--read-only` or `--profile core`) with source tools keeps the AST layer of its graph equal to the Python files under `--workspace-root`, in memory only: nothing is written to the graph file. Before each call that reads the graph it walks the folder with the scan's own rules (a few ms to tens of ms), reads only the files whose stamp (or, for files written in the last 2 s, content) changed, links the facts again and swaps the result in. Manual nodes, manual edges, tombstones, dormant edges and hand-written descriptions are kept; an existing description is never overwritten (an edited docstring shows after a rebuild).

- **When it is on:** the graph file carries the build settings (`ast_scan`: excluded directories, `include_type_checking`, `record_cycle_fallbacks`; no paths), which a sync (`python -m kg_mcp.ast_sync`, the pre-commit hook, or `kg_sync_python_ast` on the workspace root) writes while the AST layer equals that one scan. A graph file made before v0.4.4 has none: sync once. The first check at start runs in a background thread; a call that comes earlier waits for it. If the loaded graph holds cycle fallbacks that no longer close a cycle (possible after many small syncs), they become normal imports again at that point.
- **When it stays off** (answers exactly as before, one stderr line `refresh: off, <reason>`, also in telemetry): the server is writable, `--no-refresh`, `--no-source-tools`, no build settings, no AST file nodes or fewer than half of them under the workspace root (wrong folder), more than 10,000 Python files, or bare class IDs that a sync would migrate.
- **`not_refreshed`:** a file that cannot be read or parsed keeps its last good facts. While that is so, every answer (errors included, except a rejected argument name or type; one last line of the Markdown tool) carries `"not_refreshed": {"pkg/box.py": "syntax error, line 12"}`, at most 10 files, then `"more": N`. `"*"` names a refresh that stopped (`refresh stopped: <reason>`), is behind, or a folder that lost most of its files. Nothing is added while all is well.
- **Paging:** a call with `offset > 0` starts no refresh. If the list changed since its first page, that page says `"changed_since_first_page": true` and its `next_call` starts again at offset 0.

### Agent Skill (`SKILL.md`)

A longer usage guide ships inside the package and is served as the **`kg_mcp_guide` MCP prompt** (no tool-schema cost). To install it as an agent skill file:

```bash
kg-mcp skill print                                              # bundled SKILL.md to stdout
kg-mcp skill install --agent claude                             # ./.claude/skills/kg-mcp/SKILL.md
kg-mcp skill install --agent cursor --scope user                # ~/.cursor/skills/kg-mcp/SKILL.md
kg-mcp skill install --dest DIR [--dry-run] [--force]           # DIR/kg-mcp/SKILL.md
kg-mcp skill status  --agent agents                             # up-to-date | modified | missing
kg-mcp skill uninstall --agent claude [--force]
```

Presets: `claude` (`.claude/skills`), `agents` (`.agents/skills`), `cursor` (`.cursor/skills`); `--scope project` (default: CWD or `--project-dir`) or `user` (HOME). Installs are idempotent by SHA-256 and atomic; a locally modified file is never overwritten or removed without `--force` (exit code 1, both hashes printed).

### Limits & Response Budget

Out-of-range arguments are rejected by the MCP SDK before the tool runs (numeric and item bounds are published in the JSON schemas; string-length bounds are enforced but not published) (library callers of `LayeredKnowledgeGraph` keep the engine's own validation and have no upper bounds).

| Limit | Value |
|---|---|
| Node-ID & prefix parameters (`node_id`, `source`, `target`, `seed_node_id`, `requirement_id`, `old_node_id`, `new_node_id`, `within`) | 1–512 chars, no control characters in new IDs / prefixes |
| `description` | ≤ 8,000 chars |
| `metadata` | ≤ 16,384 JSON chars |
| `kg_upsert_batch` `nodes` / `edges` | ≤ 5,000 / ≤ 20,000 items |
| `relations` / `exclude_relations` | ≤ 32 items |
| `kg_search_nodes` `query` / `limit` / `offset` | ≤ 512 chars / 1–200 / ≥ 0 |
| `kg_rank` `top` / `offset`; `kg_packages` `depth` / listed edges | 1–200 / ≥ 0; 1–4 / top 40 |
| `kg_get_node` `edge_limit` | 0–1,000 |
| `kg_topological_sort` `subset_nodes` | ≤ 5,000 items |
| `kg_find_path` `max_hops` / `max_paths`; `kg_analyze_blast_radius` `max_hops` | 0–32 / 1–20; 1–32 |
| `kg_export_context` `max_hops` / `max_nodes` / `target_dampening_alpha` | 0–6 / 1–200 (`None` = 200) / 0.0–4.0 |
| `kg_sync_python_ast` `root_dir` | 1–4,096 chars; returns at most 200 `warnings` (complete `warnings_total` / `warnings_by_kind`) |
| Source files scanned by AST sync | ≤ 2 MiB each |
| `kg_read_symbol` line range / `max_matches` / index cache | ≤ 200 lines / 1–50 / 2,000 files (LRU) |

Responses larger than `--max-response-chars` are trimmed deterministically (nearest/most relevant items are kept; a list that only repeats another field, such as `direct_impacts`, is dropped first) and marked with `"truncated": true` plus a `"truncation": {"max_chars", "omitted": {path: count}, "hint"}` block; count and total fields (`count`, `total_matches`, `total_affected`, `counts_by_relation`, `counts_by_hop`, `counts_by_package`, ...) always describe the untruncated result. When the rest can be fetched, the response carries an executable `next_call` (`{"tool", "args"}`), counted in the budget. `kg_export_context` output never exceeds the budget either: it drops triples, then node lines (never the seed), and ends with an `Output truncated at max_chars=...` footer.

### Error Contract

Every tool reports failures as data, never as a protocol error: `{"ok": false, "error_type": "<Name>", "error": "<message>", ...}` (for `kg_export_context`, the same object serialized as a compact JSON string). `error_type` is the `KGError` subclass name (`NodeNotFoundError`, `GraphValidationError`, `CycleDetectedError` with `relation` / `cycle_path`, `PersistenceError` with `persisted: false` / `rolled_back: true` / `path`, `WorkspaceViolationError`, `ResponseTooLargeError`, ...). Requests about files the AST index does not cover (non-Python files, `.pyi` stubs) carry `"scope_boundary": "python_only"`. Unexpected exceptions become `"error_type": "InternalError"` with `exception_type`. A failed save never leaves memory and disk out of step: the in-memory change is rolled back. Arguments that violate a tool's JSON-schema bounds are rejected by the MCP SDK itself before the tool runs (in-process: `mcp.server.mcpserver.exceptions.ToolError`; over stdio: a `CallToolResult` with `is_error: true` naming the parameter).

### Tool-Call Telemetry (Opt-In)

Enable stdio-safe JSONL tool-call logging (rotating logs, zero `stdout` output, fail-open on I/O errors) via CLI flags or environment variables:

```bash
.venv/bin/kg-mcp --db-path ./kg_state.json --log-path ./kg_telemetry.jsonl
```

- `--log-path` / `KG_MCP_LOG_PATH`: JSONL telemetry log file path (default: disabled).
- `--log-max-bytes` / `KG_MCP_LOG_MAX_BYTES`: Rotation size limit in bytes (default: `5242880` / 5 MB).
- `--log-backup-count` / `KG_MCP_LOG_BACKUP_COUNT`: Rotated backup files to retain (default: `3`).
- `--log-verbose` / `KG_MCP_LOG_VERBOSE=1`: Include truncated `args_preview` (max 256 chars) in each record. Free-text and bulk arguments (`description`, `query`, `metadata`, `nodes`, `edges`) are redacted to `<redacted:N chars>` / `<list:N items>`.
- Rotation never goes below `max_bytes=65536` / `backup_count=1`, so the log stays bounded.

Summarize a recorded telemetry session:

```bash
.venv/bin/python -m kg_mcp.telemetry --log-path ./kg_telemetry.jsonl
```

## MCP Tools (24 Tools)

- **CRUD, Batch & Inspection:**
  - `kg_add_node`, `kg_remove_node`, `kg_add_edge`, `kg_remove_edge`, `kg_upsert_batch`, `kg_update_node`
  - `kg_list_schema(detail=False)`: returns node types, active packs, and one direction sentence per relation (`detail=True` returns full relation metadata and ID conventions).
  - `kg_relink_node(old_node_id, new_node_id, remove_old=True)`: atomically moves a node's manual (non-AST) edges onto another node, e.g. after a file rename leaves a `missing_on_disk` tombstone.
  - `kg_get_node(node_id=None, include_edges="limited", edge_limit=20, relations=None, node_ids=None)`: compact inspection with `parent_id`, `degree_summary`, `edges_omitted`, and boilerplate metadata omission in `"limited"` mode (`"summary"` / `"limited"` / `"full"`). Pass `node_ids=[...]` (≤ 50) for batch summaries (type, `parent_id`, `degree_summary`, no edge lists). Given a function or constant, it and the lineage tools say what the name is and where it is defined.
  - `kg_search_nodes(query=None, node_type=None, within=None, has_relation=None, missing_relation=None, limit=25, query_fields=None, case_sensitive=False, offset=0)`: find nodes by name or structure (descriptions off by default), in a stable order; `has_more` and `next_call` page through larger results. With `query` and `node_type='file'|'class'`, matches names only and reports `description_only_matches` (pass `query_fields="all"` to include descriptions). Functions, methods, constants and class attributes are not graph nodes, but a `query` also looks them up in the source (not with `--no-source-tools`): exact names come back under `symbols` (5 in full) and `more_symbols` (up to 15 more as `file:name`), with `symbols_total`, `symbols_omitted` and a call to `kg_read_symbol` that names more. Without an exact match, `similar_symbols` names up to 5 that contain the text, and a `note` says when nothing has the name. `complete`, `count` and paging are about graph nodes only. A `query` of only wildcard characters (`*`, `.`, `.*`) is ignored and reported in `input_corrections`.
- **Cycle-fallback parity:** imports that would close a cycle are stored as `related_to` edges with `reason="cycle_fallback"`. `kg_rank`, `kg_importers`, `kg_imports`, `kg_analyze_blast_radius` and `kg_find_path` follow them by default (`include_cycle_fallback=True` where parameterized) and flag them (`via_cycle_fallback`, `cycle_fallback_edges_used`, `"cycle_fallback": true` on path edges). On cycle-free graphs every result is unchanged. Unknown relation names on mutating tools return a "Did you mean" suggestion; read tools accept forgiving inputs (case-insensitive enums, relation aliases, string-to-list, numeric strings, clamped `limit`/`max_hops`, `seed_node_id`↔`node_id`, a `within` of `""`, `"."`, `"./"` or the workspace root as no scope, an absolute `within` inside the workspace as a relative one, and path-suffix / class-name node ID resolution).
- **Analysis:**
  - `kg_rank(by, within=None, at_least=None, top=10, offset=0)`: rank files or classes by direct link count (`by` ∈ `"importers" | "imports" | "subclasses" | "bases"`), including cycle-fallback edges, optionally scoped to `within` (both endpoints) and filtered by `at_least`. When counting links from anywhere would rank the nodes in `within` differently, or qualify others, the result adds `counting_links_from_anywhere` (`total_qualifying` and the first 5 rows). A top-K list is `complete`; an `at_least` list cut by `top` is not. `has_more` signals further rows; only an unfinished list carries a `next_call`.
  - `kg_packages(within=None, depth=1)`: package map. Files, classes and `internal` / `in` / `out` import counts per directory, `depth` levels below `within` (or below the repo root, after one leading `src/` or `lib/`), plus the 40 largest directory-to-directory edges. Imports crossing `within` are grouped as `<outside>`; `.` is the repo root. A directory listed next to its subdirectories is shown as `pkg/*` and counts only the files directly in it (also in `counts_by_package`).
  - `kg_topological_sort(relation, subset_nodes=None)`: deterministic topological sort with optional transitivity-preserving `subset_nodes` projection; automatically reports recorded `related_to` (`reason="cycle_fallback"`) cycles (`recorded_cycles_detected`, `cycle_fallback_edges`, `cycle_groups`).
  - `kg_importers`, `kg_imports`, `kg_subclasses`, `kg_bases`: `(node_id=None, transitive=False, node_ids=None, combine="each", within=None)`. All four default to direct 1-hop results (`transitive=True` groups `by_depth`) and accept `node_ids=[...]` (≤ 50) with `combine="each"|"all"` (`"all"` returns the intersection). `within` filters the results after a full-graph traversal, so paths through other directories count and depths are true hop distances.
  - `kg_graph_stats()`: node/edge counts, orphan nodes, tombstones, and `cycle_fallback_edges_by_relation` when non-empty.
  - `kg_analyze_blast_radius(node_id, compact=True, relations=None, within=None, max_hops=None, include_cycle_fallback=True, summary_only=False)`: compact `affected_by_hop` summary by default (`compact=False` for full verbose `affected_nodes`), with optional relation scoping and `max_hops` cap (`max_hops_reached`). Above 25 affected nodes it adds `counts_by_hop` and `counts_by_package`; `summary_only=True` returns only counts. Unlike the lineage tools, `within` follows only paths inside the prefix (`"traversal": "inside_only"`), so it can report fewer nodes.
  - `kg_find_path(source, target, relations=None, exclude_relations=None, direction="outgoing", max_hops=6, max_paths=3)`: shortest/top-k path search with compact unreachable diagnostics (`visited_count`, `source_degree`, `target_degree`, `reverse_reachable`, `diagnostic`, plus `cycle_fallback_edges_in_scope` when fallback edges intersect the search scope).
- **Traceability & Hub-Safe Context:**
  - `kg_trace_requirement_coverage(requirement_id, require_tests=False)`: optionally requires both `implements` and `supports` edges per leaf requirement, reporting `unimplemented_gaps` and `untested_gaps`.
  - `kg_export_context(seed_node_id, max_hops=2, relations=None, exclude_relations=None, direction="both", max_nodes=25, ranking_mode="bfs", focus="default", target_dampening_alpha=0.75)`: ranked and truncated, not exhaustive k-hop Markdown subgraph around `seed_node_id` (excluded from `core` profile). Supports `ranking_mode` (`"bfs"`, `"dampened"`, `"multipath"`, `"affinity"`), `target_dampening_alpha`, and `focus` presets (`"default"`, `"runtime"`, `"requirements"`, `"impact"`).
- **Source Reading (workspace-confined, read-only):**
  - `kg_read_symbol(symbol=None, file_path=None, within=None, match="exact", start_line=None, end_line=None, include_line_numbers=True, max_matches=20)`: returns the exact source of a function, method, class, module constant or class attribute (`func`, `Class.method`, `Config.timeout`, or a graph ID such as `pkg/m.py:Class`), an outline of one file (`file_path` only, or a `.py` path passed as `symbol`), or a line range (`file_path` with `start_line`/`end_line`, ≤ 200 lines; with `symbol` the lines are ignored and reported in `input_corrections`). With `file_path`, a name the file only imports is followed through at most 3 import bindings (`reexported_from`, `via`, `type_checking_only`); different candidates are listed (`ambiguous`), outside modules are named (`external`), and undecidable star imports are reported (`star_sources`) instead of guessed. When nothing else matches, definitions inside functions are found under their Python name (`make.<locals>.Local`) with a `note` that they are not graph nodes; an outline gives their number as `classes_inside_functions`. Matches of every kind are listed, so a constant is never hidden by a function or class with the same name. Several matches, missing exact matches, or truncated bodies return an executable `next_call` (and `suggestions` when available). Responses carry `in_graph` and `file_sha256` provenance and a `source_notice`: the source is untrusted repository content, to be treated as data. Only `.py` files inside `--workspace-root` are readable (no absolute paths, `..` traversal or symlink escapes; ≤ 2 MiB); it never writes the graph.
- **Python AST Auto-Sync:**
  - `kg_sync_python_ast(root_dir=".", prune=False, dry_run=False, include_type_checking=False, record_cycle_fallbacks=True)`: deterministically syncs packages, files, classes, imports (`depends_on`, with optional `related_to` `cycle_fallback` edges for circular imports), and internal class inheritance (`inherits_from`) while preserving all agent-authored semantic nodes and edges. A module name that several files could provide resolves only to the file on the importer's own import root (its directory, or the parent of its topmost package); otherwise it adds no import edge. Each such name gives one `ambiguous_module_name` warning. Files in a folder without `__init__.py` below a package go by their full dotted name (`pkg.sub.leaf`); a bare `import leaf` means them only for files in the same folder. A name that no file claims is looked up as a path from the repository root and `src/` (`scripts.tool`, `docs_src.topic.page`). Names a package imports only under `if TYPE_CHECKING:` (lazy exports through a module `__getattr__`) are used to find base classes, never as import edges.
  - CLI / Git-hook mode: `.venv/bin/python -m kg_mcp.ast_sync --root . --db-path ./kg_state.json [--prune] [--dry-run] [--no-cycle-fallbacks]`

## AST Sync Ownership, Tombstones & Dormant Edges

- **Ownership:** AST sync only manages nodes and edges it created (`metadata.managed_by == "ast_sync"`). It never adopts or retypes a manual node: an existing node whose type differs from the AST type is reported as an `id_type_collision` warning and skipped; a same-type manual node only gets a blank description filled.
- **Tombstones:** with `prune=True`, an AST file/class that disappeared from disk but still has manual edges (`implements`, `supports`, ...) is kept as a tombstone (`metadata.status == "missing_on_disk"`) instead of being deleted. Sync results always report `nodes_tombstoned`, `nodes_revived` and `semantic_edges_at_risk`; coverage ignores tombstoned implementers (`tombstoned_gaps`), and `kg_graph_stats` lists `tombstoned_nodes`. A tombstone revives when its file returns. After a rename, re-attach its edges with `kg_relink_node(old_node_id, new_node_id)` or retire it with `kg_remove_node`.
- **Files that fail to parse** keep their existing nodes and AST edges until they parse again.
- **Dormant edges:** when the server runs with a subset of layer packs (`--layers`), edges of disabled (or unknown) relations are preserved as dormant edges: they are not traversed, but they are written back on every save and reported in `kg_graph_stats` (`dormant_edges_by_relation`). Strict-type violations already present in a stored graph are grandfathered and listed under `strict_type_violations`.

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

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

