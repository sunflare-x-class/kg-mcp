# Post-Build Architectural Self-Audit (`kg-mcp`)

This report documents the mandatory Phase 5 live dogfooding audit of `kg-mcp` executed against the live stdio MCP server (`python -m kg_mcp.server --db-path self_audit_graph.json --strict-types`), persisting all graph mutations to [self_audit_graph.json](file:///home/huzaifayaqob/Desktop/Projects/kg-mcp/self_audit_graph.json).

---

## 1. Graph Stats Summary (`kg_graph_stats`)

- **Total Nodes:** `35`
- **Total Edges:** `106`
- **Orphan Nodes:** `0` (`[]`)
- **Active Layer Packs:** `structural`, `dependency`, `reasoning`, `associative`
- **Active Relations (12):** `part_of`, `inherits_from`, `implements`, `depends_on`, `blocks`, `calls`, `notifies`, `causes`, `supports`, `supersedes`, `conflicts_with`, `related_to`

| Node Type | Count |
| --- | ---: |
| `file` | 19 |
| `class` | 8 |
| `requirement` | 5 |
| `module` | 3 |

| Relation | Edge Count |
| --- | ---: |
| `depends_on` | 45 |
| `part_of` | 29 |
| `implements` | 17 |
| `calls` | 10 |
| `supports` | 4 |
| `notifies` | 1 |

---

## 2. Requirement Coverage Table (`kg_trace_requirement_coverage("Req_KG_MCP")`)

- **Root Requirement:** `Req_KG_MCP`
- **Total Requirements in Tree:** `5` (`4` leaf sub-requirements)
- **Uncovered Gaps:** `0` (`[]`)
- **Coverage:** `100.0%` (`is_fully_covered: true`)

| Requirement ID | Leaf? | Covered? | Implemented By (`implements`) | Supported By (`supports`) |
| --- | :---: | :---: | --- | --- |
| `Req_KG_MCP` | No | Yes (transitive) | *(sub-requirements)* | — |
| `Req_ModularLayers` | Yes | Yes | `LayerRegistry`, `layers/__init__.py`, `layers/associative.py`, `layers/dependency.py`, `layers/reasoning.py`, `layers/structural.py`, `registry.py` | `tests/test_layers.py` |
| `Req_PerLayerAcyclicity` | Yes | Yes | `LayeredKnowledgeGraph`, `engine.py`, `models.py` | `tests/test_engine.py` |
| `Req_AtomicPersistence` | Yes | Yes | `GraphStorage`, `storage.py` | `tests/test_storage.py` |
| `Req_MCPToolSurface` | Yes | Yes | `server.py`, `tools/__init__.py`, `tools/analysis_tools.py`, `tools/context_tools.py`, `tools/crud_tools.py` | `tests/test_mcp_tools.py` |

---

## 3. Topological Dependency Order & `engine.py` Blast Radius

### Bottom-Up Dependency Order (`kg_topological_sort("depends_on")`)

Direction: `target_first` (prerequisites before dependents, deterministic lexicographical tie-breaking across all 19 nodes participating in `depends_on`):

1. `models.py`
2. `layers/associative.py`
3. `layers/dependency.py`
4. `layers/reasoning.py`
5. `layers/structural.py`
6. `layers/__init__.py`
7. `registry.py`
8. `engine.py`
9. `storage.py`
10. `src/kg_mcp/__init__.py`
11. `tests/test_engine.py`
12. `tests/test_layers.py`
13. `tests/test_storage.py`
14. `tools/__init__.py`
15. `tools/analysis_tools.py`
16. `tools/context_tools.py`
17. `tools/crud_tools.py`
18. `server.py`
19. `tests/test_mcp_tools.py`

### Blast Radius for `engine.py` (`kg_analyze_blast_radius("engine.py")`)

- **Active Impact Relations:** `depends_on`, `calls`, `inherits_from`
- **Total Affected Nodes:** `10`
- **Impact Edge Traversals by Relation:** `depends_on`: 18, `calls`: 10, `inherits_from`: 0

| Hop | Affected Node | Type | Triggering Relations / Via |
| ---: | --- | --- | --- |
| 1 | `server.py` | `file` | `calls(engine.py, storage.py, tools/*)`, `depends_on(engine.py, storage.py, tools/*)` |
| 1 | `src/kg_mcp/__init__.py` | `file` | `depends_on(engine.py, storage.py)` |
| 1 | `storage.py` | `file` | `calls(engine.py)`, `depends_on(engine.py)` |
| 1 | `tests/test_engine.py` | `file` | `depends_on(engine.py)` |
| 1 | `tests/test_storage.py` | `file` | `depends_on(engine.py, storage.py)` |
| 1 | `tools/__init__.py` | `file` | `depends_on(engine.py, storage.py)` |
| 1 | `tools/analysis_tools.py` | `file` | `calls(engine.py)`, `depends_on(tools/__init__.py)` |
| 1 | `tools/context_tools.py` | `file` | `calls(engine.py)`, `depends_on(tools/__init__.py)` |
| 1 | `tools/crud_tools.py` | `file` | `calls(engine.py, storage.py)`, `depends_on(tools/__init__.py)` |
| 2 | `tests/test_mcp_tools.py` | `file` | `depends_on(server.py)` |

---

## 4. Live Guardrail Experiments

### Test A — Forbidden Same-Layer Cycle (`models.py --[depends_on]--> server.py`)

Rejected in real time by `kg_add_edge` with exact cycle path and zero traceback:

```json
{
  "ok": false,
  "error_type": "CycleDetectedError",
  "error": "Cycle detected in acyclic layer 'depends_on': adding 'models.py --[depends_on]--> server.py' would create cycle models.py -> server.py -> engine.py -> models.py.",
  "relation": "depends_on",
  "cycle_path": [
    "models.py",
    "server.py",
    "engine.py",
    "models.py"
  ]
}
```

### Test B — Allowed Cross-Layer Loop (`server.py --[calls]--> engine.py` + `engine.py --[notifies]--> server.py`)

Accepted by `kg_add_edge` because `calls` and `notifies` live in separate layers and `notifies` permits feedback loops:

```json
{
  "ok": true,
  "edge": {
    "source": "engine.py",
    "target": "server.py",
    "relation": "notifies",
    "metadata": {}
  }
}
```

---

## 5. Raw Markdown Output of `kg_export_context("engine.py", max_hops=2)`

````markdown
# Context Subgraph: engine.py (max_hops=2)
Relations: part_of, inherits_from, implements, depends_on, blocks, calls, notifies, causes, supports, supersedes, conflicts_with, related_to

## Nodes (35)
- `engine.py` [file, hop=0]: LayeredKnowledgeGraph core graph algorithms and queries
- `LayeredKnowledgeGraph` [class, hop=1]: Core engine with partitioned adjacency and BFS/Kahn algorithms
- `Req_PerLayerAcyclicity` [requirement, hop=1]: Real-time per-layer cycle rejection while allowing cross-layer & cyclic loops
- `kg_mcp` [module, hop=1]: Root package for Layered Knowledge Graph MCP server
- `models.py` [file, hop=1]: Pydantic Node/Edge/RelationSpec/LayerPack models and exceptions
- `registry.py` [file, hop=1]: LayerRegistry for toggling packs and inspecting schema
- `server.py` [file, hop=1]: MCPServer stdio entry point and CLI/env configuration
- `src/kg_mcp/__init__.py` [file, hop=1]: Public package exports
- `storage.py` [file, hop=1]: GraphStorage atomic JSON load, save, and snapshotting
- `tests/test_engine.py` [file, hop=1]: Unit tests for cycle prevention, Kahn's sort, and multi-hop queries
- `tests/test_storage.py` [file, hop=1]: Unit tests for atomic persistence and snapshots
- `tools/__init__.py` [file, hop=1]: Shared ToolContext, MCPServer alias, and format_error
- `tools/analysis_tools.py` [file, hop=1]: Topological sort, ancestry, blast radius, and stats MCP tools
- `tools/context_tools.py` [file, hop=1]: Requirement coverage and LLM context export MCP tools
- `tools/crud_tools.py` [file, hop=1]: CRUD and schema inspection MCP tools
- `Edge` [class, hop=2]: Directed layer-scoped edge model
- `GraphStorage` [class, hop=2]: Atomic JSON persistence and snapshotting handler
- `LayerPack` [class, hop=2]: Named bundle of RelationSpecs
- `LayerRegistry` [class, hop=2]: Registry managing active layer packs
- `Node` [class, hop=2]: Typed knowledge graph entity model
- `RelationSpec` [class, hop=2]: Frozen relationship specification with acyclicity rules
- `Req_AtomicPersistence` [requirement, hop=2]: Atomic JSON persistence with auto-load and auto-save
- `Req_KG_MCP` [requirement, hop=2]: Build modular local-first layered knowledge graph MCP server
- `Req_MCPToolSurface` [requirement, hop=2]: Modular FastMCP/MCPServer stdio tools with actionable errors
- `Req_ModularLayers` [requirement, hop=2]: Pluggable layer packs selectable via CLI/env
- `ToolContext` [class, hop=2]: Shared graph and storage runtime context for MCP tools
- `kg_mcp.layers` [module, hop=2]: Subpackage containing built-in relationship layer packs
- `kg_mcp.tools` [module, hop=2]: Subpackage containing modular MCP tool registrations
- `layers/__init__.py` [file, hop=2]: Registry of BUILTIN_PACKS
- `layers/associative.py` [file, hop=2]: Pack 4: related_to
- `layers/dependency.py` [file, hop=2]: Pack 2: depends_on, blocks, calls, notifies
- `layers/reasoning.py` [file, hop=2]: Pack 3: causes, supports, supersedes, conflicts_with
- `layers/structural.py` [file, hop=2]: Pack 1: part_of, inherits_from, implements
- `tests/test_layers.py` [file, hop=2]: Unit tests for LayerRegistry and built-in packs
- `tests/test_mcp_tools.py` [file, hop=2]: Integration tests for all 12 tools and live stdio transport

## Triples (106)
- server.py --[calls]--> engine.py
- server.py --[calls]--> storage.py
- server.py --[calls]--> tools/analysis_tools.py
- server.py --[calls]--> tools/context_tools.py
- server.py --[calls]--> tools/crud_tools.py
- storage.py --[calls]--> engine.py
- tools/analysis_tools.py --[calls]--> engine.py
- tools/context_tools.py --[calls]--> engine.py
- tools/crud_tools.py --[calls]--> engine.py
- tools/crud_tools.py --[calls]--> storage.py
- engine.py --[depends_on]--> models.py
- engine.py --[depends_on]--> registry.py
- layers/__init__.py --[depends_on]--> layers/associative.py
- layers/__init__.py --[depends_on]--> layers/dependency.py
- layers/__init__.py --[depends_on]--> layers/reasoning.py
- layers/__init__.py --[depends_on]--> layers/structural.py
- layers/__init__.py --[depends_on]--> models.py
- layers/associative.py --[depends_on]--> models.py
- layers/dependency.py --[depends_on]--> models.py
- layers/reasoning.py --[depends_on]--> models.py
- layers/structural.py --[depends_on]--> models.py
- registry.py --[depends_on]--> layers/__init__.py
- registry.py --[depends_on]--> models.py
- server.py --[depends_on]--> engine.py
- server.py --[depends_on]--> registry.py
- server.py --[depends_on]--> storage.py
- server.py --[depends_on]--> tools/__init__.py
- server.py --[depends_on]--> tools/analysis_tools.py
- server.py --[depends_on]--> tools/context_tools.py
- server.py --[depends_on]--> tools/crud_tools.py
- src/kg_mcp/__init__.py --[depends_on]--> engine.py
- src/kg_mcp/__init__.py --[depends_on]--> models.py
- src/kg_mcp/__init__.py --[depends_on]--> registry.py
- src/kg_mcp/__init__.py --[depends_on]--> storage.py
- storage.py --[depends_on]--> engine.py
- storage.py --[depends_on]--> models.py
- tests/test_engine.py --[depends_on]--> engine.py
- tests/test_engine.py --[depends_on]--> models.py
- tests/test_engine.py --[depends_on]--> registry.py
- tests/test_layers.py --[depends_on]--> models.py
- tests/test_layers.py --[depends_on]--> registry.py
- tests/test_mcp_tools.py --[depends_on]--> server.py
- tests/test_storage.py --[depends_on]--> engine.py
- tests/test_storage.py --[depends_on]--> models.py
- tests/test_storage.py --[depends_on]--> registry.py
- tests/test_storage.py --[depends_on]--> storage.py
- tools/__init__.py --[depends_on]--> engine.py
- tools/__init__.py --[depends_on]--> models.py
- tools/__init__.py --[depends_on]--> storage.py
- tools/analysis_tools.py --[depends_on]--> models.py
- tools/analysis_tools.py --[depends_on]--> tools/__init__.py
- tools/context_tools.py --[depends_on]--> models.py
- tools/context_tools.py --[depends_on]--> tools/__init__.py
- tools/crud_tools.py --[depends_on]--> models.py
- tools/crud_tools.py --[depends_on]--> tools/__init__.py
- GraphStorage --[implements]--> Req_AtomicPersistence
- LayerRegistry --[implements]--> Req_ModularLayers
- LayeredKnowledgeGraph --[implements]--> Req_PerLayerAcyclicity
- engine.py --[implements]--> Req_PerLayerAcyclicity
- layers/__init__.py --[implements]--> Req_ModularLayers
- layers/associative.py --[implements]--> Req_ModularLayers
- layers/dependency.py --[implements]--> Req_ModularLayers
- layers/reasoning.py --[implements]--> Req_ModularLayers
- layers/structural.py --[implements]--> Req_ModularLayers
- models.py --[implements]--> Req_PerLayerAcyclicity
- registry.py --[implements]--> Req_ModularLayers
- server.py --[implements]--> Req_MCPToolSurface
- storage.py --[implements]--> Req_AtomicPersistence
- tools/__init__.py --[implements]--> Req_MCPToolSurface
- tools/analysis_tools.py --[implements]--> Req_MCPToolSurface
- tools/context_tools.py --[implements]--> Req_MCPToolSurface
- tools/crud_tools.py --[implements]--> Req_MCPToolSurface
- engine.py --[notifies]--> server.py
- Edge --[part_of]--> models.py
- GraphStorage --[part_of]--> storage.py
- LayerPack --[part_of]--> models.py
- LayerRegistry --[part_of]--> registry.py
- LayeredKnowledgeGraph --[part_of]--> engine.py
- Node --[part_of]--> models.py
- RelationSpec --[part_of]--> models.py
- Req_AtomicPersistence --[part_of]--> Req_KG_MCP
- Req_MCPToolSurface --[part_of]--> Req_KG_MCP
- Req_ModularLayers --[part_of]--> Req_KG_MCP
- Req_PerLayerAcyclicity --[part_of]--> Req_KG_MCP
- ToolContext --[part_of]--> tools/__init__.py
- engine.py --[part_of]--> kg_mcp
- kg_mcp.layers --[part_of]--> kg_mcp
- kg_mcp.tools --[part_of]--> kg_mcp
- layers/__init__.py --[part_of]--> kg_mcp.layers
- layers/associative.py --[part_of]--> kg_mcp.layers
- layers/dependency.py --[part_of]--> kg_mcp.layers
- layers/reasoning.py --[part_of]--> kg_mcp.layers
- layers/structural.py --[part_of]--> kg_mcp.layers
- models.py --[part_of]--> kg_mcp
- registry.py --[part_of]--> kg_mcp
- server.py --[part_of]--> kg_mcp
- src/kg_mcp/__init__.py --[part_of]--> kg_mcp
- storage.py --[part_of]--> kg_mcp
- tools/__init__.py --[part_of]--> kg_mcp.tools
- tools/analysis_tools.py --[part_of]--> kg_mcp.tools
- tools/context_tools.py --[part_of]--> kg_mcp.tools
- tools/crud_tools.py --[part_of]--> kg_mcp.tools
- tests/test_engine.py --[supports]--> Req_PerLayerAcyclicity
- tests/test_layers.py --[supports]--> Req_ModularLayers
- tests/test_mcp_tools.py --[supports]--> Req_MCPToolSurface
- tests/test_storage.py --[supports]--> Req_AtomicPersistence
````

---

## 6. Agent Friction Log

1. **Structural Hub Expansion in `kg_export_context`:** Because `engine.py` sits 1 hop from the package hub `kg_mcp` (via `part_of`), calling `kg_export_context("engine.py", max_hops=2)` without a `relations` filter traversed into `kg_mcp` and pulled in all 35 nodes and 106 edges of the repository. *v2 improvement:* add an optional `exclude_relations` parameter (or a `max_nodes` budget cap) so agents can keep 2-hop dependency/call neighborhoods compact without manually enumerating all 11 other relations.
2. **High Round-Trip Overhead for Initial Graph Population:** Populating 35 nodes and 106 edges over stdio required 141 individual tool calls and 141 full atomic JSON rewrites on disk. *v2 improvement:* add `kg_add_nodes_batch` and `kg_add_edges_batch` (with single-transaction validation and one atomic persist at the end) plus an `upsert=True` flag for idempotent re-syncs.
3. **Actionable Cycle Diagnostics Worked Exceptionally Well:** When Test A (`models.py --[depends_on]--> server.py`) was rejected, receiving `error_type: "CycleDetectedError"`, `relation: "depends_on"`, and the exact `cycle_path: ["models.py", "server.py", "engine.py", "models.py"]` made it immediately obvious why the edge violated acyclicity without needing extra read queries.
4. **No Dedicated Node Inspection / Update Tool:** Currently `kg_add_node` rejects existing IDs and there is no `kg_get_node` or `kg_update_node` tool to edit a node's description or metadata without removing and re-wiring its incident edges. *v2 improvement:* expose `kg_get_node`, `kg_update_node`, and `kg_query_nodes(node_type?, text?)`.
5. **Strict-Types Ergonomics & Test Verification Coverage:** Running with `--strict-types` worked cleanly for code-to-requirement mapping (`implements`) and test-to-requirement mapping (`supports`), and caught invalid layer pairings immediately. However, `kg_trace_requirement_coverage` currently only checks `implements` for coverage status and treats `supports` as informational—adding an optional `require_tests` flag or a dedicated `verifies` relation in v2 would let agents enforce both implementation and test coverage gates.


---

## v2 Verification Summary

Following the v2 upgrade (`kg-mcp==0.2.0`), [self_audit_graph.json](file:///home/huzaifayaqob/Desktop/Projects/kg-mcp/self_audit_graph.json) was cleaned up and re-synchronized over the live stdio MCP server:

1. **Cleanup & Canonical Re-Sync:**
   - Removed the leftover synthetic `engine.py --[notifies]--> server.py` edge from v1 via `kg_remove_edge` and removed `14` legacy short-path file nodes (`models.py`, `engine.py`, `layers/*`, `tools/*`, etc.) via `kg_remove_node`.
   - Re-synced the entire repository graph in **one** transactional `kg_upsert_batch` call using canonical repo-root-relative POSIX file paths (including `tests/test_*.py --[part_of]--> tests`):

```json
{
  "ok": true,
  "nodes_created": 15,
  "nodes_updated": 21,
  "edges_created": 95,
  "edges_updated": 14
}
```

2. **Updated Stats & Test-Aware Coverage:**
   - `kg_graph_stats()`: `36` nodes (`file`: 19, `class`: 8, `requirement`: 5, `module`: 4), `109` edges (`depends_on`: 45, `part_of`: 33, `implements`: 17, `calls`: 10, `supports`: 4), `0` orphan nodes, `0` `notifies` edges.
   - `kg_trace_requirement_coverage("Req_KG_MCP", require_tests=True)`: `100.0%` coverage (`is_fully_covered: true`), `unimplemented_gaps: []`, `untested_gaps: []`.

3. **Hub-Safe Context Export (`kg_export_context("src/kg_mcp/engine.py", max_hops=2, exclude_relations=["part_of"], max_nodes=15)`):**

````markdown
# Context Subgraph: src/kg_mcp/engine.py (max_hops=2)
Relations: inherits_from, implements, depends_on, blocks, calls, notifies, causes, supports, supersedes, conflicts_with, related_to | Direction: both

## Nodes (15)
- `src/kg_mcp/engine.py` [file, hop=0]: LayeredKnowledgeGraph core graph algorithms, batch upsert, and hub-safe queries
- `Req_PerLayerAcyclicity` [requirement, hop=1]: Real-time per-layer cycle rejection while allowing cross-layer & cyclic loops
- `src/kg_mcp/__init__.py` [file, hop=1]: Public package exports
- `src/kg_mcp/models.py` [file, hop=1]: Pydantic Node/Edge/RelationSpec/LayerPack models, path normalizer, and exceptions
- `src/kg_mcp/registry.py` [file, hop=1]: LayerRegistry for toggling packs and inspecting schema
- `src/kg_mcp/server.py` [file, hop=1]: MCPServer stdio entry point and CLI/env configuration
- `src/kg_mcp/storage.py` [file, hop=1]: GraphStorage atomic JSON load, save, and snapshotting
- `src/kg_mcp/tools/__init__.py` [file, hop=1]: Shared ToolContext, MCPServer alias, and format_error
- `src/kg_mcp/tools/analysis_tools.py` [file, hop=1]: Topological sort, ancestry, blast radius, and stats MCP tools
- `src/kg_mcp/tools/context_tools.py` [file, hop=1]: Test-aware requirement coverage and hub-safe LLM context export MCP tools
- `src/kg_mcp/tools/crud_tools.py` [file, hop=1]: CRUD, batch upsert, inspection, update, search, and schema MCP tools
- `tests/test_engine.py` [file, hop=1]: Unit tests for cycle prevention, batch upserts, normalization, and queries
- `tests/test_storage.py` [file, hop=1]: Unit tests for atomic persistence and snapshots
- `LayeredKnowledgeGraph` [class, hop=2]: Core engine with partitioned adjacency, batch transactions, and BFS/Kahn algorithms
- `src/kg_mcp/layers/__init__.py` [file, hop=2]: Registry of BUILTIN_PACKS

## Triples (48)
- src/kg_mcp/server.py --[calls]--> src/kg_mcp/engine.py
- src/kg_mcp/server.py --[calls]--> src/kg_mcp/storage.py
- src/kg_mcp/server.py --[calls]--> src/kg_mcp/tools/analysis_tools.py
- src/kg_mcp/server.py --[calls]--> src/kg_mcp/tools/context_tools.py
- src/kg_mcp/server.py --[calls]--> src/kg_mcp/tools/crud_tools.py
- src/kg_mcp/storage.py --[calls]--> src/kg_mcp/engine.py
- src/kg_mcp/tools/analysis_tools.py --[calls]--> src/kg_mcp/engine.py
- src/kg_mcp/tools/context_tools.py --[calls]--> src/kg_mcp/engine.py
- src/kg_mcp/tools/crud_tools.py --[calls]--> src/kg_mcp/engine.py
- src/kg_mcp/tools/crud_tools.py --[calls]--> src/kg_mcp/storage.py
- src/kg_mcp/__init__.py --[depends_on]--> src/kg_mcp/engine.py
- src/kg_mcp/__init__.py --[depends_on]--> src/kg_mcp/models.py
- src/kg_mcp/__init__.py --[depends_on]--> src/kg_mcp/registry.py
- src/kg_mcp/__init__.py --[depends_on]--> src/kg_mcp/storage.py
- src/kg_mcp/engine.py --[depends_on]--> src/kg_mcp/models.py
- src/kg_mcp/engine.py --[depends_on]--> src/kg_mcp/registry.py
- src/kg_mcp/layers/__init__.py --[depends_on]--> src/kg_mcp/models.py
- src/kg_mcp/registry.py --[depends_on]--> src/kg_mcp/layers/__init__.py
- src/kg_mcp/registry.py --[depends_on]--> src/kg_mcp/models.py
- src/kg_mcp/server.py --[depends_on]--> src/kg_mcp/engine.py
- src/kg_mcp/server.py --[depends_on]--> src/kg_mcp/registry.py
- src/kg_mcp/server.py --[depends_on]--> src/kg_mcp/storage.py
- src/kg_mcp/server.py --[depends_on]--> src/kg_mcp/tools/__init__.py
- src/kg_mcp/server.py --[depends_on]--> src/kg_mcp/tools/analysis_tools.py
- src/kg_mcp/server.py --[depends_on]--> src/kg_mcp/tools/context_tools.py
- src/kg_mcp/server.py --[depends_on]--> src/kg_mcp/tools/crud_tools.py
- src/kg_mcp/storage.py --[depends_on]--> src/kg_mcp/engine.py
- src/kg_mcp/storage.py --[depends_on]--> src/kg_mcp/models.py
- src/kg_mcp/tools/__init__.py --[depends_on]--> src/kg_mcp/engine.py
- src/kg_mcp/tools/__init__.py --[depends_on]--> src/kg_mcp/models.py
- src/kg_mcp/tools/__init__.py --[depends_on]--> src/kg_mcp/storage.py
- src/kg_mcp/tools/analysis_tools.py --[depends_on]--> src/kg_mcp/models.py
- src/kg_mcp/tools/analysis_tools.py --[depends_on]--> src/kg_mcp/tools/__init__.py
- src/kg_mcp/tools/context_tools.py --[depends_on]--> src/kg_mcp/models.py
- src/kg_mcp/tools/context_tools.py --[depends_on]--> src/kg_mcp/tools/__init__.py
- src/kg_mcp/tools/crud_tools.py --[depends_on]--> src/kg_mcp/models.py
- src/kg_mcp/tools/crud_tools.py --[depends_on]--> src/kg_mcp/tools/__init__.py
- tests/test_engine.py --[depends_on]--> src/kg_mcp/engine.py
- tests/test_engine.py --[depends_on]--> src/kg_mcp/models.py
- tests/test_engine.py --[depends_on]--> src/kg_mcp/registry.py
- tests/test_storage.py --[depends_on]--> src/kg_mcp/engine.py
- tests/test_storage.py --[depends_on]--> src/kg_mcp/models.py
- tests/test_storage.py --[depends_on]--> src/kg_mcp/registry.py
- tests/test_storage.py --[depends_on]--> src/kg_mcp/storage.py
- LayeredKnowledgeGraph --[implements]--> Req_PerLayerAcyclicity
- src/kg_mcp/engine.py --[implements]--> Req_PerLayerAcyclicity
- src/kg_mcp/models.py --[implements]--> Req_PerLayerAcyclicity
- tests/test_engine.py --[supports]--> Req_PerLayerAcyclicity

Truncated at max_nodes=15 (additional nodes omitted)
````


---

## v0.2.1 AST Sync Verification

Following the `v0.2.1` Python AST Auto-Syncer upgrade, the test suite and live stdio dogfooding gate were executed against [self_audit_graph.json](file:///home/huzaifayaqob/Desktop/Projects/kg-mcp/self_audit_graph.json):

1. **Automated Test Suite (`.venv/bin/pytest -v`):**
   - **50 passed** (`0` failed, `0` skipped) across [test_ast_sync.py](file:///home/huzaifayaqob/Desktop/Projects/kg-mcp/tests/test_ast_sync.py), [test_engine.py](file:///home/huzaifayaqob/Desktop/Projects/kg-mcp/tests/test_engine.py), [test_layers.py](file:///home/huzaifayaqob/Desktop/Projects/kg-mcp/tests/test_layers.py), [test_storage.py](file:///home/huzaifayaqob/Desktop/Projects/kg-mcp/tests/test_storage.py), and [test_mcp_tools.py](file:///home/huzaifayaqob/Desktop/Projects/kg-mcp/tests/test_mcp_tools.py).

2. **Live `kg_sync_python_ast` Output on `kg-mcp` (`root_dir="."`, `prune=False`, `dry_run=False`):**

```json
{
  "ok": true,
  "dry_run": false,
  "files_scanned": 22,
  "nodes_created": 13,
  "nodes_updated": 31,
  "edges_created": 32,
  "edges_updated": 74,
  "nodes_pruned": 0,
  "edges_pruned": 0,
  "warnings": []
}
```

3. **Post-Sync Requirement Coverage & Graph Integrity:**
   - `kg_trace_requirement_coverage("Req_KG_MCP", require_tests=True)` confirmed all manually authored requirements, `implements`, and `supports` edges survived untouched: `coverage_percent: 100.0`, `is_fully_covered: true`, `unimplemented_gaps: []`, `untested_gaps: []`, `uncovered_gaps: []`.
   - `kg_graph_stats()` post-sync: `49` total nodes (`file`: 22, `class`: 18, `requirement`: 5, `module`: 4), `141` total edges (`depends_on`: 59, `part_of`: 46, `implements`: 17, `calls`: 10, `inherits_from`: 5, `supports`: 4), `0` orphan nodes.


---

## v0.2.1 Post-Upgrade Verification Pass

A live post-upgrade verification pass was executed against `python -m kg_mcp.server --db-path self_audit_graph.json --strict-types` after fixing non-empty description preservation in [ast_sync.py](file:///home/huzaifayaqob/Desktop/Projects/kg-mcp/src/kg_mcp/ast_sync.py):

1. **Description Preservation Fix & Regression Test:**
   - **Finding:** `sync_python_project` previously overwrote existing non-empty agent-authored node descriptions with module/class docstrings or fallback placeholders.
   - **Fix:** Updated `sync_python_project` in [ast_sync.py](file:///home/huzaifayaqob/Desktop/Projects/kg-mcp/src/kg_mcp/ast_sync.py) to omit `"description"` from node upsert payloads whenever an existing node already has a non-empty description, filling descriptions only for newly created or blank-description nodes.
   - **Regression Test:** Added `test_sync_preserves_existing_non_empty_descriptions` in [test_ast_sync.py](file:///home/huzaifayaqob/Desktop/Projects/kg-mcp/tests/test_ast_sync.py) (all **51** `pytest -v` tests pass).
   - **Verified Descriptions via `kg_get_node`:**
     - `src/kg_mcp/engine.py`: `"LayeredKnowledgeGraph core graph algorithms, batch upsert, and hub-safe queries"`
     - `LayeredKnowledgeGraph`: `"Core engine with partitioned adjacency, batch transactions, and BFS/Kahn algorithms"`

2. **`prune=True` Idempotency Check (`kg_sync_python_ast(root_dir=".", prune=True, dry_run=False)`):**

```json
{
  "ok": true,
  "dry_run": false,
  "files_scanned": 22,
  "nodes_created": 0,
  "nodes_updated": 44,
  "edges_created": 0,
  "edges_updated": 106,
  "nodes_pruned": 0,
  "edges_pruned": 0,
  "warnings": []
}
```

All `5` existing `requirement` nodes, `17` `implements` edges, `4` `supports` edges, and `10` `calls` edges remained intact (`49` nodes, `141` edges, `0` orphans).

3. **Registered `Req_ASTAutoSync` (`kg_upsert_batch`) & Final `prune=True` Pass:**
   - `kg_upsert_batch` result: `{"ok": true, "nodes_created": 1, "nodes_updated": 0, "edges_created": 5, "edges_updated": 0}` (`Req_ASTAutoSync --[part_of]--> Req_KG_MCP`, `src/kg_mcp/ast_sync.py`, `src/kg_mcp/tools/sync_tools.py`, `ScanResult --[implements]--> Req_ASTAutoSync`, and `tests/test_ast_sync.py --[supports]--> Req_ASTAutoSync`).
   - Final `kg_sync_python_ast(root_dir=".", prune=True, dry_run=False)`: `nodes_created: 0`, `edges_created: 0`, `nodes_pruned: 0`, `edges_pruned: 0`, `warnings: []`.

4. **Raw `kg_trace_requirement_coverage("Req_KG_MCP", require_tests=True)` Output:**

```json
{
  "ok": true,
  "root_requirement": "Req_KG_MCP",
  "require_tests": true,
  "total_requirements_in_tree": 6,
  "leaf_requirements": [
    "Req_ASTAutoSync",
    "Req_AtomicPersistence",
    "Req_MCPToolSurface",
    "Req_ModularLayers",
    "Req_PerLayerAcyclicity"
  ],
  "covered_requirements": [
    "Req_ASTAutoSync",
    "Req_AtomicPersistence",
    "Req_MCPToolSurface",
    "Req_ModularLayers",
    "Req_PerLayerAcyclicity"
  ],
  "uncovered_gaps": [],
  "unimplemented_gaps": [],
  "untested_gaps": [],
  "coverage_percent": 100.0,
  "is_fully_covered": true,
  "requirements": [
    {
      "id": "Req_KG_MCP",
      "description": "Build modular local-first layered knowledge graph MCP server",
      "sub_requirements": [
        "Req_ASTAutoSync",
        "Req_AtomicPersistence",
        "Req_MCPToolSurface",
        "Req_ModularLayers",
        "Req_PerLayerAcyclicity"
      ],
      "implemented_by": [],
      "supported_by": [],
      "has_implementation": false,
      "has_tests": false,
      "is_leaf": false,
      "covered": true
    },
    {
      "id": "Req_ASTAutoSync",
      "description": "Deterministic Python AST auto-syncer with non-destructive hybrid pruning",
      "sub_requirements": [],
      "implemented_by": [
        "ScanResult",
        "src/kg_mcp/ast_sync.py",
        "src/kg_mcp/tools/sync_tools.py"
      ],
      "supported_by": [
        "tests/test_ast_sync.py"
      ],
      "has_implementation": true,
      "has_tests": true,
      "is_leaf": true,
      "covered": true
    },
    {
      "id": "Req_AtomicPersistence",
      "description": "Atomic JSON persistence with auto-load and auto-save",
      "sub_requirements": [],
      "implemented_by": [
        "GraphStorage",
        "src/kg_mcp/storage.py"
      ],
      "supported_by": [
        "tests/test_storage.py"
      ],
      "has_implementation": true,
      "has_tests": true,
      "is_leaf": true,
      "covered": true
    },
    {
      "id": "Req_MCPToolSurface",
      "description": "Modular MCPServer/FastMCP stdio tools with actionable errors, batch upserts, and hub-safe context export",
      "sub_requirements": [],
      "implemented_by": [
        "src/kg_mcp/server.py",
        "src/kg_mcp/tools/__init__.py",
        "src/kg_mcp/tools/analysis_tools.py",
        "src/kg_mcp/tools/context_tools.py",
        "src/kg_mcp/tools/crud_tools.py"
      ],
      "supported_by": [
        "tests/test_mcp_tools.py"
      ],
      "has_implementation": true,
      "has_tests": true,
      "is_leaf": true,
      "covered": true
    },
    {
      "id": "Req_ModularLayers",
      "description": "Pluggable layer packs selectable via CLI/env",
      "sub_requirements": [],
      "implemented_by": [
        "LayerRegistry",
        "src/kg_mcp/layers/__init__.py",
        "src/kg_mcp/layers/associative.py",
        "src/kg_mcp/layers/dependency.py",
        "src/kg_mcp/layers/reasoning.py",
        "src/kg_mcp/layers/structural.py",
        "src/kg_mcp/registry.py"
      ],
      "supported_by": [
        "tests/test_layers.py"
      ],
      "has_implementation": true,
      "has_tests": true,
      "is_leaf": true,
      "covered": true
    },
    {
      "id": "Req_PerLayerAcyclicity",
      "description": "Real-time per-layer cycle rejection while allowing cross-layer & cyclic loops",
      "sub_requirements": [],
      "implemented_by": [
        "LayeredKnowledgeGraph",
        "src/kg_mcp/engine.py",
        "src/kg_mcp/models.py"
      ],
      "supported_by": [
        "tests/test_engine.py"
      ],
      "has_implementation": true,
      "has_tests": true,
      "is_leaf": true,
      "covered": true
    }
  ]
}
```

5. **Raw `kg_graph_stats()` Output:**

```json
{
  "ok": true,
  "total_nodes": 50,
  "total_edges": 146,
  "nodes_by_type": {
    "class": 18,
    "requirement": 6,
    "module": 4,
    "file": 22
  },
  "edges_by_relation": {
    "calls": 10,
    "depends_on": 59,
    "implements": 20,
    "inherits_from": 5,
    "part_of": 47,
    "supports": 5
  },
  "orphan_nodes": [],
  "active_packs": [
    "structural",
    "dependency",
    "reasoning",
    "associative"
  ],
  "active_relations": [
    "part_of",
    "inherits_from",
    "implements",
    "depends_on",
    "blocks",
    "calls",
    "notifies",
    "causes",
    "supports",
    "supersedes",
    "conflicts_with",
    "related_to"
  ]
}
```


---

## v0.2.2 Hardening Verification

Following the `v0.2.2` hardening release (always-canonical `<file_path>:<ClassName>` class IDs, legacy bare-class migration, pre-clone no-op diffing, and dense-topology stress testing), all checks passed against [self_audit_graph.json](file:///home/huzaifayaqob/Desktop/Projects/kg-mcp/self_audit_graph.json):

1. **Automated Test Suite (`.venv/bin/pytest -v`):**
   - **59 passed** (`0` failed, `0` skipped), including new tests for canonical class ID normalization, collision-proof stable class IDs, legacy bare-class migration, zero-clone warm no-op (`0` `clone()` / `0` `save()` calls), partial-edit precision (`nodes_created: 1`, `nodes_updated: 0`), and `100`-file dense hub/diamond topologies.

2. **Pass 1 — Live Migration (`kg_sync_python_ast(root_dir=".", prune=True, dry_run=False)`):**
   Migrated all `18` legacy bare class nodes to `<file_path>:<ClassName>` while preserving curated descriptions and `implements` links (`src/kg_mcp/engine.py:LayeredKnowledgeGraph --[implements]--> Req_PerLayerAcyclicity`, `src/kg_mcp/ast_sync.py:ScanResult --[implements]--> Req_ASTAutoSync`, etc.):

```json
{
  "ok": true,
  "dry_run": false,
  "changed": true,
  "files_scanned": 22,
  "nodes_created": 18,
  "nodes_updated": 0,
  "edges_created": 23,
  "edges_updated": 0,
  "nodes_pruned": 0,
  "edges_pruned": 0,
  "warnings": []
}
```

3. **Pass 2 — Warm No-Op (`kg_sync_python_ast(root_dir=".", prune=True, dry_run=False)`):**

```json
{
  "ok": true,
  "dry_run": false,
  "changed": false,
  "files_scanned": 22,
  "nodes_created": 0,
  "nodes_updated": 0,
  "edges_created": 0,
  "edges_updated": 0,
  "nodes_pruned": 0,
  "edges_pruned": 0,
  "warnings": []
}
```

4. **Post-Migration Coverage & Graph Integrity:**
   - `kg_trace_requirement_coverage("Req_KG_MCP", require_tests=True)`: `100.0%` coverage (`is_fully_covered: true`, `unimplemented_gaps: []`, `untested_gaps: []`, all `5` leaf requirements covered).
   - `kg_graph_stats()`: `50` nodes (`file`: 22, `class`: 18, `requirement`: 6, `module`: 4), `146` edges (`depends_on`: 59, `part_of`: 47, `implements`: 20, `calls`: 10, `inherits_from`: 5, `supports`: 5), `0` orphan nodes.

5. **Cold vs. Warm No-Op Benchmarks (Pre-Clone Diffing Verification):**

| Workload | Files | Nodes / Edges | Cold Sync | Warm No-Op Sync | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| Linear Monorepo (`50`) | `50` | `100` / `185` | `23.17 ms` | **`13.95 ms`** | `1.66x` |
| Linear Monorepo (`200`) | `200` | `400` / `755` | `59.76 ms` | **`22.68 ms`** | `2.64x` |
| Linear Monorepo (`500`) | `500` | `1,000` / `1,895` | `117.22 ms` | **`80.76 ms`** | `1.45x` |
| Dense Hub & Diamond (`100`) | `100` | `201` / `733` | `29.65 ms` | **`12.97 ms`** | `2.29x` |


---

## v0.2.3 Telemetry Verification

Following the `v0.2.3` upgrade (opt-in stdio-safe JSONL tool-call telemetry via [src/kg_mcp/telemetry.py](file:///home/huzaifayaqob/Desktop/Projects/kg-mcp/src/kg_mcp/telemetry.py) and centralized `@instrument_tool` wrapping across all 17 MCP tools), all verification gates passed against [self_audit_graph.json](file:///home/huzaifayaqob/Desktop/Projects/kg-mcp/self_audit_graph.json):

1. **Automated Test Suite (`.venv/bin/pytest -v`):**
   - **66 passed** (`0` failed, `0` skipped), including 7 new telemetry tests in [tests/test_telemetry.py](file:///home/huzaifayaqob/Desktop/Projects/kg-mcp/tests/test_telemetry.py) covering disabled-by-default behavior, JSONL schema & summary metrics, verbose vs. default privacy truncation (`<= 256` chars), `RotatingFileHandler` rollover without corruption, fail-open I/O resilience, live stdio framing safety, and summary CLI accuracy.

2. **Live Stdio Session & CLI Summary (`python -m kg_mcp.telemetry --log-path /tmp/kg_v023_verify.jsonl`):**
   Executed a 4-call live stdio session (`kg_sync_python_ast`, `kg_graph_stats`, `kg_export_context`, and 1 intentional `CycleDetectedError` via `kg_add_edge(source="src/kg_mcp/models.py", target="src/kg_mcp/server.py", relation="depends_on")`):

```json
{
  "log_path": "/tmp/kg_v023_verify.jsonl",
  "total_calls": 4,
  "sessions_count": 1,
  "ok_calls": 3,
  "error_calls": 1,
  "error_rate_percent": 25.0,
  "total_response_chars": 6797,
  "total_response_tokens_char4": 1699,
  "errors_by_type": {
    "CycleDetectedError": 1
  },
  "per_tool": {
    "kg_add_edge": {
      "calls": 1,
      "errors": 1,
      "avg_ms": 0.08,
      "p95_ms": 0.08,
      "avg_response_chars": 427.0
    },
    "kg_export_context": {
      "calls": 1,
      "errors": 0,
      "avg_ms": 0.35,
      "p95_ms": 0.35,
      "avg_response_chars": 5649.0
    },
    "kg_graph_stats": {
      "calls": 1,
      "errors": 0,
      "avg_ms": 0.35,
      "p95_ms": 0.35,
      "avg_response_chars": 519.0
    },
    "kg_sync_python_ast": {
      "calls": 1,
      "errors": 0,
      "avg_ms": 133.55,
      "p95_ms": 133.55,
      "avg_response_chars": 202.0
    }
  },
  "malformed_lines": 0
}
```

3. **`Req_ToolTelemetry` Coverage & Graph Integrity:**
   - Registered `Req_ToolTelemetry` (`part_of` `Req_KG_MCP`), wired `implements` from `src/kg_mcp/telemetry.py` and `src/kg_mcp/telemetry.py:TelemetryLogger`, and wired `supports` from `tests/test_telemetry.py`.
   - Final `kg_sync_python_ast(root_dir=".", prune=True, dry_run=False)`: `changed: false`, `nodes_created: 0`, `nodes_pruned: 0`, `edges_pruned: 0`, `warnings: []`.
   - `kg_trace_requirement_coverage("Req_KG_MCP", require_tests=True)`: **`100.0%`** coverage across all `6` leaf requirements (`is_fully_covered: true`, `unimplemented_gaps: []`, `untested_gaps: []`).
   - `kg_graph_stats()`: `55` nodes (`file`: 24, `class`: 20, `requirement`: 7, `module`: 4), `159` edges (`depends_on`: 64, `part_of`: 52, `implements`: 22, `calls`: 10, `supports`: 6, `inherits_from`: 5), `0` orphan nodes.

