# `kg-mcp` v0.2.3 Baseline Benchmark Report (Tier 1 & Tier 2)

- **kg-mcp Version:** `0.2.3` (frozen)
- **Generated:** `2026-12-06T12:14:01.090076+00:00`
- **Tier 1 Dataset:** 359 co-change queries across 90 commits (30 commits/repo)
- **Tier 2 Subagent Model:** `gemini-4-hydrogen-medium` (isolated fresh-context `kg-bench` via `agy -p`, `PreToolUse` MCP-only guard, server-side `kg_mcp.telemetry`)
- **Unified Machine-Readable Artifact:** [`benchmarks/results/v023_baseline.json`](benchmarks/results/v023_baseline.json)

---

## 1. Manifest & Deterministic AST Ingestion Summary

| Repo | Pinned SHA | Scope | Files | Nodes (module/file/class) | Edges (part_of/depends_on/inherits_from) | Cold Sync (ms) | Warm No-Op (ms) | Warm Changed | Cycle Warnings |
| :--- | :--- | :--- | ---: | :--- | :--- | ---: | ---: | :---: | ---: |
| `fastapi` | `0124309edd` | `fastapi/` | 54 | 183 (7/54/122) | 362 (182/122/58) | 2883.99 | 335.84 | `False` | 6 |
| `rich` | `3a109ccdff` | `rich/` | 100 | 275 (2/100/173) | 693 (274/346/73) | 6418.46 | 1260.44 | `False` | 61 |
| `pytest` | `26a3e489cd` | `src/_pytest/` | 78 | 329 (7/78/244) | 780 (328/376/76) | 7758.17 | 872.36 | `False` | 15 |

### Real-World Circular Import Warnings (`CycleDetectedError` Caught & Skipped)

All 3 repositories completed cold ingestion with **0 crashes** and verified **`changed == False`** on immediate warm no-op sync:
- **`fastapi`:** 6 `cycle_skipped` warnings (e.g., `fastapi/_compat/v2.py -> fastapi/_compat/__init__.py`, `fastapi/params.py -> fastapi/_compat/__init__.py`, `fastapi/params.py -> fastapi/datastructures.py`).
- **`rich`:** 61 `cycle_skipped` warnings (e.g., `rich/console.py -> rich/_log_render.py`, `rich/console.py -> rich/_win32_console.py`, `rich/console.py -> rich/_windows.py`).
- **`pytest`:** 15 `cycle_skipped` warnings (e.g., `src/_pytest/config/__init__.py -> src/_pytest/assertion/__init__.py`, `src/_pytest/helpconfig.py -> src/_pytest/config/__init__.py`, `src/_pytest/mark/structures.py -> src/_pytest/fixtures.py`).

---

## 2. Tier 1 — Deterministic Retrieval Benchmark (`kg_export_context`)

Evaluated across **359 queries** (122 `fastapi`, 118 `rich`, 119 `pytest`) mined from the 30 most recent qualifying non-merge commits (3–8 `.py` files) per repository.

### Macro-Average Across All 3 Repositories

| Configuration | Recall@K | Precision@K | Hit@K | Hub Pollution Rate | Truncation Rate | Mean Tokens | P95 Latency (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `unfiltered_k15` | 0.524 | 0.172 | 0.840 | 0.005 | 0.997 | 955.9 | 0.60 |
| `no_part_of_k15` | 0.616 | 0.147 | 0.866 | 0.062 | 0.972 | 1016.4 | 0.46 |
| `no_part_of_k25` | 0.756 | 0.113 | 0.935 | 0.110 | 0.876 | 1876.6 | 0.56 |
| `outgoing_k15` | 0.321 | 0.100 | 0.626 | 0.126 | 0.581 | 693.7 | 0.43 |

### Per-Repository Breakdown

| Repo | Config | Queries | Recall@K | Precision@K | Hit@K | Hub Pollution | Truncation | Mean Tokens | P95 (ms) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `fastapi` | `unfiltered_k15` | 122 | 0.713 | 0.249 | 0.951 | 0.014 | 1.000 | 943.3 | 0.32 |
| `fastapi` | `no_part_of_k15` | 122 | 0.822 | 0.203 | 0.951 | 0.085 | 0.959 | 1021.8 | 0.26 |
| `fastapi` | `no_part_of_k25` | 122 | 0.951 | 0.153 | 1.000 | 0.105 | 0.770 | 1753.9 | 0.33 |
| `fastapi` | `outgoing_k15` | 122 | 0.369 | 0.150 | 0.672 | 0.113 | 0.443 | 565.9 | 0.44 |
| `rich` | `unfiltered_k15` | 118 | 0.375 | 0.111 | 0.771 | 0.000 | 1.000 | 761.3 | 0.70 |
| `rich` | `no_part_of_k15` | 118 | 0.480 | 0.111 | 0.831 | 0.045 | 0.966 | 762.4 | 0.56 |
| `rich` | `no_part_of_k25` | 118 | 0.582 | 0.082 | 0.864 | 0.119 | 0.966 | 1400.6 | 0.71 |
| `rich` | `outgoing_k15` | 118 | 0.271 | 0.073 | 0.551 | 0.158 | 0.568 | 539.6 | 0.38 |
| `pytest` | `unfiltered_k15` | 119 | 0.483 | 0.156 | 0.798 | 0.002 | 0.992 | 1163.1 | 0.77 |
| `pytest` | `no_part_of_k15` | 119 | 0.545 | 0.128 | 0.815 | 0.057 | 0.992 | 1265.0 | 0.56 |
| `pytest` | `no_part_of_k25` | 119 | 0.736 | 0.105 | 0.941 | 0.106 | 0.891 | 2475.4 | 0.63 |
| `pytest` | `outgoing_k15` | 119 | 0.322 | 0.078 | 0.655 | 0.108 | 0.731 | 975.6 | 0.46 |

---

## 3. Tier 2 — Agentic Navigation Benchmark (`gemini-4-hydrogen-medium` Subagents)

Each of the **18 tasks** (6 archetypes × 3 repositories) was executed by a fresh, isolated `gemini-4-hydrogen-medium` subagent in `/tmp/kg_bench_sandbox/<task_id>/` with `PreToolUse` hook enforcement allowing **only** `kg-mcp` MCP tools (`0` non-MCP tool leaks across all 18 runs). All call counts, latencies, errors, and token counts come directly from `kg_mcp.telemetry` JSONL logs.

### Overall & Per-Repository Summary

| Scope | Tasks | Exact-Match Acc | Mean F1 | Total Calls | Mean Calls/Task | Error Rate | Total Payload Tokens | Mean Tokens/Task |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Overall** | 18 | **1.000** | **1.000** | 99 | 5.50 | 0.00% | 29177 | 1620.9 |
| `fastapi` | 6 | 1.000 | 1.000 | 32 | 5.33 | 0.00% | 8533 | 1422.2 |
| `rich` | 6 | 1.000 | 1.000 | 33 | 5.50 | 0.00% | 9745 | 1624.2 |
| `pytest` | 6 | 1.000 | 1.000 | 34 | 5.67 | 0.00% | 10899 | 1816.5 |

### Per-Archetype Breakdown (`T1`–`T6`)

| Archetype | Pattern | Tasks | Exact-Match | Mean F1 | Mean Calls | Error Rate | Total Tokens | Mean Tokens |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **T1** | Blast Radius | 3 | 1.000 | 1.000 | 3.33 | 0.00% | 5987 | 1995.7 |
| **T2** | Inheritance Tree | 3 | 1.000 | 1.000 | 5.67 | 0.00% | 2461 | 820.3 |
| **T3** | Dependency Chain | 3 | 1.000 | 1.000 | 6.00 | 0.00% | 7569 | 2523.0 |
| **T4** | Hub Identification | 3 | 1.000 | 1.000 | 1.33 | 0.00% | 4226 | 1408.7 |
| **T5** | Topological Order | 3 | 1.000 | 1.000 | 5.33 | 0.00% | 5099 | 1699.7 |
| **T6** | Cross-Cutting Search | 3 | 1.000 | 1.000 | 11.33 | 0.00% | 3835 | 1278.3 |

### Aggregate Per-Tool Telemetry Breakdown

| MCP Tool | Calls | Errors | Avg Latency (ms) | Total Payload Tokens | Avg Tokens/Call |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `kg_get_node` | 68 | 0 | 0.20 | 17620 | 259.1 |
| `kg_get_descendants` | 10 | 0 | 0.04 | 2579 | 257.9 |
| `kg_search_nodes` | 7 | 0 | 0.28 | 2266 | 323.8 |
| `kg_get_ancestors` | 6 | 0 | 0.03 | 922 | 153.7 |
| `kg_analyze_blast_radius` | 3 | 0 | 0.10 | 4005 | 1335.0 |
| `kg_topological_sort` | 3 | 0 | 0.18 | 1553 | 517.8 |
| `kg_graph_stats` | 2 | 0 | 0.33 | 230 | 115.1 |

### Per-Task Telemetry & Grading Detail

| Task ID | Repo | Archetype | Exact-Match | F1 | Calls | Errors | Payload Tokens | Duration (s) | Non-MCP Leaks |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `fastapi_T1` | `fastapi` | T1 (Blast Radius) | 1 | 1.000 | 3 | 0 | 1973 | 25.76 | 0 |
| `fastapi_T2` | `fastapi` | T2 (Inheritance Tree) | 1 | 1.000 | 3 | 0 | 455 | 38.85 | 0 |
| `fastapi_T3` | `fastapi` | T3 (Dependency Chain) | 1 | 1.000 | 7 | 0 | 2324 | 26.86 | 0 |
| `fastapi_T4` | `fastapi` | T4 (Hub Identification) | 1 | 1.000 | 1 | 0 | 705 | 19.27 | 0 |
| `fastapi_T5` | `fastapi` | T5 (Topological Order) | 1 | 1.000 | 7 | 0 | 1761 | 23.86 | 0 |
| `fastapi_T6` | `fastapi` | T6 (Cross-Cutting Search) | 1 | 1.000 | 11 | 0 | 1315 | 33.01 | 0 |
| `rich_T1` | `rich` | T1 (Blast Radius) | 1 | 1.000 | 3 | 0 | 1430 | 25.16 | 0 |
| `rich_T2` | `rich` | T2 (Inheritance Tree) | 1 | 1.000 | 3 | 0 | 558 | 34.81 | 0 |
| `rich_T3` | `rich` | T3 (Dependency Chain) | 1 | 1.000 | 7 | 0 | 2561 | 25.40 | 0 |
| `rich_T4` | `rich` | T4 (Hub Identification) | 1 | 1.000 | 2 | 0 | 2236 | 28.31 | 0 |
| `rich_T5` | `rich` | T5 (Topological Order) | 1 | 1.000 | 4 | 0 | 1442 | 24.10 | 0 |
| `rich_T6` | `rich` | T6 (Cross-Cutting Search) | 1 | 1.000 | 14 | 0 | 1518 | 32.71 | 0 |
| `pytest_T1` | `pytest` | T1 (Blast Radius) | 1 | 1.000 | 4 | 0 | 2584 | 27.66 | 0 |
| `pytest_T2` | `pytest` | T2 (Inheritance Tree) | 1 | 1.000 | 11 | 0 | 1448 | 33.16 | 0 |
| `pytest_T3` | `pytest` | T3 (Dependency Chain) | 1 | 1.000 | 4 | 0 | 2684 | 19.16 | 0 |
| `pytest_T4` | `pytest` | T4 (Hub Identification) | 1 | 1.000 | 1 | 0 | 1285 | 25.20 | 0 |
| `pytest_T5` | `pytest` | T5 (Topological Order) | 1 | 1.000 | 5 | 0 | 1896 | 20.94 | 0 |
| `pytest_T6` | `pytest` | T6 (Cross-Cutting Search) | 1 | 1.000 | 9 | 0 | 1002 | 31.56 | 0 |

---

## 4. Failure & Bottleneck Diagnosis (Data-Driven Input for `v3`)

### 4.1 Top 5 Hub Files Causing Hop-2 Pollution in Tier 1 (`no_part_of_k25`)

Unweighted BFS in `kg_export_context` expands every neighbor uniformly at hop 1 and hop 2. High-degree hub files occupy hop-2 slots even when unrelated to the co-change commit:

| Rank | Repo | Hub File | `depends_on` Degree | Unrelated Hop-2 Appearances (`no_part_of_k25`) |
| ---: | :--- | :--- | ---: | ---: |
| 1 | `fastapi` | `fastapi/applications.py` | 16 | 48 |
| 2 | `rich` | `rich/table.py` | 28 | 35 |
| 3 | `fastapi` | `fastapi/openapi/utils.py` | 15 | 34 |
| 4 | `pytest` | `src/_pytest/compat.py` | 22 | 32 |
| 5 | `rich` | `rich/panel.py` | 16 | 31 |

Key Tier 1 observations:
- **Truncation dominates `k=15`:** `unfiltered_k15` hits `max_nodes=15` on **99.7%** of queries because `part_of` pulls in parent modules and sibling classes, capping Recall@15 at **0.524**.
- **Excluding `part_of` helps Recall but spikes Hub Pollution:** Moving from `unfiltered_k15` to `no_part_of_k25` lifts Recall from **0.524** to **0.756** (Hit@K **0.935**), but Hub Pollution rises **22×** from **0.005** to **0.110** and Precision drops to **0.113** (1,876.6 tokens/query).

### 4.2 Tier 2 Tool-Call & Token Bottlenecks (`kg_mcp.telemetry`)

Although `gemini-4-hydrogen-medium` achieved **100% Exact-Match (18/18)**, `kg_get_node` accounted for **68 of 99 total tool calls (68.7%)** and **17,620 of 29,177 payload tokens (60.4%)**:
- **T6 (Cross-Cutting Search) — Highest Call Fan-Out (11.33 calls/task):** `kg_search_nodes` returns node IDs and descriptions without parent `part_of` context, forcing Hydrogen 4 to issue individual `kg_get_node` calls for every matched class (up to 14 calls on `rich_T6`).
- **T3 (Dependency Chain) — Highest Token Burn (7569 tokens total, 2523.0/task):** Without `kg_find_path`, Hydrogen 4 had to perform manual multi-hop BFS via `kg_get_node` and `kg_get_descendants` (6.00 calls/task).
- **T5 (Topological Order) — Over-Broad Graph Dumps (5099 tokens, 5.33 calls/task):** `kg_topological_sort` returns the entire graph's ordering rather than a scoped subgraph/subset, leading to large payloads and follow-up `kg_get_node` checks.
- **T4 (Hub Identification) — Verbose Edge Arrays (1408.7 tokens/task in 1.33 calls):** `kg_get_node` on `rich/console.py` and `src/_pytest/config/__init__.py` dumps every raw edge object without compact degree summaries.

### 4.3 Quantified `v3` Ablation Targets

1. **Tier 1 (`no_part_of_k15` / `no_part_of_k25` with Hub Dampening + Weighted Multi-Path Scoring):**
   - Cut `no_part_of_k25` Hub Pollution Rate by **>= 40%** (from `0.110` to `<= 0.066`) while maintaining or improving Recall@25 (`>= 0.756`) and improving Precision@25 (`> 0.113`).
   - Improve `no_part_of_k15` Recall@15 (`> 0.616`) and Precision@15 (`> 0.147`) at lower or equal token budget (`<= 1,016` tokens).
2. **Tier 2 (`kg_find_path` + Compact Search/Node Summaries):**
   - Maintain **100% Exact-Match (18/18)** while reducing **T3** mean tool calls from `6.00` to `<= 2.00` and payload tokens by **>= 65%** (from `2,523` to `<= 850` tokens/task).
   - Reduce overall Tier 2 mean tool calls from `5.50` to `<= 3.00` and total payload tokens from `29,177` to `<= 15,000`.
