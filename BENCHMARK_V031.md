# `kg-mcp` `v0.3.1` Benchmark Report

All tables are GENERATED from raw artifacts declared in `benchmarks/report_manifest.json`
(`python -m benchmarks.render_reports --write`; the pre-commit hook runs `--check`). Do not
edit them by hand.

## 1. Scope

- **Re-run for v0.3.1 (deterministic, offline):** Tier 1 retrieval on the frozen `v0.2.3`
  graphs (`benchmarks/results/v031_tier1.json`) and the cold/warm AST-sync benchmark, measured
  for both `v0.3.0` (`v030_sync_measured.json`) and `v0.3.1` (`v031_sync.json`) on the same
  machine, back to back, with `benchmarks/bench_sync.py`.
- **Not re-run:** Tier 2 (end-to-end agent tasks). It needs the external agent harness; the
  v0.3.1 changes do not alter any default tool output on the benchmark graphs (Tier 1 is
  identical). The Tier 2 tables below are the **v0.3.0** results, re-derived from the raw
  files with corrected units and attribution.
- **Tier 1 acceptance:** every non-latency metric of `v031_tier1.json` is identical to
  `v030_tier1.json`, including `mean_tokens` in every repository and configuration (no
  description on the benchmark graphs exceeds the new 200-character export limit, so the
  per-repo `mean_tokens` difference is 0.00 everywhere).
- **Latency:** the v0.3.1 export renders IDs as escaped code spans and descriptions as single
  lines (injection safety, M8) and serializes calls behind the graph lock. On this machine
  the `no_part_of_k25` P95 (mean of per-repo P95) went from 0.354 ms to about 0.63 ms; still
  well within the 1.50 ms latency target.

## 2. Tier 1 Retrieval (`359` queries, `no_part_of_k25` & `no_part_of_k15`)

<!-- BEGIN GENERATED: tier1_table -->
| Version / variant | Source | Recall@25 | P@25 | HubPoll | P95 ms (mean of per-repo P95) | R@15 | P@15 | HubPoll@15 | tokens@15 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v0.2.3 bfs baseline (frozen v0.2.3 graphs) | `v023_tier1.json` | 0.7562 | 0.1132 | 0.1100 | 0.559 | 0.6160 | 0.1473 | 0.0624 | 1016.39 |
| v0.2.4 dampened (frozen) | `v024.json` | 0.7648 | 0.1146 | 0.1310 | 0.718 | 0.6326 | 0.1509 | 0.0854 | 1034.53 |
| v0.2.5 multipath (frozen) | `v025.json` | 0.7712 | 0.1163 | 0.1622 | 0.966 | 0.6353 | 0.1516 | 0.1954 | 1101.39 |
| v0.2.6 multipath, focus=default (frozen) | `v026.json` | 0.7712 | 0.1163 | 0.1622 | 2.613 | 0.6353 | 0.1516 | 0.1954 | 1101.39 |
| v0.2.9-A affinity alpha=0.50 (frozen) | `v029_stepA_a050.json` | 0.7624 | 0.1140 | 0.1184 | 0.543 | 0.6389 | 0.1522 | 0.0734 | 1060.09 |
| v0.2.9-A affinity alpha=0.75 (frozen) | `v029_stepA_a075.json` | 0.7471 | 0.1113 | 0.0882 | 0.672 | 0.6282 | 0.1496 | 0.0359 | 1036.38 |
| v0.2.9-A affinity alpha=1.00 (frozen) | `v029_stepA_a100.json` | 0.7341 | 0.1091 | 0.0561 | 0.550 | 0.6281 | 0.1490 | 0.0204 | 1017.92 |
| v0.2.9-B bfs + cycle_fallback edges (graphs_v029) | `v029_stepB.json` (`bfs`) | 0.7701 | 0.1142 | 0.0977 | 0.437 | 0.6222 | 0.1478 | 0.0552 | 1108.15 |
| v0.2.9-B affinity alpha=1.00, cycle_fallback_weight=0.5 (graphs_v029; engine-only, not reachable through MCP) | `v029_stepB.json` (`affinity_a100_cf05`) | 0.7426 | 0.1095 | 0.0475 | 0.648 | 0.6270 | 0.1482 | 0.0216 | 1076.00 |
| v0.3.0 bfs release default (frozen) | `v030_tier1.json` | 0.7562 | 0.1132 | 0.1100 | 0.354 | 0.6160 | 0.1473 | 0.0624 | 1044.87 |
| v0.3.0 bfs release default (graphs_v029) | `v030_tier1_v029graphs.json` | 0.7701 | 0.1142 | 0.0977 | 0.394 | 0.6222 | 0.1478 | 0.0552 | 1108.15 |
| v0.3.1 bfs release default (frozen) | `v031_tier1.json` | 0.7562 | 0.1132 | 0.1100 | 0.633 | 0.6160 | 0.1473 | 0.0624 | 1044.87 |
| v0.3.2 bfs release default (frozen) | `v032_tier1.json` | 0.7562 | 0.1132 | 0.1100 | 0.178 | 0.6160 | 0.1473 | 0.0624 | 1044.87 |
<!-- END GENERATED: tier1_table -->

## 3. Gates

<!-- BEGIN GENERATED: gates -->
| Configuration | `hub_pollution_rate_k25` <= 0.066 | `mean_tokens_k15` <= 1016 | `precision_at_k15` > 0.147 | `precision_at_k25` >= 0.113 | `recall_at_k15` > 0.616 | `recall_at_k25` >= 0.756 | all_gates |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| v0.2.3 bfs baseline (frozen v0.2.3 graphs) | FAIL (0.1100) | FAIL (1016.39) | PASS (0.1473) | PASS (0.1132) | FAIL (0.6160) | PASS (0.7562) | FAIL |
| v0.2.4 dampened (frozen) | FAIL (0.1310) | FAIL (1034.53) | PASS (0.1509) | PASS (0.1146) | PASS (0.6326) | PASS (0.7648) | FAIL |
| v0.2.5 multipath (frozen) | FAIL (0.1622) | FAIL (1101.39) | PASS (0.1516) | PASS (0.1163) | PASS (0.6353) | PASS (0.7712) | FAIL |
| v0.2.6 multipath, focus=default (frozen) | FAIL (0.1622) | FAIL (1101.39) | PASS (0.1516) | PASS (0.1163) | PASS (0.6353) | PASS (0.7712) | FAIL |
| v0.2.9-A affinity alpha=0.50 (frozen) | FAIL (0.1184) | FAIL (1060.09) | PASS (0.1522) | PASS (0.1140) | PASS (0.6389) | PASS (0.7624) | FAIL |
| v0.2.9-A affinity alpha=0.75 (frozen) | FAIL (0.0882) | FAIL (1036.38) | PASS (0.1496) | FAIL (0.1113) | PASS (0.6282) | FAIL (0.7471) | FAIL |
| v0.2.9-A affinity alpha=1.00 (frozen) | PASS (0.0561) | FAIL (1017.92) | PASS (0.1490) | FAIL (0.1091) | PASS (0.6281) | FAIL (0.7341) | FAIL |
| v0.2.9-B bfs + cycle_fallback edges (graphs_v029) | FAIL (0.0977) | FAIL (1108.15) | PASS (0.1478) | PASS (0.1142) | PASS (0.6222) | PASS (0.7701) | FAIL |
| v0.2.9-B affinity alpha=1.00, cycle_fallback_weight=0.5 (graphs_v029; engine-only, not reachable through MCP) | PASS (0.0475) | FAIL (1076.00) | PASS (0.1482) | FAIL (0.1095) | PASS (0.6270) | FAIL (0.7426) | FAIL |
| v0.3.0 bfs release default (frozen) | FAIL (0.1100) | FAIL (1044.87) | PASS (0.1473) | PASS (0.1132) | FAIL (0.6160) | PASS (0.7562) | FAIL |
| v0.3.0 bfs release default (graphs_v029) | FAIL (0.0977) | FAIL (1108.15) | PASS (0.1478) | PASS (0.1142) | PASS (0.6222) | PASS (0.7701) | FAIL |
| v0.3.1 bfs release default (frozen) | FAIL (0.1100) | FAIL (1044.87) | PASS (0.1473) | PASS (0.1132) | FAIL (0.6160) | PASS (0.7562) | FAIL |
| v0.3.2 bfs release default (frozen) | FAIL (0.1100) | FAIL (1044.87) | PASS (0.1473) | PASS (0.1132) | FAIL (0.6160) | PASS (0.7562) | FAIL |

Configurations meeting all gates jointly: none.
<!-- END GENERATED: gates -->

## 4. AST Sync (measured `v0.3.0` vs `v0.3.1`)

<!-- BEGIN GENERATED: sync_table -->
| Repository | Source | Cold ms median (min–max) | Warm ms median (min–max) | warm changed | warm clone() / save() |
| :--- | :--- | ---: | ---: | :---: | :---: |
| `fastapi` | v0.2.3 (single sample, manifest.json) | 2883.990 (single sample) | 335.840 (single sample) | — | — |
| `fastapi` | v0.3.0 (measured) | 274.170 (259.340–310.440) | 273.130 (250.580–347.710) | False | 0 / 0 |
| `fastapi` | v0.3.1 (measured) | 291.830 (240.900–324.610) | 269.450 (268.570–365.970) | False | 0 / 0 |
| `fastapi` | v0.3.2 (measured) | 82.660 (81.100–108.650) | 79.930 (74.200–110.580) | False | 0 / 0 |
| `pytest` | v0.2.3 (single sample, manifest.json) | 7758.170 (single sample) | 872.360 (single sample) | — | — |
| `pytest` | v0.3.0 (measured) | 688.660 (629.600–878.090) | 661.710 (645.660–761.810) | False | 0 / 0 |
| `pytest` | v0.3.1 (measured) | 673.980 (659.370–828.930) | 651.260 (611.720–698.720) | False | 0 / 0 |
| `pytest` | v0.3.2 (measured) | 233.580 (210.910–277.690) | 198.330 (197.420–221.260) | False | 0 / 0 |
| `rich` | v0.2.3 (single sample, manifest.json) | 6418.460 (single sample) | 1260.440 (single sample) | — | — |
| `rich` | v0.3.0 (measured) | 588.780 (571.600–679.220) | 557.650 (481.910–756.950) | False | 0 / 0 |
| `rich` | v0.3.1 (measured) | 574.360 (543.480–720.790) | 522.760 (484.880–588.770) | False | 0 / 0 |
| `rich` | v0.3.2 (measured) | 172.900 (167.640–243.120) | 159.840 (149.410–189.770) | False | 0 / 0 |

| Repository | Cold median Δ (v0.3.0 (measured) → v0.3.2 (measured)) | Warm median Δ (v0.3.0 (measured) → v0.3.2 (measured)) |
| :--- | ---: | ---: |
| `fastapi` | -69.85% | -70.74% |
| `pytest` | -66.08% | -70.03% |
| `rich` | -70.63% | -71.34% |
<!-- END GENERATED: sync_table -->

Both versions build identical graphs on all three repositories and take the zero-clone,
zero-save warm path; median differences between them are within run-to-run noise.

## 5. Tier 2 (v0.3.0 results, corrected)

### Overall

<!-- BEGIN GENERATED: tier2_overall -->
| Version | Scope | exact_match | calls | calls/task | payload_tokens_char4 | payload_tokens_char4/task | model_total_tokens | agent_duration_s | non_mcp_allowed | hook_denied |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v0.2.3 | 18 tasks (`v023_tier2.json`) | 1.0000 (18/18) | 99 | 5.50 | 29,177 | 1620.94 | 556,944 | 495.77 | 0 | 0 |
| v0.2.7 (T3 only) | 3 tasks (`v027.json`) | 1.0000 (3/3) | 5 | 1.67 | 2,681 | 893.67 | 83,360 | 97.01 | 0 | 0 |
| v0.2.8 (16 targeted tasks) | 16 tasks (`v028.json`) | 1.0000 (16/16) | 30 | 1.88 | 7,561 | 472.56 | 477,405 | 645.54 | 0 | 0 |
| v0.3.0 | 18 tasks (`v030_tier2.json`) | 1.0000 (18/18) | 30 | 1.67 | 8,129 | 451.61 | 531,294 | 710.25 | 0 | 0 |
<!-- END GENERATED: tier2_overall -->

### By Archetype (v0.3.0)

<!-- BEGIN GENERATED: tier2_by_archetype -->
| archetype | archetype_name | tasks | exact_match | calls/task | payload_tokens_char4/task | tools called |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| `T1` | Blast Radius | 3 | 1.0000 (3/3) | 1.33 | 573.67 | `kg_analyze_blast_radius` ×3, `kg_get_node` ×1 |
| `T2` | Inheritance Tree | 3 | 1.0000 (3/3) | 2.00 | 329.00 | `kg_get_ancestors` ×3, `kg_get_node` ×3 |
| `T3` | Dependency Chain | 3 | 1.0000 (3/3) | 1.00 | 168.67 | `kg_find_path` ×3 |
| `T4` | Hub Identification | 3 | 1.0000 (3/3) | 1.00 | 644.67 | `kg_get_node` ×3 |
| `T5` | Topological Order | 3 | 1.0000 (3/3) | 3.33 | 502.33 | `kg_get_descendants` ×3, `kg_get_node` ×4, `kg_topological_sort` ×3 |
| `T6` | Cross-Cutting Search | 3 | 1.0000 (3/3) | 1.33 | 491.33 | `kg_graph_stats` ×1, `kg_search_nodes` ×3 |
<!-- END GENERATED: tier2_by_archetype -->

### Tool Attribution (v0.3.0 telemetry)

<!-- BEGIN GENERATED: tier2_tool_attribution -->
| archetype | archetype_name | tools called (telemetry) | argument overrides vs live defaults |
| :--- | :--- | :--- | :--- |
| `T1` | Blast Radius | `kg_analyze_blast_radius` ×3, `kg_get_node` ×1 | `kg_get_node`: `include_edges="summary" (default "limited")` ×1 |
| `T2` | Inheritance Tree | `kg_get_ancestors` ×3, `kg_get_node` ×3 | `kg_get_node`: `edge_limit=50 (default 20)` ×3; `relations=["inherits_from"] (default null)` ×3 |
| `T3` | Dependency Chain | `kg_find_path` ×3 | `kg_find_path`: `max_hops=10 (default 6)` ×2; `max_hops=20 (default 6)` ×1; `max_paths=1 (default 3)` ×2; `relations=["depends_on"] (default null)` ×3 |
| `T4` | Hub Identification | `kg_get_node` ×3 | `kg_get_node`: `edge_limit=1000 (default 20)` ×1; `edge_limit=500 (default 20)` ×2; `include_edges="full" (default "limited")` ×1; `relations=["depends_on"] (default null)` ×3 |
| `T5` | Topological Order | `kg_get_descendants` ×3, `kg_get_node` ×4, `kg_topological_sort` ×3 | `kg_get_node`: `relations=["depends_on"] (default null)` ×4<br>`kg_topological_sort`: `subset_nodes=["fastapi/openapi/utils.py", "fastapi/__init__.py", "fastapi/_body_limit.py"] (default null)` ×1; `subset_nodes=["rich/box.py", "rich/layout.py", "rich/__init__.py"] (default null)` ×1; `subset_nodes=["src/_pytest/_code/__init__.py", "src/_pytest/assertion/__init__.py", "src/_pytest/__init__.py"] (default null)` ×1 |
| `T6` | Cross-Cutting Search | `kg_graph_stats` ×1, `kg_search_nodes` ×3 | `kg_search_nodes`: `limit=200 (default 25)` ×3; `node_type="class" (default null)` ×3; `query="Hook" (default null)` ×1; `query="Response" (default null)` ×1; `query="Style" (default null)` ×1 |
<!-- END GENERATED: tier2_tool_attribution -->

## 6. Token Units

<!-- BEGIN GENERATED: token_units -->
Tier 2 reports three different cost measures. `payload_tokens_char4` is the total length of the MCP tool responses in characters divided by 4 (server-side telemetry); it measures what the tools returned, not what the model consumed. `model_total_tokens` is the sum of the harness-reported `usage.total_tokens` over all tasks in the raw results file. `agent_duration_s` is the sum of the per-task `duration_seconds`.

| Measure | v0.2.3 | v0.3.0 | Δ |
| :--- | ---: | ---: | ---: |
| `payload_tokens_char4` | 29,177 | 8,129 | -72.14% |
| `model_total_tokens` | 556,944 | 531,294 | -4.61% |
| `agent_duration_s` | 495.77 | 710.25 | +43.26% |
<!-- END GENERATED: token_units -->

## 7. Robustness Changes in v0.3.1

- **a — Error contract & algorithmic hardening.** Every tool runs behind one guard that turns
  `KGError`s into `{"ok": false, "error_type", "error", ...}` payloads and any other exception
  into a structured `InternalError`. Coverage tracing, `find_path` and AST traversal are
  iterative (no `RecursionError` on deep chains), affinity scoring survives α overflow, and
  pathological source files produce a warning instead of aborting the sync.
- **b — Concurrency & commit discipline.** All graph mutation and persistence happen under a
  single graph lock. Multi-item operations validate a staged clone, persist it, and only then
  swap it in; single-item CRUD registers an exact undo and rolls back if the save fails
  (`PersistenceError`), so memory and disk never diverge.
- **c — Storage, pack subsets & strict-types recovery.** Saves are atomic with directory
  fsync and preserved file modes. Edges whose relation pack is disabled (or unknown) are kept
  as dormant edges and written back; strict-type violations in existing files are
  grandfathered and reported; corrupt files fail startup with exit code 2; snapshots never
  collide.
- **d — Ownership-safe AST sync.** Prune turns missing AST nodes that still carry manual edges
  into `missing_on_disk` tombstones instead of deleting them; sync never adopts or retypes
  manual nodes; files that fail to parse are protected; `kg_relink_node` (tool 19) moves manual
  edges atomically; `kg_sync_python_ast` is confined to `--workspace-root`, and symlinks out of
  the scan root are skipped.
- **e — Payload, input & output governance.** JSON-schema bounds on every tool parameter, a
  60,000-character response budget with exact truncation metadata, an export character budget,
  control-character-free IDs, injection-safe Markdown export (byte-identical for ordinary
  graphs), a visible ranking label, and redacted, bounded telemetry.
