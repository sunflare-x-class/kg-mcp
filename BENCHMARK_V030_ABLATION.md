# `kg-mcp` `v0.3.0` Ablation & Release Benchmark Report

**Version:** `0.3.0` (corrected in `v0.3.1`; see [Errata](#errata-v031-audit))  
**Consolidation Artifact:** [v030_release.json](benchmarks/results/v030_release.json)  
**Ablation Ledger:** [ablation_ledger.md](benchmarks/results/ablation_ledger.md)  
**Test Suite at v0.3.0:** `.venv/bin/pytest -v` — **74 passed** (zero mutations to `self_audit_graph.json`)

All tables below are GENERATED from the raw result files listed in
`benchmarks/report_manifest.json` (`python -m benchmarks.render_reports --write`); do not edit
them by hand.

---

## 1. Locked `v0.3.0` Defaults (Keep-or-Guard Summary)

| Component | Locked Default | Opt-In Alternatives | Rationale from Ablation |
| :--- | :--- | :--- | :--- |
| `kg_export_context` | `ranking_mode="bfs"`, `focus="default"`, `target_dampening_alpha=0.75` | `ranking_mode="affinity"` (`target_dampening_alpha=1.0` gives `-49.0%` HubPoll on frozen graphs; `0.5` gives peak recall), `"dampened"`, `"multipath"`; `focus="runtime" \| "requirements" \| "impact"` | Preserves `v0.2.3` Recall@25 without Pareto recall loss. `focus` other than `default` enables weighted (sum-of-paths) ranking for hops 1–2 even when `ranking_mode="bfs"`. |
| `kg_sync_python_ast` | `record_cycle_fallbacks=True` | `--no-cycle-fallbacks` / `record_cycle_fallbacks=False` | Lifts `graphs_v029` `k25` Recall (`0.756 -> 0.770`) and lowers HubPoll (`0.110 -> 0.098`). The cold-sync speedup since `v0.2.3` comes from removing the per-edge clone in `v0.2.9`, not from this flag. |
| `kg_get_node` | `include_edges="limited"`, `edge_limit=20` | `"summary"`, `"full"`, `relations=[...]` | Compact inspection; note that the agent overrode these defaults in T2/T4 (see tool attribution below). |
| `kg_analyze_blast_radius` | `compact=True` | `compact=False` | T1 (Blast Radius) answered with `kg_analyze_blast_radius` (plus one `kg_get_node`). |
| `kg_search_nodes` | `limit=25`, `sort_by="id"`, `include_parent=True` | `has_relation`, `missing_relation`, `min_degree`, `max_degree`, `sort_by="degree"` | T6 (Cross-Cutting Search) answered with `kg_search_nodes` (plus one `kg_graph_stats`), always with `limit=200`. |
| `kg_find_path` | `direction="outgoing"`, `max_hops=6`, `max_paths=3` | `direction="both" \| "incoming"`, `relations`, `exclude_relations` | T3 answered with a single `kg_find_path` call per task (including `pytest_T3`). |

---

## 2. Version-by-Version Progression (`v0.2.3` → `v0.3.0`)

### Tier 1 Retrieval Progression (`359` Queries, `no_part_of_k25` & `no_part_of_k15`)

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

### Tier 2 End-to-End Agent Progression

<!-- BEGIN GENERATED: tier2_overall -->
| Version | Scope | exact_match | calls | calls/task | payload_tokens_char4 | payload_tokens_char4/task | model_total_tokens | agent_duration_s | non_mcp_allowed | hook_denied |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v0.2.3 | 18 tasks (`v023_tier2.json`) | 1.0000 (18/18) | 99 | 5.50 | 29,177 | 1620.94 | 556,944 | 495.77 | 0 | 0 |
| v0.2.7 (T3 only) | 3 tasks (`v027.json`) | 1.0000 (3/3) | 5 | 1.67 | 2,681 | 893.67 | 83,360 | 97.01 | 0 | 0 |
| v0.2.8 (16 targeted tasks) | 16 tasks (`v028.json`) | 1.0000 (16/16) | 30 | 1.88 | 7,561 | 472.56 | 477,405 | 645.54 | 0 | 0 |
| v0.3.0 | 18 tasks (`v030_tier2.json`) | 1.0000 (18/18) | 30 | 1.67 | 8,129 | 451.61 | 531,294 | 710.25 | 0 | 0 |
<!-- END GENERATED: tier2_overall -->

---

## 3. `v0.3.0` Tier 2 Per-Repo & Per-Archetype Breakdown (`18` Tasks)

### By Repository

<!-- BEGIN GENERATED: tier2_by_repo -->
| Version | Repository | exact_match | calls | calls/task | payload_tokens_char4 | payload_tokens_char4/task | model_total_tokens | agent_duration_s | non_mcp_allowed | hook_denied |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v0.3.0 | `fastapi` | 1.0000 (6/6) | 11 | 1.83 | 2,568 | 428.00 | 167,356 | 261.87 | 0 | 0 |
| v0.3.0 | `pytest` | 1.0000 (6/6) | 10 | 1.67 | 2,615 | 435.83 | 193,778 | 202.74 | 0 | 0 |
| v0.3.0 | `rich` | 1.0000 (6/6) | 9 | 1.50 | 2,946 | 491.00 | 170,160 | 245.65 | 0 | 0 |
<!-- END GENERATED: tier2_by_repo -->

### By Archetype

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

### Tool Attribution (server telemetry, `benchmarks/telemetry/v030/`)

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

### Per-Task Detail

<!-- BEGIN GENERATED: tier2_task_detail -->
| task_id | archetype | tools called | payload_tokens_char4 |
| :--- | :--- | :--- | ---: |
| `fastapi_T1` | `T1` Blast Radius | `kg_analyze_blast_radius` ×1 | 602 |
| `fastapi_T2` | `T2` Inheritance Tree | `kg_get_ancestors` ×1, `kg_get_node` ×1 | 331 |
| `fastapi_T3` | `T3` Dependency Chain | `kg_find_path` ×1 | 162 |
| `fastapi_T4` | `T4` Hub Identification | `kg_get_node` ×1 | 254 |
| `fastapi_T5` | `T5` Topological Order | `kg_get_descendants` ×3, `kg_topological_sort` ×1 | 640 |
| `fastapi_T6` | `T6` Cross-Cutting Search | `kg_graph_stats` ×1, `kg_search_nodes` ×1 | 579 |
| `pytest_T1` | `T1` Blast Radius | `kg_analyze_blast_radius` ×1 | 569 |
| `pytest_T2` | `T2` Inheritance Tree | `kg_get_ancestors` ×1, `kg_get_node` ×1 | 274 |
| `pytest_T3` | `T3` Dependency Chain | `kg_find_path` ×1 | 101 |
| `pytest_T4` | `T4` Hub Identification | `kg_get_node` ×1 | 619 |
| `pytest_T5` | `T5` Topological Order | `kg_get_node` ×3, `kg_topological_sort` ×1 | 639 |
| `pytest_T6` | `T6` Cross-Cutting Search | `kg_search_nodes` ×1 | 413 |
| `rich_T1` | `T1` Blast Radius | `kg_analyze_blast_radius` ×1, `kg_get_node` ×1 | 550 |
| `rich_T2` | `T2` Inheritance Tree | `kg_get_ancestors` ×1, `kg_get_node` ×1 | 382 |
| `rich_T3` | `T3` Dependency Chain | `kg_find_path` ×1 | 243 |
| `rich_T4` | `T4` Hub Identification | `kg_get_node` ×1 | 1,061 |
| `rich_T5` | `T5` Topological Order | `kg_get_node` ×1, `kg_topological_sort` ×1 | 228 |
| `rich_T6` | `T6` Cross-Cutting Search | `kg_search_nodes` ×1 | 482 |
<!-- END GENERATED: tier2_task_detail -->

### Token Units

<!-- BEGIN GENERATED: token_units -->
Tier 2 reports three different cost measures. `payload_tokens_char4` is the total length of the MCP tool responses in characters divided by 4 (server-side telemetry); it measures what the tools returned, not what the model consumed. `model_total_tokens` is the sum of the harness-reported `usage.total_tokens` over all tasks in the raw results file. `agent_duration_s` is the sum of the per-task `duration_seconds`.

| Measure | v0.2.3 | v0.3.0 | Δ |
| :--- | ---: | ---: | ---: |
| `payload_tokens_char4` | 29,177 | 8,129 | -72.14% |
| `model_total_tokens` | 556,944 | 531,294 | -4.61% |
| `agent_duration_s` | 495.77 | 710.25 | +43.26% |
<!-- END GENERATED: token_units -->

---

## 4. Cold & Warm AST Sync Benchmarks

Measured with `benchmarks/bench_sync.py` (5 repeats, strict graph, `prune=True`, fresh temp
storage) for `v0.3.0` and `v0.3.1` on the same machine, back to back. The `v0.2.3` row is the
single sample recorded in `benchmarks/manifest.json`.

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

---

## 5. `v0.3.0` Release Exit Gate Verification

Tier 1 gates, evaluated strictly with the manifest operators for every configuration:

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

Non-Tier-1 checks at `v0.3.0`: Tier 2 exact match `18/18` with `0` errors and `0` non-MCP
calls; warm AST sync `changed == False` with `0` clones / `0` saves; self-audit `Req_KG_MCP`
(`require_tests=True`) at `100.0%` with `0` orphans.

---

## Errata (v0.3.1 audit)

Corrections from `INDEPENDENT_AUDIT_V030.md` §4 (Phase 3 — Benchmark & Telemetry Verification):

1. The headline HubPoll reduction is **−49.0%** (α = 1.0, frozen graphs, reachable via MCP `ranking_mode="affinity", target_dampening_alpha=1.0`); the −56.8% figure required the engine-only `cycle_fallback_weight=0.5`, which is not reachable through MCP.
2. Rows 17 and 18 of the defaults table were swapped: T1 = Blast Radius → `kg_analyze_blast_radius`; T6 = Cross-Cutting Search → `kg_search_nodes`.
3. The `kg_find_path` parameter is named `max_paths` (the report previously used a different name).
4. The pytest_T3 improvement came from `kg_find_path`, not `kg_get_node`.
5. The previous "v0.3.0" AST-sync columns were copied from v0.2.9; they are replaced by measured values, and the speedup since v0.2.3 is attributed to removing the per-edge clone in v0.2.9.
6. Gates: the release default fails HubPoll; no configuration meets HubPoll and Recall@25 jointly; k15 tokens fails in every configuration (see the generated gates table).
7. Tier 2 "tokens" are `payload_tokens_char4` (tool-response characters ÷ 4); model-side tokens (`model_total_tokens`) changed by −4.6% from v0.2.3 to v0.3.0.
8. The agent overrode several defaults (see tool attribution); rich_T4 used `include_edges="full"`, which makes T4 (644.7 payload tokens/task) a +38.7% regression versus v0.2.8 (464.7).
9. Model identity (`gemini-4-hydrogen-medium`) is asserted by the harness configuration (`run_tier2.py:27`), not evidenced in server telemetry.
10. P95 is the mean of the per-repo P95 values; corrected deltas are −86.45% versus v0.2.6 and −36.7% versus v0.2.3.
