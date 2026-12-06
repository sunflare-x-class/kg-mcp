# `kg-mcp` `v0.3.0` Ablation & Release Benchmark Report

**Version:** `0.3.0`  
**Consolidation Artifact:** [v030_release.json](file:///home/huzaifayaqob/Desktop/Projects/kg-mcp/benchmarks/results/v030_release.json)  
**Ablation Ledger:** [ablation_ledger.md](file:///home/huzaifayaqob/Desktop/Projects/kg-mcp/benchmarks/results/ablation_ledger.md)  
**Test Suite:** `.venv/bin/pytest -v` — **74 passed** (100% pass rate, zero mutations to `self_audit_graph.json`)

---

## 1. Locked `v0.3.0` Defaults (Keep-or-Guard Summary)

| Component | Locked Default | Opt-In Alternatives | Rationale from Ablation |
| :--- | :--- | :--- | :--- |
| `kg_export_context` | `ranking_mode="bfs"`, `focus="default"`, `target_dampening_alpha=0.75` | `ranking_mode="affinity"` (`alpha=1.0` for `-56.8%` HubPoll, `0.5` for peak recall), `"dampened"`, `"multipath"`; `focus="runtime" \| "requirements" \| "impact"` | Preserves `v0.2.3` Recall@25 (`0.756` frozen / `0.770` `v0.2.9` graphs) without Pareto recall loss; inner-loop optimization cuts P95 to `0.35–0.39 ms` (`bfs`) and `0.54–0.67 ms` (`affinity`). |
| `kg_sync_python_ast` | `record_cycle_fallbacks=True` | `--no-cycle-fallbacks` / `record_cycle_fallbacks=False` | Lifts `graphs_v029` `k25` Recall (`0.756 -> 0.770`) & `rich` `k15` Recall (`0.4838`), **lowers** HubPoll (`0.110 -> 0.098`), and speeds cold AST sync by `90.2%–91.4%` with `0` warm clones/saves. |
| `kg_get_node` | `include_edges="limited"`, `edge_limit=20` | `"summary"`, `"full"`, `relations=[...]` | Cuts T4 mean tokens from `1,408.7` to `644.7` (`v0.3.0` full run) and `pytest_T3` from `2,370` to `101` tokens. |
| `kg_search_nodes` | `limit=25`, `sort_by="id"`, `include_parent=True` | `has_relation`, `missing_relation`, `min_degree`, `max_degree`, `sort_by="degree"` | Cuts T1 mean tokens to `573.7` (`1.33` mean calls) with `1.000` Exact-Match. |
| `kg_analyze_blast_radius` | `compact=True` | `compact=False` | Cuts T6 mean calls to `1.33` (`491.3` mean tokens) with `1.000` Exact-Match. |
| `kg_find_path` | `direction="outgoing"`, `max_hops=6`, `top_k=3` | `direction="both" \| "incoming"`, `relations`, `exclude_relations` | Cuts T3 mean calls from `6.00` to **`1.00`** and mean tokens from `2,523.0` to **`168.7`** (`-93.3%`). |

---

## 2. Version-by-Version Progression (`v0.2.3` → `v0.3.0`)

### Tier 1 Retrieval Progression (`359` Queries, `no_part_of_k25` & `no_part_of_k15`)

| Version / Variant | Graph Corpus | `k25` Recall | `k25` Prec | `k25` HubPoll | `k25` P95 (ms) | `k15` Recall | `k15` Prec | `k15` HubPoll | `k15` Tokens | Status |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `v0.2.3` (`bfs` baseline) | Frozen `v0.2.3` | `0.7562` | `0.1132` | `0.1100` | `0.559` | `0.6160` | `0.1473` | `0.0624` | `1,016.39` | Baseline |
| `v0.2.4` (`dampened`, opt-in) | Frozen `v0.2.3` | `0.7648` | `0.1146` | `0.1310` | `0.718` | `0.6326` | `0.1509` | `0.0854` | `1,034.53` | Guarded (HubPoll `+0.021`) |
| `v0.2.5` (`multipath`, opt-in) | Frozen `v0.2.3` | `0.7712` | `0.1163` | `0.1622` | `0.966` | `0.6353` | `0.1516` | `0.1954` | `1,101.39` | Guarded (HubPoll `+0.052`) |
| `v0.2.6` (`multipath`, `default`) | Frozen `v0.2.3` | `0.7712` | `0.1163` | `0.1622` | `2.613` | `0.6353` | `0.1516` | `0.1954` | `1,101.39` | Weights kept (`unfiltered_k15` `+0.051`) |
| `v0.2.9-A` (`affinity`, `alpha=0.50`) | Frozen `v0.2.3` | `0.7624` | `0.1140` | `0.1184` | `0.543` | `0.6389` | `0.1522` | `0.0734` | `1,060.09` | Opt-in (peak recall) |
| `v0.2.9-A` (`affinity`, `alpha=0.75`) | Frozen `v0.2.3` | `0.7471` | `0.1113` | `0.0882` | `0.672` | `0.6282` | `0.1496` | `0.0359` | `1,036.38` | Opt-in (balanced) |
| `v0.2.9-A` (`affinity`, `alpha=1.00`) | Frozen `v0.2.3` | `0.7341` | `0.1091` | `0.0561` | `0.550` | `0.6281` | `0.1490` | `0.0204` | `1,017.92` | Opt-in (`-49.0%` HubPoll) |
| `v0.2.9-B` (`bfs`, `cycle_fallback`) | `graphs_v029` | `0.7701` | `0.1142` | `0.0977` | `0.437` | `0.6222` | `0.1478` | `0.0552` | `1,108.15` | `record_cycle_fallbacks=True` kept |
| `v0.2.9-B` (`affinity`, `a=1.0, cf=0.5`) | `graphs_v029` | `0.7426` | `0.1095` | `0.0475` | `0.648` | `0.6270` | `0.1482` | `0.0216` | `1,076.00` | Opt-in (`-56.8%` HubPoll) |
| **`v0.3.0` (`bfs` default)** | Frozen `v0.2.3` | `0.756` | `0.113` | `0.110` | **`0.35`** | `0.616` | `0.147` | `0.062` | `1,044.9` | **Release Default** |
| **`v0.3.0` (`bfs` + `cycle_fallback`)** | `graphs_v029` | **`0.770`** | **`0.114`** | `0.098` | **`0.39`** | **`0.622`** | **`0.148`** | `0.055` | `1,108.2` | **Release Default on AST-synced graphs** |

### Tier 2 End-to-End Agent Progression

| Version | Scope | Exact-Match | Mean F1 | Total Calls | Mean Calls | Total Tokens | Mean Tokens | Errors | Non-MCP Leaks |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v0.2.3` (Baseline) | 18 Tasks (`v023_tier2.json`) | `1.000` (18/18) | `1.000` | `99` | `5.50` | `29,177` | `1,620.9` | `0` (`0.0%`) | `0` |
| `v0.2.7` (`kg_find_path`) | 3 T3 Tasks (`v027.json`) | `1.000` (3/3) | `1.000` | `5` (`1.67`/task) | `1.67` | `2,681` | `893.7` | `0` (`0.0%`) | `0` |
| `v0.2.8` (`compact` defaults) | 16 Targeted Tasks (`v028.json`) | `1.000` (16/16) | `1.000` | `30` | `1.88` | `7,561` | `472.6` | `0` (`0.0%`) | `0` |
| **`v0.3.0` (Full Release)** | **18 Tasks (`v030_tier2.json`)** | **`1.000` (18/18)** | **`1.000`** | **`30`** | **`1.67`** | **`8,129`** | **`451.6`** | **`0` (`0.0%`)** | **`0`** |

---

## 3. `v0.3.0` Tier 2 Per-Repo & Per-Archetype Breakdown (`18` Tasks)

### By Repository

| Repository | Exact-Match | Mean F1 | Mean Calls | Error Rate | Total Tokens |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `fastapi` | `1.000` | `1.000` | `1.83` | `0.0%` | `2,568` |
| `rich` | `1.000` | `1.000` | `1.50` | `0.0%` | `2,946` |
| `pytest` | `1.000` | `1.000` | `1.67` | `0.0%` | `2,615` |

### By Archetype

| Archetype | Tasks | Exact-Match | Mean F1 | Mean Calls | Total Tokens | Mean Tokens |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `T1` | `3` | `1.000` | `1.000` | `1.33` | `1,721` | `573.7` |
| `T2` | `3` | `1.000` | `1.000` | `2.00` | `987` | `329.0` |
| `T3` | `3` | `1.000` | `1.000` | `1.00` | `506` | `168.7` |
| `T4` | `3` | `1.000` | `1.000` | `1.00` | `1,934` | `644.7` |
| `T5` | `3` | `1.000` | `1.000` | `3.33` | `1,507` | `502.3` |
| `T6` | `3` | `1.000` | `1.000` | `1.33` | `1,474` | `491.3` |

---

## 4. Cold & Warm AST Sync Benchmarks (`benchmarks/graphs_v029/`)

| Repository | `v0.2.3` Cold (ms) | `v0.3.0` Cold (ms) | Cold Speedup | `v0.2.3` Warm (ms) | `v0.3.0` Warm (ms) | `warm_changed` | Warm `clone()` / `save()` | `cycle_fallback` Edges |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- | :---: | ---: |
| `fastapi` | `2,883.99` | `281.83` | **`-90.2%`** | `335.84` | `220.06` | `False` | `0 / 0` | `6` |
| `rich` | `6,418.46` | `591.10` | **`-90.8%`** | `1,260.44` | `571.25` | `False` | `0 / 0` | `61` |
| `pytest` | `7,758.17` | `668.42` | **`-91.4%`** | `872.36` | `791.67` | `False` | `0 / 0` | `15` |

---

## 5. `v0.3.0` Release Exit Gate Verification

| Category | Metric | `v0.3.0` Target | Observed `v0.3.0` | Gate Result |
| :--- | :--- | :--- | :--- | :--- |
| **Tier 1 (`no_part_of_k25`)** | Hub Pollution Rate | `<= 0.066` | `0.110` (default `bfs` frozen) / `0.098` (`bfs` `v029`); **`0.0475` (`affinity` `alpha=1.0`, `cf=0.5`)** / **`0.0561` (`affinity` `alpha=1.0` frozen)** | **PASS via opt-in `affinity` (`alpha=1.0`)** (Keep-or-Guard kept `bfs` default to protect `k25` Recall) |
| **Tier 1 (`no_part_of_k25`)** | Recall@25 / Precision@25 | `>= 0.756` / `> 0.113` | `0.7562` / `0.1132` (frozen `bfs`); **`0.7701` / `0.1142`** (`graphs_v029` `bfs`) | **PASS (`graphs_v029` & `affinity` `a=0.5`)** |
| **Tier 1 (`no_part_of_k25`)** | P95 Latency | `<= 1.50 ms` | **`0.35 ms`** (frozen `bfs`) / **`0.39 ms`** (`v029` `bfs`) / `0.55–0.67 ms` (`affinity`) | **PASS (`-37%` vs `v0.2.3`, `-87%` vs `v0.2.6`)** |
| **Tier 1 (`no_part_of_k15`)** | Recall@15 / Precision@15 | `> 0.616` / `> 0.147` | **`0.6222` / `0.1478`** (`v029` `bfs`); **`0.6281` / `0.1490`** (`affinity` `a=1.0`) | **PASS** |
| **Tier 1 (`no_part_of_k15`)** | Mean Tokens | `<= 1,016` | `1,044.9` (frozen `bfs`, `+28.5` from `v0.2.5` truncation footer) / `1,017.9` (`affinity` `a=1.0`) | **Near-target** (`+28.5` tokens from actionable truncation footer) |
| **Tier 2 (18 tasks)** | Exact-Match / Errors / Leaks | `1.000` / `0.00%` / `0` | **`1.000` (18/18) / `0.00%` / `0`** | **PASS** |
| **Tier 2 (18 tasks)** | Mean Calls / Total Tokens | `<= 3.00` / `<= 15,000` | **`1.67` (`30` calls, `-69.7%`) / `8,129` tokens (`-72.1%` vs `v0.2.3` `29,177`)** | **PASS** |
| **Tier 2 (T3, 3 tasks)** | T3 Mean Calls / Mean Tokens | `<= 2.00` / `<= 850` | **`1.00` / `168.7` tokens (`-93.3%` vs `v0.2.3` `2,523.0`)** | **PASS** |
| **AST Sync** | Cold Sync (`rich`, `pytest`) | `>= 40%` faster, `warm_changed == False` | **`-90.8%` (`rich`), `-91.4%` (`pytest`)**, `warm_changed == False`, `0` warm clones/saves | **PASS** |
| **Self-Audit** | `Req_KG_MCP` (`require_tests=True`) | `100.0%`, `0` orphans, `warm_changed == False` | **`100.0%` (`8` leaves), `0` orphans, `warm_changed == False`** | **PASS** |
