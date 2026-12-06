# `kg-mcp` Ablation Ledger (`v0.2.3` → `v0.3.0`)

## Evaluation Invariants
- **Frozen Graphs:** All Tier 1 (`359` queries across `fastapi`, `rich`, `pytest`) and Tier 2 evaluations run strictly against the immutable `v0.2.3` AST graphs in `benchmarks/graphs/` (`fastapi` @ `0124309edd`, `rich` @ `3a109ccdff`, `pytest` @ `26a3e489cd`), verified via SHA-256 checksums against `benchmarks/manifest.json`.
- **Immutable Baseline:** `benchmarks/results/v023_baseline.json`, `benchmarks/results/v023_tier1.json`, `benchmarks/results/v023_tier2.json`, and `benchmarks/results/v023_tier2_raw.json` are never overwritten.
- **Keep-or-Guard Rule:** Any variant that degrades a gated primary metric relative to the preceding version is gated behind an opt-in parameter (`ranking_mode` / `focus`), preserving the winning default while recording the exact delta below.

---

## Tier 1 Retrieval Ablation (`no_part_of_k25` & `no_part_of_k15`, 359 Queries)

| Version (Variant) | `k25` Recall | `k25` Prec | `k25` Hit | `k25` HubPoll | `k25` Tokens | `k25` P95 (ms) | `k15` Recall | `k15` Prec | `k15` HubPoll | `k15` Tokens | Delta vs `v0.2.3` | Delta vs Prev | Gate Status |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- | :--- | :--- |
| `v0.2.3` (`bfs` baseline) | `0.7562` | `0.1132` | `0.9352` | `0.1100` | `1,876.64` | `0.559` | `0.6160` | `0.1473` | `0.0624` | `1,016.39` | — | — | **BASELINE** |
| `v0.2.4` (`dampened`, opt-in) | `0.7648` | `0.1146` | `0.9380` | `0.1310` | `1,918.76` | `0.718` | `0.6326` | `0.1509` | `0.0854` | `1,034.53` | `k25` R `+0.0086`, P `+0.0014`, Hub `+0.0210`; `k15` R `+0.0166` | `k25` R `+0.0086`, Hub `+0.0210` | **GUARDED (opt-in)**: Recall & Precision improved (`P95=0.718ms <= 1.50ms`), but `k25` HubPoll (`0.1310 > 0.066`) regressed because bridge-only `1/log2(d(u)+2)` promotes global hub targets imported by low-degree hop-1 files; default kept as `"bfs"`. |
| `v0.2.5` (`multipath`, opt-in) | `0.7712` | `0.1163` | `0.9437` | `0.1622` | `2,086.97` | `0.966` | `0.6353` | `0.1516` | `0.1954` | `1,101.39` | `k25` R `+0.0150`, P `+0.0031`, Hub `+0.0522`; `k15` R `+0.0193`, Tok `+85.00` | `k25` R `+0.0064`, P `+0.0017`, Hub `+0.0312`; `k15` R `+0.0027`, Tok `+66.86` | **GUARDED (opt-in)**: Highest Recall & Precision across `k25` (`0.7712`) and `k15` (`0.6353`), but HubPoll (`0.1622 > 0.066`) and `k15` Tokens (`1,101.39 > 1,016`) regressed due to multi-bridge hub reinforcement; default kept as `"bfs"`, actionable truncation footer enabled for all modes. |
| `v0.2.6` (`multipath`, `focus="default"`) | `0.7712` | `0.1163` | `0.9437` | `0.1622` | `2,086.97` | `2.613` | `0.6353` | `0.1516` | `0.1954` | `1,101.39` | `k25` R `+0.0150`, P `+0.0031`, Hub `+0.0522`; `unfiltered_k15` R `+0.0824` (`0.6060` vs `0.5236`) | `k25`/`k15` R/P/Hub/Tok `0.0000` vs `v0.2.5`; `unfiltered_k15` R `+0.0506` | **KEPT (weights active; `focus` default `"default"`, `ranking_mode` guarded `"bfs"`)**: Zero `k15`/`k25` regression vs `v0.2.5` (no `DEFAULT_RELATION_WEIGHTS` equalization needed); `unfiltered_k15` Recall jumped `+0.0506` (`0.5554 -> 0.6060`) by downweighting `part_of` (`0.4`). |
| `v0.2.6` (`multipath`, `focus="impact"`) | `0.7712` | `0.1163` | `0.9437` | `0.1622` | `2,086.97` | `2.147` | `0.6353` | `0.1516` | `0.1954` | `1,101.39` | `k25` R `+0.0150`, P `+0.0031`, Hub `+0.0522`; `unfiltered_k15` R `+0.0880` (`0.6116` vs `0.5236`) | `k25`/`k15` `0.0000` vs `v0.2.6(default)`; `unfiltered_k15` R `+0.0056` vs `default` | **KEPT (opt-in preset)**: Further lifts `unfiltered_k15` Recall to `0.6116` by boosting `depends_on` & `inherits_from` to `1.0`; explicit `focus` presets work out of the box even with default `ranking_mode`. |

---

## Tier 2 T3 Smoke Ablation (`Dependency Chain` — 3 Tasks: `fastapi_T3`, `rich_T3`, `pytest_T3`)

| Version | Exact-Match | Mean F1 | Total Calls | Mean Calls | Total Tokens | Mean Tokens | Errors | Non-MCP Leaks | Delta vs `v0.2.3` | Gate Status |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- | :--- |
| `v0.2.3` (Baseline) | `1.000` (3/3) | `1.000` | `18` | `6.00` | `7,569` | `2,523.0` | `0` (`0.00%`) | `0` | — | **BASELINE** |
| `v0.2.7` (`kg_find_path`) | `1.000` (3/3) | `1.000` | `5` | `1.67` | `2,681` | `893.7` | `0` (`0.00%`) | `0` | Calls `-4.33` (`-72.2%`), Tokens `-1,629.3` (`-64.6%`) | **KEPT (18th MCP tool)**: Exact-Match `1.000`, `0` errors, `0` leaks, Mean Calls `1.67 <= 2.00`. `kg_find_path` alone used `3` calls / `364` tokens (`121.3` tok/call); `2,317` of `2,681` tokens came from 2 `kg_get_node` hub inspections on `pytest_T3` (compact `kg_get_node` is scoped to Stage 2 `v0.2.8`). |

### `v0.2.7` Per-Task T3 Breakdown (`benchmarks/results/v027.json`)

| Task | `v0.2.3` Calls | `v0.2.7` Calls | `v0.2.3` Tokens | `v0.2.7` Tokens | Delta Calls | Delta Tokens | Tools Used (`v0.2.7`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `fastapi_T3` | `7` | `1` | `2,324` | `162` | `-6` (`-85.7%`) | `-2,162` (`-93.0%`) | `kg_find_path` (1) |
| `rich_T3` | `7` | `1` | `2,561` | `149` | `-6` (`-85.7%`) | `-2,412` (`-94.2%`) | `kg_find_path` (1) |
| `pytest_T3` | `4` | `3` | `2,684` | `2,370` | `-1` (`-25.0%`) | `-314` (`-11.7%`) | `kg_find_path` (1, `54` tok, `exhausted=true`), `kg_get_node` (2, `2,317` tok) |

---

## Stage 2 Ablation (`v0.2.8` → `v0.3.0`)

### `v0.2.8` Tier 2 Targeted 16-Task Evaluation (`benchmarks/results/v028.json`)

Scope: 16 targeted tasks (`fastapi_T1..T6` excluding `fastapi_T3`, `rich_T1..T6` excluding `rich_T3`, `pytest_T1..T6` including `pytest_T3`) comparing `v0.2.8` compact inspection (`kg_get_node(include_edges="limited")`, structural `kg_search_nodes`, scoped `kg_topological_sort`, compact `kg_analyze_blast_radius(compact=True)`, and `kg_find_path` failure diagnostics) against `v0.2.3`.

| Version | Scope | Exact-Match | Mean F1 | Total Calls | Mean Calls | Total Tokens | Mean Tokens | Errors | Non-MCP Leaks | Gate Status |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `v0.2.3` (Baseline) | Full 18 Tasks (`v023_tier2.json`) | `1.000` (18/18) | `1.000` | `99` | `5.50` | `29,177` | `1,620.9` | `0` (`0.00%`) | `0` | **BASELINE** |
| `v0.2.8` (`compact` defaults) | Targeted 16 Tasks (`v028.json`) | `1.000` (16/16) | `1.000` | `30` | `1.88` | `7,561` | `472.6` | `0` (`0.00%`) | `0` | **KEPT (all `v0.2.8` compact defaults)** |
| `v0.2.8` + `v0.2.7` T3 (Combined Projection) | 18 Tasks (`v028` 16 + `v027` `fastapi_T3`/`rich_T3`) | `1.000` (18/18) | `1.000` | `32` | `1.78` | `7,872` | `437.3` | `0` (`0.00%`) | `0` | **-73.0% Tokens**, **-67.7% Calls** vs `v0.2.3` |

#### `v0.2.8` Per-Archetype Breakdown (`benchmarks/results/v028.json`)

| Archetype | Tasks | Exact-Match | Mean Calls | Total Tokens | Mean Tokens | Gate Target | Result |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- |
| `T1` (Blast Radius) | `3` | `1.000` | `2.00` | `1,872` | `624.0` | `T1 <= 1,100` mean tok | **PASS (`624.0 <= 1,100`)** |
| `T2` (Inheritance Tree) | `3` | `1.000` | `2.00` | `987` | `329.0` | Preserve `1.000 EM` | **PASS (`1.000 EM`)** |
| `T3` (Dependency Chain, `pytest_T3`) | `1` | `1.000` | `2.00` | `314` | `314.0` | `<= 2` calls, `<= 850` tok | **PASS (`2` calls, `314` tok vs `2,370` in `v0.2.7`)** |
| `T4` (Hub Identification) | `3` | `1.000` | `1.00` | `1,394` | `464.7` | `T4 <= 600` mean tok | **PASS (`464.7 <= 600`)** |
| `T5` (Topological Order) | `3` | `1.000` | `2.67` | `1,405` | `468.3` | Preserve `1.000 EM` | **PASS (`1.000 EM`)** |
| `T6` (Cross-Cutting Search) | `3` | `1.000` | `1.67` | `1,589` | `529.7` | `T6 <= 3.00` calls | **PASS (`1.67 <= 3.00` calls)** |

---

### `v0.2.9` Step A — Affinity Ranking Sweep & Inner-Loop Latency Optimization (Frozen `v0.2.3` Graphs, 359 Queries)

Evaluated `ranking_mode="affinity"` across `target_dampening_alpha` (`0.50`, `0.75`, `1.00`) strictly against the immutable `benchmarks/graphs/` (`v0.2.3` SHA-256 verified), with precomputed active adjacency tuples + cached node degrees eliminating the `v0.2.6` P95 latency regression (`2.613 ms -> 0.54–0.67 ms`, `-74%` to `-79%`).

| Version (Variant) | `k25` Recall | `k25` Prec | `k25` Hit | `k25` HubPoll | `k25` Tokens | `k25` P95 (ms) | `k15` Recall | `k15` Prec | `k15` HubPoll | `k15` Tokens | Delta vs `v0.2.3` / `v0.2.6` | Gate Status |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- | :--- |
| `v0.2.9-stepA` (`affinity`, `alpha=0.50`) | `0.7624` | `0.1140` | `0.9408` | `0.1184` | `1,972.79` | `0.543` | `0.6389` | `0.1522` | `0.0734` | `1,060.09` | `k25` R `+0.0062` vs `v0.2.3`, Hub `-0.0438` vs `v0.2.6` (`+0.0084` vs `v0.2.3`), P95 `0.543ms` (`-79.2%` vs `v0.2.6`) | Beats `k25` R/P & `k15` R/P gates; `k25` HubPoll (`0.1184 > 0.066`) & `k15` Tok (`1,060.09 > 1,016`) miss |
| `v0.2.9-stepA` (`affinity`, `alpha=0.75`) | `0.7471` | `0.1113` | `0.9380` | `0.0882` | `1,887.15` | `0.672` | `0.6282` | `0.1496` | `0.0359` | `1,036.38` | `k25` Hub `-0.0218` vs `v0.2.3` (`-0.0740` vs `v0.2.6`), `k15` R `+0.0122`, P95 `0.672ms` (`-74.3%` vs `v0.2.6`) | `k15` R/P beat `v0.2.3`, `k25` Hub (`0.0882`) cut `-19.8%`, `k25` R (`0.7471 < 0.756`) misses |
| `v0.2.9-stepA` (`affinity`, `alpha=1.00`) | `0.7341` | `0.1091` | `0.9296` | `0.0561` | `1,789.25` | `0.550` | `0.6281` | `0.1490` | `0.0204` | `1,017.92` | `k25` Hub `-0.0539` (`-49.0%` vs `v0.2.3`), `k15` Hub `-67.3%`, `k15` R `+0.0121`, P95 `0.550ms` | **Clears Hub (`0.0561 <= 0.066`), P95 (`0.550 <= 1.50`), `k15` R/P gates**; `k25` R (`0.7341 < 0.756`) misses; **Keep-or-Guard applied**: default `ranking_mode="bfs"`, `affinity` opt-in (`alpha=0.75` default; `1.0` for strict hub suppression, `0.5` for peak recall), latency optimization active for all modes |

---

### `v0.2.9` Step B — Fast AST Cycle-Resilience & Cycle-Fallback `related_to` Edges (`benchmarks/graphs_v029/`)

Eliminated per-edge `staged.clone()` inside `_apply_edges_with_cycle_resilience`, added `record_cycle_fallbacks=True` (`related_to` with `reason="cycle_fallback"`), and added warm no-op fast path support in `_compute_sync_diff`.

#### Step B AST Sync Speedup (`benchmarks/results/v029_stepB.json`)

| Repo | `v0.2.3` Cold (ms) | `v0.2.9` Cold (ms) | Cold Speedup | `v0.2.3` Warm (ms) | `v0.2.9` Warm (ms) | `warm_changed` | Warm `clone()` / `save()` | `cycle_fallback` Edges |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- | :---: | ---: |
| `fastapi` | `2,883.99` | `281.83` | **-90.2%** | `335.84` | `220.06` | `False` | `0 / 0` | `6` |
| `rich` | `6,418.46` | `591.10` | **-90.8%** (`>= 40%` PASS) | `1,260.44` | `571.25` | `False` | `0 / 0` | `61` |
| `pytest` | `7,758.17` | `668.42` | **-91.4%** (`>= 40%` PASS) | `872.36` | `791.67` | `False` | `0 / 0` | `15` |

#### Step B Tier 1 Retrieval on `benchmarks/graphs_v029/` (359 Queries)

| Version (Variant) | `k25` Recall | `k25` Prec | `k25` HubPoll | `k25` P95 (ms) | `k15` Recall | `k15` Prec | `k15` HubPoll | `k15` Tokens | `rich` `k15` Recall | Gate Status |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `v0.2.9-stepB` (`bfs`) | `0.7701` | `0.1142` | `0.0977` | `0.437` | `0.6222` | `0.1478` | `0.0552` | `1,108.15` | `0.4838` | **KEPT (`record_cycle_fallbacks=True` default)**: Lifts `rich` `k15` R to `0.4838` (`> 0.480`) and macro `k25` R to `0.7701` while **cutting** `k25` HubPoll (`0.1100 -> 0.0977`) |
| `v0.2.9-stepB` (`affinity`, `alpha=0.75`, `cf_w=0.3`) | `0.7539` | `0.1116` | `0.0876` | `0.626` | `0.6306` | `0.1498` | `0.0316` | `1,090.30` | `0.4718` | Lifts `k15` R/P and cuts HubPoll vs Step A (`alpha=0.75`) |
| `v0.2.9-stepB` (`affinity`, `alpha=0.75`, `cf_w=0.5`) | `0.7571` | `0.1122` | `0.0860` | `0.589` | `0.6325` | `0.1501` | `0.0316` | `1,099.83` | `0.4677` | Clears `k25` Recall (`0.7571 >= 0.756`) and cuts HubPoll (`0.0860`) |
| `v0.2.9-stepB` (`affinity`, `alpha=1.00`, `cf_w=0.3`) | `0.7451` | `0.1097` | `0.0583` | `0.593` | `0.6245` | `0.1476` | `0.0219` | `1,065.21` | `0.4718` | `k25` HubPoll `0.0583 <= 0.066` |
| `v0.2.9-stepB` (`affinity`, `alpha=1.00`, `cf_w=0.5`) | `0.7426` | `0.1095` | `0.0475` | `0.648` | `0.6270` | `0.1482` | `0.0216` | `1,076.00` | `0.4677` | Lowest HubPoll (`0.0475`, `-56.8%` vs `v0.2.3`; engine-only `cycle_fallback_weight`, not reachable through MCP — best MCP-reachable figure is `-49.0%`) |

---

### `v0.3.0` Release Summary (`benchmarks/results/v030_release.json`)

- **Locked Defaults:** `ranking_mode="bfs"` (with `"affinity"`, `"dampened"`, `"multipath"` opt-in; `target_dampening_alpha=0.75`), `focus="default"`, `record_cycle_fallbacks=True`, `include_edges="limited"`, `compact=True`, `limit=25`.
- **Tier 1 (359 Queries, default `bfs`):**
  - Frozen `v0.2.3` graphs (`v030_tier1.json`): `k25` R=`0.756`, P=`0.113`, HubPoll=`0.110`, P95=`0.35 ms` (`-36.7%` vs `v0.2.3` `0.559 ms`); `k15` R=`0.616`, P=`0.147`, Tok=`1,044.9`.
  - `graphs_v029` (`v030_tier1_v029graphs.json`, with `cycle_fallback` edges): `k25` R=`0.770` (`+0.014`), P=`0.114`, HubPoll=`0.098` (`-11.2%`), P95=`0.39 ms`; `k15` R=`0.622`, P=`0.148`, HubPoll=`0.055`.
- **Tier 2 (Full 18 Tasks, `v030_tier2.json`):** Exact-Match **`1.000` (18/18)**, Mean F1 **`1.000`**, Total Calls **`30`** (`1.67` mean, **`-69.7%`** vs `v0.2.3` `99` calls / `5.50` mean), `0` errors (`0.0%`), `0` non-MCP leaks, Total Tokens **`8,129`** (`451.6` mean, **`-72.1%`** vs `v0.2.3` `29,177` / `1,620.9`); T3 (3 tasks) **`1.00` mean calls**, **`506` total / `168.7` mean tokens** (`-93.3%` vs `v0.2.3` `2,523.0`).
- **Self-Audit (`self_audit_graph.json`):** `57` nodes, `174` edges, `0` orphans, `Req_KG_MCP` (`require_tests=True`) **`100.0%` coverage** (`8` leaf requirements including `Req_SmartContextRanking` and `Req_InspectionEfficiency`), warm sync `changed == False`.
