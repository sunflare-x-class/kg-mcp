# `kg-mcp` Stage 1 Ablation Ledger (`v0.2.3` → `v0.2.7`)

## Evaluation Invariants
- **Frozen Graphs:** All Tier 1 (`359` queries across `fastapi`, `rich`, `pytest`) and Tier 2 evaluations run strictly against the immutable `v0.2.3` AST graphs in `benchmarks/graphs/` (`fastapi` @ `0124309edd`, `rich` @ `3a109ccdff`, `pytest` @ `26a3e489cd`), verified via SHA-256 checksums against `benchmarks/manifest.json`.
- **Immutable Baseline:** `benchmarks/results/v023_baseline.json`, `benchmarks/results/v023_tier1.json`, `benchmarks/results/v023_tier2.json`, and `benchmarks/results/v023_tier2_raw.json` are never overwritten.
- **Keep-or-Guard Rule:** Any variant that degrades a gated primary metric relative to the preceding version is gated behind an opt-in parameter (`ranking_mode` / `focus`), preserving the winning default while recording the exact delta below.

---

## Tier 1 Retrieval Ablation (`no_part_of_k25` & `no_part_of_k15`, 359 Queries)

| Version (Variant) | `k25` Recall | `k25` Prec | `k25` Hit | `k25` HubPoll | `k25` Tokens | `k25` P95 (ms) | `k15` Recall | `k15` Prec | `k15` HubPoll | `k15` Tokens | Delta vs `v0.2.3` | Delta vs Prev | Gate Status |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- | :--- | :--- |
| `v0.2.3` (`bfs` baseline) | `0.7562` | `0.1132` | `0.9352` | `0.1100` | `1,876.64` | `0.559` | `0.6160` | `0.1473` | `0.0624` | `1,016.39` | — | — | **BASELINE** |
| `v0.2.4` (`dampened`, opt-in) | `0.7648` | `0.1146` | `0.9380` | `0.1310` | `1,918.76` | `0.718` | `0.6326` | `0.1509` | `0.0854` | `1,034.53` | `k25` R `+0.0086`, P `+0.0014`, Hub `+0.0210`; `k15` R `+0.0166` | `k25` R `+0.0086`, Hub `+0.0210` | **GUARDED (opt-in)**: Recall & Precision improved (`P95=0.718ms <= 1.50ms`), but `k25` HubPoll (`0.1310 > 0.075`) regressed because bridge-only `1/log2(d(u)+2)` promotes global hub targets imported by low-degree hop-1 files; default kept as `"bfs"`. |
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
| `v0.2.3` (Baseline) | Full 18 Tasks (`v023_tier2.json`) | `1.000` (18/18) | `1.000` | `42` | `2.33` | `38,091` | `2,116.2` | `0` (`0.00%`) | `0` | **BASELINE** |
| `v0.2.8` (`compact` defaults) | Targeted 16 Tasks (`v028.json`) | `1.000` (16/16) | `1.000` | `30` | `1.88` | `7,561` | `472.6` | `0` (`0.00%`) | `0` | **KEPT (all `v0.2.8` compact defaults)** |
| `v0.2.8` + `v0.2.7` T3 (Combined Projection) | 18 Tasks (`v028` 16 + `v027` `fastapi_T3`/`rich_T3`) | `1.000` (18/18) | `1.000` | `32` | `1.78` | `7,872` | `437.3` | `0` (`0.00%`) | `0` | **-79.3% Tokens**, **-23.8% Calls** vs `v0.2.3` |

#### `v0.2.8` Per-Archetype Breakdown (`benchmarks/results/v028.json`)

| Archetype | Tasks | Exact-Match | Mean Calls | Total Tokens | Mean Tokens | Gate Target | Result |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- |
| `T1` (`kg_search_nodes` + `kg_get_node`) | `3` | `1.000` | `2.00` | `1,872` | `624.0` | `T1 <= 1,100` mean tok | **PASS (`624.0 <= 1,100`)** |
| `T2` (`kg_get_ancestors` / `descendants`) | `3` | `1.000` | `2.00` | `987` | `329.0` | Preserve `1.000 EM` | **PASS (`1.000 EM`)** |
| `T3` (`pytest_T3` via `kg_find_path`) | `1` | `1.000` | `2.00` | `314` | `314.0` | `<= 2` calls, `<= 850` tok | **PASS (`2` calls, `314` tok vs `2,370` in `v0.2.7`)** |
| `T4` (`kg_get_node` direct inspection) | `3` | `1.000` | `1.00` | `1,394` | `464.7` | `T4 <= 600` mean tok | **PASS (`464.7 <= 600`)** |
| `T5` (`kg_topological_sort` scoped) | `3` | `1.000` | `2.67` | `1,405` | `468.3` | Preserve `1.000 EM` | **PASS (`1.000 EM`)** |
| `T6` (`kg_analyze_blast_radius` compact) | `3` | `1.000` | `1.67` | `1,589` | `529.7` | `T6 <= 3.00` calls | **PASS (`1.67 <= 3.00` calls)** |
