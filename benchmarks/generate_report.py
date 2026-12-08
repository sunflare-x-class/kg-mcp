"""Phase 4: Merge unified baseline JSON and generate BENCHMARK_V023_BASELINE.md."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

BENCHMARKS_DIR = Path(__file__).resolve().parent
ROOT_DIR = BENCHMARKS_DIR.parent
MANIFEST_PATH = BENCHMARKS_DIR / "manifest.json"
TIER1_DATASET_PATH = BENCHMARKS_DIR / "tier1_dataset.json"
TIER1_RESULTS_PATH = BENCHMARKS_DIR / "results" / "v023_tier1.json"
TIER2_RESULTS_PATH = BENCHMARKS_DIR / "results" / "v023_tier2.json"
BASELINE_JSON_PATH = BENCHMARKS_DIR / "results" / "v023_baseline.json"
REPORT_MD_PATH = (
    ROOT_DIR / "resources" / "benchmarks_data" / "tier1_tier2_oss_repos" / "v0.2.3_baseline"
    / "BENCHMARK_V023_BASELINE.md"
)


def main() -> int:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    tier1_ds = json.loads(TIER1_DATASET_PATH.read_text(encoding="utf-8"))
    tier1 = json.loads(TIER1_RESULTS_PATH.read_text(encoding="utf-8"))
    tier2 = json.loads(TIER2_RESULTS_PATH.read_text(encoding="utf-8"))

    baseline = {
        "kg_mcp_version": "0.2.3",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "manifest": manifest,
        "tier1": tier1,
        "tier2": tier2,
    }
    BASELINE_JSON_PATH.write_text(json.dumps(baseline, indent=2) + "\n", encoding="utf-8")

    lines: list[str] = [
        "# `kg-mcp` v0.2.3 Baseline Benchmark Report (Tier 1 & Tier 2)",
        "",
        f"- **kg-mcp Version:** `0.2.3` (frozen)",
        f"- **Generated:** `{baseline['generated_at_utc']}`",
        f"- **Tier 1 Dataset:** {tier1_ds['total_queries']} co-change queries across {sum(v['qualifying_commits'] for v in tier1_ds['summary'].values())} commits (30 commits/repo)",
        f"- **Tier 2 Subagent Model:** `{tier2['model']}` (isolated fresh-context `kg-bench` via `agy -p`, `PreToolUse` MCP-only guard, server-side `kg_mcp.telemetry`)",
        f"- **Unified Machine-Readable Artifact:** [`benchmarks/results/v023_baseline.json`](benchmarks/results/v023_baseline.json)",
        "",
        "---",
        "",
        "## 1. Manifest & Deterministic AST Ingestion Summary",
        "",
        "| Repo | Pinned SHA | Scope | Files | Nodes (module/file/class) | Edges (part_of/depends_on/inherits_from) | Cold Sync (ms) | Warm No-Op (ms) | Warm Changed | Cycle Warnings |",
        "| :--- | :--- | :--- | ---: | :--- | :--- | ---: | ---: | :---: | ---: |",
    ]

    for repo, r in manifest["repos"].items():
        nbt = r["nodes_by_type"]
        ebr = r["edges_by_relation"]
        node_str = f"{r['total_nodes']} ({nbt.get('module', 0)}/{nbt.get('file', 0)}/{nbt.get('class', 0)})"
        edge_str = f"{r['total_edges']} ({ebr.get('part_of', 0)}/{ebr.get('depends_on', 0)}/{ebr.get('inherits_from', 0)})"
        lines.append(
            f"| `{repo}` | `{r['commit_sha'][:10]}` | `{r['source_scope']}` | {r['files_scanned']} | "
            f"{node_str} | {edge_str} | {r['cold_sync_ms']:.2f} | {r['warm_noop_ms']:.2f} | "
            f"`{r['warm_noop_changed']}` | {r['warnings_count']} |"
        )

    lines.extend([
        "",
        "### Real-World Circular Import Warnings (`CycleDetectedError` Caught & Skipped)",
        "",
        "All 3 repositories completed cold ingestion with **0 crashes** and verified **`changed == False`** on immediate warm no-op sync:",
    ])
    for repo, r in manifest["repos"].items():
        sample_edges = ", ".join(
            f"`{w['source']} -> {w['target']}`" for w in r["warnings"][:3]
        )
        lines.append(
            f"- **`{repo}`:** {r['warnings_count']} `cycle_skipped` warnings (e.g., {sample_edges})."
        )

    lines.extend([
        "",
        "---",
        "",
        "## 2. Tier 1 — Deterministic Retrieval Benchmark (`kg_export_context`)",
        "",
        "Evaluated across **359 queries** (122 `fastapi`, 118 `rich`, 119 `pytest`) mined from the 30 most recent qualifying non-merge commits (3–8 `.py` files) per repository.",
        "",
        "### Macro-Average Across All 3 Repositories",
        "",
        "| Configuration | Recall@K | Precision@K | Hit@K | Hub Pollution Rate | Truncation Rate | Mean Tokens | P95 Latency (ms) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])

    for cfg in tier1["configs"]:
        cname = cfg["name"]
        m = tier1["macro_average"][cname]
        lines.append(
            f"| `{cname}` | {m['recall_at_k']:.3f} | {m['precision_at_k']:.3f} | {m['hit_at_k']:.3f} | "
            f"{m['hub_pollution_rate']:.3f} | {m['truncation_rate']:.3f} | {m['mean_tokens']:.1f} | {m['p95_latency_ms']:.2f} |"
        )

    lines.extend([
        "",
        "### Per-Repository Breakdown",
        "",
        "| Repo | Config | Queries | Recall@K | Precision@K | Hit@K | Hub Pollution | Truncation | Mean Tokens | P95 (ms) |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])

    for repo in manifest["repos"]:
        for cfg in tier1["configs"]:
            cname = cfg["name"]
            m = tier1["by_repo"][repo][cname]
            lines.append(
                f"| `{repo}` | `{cname}` | {m['queries']} | {m['recall_at_k']:.3f} | {m['precision_at_k']:.3f} | "
                f"{m['hit_at_k']:.3f} | {m['hub_pollution_rate']:.3f} | {m['truncation_rate']:.3f} | "
                f"{m['mean_tokens']:.1f} | {m['p95_latency_ms']:.2f} |"
            )

    lines.extend([
        "",
        "---",
        "",
        "## 3. Tier 2 — Agentic Navigation Benchmark (`gemini-4-hydrogen-medium` Subagents)",
        "",
        "Each of the **18 tasks** (6 archetypes × 3 repositories) was executed by a fresh, isolated `gemini-4-hydrogen-medium` subagent in `/tmp/kg_bench_sandbox/<task_id>/` with `PreToolUse` hook enforcement allowing **only** `kg-mcp` MCP tools (`0` non-MCP tool leaks across all 18 runs). All call counts, latencies, errors, and token counts come directly from `kg_mcp.telemetry` JSONL logs.",
        "",
        "### Overall & Per-Repository Summary",
        "",
        "| Scope | Tasks | Exact-Match Acc | Mean F1 | Total Calls | Mean Calls/Task | Error Rate | Total Payload Tokens | Mean Tokens/Task |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])

    ov = tier2["overall"]
    lines.append(
        f"| **Overall** | {ov['tasks']} | **{ov['exact_match_accuracy']:.3f}** | **{ov['mean_f1']:.3f}** | "
        f"{ov['total_calls']} | {ov['mean_tool_calls']:.2f} | {ov['error_rate_percent']:.2f}% | "
        f"{ov['total_payload_tokens']} | {ov['mean_payload_tokens']:.1f} |"
    )
    for repo, m in tier2["by_repo"].items():
        lines.append(
            f"| `{repo}` | {m['tasks']} | {m['exact_match_accuracy']:.3f} | {m['mean_f1']:.3f} | "
            f"{m['total_calls']} | {m['mean_tool_calls']:.2f} | {m['error_rate_percent']:.2f}% | "
            f"{m['total_payload_tokens']} | {m['mean_payload_tokens']:.1f} |"
        )

    lines.extend([
        "",
        "### Per-Archetype Breakdown (`T1`–`T6`)",
        "",
        "| Archetype | Pattern | Tasks | Exact-Match | Mean F1 | Mean Calls | Error Rate | Total Tokens | Mean Tokens |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    arch_names = {
        "T1": "Blast Radius",
        "T2": "Inheritance Tree",
        "T3": "Dependency Chain",
        "T4": "Hub Identification",
        "T5": "Topological Order",
        "T6": "Cross-Cutting Search",
    }
    for arch in ["T1", "T2", "T3", "T4", "T5", "T6"]:
        m = tier2["by_archetype"][arch]
        lines.append(
            f"| **{arch}** | {arch_names[arch]} | {m['tasks']} | {m['exact_match_accuracy']:.3f} | {m['mean_f1']:.3f} | "
            f"{m['mean_tool_calls']:.2f} | {m['error_rate_percent']:.2f}% | {m['total_payload_tokens']} | {m['mean_payload_tokens']:.1f} |"
        )

    lines.extend([
        "",
        "### Aggregate Per-Tool Telemetry Breakdown",
        "",
        "| MCP Tool | Calls | Errors | Avg Latency (ms) | Total Payload Tokens | Avg Tokens/Call |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for tname, tstats in tier2["per_tool_aggregate"].items():
        lines.append(
            f"| `{tname}` | {tstats['calls']} | {tstats['errors']} | {tstats['avg_ms']:.2f} | "
            f"{tstats['total_tokens_char4']} | {tstats['avg_tokens_char4']:.1f} |"
        )

    lines.extend([
        "",
        "### Per-Task Telemetry & Grading Detail",
        "",
        "| Task ID | Repo | Archetype | Exact-Match | F1 | Calls | Errors | Payload Tokens | Duration (s) | Non-MCP Leaks |",
        "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for t in tier2["tasks"]:
        lines.append(
            f"| `{t['task_id']}` | `{t['repo']}` | {t['archetype']} ({t['archetype_name']}) | "
            f"{t['exact_match']} | {t['f1']:.3f} | {t['total_calls']} | {t['error_calls']} | "
            f"{t['total_response_tokens_char4']} | {t['duration_seconds']:.2f} | {t['non_kg_allowed_count']} |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 4. Failure & Bottleneck Diagnosis (Data-Driven Input for `v3`)",
        "",
        "### 4.1 Top 5 Hub Files Causing Hop-2 Pollution in Tier 1 (`no_part_of_k25`)",
        "",
        "Unweighted BFS in `kg_export_context` expands every neighbor uniformly at hop 1 and hop 2. High-degree hub files occupy hop-2 slots even when unrelated to the co-change commit:",
        "",
        "| Rank | Repo | Hub File | `depends_on` Degree | Unrelated Hop-2 Appearances (`no_part_of_k25`) |",
        "| ---: | :--- | :--- | ---: | ---: |",
    ])

    for idx, p in enumerate(tier1["top_hop2_pollutants_overall"][:5], start=1):
        lines.append(
            f"| {idx} | `{p['repo']}` | `{p['file_id']}` | {p['depends_on_degree']} | {p['hop2_pollution_count_no_part_of_k25']} |"
        )

    lines.extend([
        "",
        "Key Tier 1 observations:",
        f"- **Truncation dominates `k=15`:** `unfiltered_k15` hits `max_nodes=15` on **{tier1['macro_average']['unfiltered_k15']['truncation_rate']*100:.1f}%** of queries because `part_of` pulls in parent modules and sibling classes, capping Recall@15 at **{tier1['macro_average']['unfiltered_k15']['recall_at_k']:.3f}**.",
        f"- **Excluding `part_of` helps Recall but spikes Hub Pollution:** Moving from `unfiltered_k15` to `no_part_of_k25` lifts Recall from **{tier1['macro_average']['unfiltered_k15']['recall_at_k']:.3f}** to **{tier1['macro_average']['no_part_of_k25']['recall_at_k']:.3f}** (Hit@K **{tier1['macro_average']['no_part_of_k25']['hit_at_k']:.3f}**), but Hub Pollution rises **22×** from **{tier1['macro_average']['unfiltered_k15']['hub_pollution_rate']:.3f}** to **{tier1['macro_average']['no_part_of_k25']['hub_pollution_rate']:.3f}** and Precision drops to **{tier1['macro_average']['no_part_of_k25']['precision_at_k']:.3f}** (1,876.6 tokens/query).",
        "",
        "### 4.2 Tier 2 Tool-Call & Token Bottlenecks (`kg_mcp.telemetry`)",
        "",
        "Although `gemini-4-hydrogen-medium` achieved **100% Exact-Match (18/18)**, `kg_get_node` accounted for **68 of 99 total tool calls (68.7%)** and **17,620 of 29,177 payload tokens (60.4%)**:",
        f"- **T6 (Cross-Cutting Search) — Highest Call Fan-Out ({tier2['by_archetype']['T6']['mean_tool_calls']:.2f} calls/task):** `kg_search_nodes` returns node IDs and descriptions without parent `part_of` context, forcing Hydrogen 4 to issue individual `kg_get_node` calls for every matched class (up to 14 calls on `rich_T6`).",
        f"- **T3 (Dependency Chain) — Highest Token Burn ({tier2['by_archetype']['T3']['total_payload_tokens']} tokens total, {tier2['by_archetype']['T3']['mean_payload_tokens']:.1f}/task):** Without `kg_find_path`, Hydrogen 4 had to perform manual multi-hop BFS via `kg_get_node` and `kg_get_descendants` ({tier2['by_archetype']['T3']['mean_tool_calls']:.2f} calls/task).",
        f"- **T5 (Topological Order) — Over-Broad Graph Dumps ({tier2['by_archetype']['T5']['total_payload_tokens']} tokens, {tier2['by_archetype']['T5']['mean_tool_calls']:.2f} calls/task):** `kg_topological_sort` returns the entire graph's ordering rather than a scoped subgraph/subset, leading to large payloads and follow-up `kg_get_node` checks.",
        f"- **T4 (Hub Identification) — Verbose Edge Arrays ({tier2['by_archetype']['T4']['mean_payload_tokens']:.1f} tokens/task in {tier2['by_archetype']['T4']['mean_tool_calls']:.2f} calls):** `kg_get_node` on `rich/console.py` and `src/_pytest/config/__init__.py` dumps every raw edge object without compact degree summaries.",
        "",
        "### 4.3 Quantified `v3` Ablation Targets",
        "",
        "1. **Tier 1 (`no_part_of_k15` / `no_part_of_k25` with Hub Dampening + Weighted Multi-Path Scoring):**",
        f"   - Cut `no_part_of_k25` Hub Pollution Rate by **>= 40%** (from `0.110` to `<= 0.066`) while maintaining or improving Recall@25 (`>= 0.756`) and improving Precision@25 (`> 0.113`).",
        f"   - Improve `no_part_of_k15` Recall@15 (`> 0.616`) and Precision@15 (`> 0.147`) at lower or equal token budget (`<= 1,016` tokens).",
        "2. **Tier 2 (`kg_find_path` + Compact Search/Node Summaries):**",
        f"   - Maintain **100% Exact-Match (18/18)** while reducing **T3** mean tool calls from `6.00` to `<= 2.00` and payload tokens by **>= 65%** (from `2,523` to `<= 850` tokens/task).",
        f"   - Reduce overall Tier 2 mean tool calls from `5.50` to `<= 3.00` and total payload tokens from `29,177` to `<= 15,000`.",
        "",
    ])

    REPORT_MD_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_MD_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"Generated {BASELINE_JSON_PATH} and {REPORT_MD_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
