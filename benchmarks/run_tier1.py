"""Phase 2: Tier 1 Deterministic Retrieval Benchmark runner."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

from kg_mcp.engine import LayeredKnowledgeGraph
from kg_mcp.models import NodeType
from kg_mcp.registry import LayerRegistry
from kg_mcp.storage import GraphStorage

BENCHMARKS_DIR = Path(__file__).resolve().parent
ROOT_DIR = BENCHMARKS_DIR.parent
MANIFEST_PATH = BENCHMARKS_DIR / "manifest.json"
TIER1_DATASET_PATH = BENCHMARKS_DIR / "tier1_dataset.json"
TIER1_RESULTS_PATH = BENCHMARKS_DIR / "results" / "v023_tier1.json"

_NODE_LINE_RE = re.compile(r"^- `([^`]+)` \[([a-z_]+), hop=(\d+)\]")

CONFIGS: list[dict[str, Any]] = [
    {
        "name": "unfiltered_k15",
        "max_hops": 2,
        "exclude_relations": None,
        "direction": "both",
        "max_nodes": 15,
    },
    {
        "name": "no_part_of_k15",
        "max_hops": 2,
        "exclude_relations": ["part_of"],
        "direction": "both",
        "max_nodes": 15,
    },
    {
        "name": "no_part_of_k25",
        "max_hops": 2,
        "exclude_relations": ["part_of"],
        "direction": "both",
        "max_nodes": 25,
    },
    {
        "name": "outgoing_k15",
        "max_hops": 2,
        "exclude_relations": ["part_of"],
        "direction": "outgoing",
        "max_nodes": 15,
    },
]


def _nearest_rank_p95(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = max(0, min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1))
    return round(ordered[idx], 3)


def _compute_hub_files(graph: LayeredKnowledgeGraph) -> list[dict[str, Any]]:
    file_nodes = sorted(n.id for n in graph.list_nodes() if n.type == NodeType.FILE)
    file_set = set(file_nodes)
    dep_out = graph._outgoing.get("depends_on", {})
    dep_in = graph._incoming.get("depends_on", {})

    scored: list[tuple[int, int, int, str]] = []
    for fid in file_nodes:
        out_deg = sum(1 for n in dep_out.get(fid, ()) if n in file_set)
        in_deg = sum(1 for n in dep_in.get(fid, ()) if n in file_set)
        tot_deg = out_deg + in_deg
        scored.append((-tot_deg, -in_deg, -out_deg, fid))
    scored.sort()

    top_k = max(1, math.ceil(0.10 * len(file_nodes)))
    return [
        {
            "file_id": fid,
            "total_depends_on_degree": -neg_tot,
            "in_degree": -neg_in,
            "out_degree": -neg_out,
        }
        for neg_tot, neg_in, neg_out, fid in scored[:top_k]
    ]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _parse_exported_nodes(md: str, seed: str) -> tuple[list[tuple[str, str, int]], bool]:
    nodes: list[tuple[str, str, int]] = []
    for line in md.splitlines():
        m = _NODE_LINE_RE.match(line)
        if m:
            nid, ntype, hop_str = m.group(1), m.group(2), m.group(3)
            if nid != seed:
                nodes.append((nid, ntype, int(hop_str)))
    truncated = "Truncated at max_nodes=" in md
    return nodes, truncated


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Tier 1 deterministic retrieval benchmark.")
    parser.add_argument(
        "--output",
        default=str(TIER1_RESULTS_PATH),
        help="Path to write JSON results (default: benchmarks/results/v023_tier1.json).",
    )
    parser.add_argument(
        "--version",
        default="0.2.3",
        help="kg-mcp version label recorded in output JSON (default: 0.2.3).",
    )
    parser.add_argument(
        "--ranking-mode",
        default=None,
        help="Optional ranking_mode override passed to export_llm_context.",
    )
    parser.add_argument(
        "--focus",
        default=None,
        help="Optional focus preset override passed to export_llm_context.",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=None,
        help="Optional target_dampening_alpha override passed to export_llm_context.",
    )
    parser.add_argument(
        "--cycle-fallback-weight",
        type=float,
        default=None,
        help="Optional cycle_fallback_weight override passed to export_llm_context.",
    )
    parser.add_argument(
        "--graphs-dir",
        default=None,
        help="Optional directory containing <repo>.json graphs (skips frozen SHA-256 assertion when specified).",
    )
    args = parser.parse_args(argv)
    output_path = Path(args.output)

    export_kwargs: dict[str, Any] = {}
    if args.ranking_mode is not None:
        export_kwargs["ranking_mode"] = args.ranking_mode
    if args.focus is not None:
        export_kwargs["focus"] = args.focus
    if args.alpha is not None:
        export_kwargs["target_dampening_alpha"] = args.alpha
    if args.cycle_fallback_weight is not None:
        export_kwargs["cycle_fallback_weight"] = args.cycle_fallback_weight

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    dataset = json.loads(TIER1_DATASET_PATH.read_text(encoding="utf-8"))
    queries_by_repo: dict[str, list[dict[str, Any]]] = {}
    for q in dataset["queries"]:
        queries_by_repo.setdefault(q["repo"], []).append(q)

    graphs: dict[str, LayeredKnowledgeGraph] = {}
    hubs_by_repo: dict[str, list[dict[str, Any]]] = {}
    hub_sets_by_repo: dict[str, set[str]] = {}
    graphs_dir_override = Path(args.graphs_dir) if args.graphs_dir is not None else None

    for repo, info in manifest["repos"].items():
        if graphs_dir_override is not None:
            graph_file = graphs_dir_override / f"{repo}.json"
        else:
            graph_file = ROOT_DIR / info["graph_path"]
            actual_sha = _sha256_file(graph_file)
            assert actual_sha == info["graph_sha256"], (
                f"Frozen graph checksum mismatch for {repo}: {actual_sha} != {info['graph_sha256']}"
            )
        g = LayeredKnowledgeGraph(registry=LayerRegistry(), strict_types=True)
        GraphStorage(path=graph_file).load(g)
        graphs[repo] = g
        hubs = _compute_hub_files(g)
        hubs_by_repo[repo] = hubs
        hub_sets_by_repo[repo] = {h["file_id"] for h in hubs}

    results_by_repo: dict[str, dict[str, Any]] = {}
    macro_by_config: dict[str, dict[str, Any]] = {}

    for cfg in CONFIGS:
        cfg_name = cfg["name"]
        repo_metrics_list: list[dict[str, Any]] = []

        for repo in manifest["repos"]:
            g = graphs[repo]
            hub_set = hub_sets_by_repo[repo]
            queries = queries_by_repo.get(repo, [])

            recalls: list[float] = []
            precisions: list[float] = []
            hits: list[float] = []
            hub_pollutions: list[float] = []
            truncations: list[float] = []
            tokens_list: list[int] = []
            latencies_ms: list[float] = []
            pollutant_counts: Counter[str] = Counter()

            for q in queries:
                seed = q["seed"]
                targets = set(q["targets"])

                t0 = time.perf_counter()
                md = g.export_llm_context(
                    seed_node_id=seed,
                    max_hops=cfg["max_hops"],
                    exclude_relations=cfg["exclude_relations"],
                    direction=cfg["direction"],
                    max_nodes=cfg["max_nodes"],
                    **export_kwargs,
                )
                elapsed_ms = (time.perf_counter() - t0) * 1000.0

                exported_nodes, truncated = _parse_exported_nodes(md, seed)
                exported_files = {nid for nid, ntype, _hop in exported_nodes if ntype == "file"}
                hop2_nodes = [nid for nid, ntype, hop in exported_nodes if hop == 2]
                hop2_pollutants = [
                    nid
                    for nid, ntype, hop in exported_nodes
                    if hop == 2 and ntype == "file" and nid in hub_set and nid not in targets
                ]
                for p in hop2_pollutants:
                    pollutant_counts[p] += 1

                tp = len(exported_files & targets)
                recall = tp / len(targets) if targets else 0.0
                precision = tp / len(exported_files) if exported_files else 0.0
                hit = 1.0 if tp >= 1 else 0.0
                hub_poll = len(hop2_pollutants) / len(hop2_nodes) if hop2_nodes else 0.0

                recalls.append(recall)
                precisions.append(precision)
                hits.append(hit)
                hub_pollutions.append(hub_poll)
                truncations.append(1.0 if truncated else 0.0)
                tokens_list.append(len(md) // 4)
                latencies_ms.append(elapsed_ms)

            n = len(queries)
            metrics = {
                "queries": n,
                "recall_at_k": round(sum(recalls) / n, 4) if n else 0.0,
                "precision_at_k": round(sum(precisions) / n, 4) if n else 0.0,
                "hit_at_k": round(sum(hits) / n, 4) if n else 0.0,
                "hub_pollution_rate": round(sum(hub_pollutions) / n, 4) if n else 0.0,
                "truncation_rate": round(sum(truncations) / n, 4) if n else 0.0,
                "mean_tokens": round(sum(tokens_list) / n, 2) if n else 0.0,
                "mean_latency_ms": round(sum(latencies_ms) / n, 3) if n else 0.0,
                "p95_latency_ms": _nearest_rank_p95(latencies_ms),
                "top_hop2_pollutants": [
                    {"file_id": fid, "count": cnt}
                    for fid, cnt in pollutant_counts.most_common(10)
                ],
            }
            results_by_repo.setdefault(repo, {})[cfg_name] = metrics
            repo_metrics_list.append(metrics)

        k_repos = len(repo_metrics_list)
        macro_by_config[cfg_name] = {
            "recall_at_k": round(sum(m["recall_at_k"] for m in repo_metrics_list) / k_repos, 4),
            "precision_at_k": round(sum(m["precision_at_k"] for m in repo_metrics_list) / k_repos, 4),
            "hit_at_k": round(sum(m["hit_at_k"] for m in repo_metrics_list) / k_repos, 4),
            "hub_pollution_rate": round(
                sum(m["hub_pollution_rate"] for m in repo_metrics_list) / k_repos, 4
            ),
            "truncation_rate": round(sum(m["truncation_rate"] for m in repo_metrics_list) / k_repos, 4),
            "mean_tokens": round(sum(m["mean_tokens"] for m in repo_metrics_list) / k_repos, 2),
            "mean_latency_ms": round(
                sum(m["mean_latency_ms"] for m in repo_metrics_list) / k_repos, 3
            ),
            "p95_latency_ms": round(
                sum(m["p95_latency_ms"] for m in repo_metrics_list) / k_repos, 3
            ),
        }

    # Aggregate top pollutants across no_part_of_k25 (all repos combined)
    overall_pollutants: list[dict[str, Any]] = []
    for repo in manifest["repos"]:
        deg_lookup = {h["file_id"]: h["total_depends_on_degree"] for h in hubs_by_repo[repo]}
        for item in results_by_repo[repo]["no_part_of_k25"]["top_hop2_pollutants"]:
            overall_pollutants.append(
                {
                    "repo": repo,
                    "file_id": item["file_id"],
                    "hop2_pollution_count_no_part_of_k25": item["count"],
                    "depends_on_degree": deg_lookup.get(item["file_id"], 0),
                }
            )
    overall_pollutants.sort(key=lambda x: -x["hop2_pollution_count_no_part_of_k25"])

    output: dict[str, Any] = {
        "kg_mcp_version": args.version,
        "configs": CONFIGS,
        "hub_files_top10pct": hubs_by_repo,
        "by_repo": results_by_repo,
        "macro_average": macro_by_config,
        "top_hop2_pollutants_overall": overall_pollutants[:10],
    }
    if args.ranking_mode is not None:
        output["ranking_mode"] = args.ranking_mode
    if args.focus is not None:
        output["focus"] = args.focus
    if args.alpha is not None:
        output["target_dampening_alpha"] = args.alpha
    if args.cycle_fallback_weight is not None:
        output["cycle_fallback_weight"] = args.cycle_fallback_weight
    if args.graphs_dir is not None:
        output["graphs_dir"] = args.graphs_dir
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")

    print("=== Tier 1 Macro-Average Results ===")
    header = f"{'Config':<16} {'Recall':>8} {'Prec':>8} {'Hit@K':>8} {'HubPoll':>8} {'Trunc':>8} {'Tokens':>8} {'P95ms':>8}"
    print(header)
    for cfg in CONFIGS:
        m = macro_by_config[cfg["name"]]
        print(
            f"{cfg['name']:<16} {m['recall_at_k']:>8.3f} {m['precision_at_k']:>8.3f} "
            f"{m['hit_at_k']:>8.3f} {m['hub_pollution_rate']:>8.3f} {m['truncation_rate']:>8.3f} "
            f"{m['mean_tokens']:>8.1f} {m['p95_latency_ms']:>8.2f}"
        )
    print(f"\nSaved {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
