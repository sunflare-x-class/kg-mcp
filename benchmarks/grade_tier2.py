"""Programmatic exact-match & F1 grader for Tier 2 using kg_mcp.telemetry."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from kg_mcp.engine import LayeredKnowledgeGraph
from kg_mcp.registry import LayerRegistry
from kg_mcp.storage import GraphStorage
from kg_mcp.telemetry import summarize_telemetry

BENCHMARKS_DIR = Path(__file__).resolve().parent
ROOT_DIR = BENCHMARKS_DIR.parent
MANIFEST_PATH = BENCHMARKS_DIR / "manifest.json"
TIER2_TASKS_PATH = BENCHMARKS_DIR / "tier2_tasks.json"
RAW_RESULTS_PATH = BENCHMARKS_DIR / "results" / "v023_tier2_raw.json"
TIER2_RESULTS_PATH = BENCHMARKS_DIR / "results" / "v023_tier2.json"

_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


def _extract_json_answer(raw_item: dict[str, Any]) -> dict[str, Any] | None:
    so = raw_item.get("structured_output")
    if isinstance(so, dict):
        return so
    resp = raw_item.get("response") or ""
    if not isinstance(resp, str) or not resp.strip():
        return None

    # Try full string first
    try:
        obj = json.loads(resp.strip())
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass

    # Try fenced code blocks
    fences = _FENCE_RE.findall(resp)
    for block in reversed(fences):
        try:
            obj = json.loads(block)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue

    # Try scanning lines or JSONDecoder raw_decode from the end
    decoder = json.JSONDecoder()
    candidates: list[dict[str, Any]] = []
    idx = 0
    while idx < len(resp):
        brace = resp.find("{", idx)
        if brace == -1:
            break
        try:
            obj, end = decoder.raw_decode(resp, brace)
            if isinstance(obj, dict):
                candidates.append(obj)
            idx = end
        except json.JSONDecodeError:
            idx = brace + 1
    return candidates[-1] if candidates else None


def _set_f1(pred: set[Any], gt: set[Any]) -> tuple[float, float, float]:
    if not pred and not gt:
        return 1.0, 1.0, 1.0
    if not pred or not gt:
        return 0.0, 0.0, 0.0
    tp = len(pred & gt)
    prec = tp / len(pred)
    rec = tp / len(gt)
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return round(prec, 4), round(rec, 4), round(f1, 4)


def _grade_task(
    task: dict[str, Any],
    pred: dict[str, Any] | None,
    graph: LayeredKnowledgeGraph,
) -> dict[str, Any]:
    arch = task["archetype"]
    gt = task["ground_truth"]

    if pred is None:
        return {"exact_match": 0, "f1": 0.0, "precision": 0.0, "recall": 0.0, "note": "unparseable_json"}

    if arch == "T1":
        pred_set = set(pred.get("affected_files") or [])
        gt_set = set(gt["affected_files"])
        p, r, f1 = _set_f1(pred_set, gt_set)
        return {"exact_match": int(pred_set == gt_set), "f1": f1, "precision": p, "recall": r}

    if arch == "T2":
        pred_set = set(pred.get("subclasses") or [])
        gt_set = set(gt["subclasses"])
        p, r, f1 = _set_f1(pred_set, gt_set)
        return {"exact_match": int(pred_set == gt_set), "f1": f1, "precision": p, "recall": r}

    if arch == "T3":
        raw_path = pred.get("path")
        if not gt["reachable"]:
            is_none = raw_path is None or raw_path == [] or (isinstance(raw_path, str) and raw_path.strip().upper() == "NONE")
            return {
                "exact_match": int(is_none),
                "f1": 1.0 if is_none else 0.0,
                "precision": 1.0 if is_none else 0.0,
                "recall": 1.0 if is_none else 0.0,
            }
        # Reachable: verify directed depends_on path in frozen graph
        src, tgt = gt["source"], gt["target"]
        dep_out = graph._outgoing.get("depends_on", {})
        if (
            isinstance(raw_path, list)
            and len(raw_path) >= 2
            and raw_path[0] == src
            and raw_path[-1] == tgt
            and all(raw_path[i + 1] in dep_out.get(raw_path[i], ()) for i in range(len(raw_path) - 1))
        ):
            return {"exact_match": 1, "f1": 1.0, "precision": 1.0, "recall": 1.0}
        pred_nodes = set(raw_path) if isinstance(raw_path, list) else set()
        gt_nodes = set(gt["shortest_path"] or [])
        p, r, f1 = _set_f1(pred_nodes, gt_nodes)
        return {"exact_match": 0, "f1": f1, "precision": p, "recall": r}

    if arch == "T4":
        pred_pr = set(pred.get("prerequisites") or [])
        pred_dp = set(pred.get("dependents") or [])
        gt_pr = set(gt["prerequisites"])
        gt_dp = set(gt["dependents"])
        exact = int(pred_pr == gt_pr and pred_dp == gt_dp)
        pred_tagged = {("prereq", x) for x in pred_pr} | {("dep", x) for x in pred_dp}
        gt_tagged = {("prereq", x) for x in gt_pr} | {("dep", x) for x in gt_dp}
        p, r, f1 = _set_f1(pred_tagged, gt_tagged)
        return {"exact_match": exact, "f1": f1, "precision": p, "recall": r}

    if arch == "T5":
        pred_order = pred.get("order") or []
        gt_nodes = gt["nodes"]
        constraints = gt["constraints"]
        if isinstance(pred_order, list) and len(pred_order) == len(gt_nodes) and set(pred_order) == set(gt_nodes):
            satisfied = sum(
                1 for pre, dep in constraints if pred_order.index(pre) < pred_order.index(dep)
            )
            exact = int(satisfied == len(constraints))
            frac = round(satisfied / len(constraints), 4)
            return {"exact_match": exact, "f1": frac, "precision": frac, "recall": frac}
        return {"exact_match": 0, "f1": 0.0, "precision": 0.0, "recall": 0.0}

    if arch == "T6":
        pred_pairs = {
            (str(m.get("class_id", "")), str(m.get("file_id", "")))
            for m in (pred.get("matches") or [])
            if isinstance(m, dict)
        }
        gt_pairs = {(m["class_id"], m["file_id"]) for m in gt["matches"]}
        p, r, f1 = _set_f1(pred_pairs, gt_pairs)
        return {"exact_match": int(pred_pairs == gt_pairs), "f1": f1, "precision": p, "recall": r}

    raise ValueError(f"Unknown archetype: {arch}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Grade Tier 2 benchmark raw results.")
    parser.add_argument(
        "--raw-input",
        default=str(RAW_RESULTS_PATH),
        help="Path to raw Tier 2 JSON results (default: benchmarks/results/v023_tier2_raw.json).",
    )
    parser.add_argument(
        "--output",
        default=str(TIER2_RESULTS_PATH),
        help="Path to write graded Tier 2 JSON results (default: benchmarks/results/v023_tier2.json).",
    )
    parser.add_argument(
        "--version",
        default="0.2.3",
        help="kg-mcp version label recorded in output JSON (default: 0.2.3).",
    )
    args = parser.parse_args(argv)
    raw_input_path = Path(args.raw_input)
    output_path = Path(args.output)

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    tasks_doc = json.loads(TIER2_TASKS_PATH.read_text(encoding="utf-8"))
    raw_doc = json.loads(raw_input_path.read_text(encoding="utf-8"))

    tasks_by_id = {t["task_id"]: t for t in tasks_doc["tasks"]}
    graphs: dict[str, LayeredKnowledgeGraph] = {}
    for repo, info in manifest["repos"].items():
        g = LayeredKnowledgeGraph(registry=LayerRegistry(), strict_types=True)
        GraphStorage(path=ROOT_DIR / info["graph_path"]).load(g)
        graphs[repo] = g

    graded_tasks: list[dict[str, Any]] = []
    agg_tool_calls: dict[str, dict[str, Any]] = {}

    for raw in raw_doc["results"]:
        tid = raw["task_id"]
        task = tasks_by_id[tid]
        repo = task["repo"]
        pred = _extract_json_answer(raw)
        grade = _grade_task(task, pred, graphs[repo])

        tel_path = ROOT_DIR / raw["telemetry_log_path"]
        tel = summarize_telemetry(tel_path)

        for tool_name, tstats in tel.get("per_tool", {}).items():
            b = agg_tool_calls.setdefault(
                tool_name,
                {"calls": 0, "errors": 0, "response_chars": 0, "weighted_ms": 0.0},
            )
            b["calls"] += tstats["calls"]
            b["errors"] += tstats["errors"]
            b["response_chars"] += round(tstats["avg_response_chars"] * tstats["calls"])
            b["weighted_ms"] += tstats["avg_ms"] * tstats["calls"]

        graded_tasks.append(
            {
                "task_id": tid,
                "repo": repo,
                "archetype": task["archetype"],
                "archetype_name": task["archetype_name"],
                "exact_match": grade["exact_match"],
                "f1": grade["f1"],
                "precision": grade["precision"],
                "recall": grade["recall"],
                "total_calls": tel["total_calls"],
                "error_calls": tel["error_calls"],
                "error_rate_percent": tel["error_rate_percent"],
                "errors_by_type": tel["errors_by_type"],
                "total_response_tokens_char4": tel["total_response_tokens_char4"],
                "per_tool": tel["per_tool"],
                "duration_seconds": raw["duration_seconds"],
                "non_kg_allowed_count": raw["hook_audit"].get("non_kg_allowed_count", 0),
                "hook_denied_count": raw["hook_audit"].get("denied", 0),
                "parsed_prediction": pred,
            }
        )

    def _summarize_group(items: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(items)
        tot_calls = sum(x["total_calls"] for x in items)
        tot_errs = sum(x["error_calls"] for x in items)
        tot_toks = sum(x["total_response_tokens_char4"] for x in items)
        return {
            "tasks": n,
            "exact_match_accuracy": round(sum(x["exact_match"] for x in items) / n, 4) if n else 0.0,
            "mean_f1": round(sum(x["f1"] for x in items) / n, 4) if n else 0.0,
            "total_calls": tot_calls,
            "mean_tool_calls": round(tot_calls / n, 2) if n else 0.0,
            "total_errors": tot_errs,
            "error_rate_percent": round((tot_errs / tot_calls) * 100.0, 2) if tot_calls else 0.0,
            "total_payload_tokens": tot_toks,
            "mean_payload_tokens": round(tot_toks / n, 1) if n else 0.0,
        }

    by_repo = {
        repo: _summarize_group([x for x in graded_tasks if x["repo"] == repo])
        for repo in manifest["repos"]
    }
    by_archetype = {
        arch: _summarize_group([x for x in graded_tasks if x["archetype"] == arch])
        for arch in ["T1", "T2", "T3", "T4", "T5", "T6"]
    }
    overall = _summarize_group(graded_tasks)

    per_tool_summary = {
        tname: {
            "calls": b["calls"],
            "errors": b["errors"],
            "avg_ms": round(b["weighted_ms"] / b["calls"], 2) if b["calls"] else 0.0,
            "total_tokens_char4": round(b["response_chars"] / 4),
            "avg_tokens_char4": round((b["response_chars"] / 4) / b["calls"], 1) if b["calls"] else 0.0,
        }
        for tname, b in sorted(agg_tool_calls.items(), key=lambda kv: (-kv[1]["calls"], kv[0]))
    }

    output = {
        "kg_mcp_version": args.version,
        "model": raw_doc["model"],
        "overall": overall,
        "by_repo": by_repo,
        "by_archetype": by_archetype,
        "per_tool_aggregate": per_tool_summary,
        "tasks": graded_tasks,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")

    print("=== Tier 2 Overall ===")
    print(json.dumps(overall, indent=2))
    print("\n=== Tier 2 By Repo ===")
    for r, m in by_repo.items():
        print(f"{r:<10} EM={m['exact_match_accuracy']:.3f} F1={m['mean_f1']:.3f} calls={m['mean_tool_calls']:.2f} err={m['error_rate_percent']}% toks={m['total_payload_tokens']}")
    print("\n=== Tier 2 By Archetype ===")
    for a, m in by_archetype.items():
        print(f"{a:<10} EM={m['exact_match_accuracy']:.3f} F1={m['mean_f1']:.3f} calls={m['mean_tool_calls']:.2f} err={m['error_rate_percent']}% toks={m['total_payload_tokens']}")
    print("\n=== Per-Tool Breakdown ===")
    for tname, b in per_tool_summary.items():
        print(f"{tname:<28} calls={b['calls']:>3} errors={b['errors']:>2} tokens={b['total_tokens_char4']:>6}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
