"""Phase 3: Tier 2 Agentic Navigation Benchmark using isolated Hydrogen 4 subagents."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from kg_mcp.telemetry import summarize_telemetry

BENCHMARKS_DIR = Path(__file__).resolve().parent
ROOT_DIR = BENCHMARKS_DIR.parent
VENV_PYTHON = ROOT_DIR / ".venv" / "bin" / "python"
MANIFEST_PATH = BENCHMARKS_DIR / "manifest.json"
TIER2_TASKS_PATH = BENCHMARKS_DIR / "tier2_tasks.json"
TELEMETRY_DIR = BENCHMARKS_DIR / "telemetry"
RAW_RESULTS_PATH = BENCHMARKS_DIR / "results" / "v023_tier2_raw.json"
SANDBOX_BASE = Path("/tmp/kg_bench_sandbox")

MODEL_ID = "gemini-4-hydrogen-medium"
TIMEOUT_SEC = 240

PRE_TOOL_GUARD_SOURCE = '''#!/usr/bin/env python3
"""PreToolUse isolation guard: allow ONLY kg-mcp MCP tools."""
import json
import sys
from pathlib import Path

AUDIT_PATH = Path(__file__).resolve().parent / "hook_audit.jsonl"

def main() -> int:
    payload = json.load(sys.stdin)
    tool_call = payload.get("toolCall") or {}
    name = str(tool_call.get("name") or "")
    args = tool_call.get("args") or {}

    allowed = False
    reason = "Benchmark isolation: only kg-mcp MCP tools are permitted."

    if name.startswith("kg_") or "kg-mcp" in name:
        allowed = True
    elif name == "call_mcp_tool":
        server_name = str(args.get("ServerName") or args.get("serverName") or "")
        if "kg-mcp" in server_name:
            allowed = True
    elif name in ("read_file", "view_file"):
        path_str = str(args.get("Path") or args.get("path") or "")
        if "/.gemini/antigravity-cli/mcp/" in path_str and "kg-mcp" in path_str:
            allowed = True

    decision = "allow" if allowed else "deny"
    record = {
        "tool": name,
        "args_keys": sorted(args.keys()) if isinstance(args, dict) else [],
        "server": args.get("ServerName") if isinstance(args, dict) else None,
        "mcp_tool": args.get("ToolName") if isinstance(args, dict) else None,
        "decision": decision,
    }
    with AUDIT_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\\n")

    if allowed:
        print(json.dumps({"decision": "allow"}))
    else:
        print(json.dumps({"decision": "deny", "reason": reason}))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
'''


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _prepare_sandbox(
    sandbox_dir: Path,
    graph_src_path: Path,
    telemetry_log_path: Path,
    schema: dict[str, Any],
    *,
    inherit_mcp: bool = False,
) -> Path:
    if sandbox_dir.exists():
        shutil.rmtree(sandbox_dir)
    sandbox_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-q"], cwd=str(sandbox_dir), check=True)

    sandbox_graph = sandbox_dir / "graph.json"
    shutil.copy2(graph_src_path, sandbox_graph)

    if telemetry_log_path.exists():
        telemetry_log_path.unlink()
    telemetry_log_path.parent.mkdir(parents=True, exist_ok=True)

    plugin_dir = sandbox_dir / ".agents" / "plugins" / "kg-mcp-bench"
    plugin_dir.mkdir(parents=True, exist_ok=True)
    (plugin_dir / "plugin.json").write_text(
        json.dumps({"name": "kg-mcp-bench"}, indent=2) + "\n", encoding="utf-8"
    )

    mcp_cfg = {
        "mcpServers": {
            "kg-mcp": {
                "command": str(VENV_PYTHON),
                "args": [
                    "-m",
                    "kg_mcp.server",
                    "--db-path",
                    str(sandbox_graph),
                    "--strict-types",
                    "--log-path",
                    str(telemetry_log_path),
                    "--log-verbose",
                ],
                "env": {
                    "KG_MCP_LOG_PATH": str(telemetry_log_path),
                    "KG_MCP_TELEMETRY_LOG": str(telemetry_log_path),
                },
            }
        }
    }
    (plugin_dir / "mcp_config.json").write_text(
        json.dumps(mcp_cfg, indent=2) + "\n", encoding="utf-8"
    )

    guard_path = plugin_dir / "pre_tool_guard.py"
    guard_path.write_text(PRE_TOOL_GUARD_SOURCE, encoding="utf-8")
    guard_path.chmod(0o755)

    hooks_cfg = {
        "kg-bench-isolation": {
            "PreToolUse": [
                {
                    "matcher": "*",
                    "hooks": [
                        {
                            "type": "command",
                            "command": f"{VENV_PYTHON} {guard_path}",
                            "timeout": 10,
                        }
                    ],
                }
            ]
        }
    }
    (plugin_dir / "hooks.json").write_text(
        json.dumps(hooks_cfg, indent=2) + "\n", encoding="utf-8"
    )

    agent_dir = sandbox_dir / ".agents" / "agents" / "kg-bench"
    agent_dir.mkdir(parents=True, exist_ok=True)
    agent_md = f"""---
name: kg-bench
description: Isolated kg-mcp Tier 2 benchmark agent
mainAgent: true
subagent: true
inheritMcp: {str(inherit_mcp).lower()}
commandExecutionPolicy: off
---

# System Prompt
You are an isolated benchmark agent evaluating `kg-mcp`.
You have access ONLY to the `kg-mcp` MCP server.
You MUST answer the user's question strictly by querying `kg-mcp` tools (`kg_get_node`, `kg_search_nodes`, `kg_analyze_blast_radius`, `kg_importers`, `kg_imports`, `kg_subclasses`, `kg_bases`, `kg_packages`, `kg_find_path`, `kg_export_context`, `kg_graph_stats`, `kg_topological_sort`, `kg_list_schema`).
Do NOT mutate the graph (never call add/remove/update/sync tools).
Do NOT attempt to read source files or run shell commands.
Return ONLY valid JSON matching the requested schema.
"""
    (agent_dir / "agent.md").write_text(agent_md, encoding="utf-8")

    schema_path = sandbox_dir / "schema.json"
    schema_path.write_text(json.dumps(schema, indent=2) + "\n", encoding="utf-8")
    return schema_path


def _read_hook_audit(sandbox_dir: Path) -> dict[str, Any]:
    audit_path = sandbox_dir / ".agents" / "plugins" / "kg-mcp-bench" / "hook_audit.jsonl"
    if not audit_path.exists():
        return {"total_hook_events": 0, "allowed": 0, "denied": 0, "tools": []}
    events = [json.loads(line) for line in audit_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    allowed = sum(1 for e in events if e.get("decision") == "allow")
    denied = sum(1 for e in events if e.get("decision") == "deny")
    non_kg_allowed = [
        e for e in events
        if e.get("decision") == "allow"
        and not (
            str(e.get("tool", "")).startswith("kg_")
            or "kg-mcp" in str(e.get("tool", ""))
            or (e.get("tool") == "call_mcp_tool" and "kg-mcp" in str(e.get("server") or ""))
            or e.get("tool") in ("read_file", "view_file")
        )
    ]
    return {
        "total_hook_events": len(events),
        "allowed": allowed,
        "denied": denied,
        "non_kg_allowed_count": len(non_kg_allowed),
        "events": events,
    }


def _run_single_task(
    task: dict[str, Any],
    manifest: dict[str, Any],
    *,
    inherit_mcp: bool = False,
    telemetry_dir: Path = TELEMETRY_DIR,
    telemetry_override: Path | None = None,
) -> dict[str, Any]:
    task_id = task["task_id"]
    repo = task["repo"]
    graph_src = ROOT_DIR / manifest["repos"][repo]["graph_path"]
    telemetry_log = (telemetry_override or (telemetry_dir / f"tier2_{repo}_{task_id}.jsonl")).resolve()
    sandbox_dir = SANDBOX_BASE / task_id

    schema_path = _prepare_sandbox(
        sandbox_dir=sandbox_dir,
        graph_src_path=graph_src,
        telemetry_log_path=telemetry_log,
        schema=task["schema"],
        inherit_mcp=inherit_mcp,
    )

    cmd = [
        "agy",
        "-p",
        task["prompt"],
        "--model",
        MODEL_ID,
        "--agent",
        "kg-bench",
        "--disable-slash-commands",
        "--dangerously-skip-permissions",
        "--output-format",
        "json",
        "--json-schema",
        str(schema_path),
        "--print-timeout",
        f"{TIMEOUT_SEC}s",
    ]

    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        cwd=str(sandbox_dir),
        capture_output=True,
        text=True,
        timeout=TIMEOUT_SEC + 30,
    )
    wall_s = round(time.perf_counter() - t0, 2)

    parsed_out: dict[str, Any] = {}
    parse_error: str | None = None
    if proc.stdout.strip():
        try:
            parsed_out = json.loads(proc.stdout.strip())
        except json.JSONDecodeError as exc:
            parse_error = f"JSONDecodeError: {exc}"
    else:
        parse_error = f"Empty stdout (returncode={proc.returncode}, stderr={proc.stderr[:400]})"

    telemetry_summary: dict[str, Any] | None = None
    if telemetry_log.exists():
        telemetry_summary = summarize_telemetry(telemetry_log)

    hook_audit = _read_hook_audit(sandbox_dir)

    return {
        "task_id": task_id,
        "repo": repo,
        "archetype": task["archetype"],
        "archetype_name": task["archetype_name"],
        "returncode": proc.returncode,
        "status": parsed_out.get("status", "ERROR"),
        "error": parsed_out.get("error") or parse_error,
        "conversation_id": parsed_out.get("conversation_id"),
        "duration_seconds": parsed_out.get("duration_seconds", wall_s),
        "wall_seconds": wall_s,
        "num_turns": parsed_out.get("num_turns"),
        "usage": parsed_out.get("usage", {}),
        "structured_output": parsed_out.get("structured_output"),
        "response": parsed_out.get("response"),
        "telemetry_log_path": str(telemetry_log.relative_to(ROOT_DIR)),
        "telemetry_summary": telemetry_summary,
        "hook_audit": {k: v for k, v in hook_audit.items() if k != "events"},
        "stderr_tail": proc.stderr[-500:] if proc.stderr else "",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Tier 2 isolated Hydrogen 4 benchmark.")
    parser.add_argument("--smoke-test", action="store_true", help="Run single isolation smoke test.")
    parser.add_argument("--inherit-mcp", action="store_true", default=True, help="Set inheritMcp: true in agent.md.")
    parser.add_argument("--workers", type=int, default=1, help="Parallel task workers (default: 1).")
    parser.add_argument("--only", nargs="*", help="Run only specific task_ids (e.g. fastapi_T1).")
    parser.add_argument(
        "--output",
        default=str(RAW_RESULTS_PATH),
        help="Path to write raw Tier 2 JSON results (default: benchmarks/results/v023_tier2_raw.json).",
    )
    parser.add_argument(
        "--telemetry-dir",
        default=str(TELEMETRY_DIR),
        help="Directory for per-task telemetry JSONL logs (default: benchmarks/telemetry).",
    )
    parser.add_argument(
        "--version",
        default="0.2.3",
        help="kg-mcp version label recorded in output JSON (default: 0.2.3).",
    )
    args = parser.parse_args(argv)
    output_path = Path(args.output).resolve()
    telemetry_dir = Path(args.telemetry_dir).resolve()
    telemetry_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))

    if args.smoke_test:
        smoke_task = {
            "task_id": "smoke_test",
            "repo": "fastapi",
            "archetype": "SMOKE",
            "archetype_name": "Smoke Test",
            "prompt": (
                "Call `kg_graph_stats` on the `kg-mcp` server and return ONLY JSON "
                'matching `{"total_nodes": <int>, "total_edges": <int>}`.'
            ),
            "schema": {
                "type": "object",
                "properties": {
                    "total_nodes": {"type": "integer"},
                    "total_edges": {"type": "integer"},
                },
                "required": ["total_nodes", "total_edges"],
                "additionalProperties": False,
            },
        }
        smoke_log = TELEMETRY_DIR / "tier2_smoke.jsonl"
        res = _run_single_task(
            smoke_task,
            manifest,
            inherit_mcp=args.inherit_mcp,
            telemetry_override=smoke_log,
        )
        print(json.dumps(res, indent=2))
        return 0 if res["status"] == "SUCCESS" and (res["telemetry_summary"] or {}).get("total_calls", 0) >= 1 else 1

    tasks_doc = json.loads(TIER2_TASKS_PATH.read_text(encoding="utf-8"))
    tasks: list[dict[str, Any]] = tasks_doc["tasks"]
    if args.only:
        only_set = set(args.only)
        tasks = [t for t in tasks if t["task_id"] in only_set]

    results_by_id: dict[str, dict[str, Any]] = {}
    if output_path.exists() and args.only:
        existing = json.loads(output_path.read_text(encoding="utf-8"))
        for r in existing.get("results", []):
            results_by_id[r["task_id"]] = r

    def _run_with_retry(task: dict[str, Any]) -> dict[str, Any]:
        res = _run_single_task(
            task,
            manifest,
            inherit_mcp=args.inherit_mcp,
            telemetry_dir=telemetry_dir,
        )
        calls = (res.get("telemetry_summary") or {}).get("total_calls", 0)
        if res["status"] != "SUCCESS" or calls == 0:
            print(f"[{task['task_id']}] Retry once (status={res['status']}, calls={calls})...")
            res = _run_single_task(
                task,
                manifest,
                inherit_mcp=args.inherit_mcp,
                telemetry_dir=telemetry_dir,
            )
        return res

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = {pool.submit(_run_with_retry, t): t for t in tasks}
        for fut in as_completed(futs):
            t = futs[fut]
            res = fut.result()
            results_by_id[t["task_id"]] = res
            calls = (res.get("telemetry_summary") or {}).get("total_calls", 0)
            toks = (res.get("telemetry_summary") or {}).get("total_response_tokens_char4", 0)
            print(
                f"[{res['task_id']}] status={res['status']} calls={calls} "
                f"tokens={toks} wall={res['wall_seconds']}s non_kg_allowed={res['hook_audit'].get('non_kg_allowed_count', 0)}"
            )

    # Verify frozen graph SHA-256 unchanged
    for repo, info in manifest["repos"].items():
        actual_sha = _sha256_file(ROOT_DIR / info["graph_path"])
        assert actual_sha == info["graph_sha256"], f"Frozen graph mutated for {repo}!"

    ordered_results = [results_by_id[t["task_id"]] for t in tasks_doc["tasks"] if t["task_id"] in results_by_id]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(
            {
                "kg_mcp_version": args.version,
                "model": MODEL_ID,
                "total_tasks": len(ordered_results),
                "results": ordered_results,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"\nSaved raw Tier 2 results to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
