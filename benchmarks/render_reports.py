"""Render benchmark tables in the Markdown reports from raw result artifacts.

Only text between ``<!-- BEGIN GENERATED: <id> -->`` and ``<!-- END GENERATED: <id> -->`` is
rewritten. Inputs are declared in ``benchmarks/report_manifest.json``; nothing is hand-typed.

    python -m benchmarks.render_reports --write    # regenerate blocks in place
    python -m benchmarks.render_reports --check    # exit 1 (with a diff) if any block drifted

Exit codes: 0 clean, 1 drift (``--check``), 2 missing marker pair or bad manifest.
A target marked ``"optional": true`` is skipped (with a note on stderr) when its document is
absent: the reports live in the git-ignored ``resources/`` folder, which only the main checkout
has.
Output is deterministic: sorted iteration, no timestamps, fixed float formats
(rates ``.4f``, milliseconds ``.3f``, tokens/other ratios ``.2f``).
"""

from __future__ import annotations

import argparse
import difflib
import json
import operator
import re
import sys
import tempfile
from collections import Counter, defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MANIFEST = REPO_ROOT / "benchmarks" / "report_manifest.json"

OPS: dict[str, Callable[[float, float], bool]] = {
    "<=": operator.le,
    ">=": operator.ge,
    "<": operator.lt,
    ">": operator.gt,
}
UNPARSED = "<unparsed_truncated_preview>"
NO_PREVIEW = "<no_preview>"


class ReportError(Exception):
    """Manifest or document problem that must stop rendering (exit 2)."""


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------


def _rate(x: float) -> str:
    return f"{x:.4f}"


def _ms(x: float) -> str:
    return f"{x:.3f}"


def _num(x: float) -> str:
    return f"{x:.2f}"


def _int(x: int) -> str:
    return f"{int(x):,}"


def _pct(new: float, old: float) -> str:
    if old == 0:
        return "n/a"
    return f"{(new - old) / old * 100.0:+.2f}%"


def _table(header: list[str], align: list[str], rows: list[list[str]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(align) + " |"]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return lines


# ---------------------------------------------------------------------------
# Data access
# ---------------------------------------------------------------------------


class Context:
    def __init__(self, manifest: dict[str, Any], root: Path) -> None:
        self.manifest = manifest
        self.root = root
        self._json_cache: dict[str, Any] = {}
        self._defaults: dict[str, dict[str, Any]] | None = None

    def load_json(self, rel: str) -> Any:
        if rel not in self._json_cache:
            path = self.root / rel
            try:
                self._json_cache[rel] = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise ReportError(f"cannot read {rel}: {exc}") from exc
        return self._json_cache[rel]

    # --- Tier 1 -----------------------------------------------------------
    def tier1_metrics(self, entry: dict[str, Any], k: str) -> dict[str, Any]:
        data = self.load_json(entry["file"])
        if entry.get("variant"):
            data = data["tier1_variants"][entry["variant"]]
        return data["macro_average"][f"{entry['config_key']}_{k}"]

    # --- Tier 2 -----------------------------------------------------------
    def tier2_entry(self, label: str) -> dict[str, Any]:
        for entry in self.manifest.get("tier2", []):
            if entry["label"] == label:
                return entry
        raise ReportError(f"unknown tier2 label {label!r}")

    def tier2_tasks(self, entry: dict[str, Any]) -> list[dict[str, Any]]:
        return sorted(self.load_json(entry["graded"])["tasks"], key=lambda t: t["task_id"])

    def tier2_raw(self, entry: dict[str, Any]) -> dict[str, dict[str, Any]]:
        raw = self.load_json(entry["raw"])
        return {r["task_id"]: r for r in raw.get("results", [])}

    def tool_defaults(self) -> dict[str, dict[str, Any]]:
        """Live tool parameter defaults from the current kg_mcp server (by tool name)."""
        if self._defaults is None:
            import asyncio
            import logging

            from kg_mcp.server import create_server

            logging.getLogger("kg_mcp").setLevel(logging.WARNING)
            with tempfile.TemporaryDirectory() as tmp:
                mcp, ctx = create_server(db_path=Path(tmp) / "x.json", workspace_root=tmp)
                tools = asyncio.run(mcp.list_tools())
                ctx.telemetry.close()
            defaults: dict[str, dict[str, Any]] = {}
            for tool in tools:
                schema = getattr(tool, "input_schema", None) or getattr(tool, "inputSchema", {})
                props = schema.get("properties", {})
                required = schema.get("required", ())
                # Published schemas omit "default": null, so an optional parameter without a
                # default has the default null.
                defaults[tool.name] = {
                    name: prop.get("default") for name, prop in props.items() if name not in required
                }
                # One of these two is always needed: the query target, not an override.
                if {"node_id", "node_ids"} <= props.keys():
                    del defaults[tool.name]["node_id"], defaults[tool.name]["node_ids"]
            self._defaults = defaults
        return self._defaults


def _tier2_rollup(tasks: list[dict[str, Any]], raw: dict[str, dict[str, Any]]) -> dict[str, Any]:
    n = len(tasks)
    calls = sum(int(t.get("total_calls", 0)) for t in tasks)
    payload = sum(int(t.get("total_response_tokens_char4", 0)) for t in tasks)
    model_tokens = sum(
        int((raw.get(t["task_id"], {}).get("usage") or {}).get("total_tokens", 0)) for t in tasks
    )
    duration = sum(float(raw.get(t["task_id"], {}).get("duration_seconds") or 0.0) for t in tasks)
    return {
        "tasks": n,
        "exact": sum(int(t.get("exact_match", 0)) for t in tasks),
        "calls": calls,
        "payload": payload,
        "model_tokens": model_tokens,
        "duration": duration,
        "non_mcp": sum(int(t.get("non_kg_allowed_count", 0)) for t in tasks),
        "hook_denied": sum(int(t.get("hook_denied_count", 0)) for t in tasks),
    }


def _tools_called(tasks: list[dict[str, Any]]) -> str:
    counts: Counter[str] = Counter()
    for task in tasks:
        for tool, stats in (task.get("per_tool") or {}).items():
            counts[tool] += int(stats.get("calls", 0))
    if not counts:
        return "—"
    return ", ".join(f"`{tool}` ×{count}" for tool, count in sorted(counts.items()))


# ---------------------------------------------------------------------------
# Block renderers
# ---------------------------------------------------------------------------


def render_tier1_table(ctx: Context, params: dict[str, Any]) -> list[str]:
    header = [
        "Version / variant",
        "Source",
        "Recall@25",
        "P@25",
        "HubPoll",
        "P95 ms (mean of per-repo P95)",
        "R@15",
        "P@15",
        "HubPoll@15",
        "tokens@15",
    ]
    rows = []
    for entry in ctx.manifest["tier1"]:
        k25 = ctx.tier1_metrics(entry, "k25")
        k15 = ctx.tier1_metrics(entry, "k15")
        source = f"`{Path(entry['file']).name}`" + (
            f" (`{entry['variant']}`)" if entry.get("variant") else ""
        )
        rows.append(
            [
                entry["label"],
                source,
                _rate(k25["recall_at_k"]),
                _rate(k25["precision_at_k"]),
                _rate(k25["hub_pollution_rate"]),
                _ms(k25["p95_latency_ms"]),
                _rate(k15["recall_at_k"]),
                _rate(k15["precision_at_k"]),
                _rate(k15["hub_pollution_rate"]),
                _num(k15["mean_tokens"]),
            ]
        )
    return _table(header, [":---", ":---"] + ["---:"] * 8, rows)


def _gate_value(ctx: Context, entry: dict[str, Any], gate: str) -> float:
    spec = ctx.manifest["gate_fields"][gate]
    return float(ctx.tier1_metrics(entry, spec["k"])[spec["field"]])


def render_gates(ctx: Context, params: dict[str, Any]) -> list[str]:
    gates = ctx.manifest["gates"]
    gate_names = sorted(gates)
    header = ["Configuration"] + [
        f"`{name}` {gates[name][0]} {gates[name][1]}" for name in gate_names
    ] + ["all_gates"]
    rows = []
    joint: list[str] = []
    for entry in ctx.manifest["tier1"]:
        cells = [entry["label"]]
        all_pass = True
        for name in gate_names:
            op, threshold = gates[name]
            value = _gate_value(ctx, entry, name)
            passed = OPS[op](value, float(threshold))
            all_pass = all_pass and passed
            shown = _num(value) if ctx.manifest["gate_fields"][name]["field"] == "mean_tokens" else _rate(value)
            cells.append(f"{'PASS' if passed else 'FAIL'} ({shown})")
        cells.append("PASS" if all_pass else "FAIL")
        if all_pass:
            joint.append(entry["label"])
        rows.append(cells)
    lines = _table(header, [":---"] + [":---:"] * (len(gate_names) + 1), rows)
    lines.append("")
    lines.append(
        f"Configurations meeting all gates jointly: {', '.join(joint) if joint else 'none'}."
    )
    banned = re.compile(r"opt-in|near-target|\bvia\b", re.IGNORECASE)
    for line in lines:
        if banned.search(line):
            raise ReportError(f"gates block must not use hedging words: {line!r}")
    return lines


def _tier2_labels(ctx: Context, params: dict[str, Any]) -> list[str]:
    return params.get("labels") or [entry["label"] for entry in ctx.manifest.get("tier2", [])]


def _tier2_header(first: list[str]) -> list[str]:
    return first + [
        "exact_match",
        "calls",
        "calls/task",
        "payload_tokens_char4",
        "payload_tokens_char4/task",
        "model_total_tokens",
        "agent_duration_s",
        "non_mcp_allowed",
        "hook_denied",
    ]


def _tier2_cells(roll: dict[str, Any]) -> list[str]:
    n = max(roll["tasks"], 1)
    return [
        f"{_rate(roll['exact'] / n)} ({roll['exact']}/{roll['tasks']})",
        _int(roll["calls"]),
        _num(roll["calls"] / n),
        _int(roll["payload"]),
        _num(roll["payload"] / n),
        _int(roll["model_tokens"]),
        _num(roll["duration"]),
        _int(roll["non_mcp"]),
        _int(roll["hook_denied"]),
    ]


def render_tier2_overall(ctx: Context, params: dict[str, Any]) -> list[str]:
    rows = []
    for label in _tier2_labels(ctx, params):
        entry = ctx.tier2_entry(label)
        roll = _tier2_rollup(ctx.tier2_tasks(entry), ctx.tier2_raw(entry))
        rows.append([label, f"{roll['tasks']} tasks (`{Path(entry['graded']).name}`)"] + _tier2_cells(roll))
    return _table(_tier2_header(["Version", "Scope"]), [":---", ":---"] + ["---:"] * 9, rows)


def render_tier2_by_repo(ctx: Context, params: dict[str, Any]) -> list[str]:
    rows = []
    for label in _tier2_labels(ctx, params):
        entry = ctx.tier2_entry(label)
        tasks = ctx.tier2_tasks(entry)
        raw = ctx.tier2_raw(entry)
        by_repo: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for task in tasks:
            by_repo[task["repo"]].append(task)
        for repo in sorted(by_repo):
            rows.append([label, f"`{repo}`"] + _tier2_cells(_tier2_rollup(by_repo[repo], raw)))
    return _table(_tier2_header(["Version", "Repository"]), [":---", ":---"] + ["---:"] * 9, rows)


def render_tier2_by_archetype(ctx: Context, params: dict[str, Any]) -> list[str]:
    entry = ctx.tier2_entry(params["label"])
    tasks = ctx.tier2_tasks(entry)
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for task in tasks:
        groups[task["archetype"]].append(task)
    rows = []
    for archetype in sorted(groups):
        group = groups[archetype]
        names = sorted({str(t.get("archetype_name", "")) for t in group})
        n = len(group)
        exact = sum(int(t.get("exact_match", 0)) for t in group)
        calls = sum(int(t.get("total_calls", 0)) for t in group)
        payload = sum(int(t.get("total_response_tokens_char4", 0)) for t in group)
        rows.append(
            [
                f"`{archetype}`",
                " / ".join(names),
                str(n),
                f"{_rate(exact / n)} ({exact}/{n})",
                _num(calls / n),
                _num(payload / n),
                _tools_called(group),
            ]
        )
    header = [
        "archetype",
        "archetype_name",
        "tasks",
        "exact_match",
        "calls/task",
        "payload_tokens_char4/task",
        "tools called",
    ]
    return _table(header, [":---", ":---"] + ["---:"] * 4 + [":---"], rows)


def _read_telemetry(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(record, dict):
            records.append(record)
    return records


def _override_marks(
    record: dict[str, Any], defaults: dict[str, dict[str, Any]]
) -> list[str]:
    preview = record.get("args_preview")
    if preview is None:
        return [NO_PREVIEW]
    try:
        args = json.loads(preview)
    except (json.JSONDecodeError, TypeError):
        return [UNPARSED]
    if not isinstance(args, dict):
        return [UNPARSED]
    tool_defaults = defaults.get(str(record.get("tool")), {})
    marks = []
    for key in sorted(args):
        if key in tool_defaults and args[key] != tool_defaults[key]:
            if isinstance(args[key], list) and len(args[key]) > 3:
                value = f"<list:{len(args[key])} items>"
            else:
                value = json.dumps(args[key], ensure_ascii=False, sort_keys=True)
            default = json.dumps(tool_defaults[key], ensure_ascii=False, sort_keys=True)
            marks.append(f"{key}={value} (default {default})")
    return marks


def render_tier2_tool_attribution(ctx: Context, params: dict[str, Any]) -> list[str]:
    entry = ctx.tier2_entry(params["label"])
    tasks = ctx.tier2_tasks(entry)
    telemetry_dir = ctx.root / entry["telemetry_dir"]
    defaults = ctx.tool_defaults()

    per_arch_tools: dict[str, Counter[str]] = defaultdict(Counter)
    per_arch_marks: dict[str, dict[str, Counter[str]]] = defaultdict(lambda: defaultdict(Counter))
    names: dict[str, set[str]] = defaultdict(set)
    for task in tasks:
        archetype = task["archetype"]
        names[archetype].add(str(task.get("archetype_name", "")))
        path = telemetry_dir / f"tier2_{task['repo']}_{task['task_id']}.jsonl"
        for record in _read_telemetry(path):
            tool = str(record.get("tool"))
            per_arch_tools[archetype][tool] += 1
            for mark in _override_marks(record, defaults):
                per_arch_marks[archetype][tool][mark] += 1

    rows = []
    for archetype in sorted(names):
        tools = per_arch_tools[archetype]
        called = ", ".join(f"`{t}` ×{c}" for t, c in sorted(tools.items())) or "—"
        override_parts = []
        for tool in sorted(per_arch_marks[archetype]):
            marks = per_arch_marks[archetype][tool]
            rendered = "; ".join(f"`{m}` ×{c}" for m, c in sorted(marks.items()))
            override_parts.append(f"`{tool}`: {rendered}")
        rows.append(
            [
                f"`{archetype}`",
                " / ".join(sorted(names[archetype])),
                called,
                "<br>".join(override_parts) if override_parts else "none (all defaults)",
            ]
        )
    header = ["archetype", "archetype_name", "tools called (telemetry)", "argument overrides vs live defaults"]
    return _table(header, [":---", ":---", ":---", ":---"], rows)


def render_tier2_task_detail(ctx: Context, params: dict[str, Any]) -> list[str]:
    entry = ctx.tier2_entry(params["label"])
    rows = []
    for task in ctx.tier2_tasks(entry):
        rows.append(
            [
                f"`{task['task_id']}`",
                f"`{task['archetype']}` {task.get('archetype_name', '')}".strip(),
                _tools_called([task]),
                _int(task.get("total_response_tokens_char4", 0)),
            ]
        )
    return _table(
        ["task_id", "archetype", "tools called", "payload_tokens_char4"],
        [":---", ":---", ":---", "---:"],
        rows,
    )


def _sync_repo_stats(ctx: Context, source: dict[str, Any]) -> dict[str, dict[str, Any]]:
    data = ctx.load_json(source["file"])
    out: dict[str, dict[str, Any]] = {}
    if source.get("kind") == "manifest":
        for repo, info in data["repos"].items():
            out[repo] = {
                "cold": (info["cold_sync_ms"], None, None),
                "warm": (info["warm_noop_ms"], None, None),
                "changed": None,
                "clones": None,
                "saves": None,
            }
        return out
    for repo, info in data["repos"].items():
        out[repo] = {
            "cold": (info["cold_ms"]["median"], info["cold_ms"]["min"], info["cold_ms"]["max"]),
            "warm": (info["warm_ms"]["median"], info["warm_ms"]["min"], info["warm_ms"]["max"]),
            "changed": info["warm_changed"],
            "clones": info["warm_clone_calls"],
            "saves": info["warm_save_calls"],
        }
    return out


def _fmt_timing(value: tuple[float, float | None, float | None]) -> str:
    median, lo, hi = value
    if lo is None or hi is None:
        return f"{_ms(median)} (single sample)"
    return f"{_ms(median)} ({_ms(lo)}–{_ms(hi)})"


def render_sync_table(ctx: Context, params: dict[str, Any]) -> list[str]:
    sources = ctx.manifest["sync"]
    stats = {s["label"]: _sync_repo_stats(ctx, s) for s in sources}
    repos = sorted({repo for per in stats.values() for repo in per})
    rows = []
    for repo in repos:
        for source in sources:
            info = stats[source["label"]].get(repo)
            if info is None:
                continue
            rows.append(
                [
                    f"`{repo}`",
                    source["label"],
                    _fmt_timing(info["cold"]),
                    _fmt_timing(info["warm"]),
                    "—" if info["changed"] is None else str(info["changed"]),
                    "—" if info["clones"] is None else f"{info['clones']} / {info['saves']}",
                ]
            )
    lines = _table(
        [
            "Repository",
            "Source",
            "Cold ms median (min–max)",
            "Warm ms median (min–max)",
            "warm changed",
            "warm clone() / save()",
        ],
        [":---", ":---", "---:", "---:", ":---:", ":---:"],
        rows,
    )
    measured = [s for s in sources if s.get("measured")]
    if len(measured) >= 2:
        old, new = measured[0], measured[-1]
        lines.append("")
        lines.extend(
            _table(
                [
                    "Repository",
                    f"Cold median Δ ({old['label']} → {new['label']})",
                    f"Warm median Δ ({old['label']} → {new['label']})",
                ],
                [":---", "---:", "---:"],
                [
                    [
                        f"`{repo}`",
                        _pct(stats[new["label"]][repo]["cold"][0], stats[old["label"]][repo]["cold"][0]),
                        _pct(stats[new["label"]][repo]["warm"][0], stats[old["label"]][repo]["warm"][0]),
                    ]
                    for repo in repos
                    if repo in stats[old["label"]] and repo in stats[new["label"]]
                ],
            )
        )
    return lines


def render_token_units(ctx: Context, params: dict[str, Any]) -> list[str]:
    old_entry = ctx.tier2_entry(params["from"])
    new_entry = ctx.tier2_entry(params["to"])
    old = _tier2_rollup(ctx.tier2_tasks(old_entry), ctx.tier2_raw(old_entry))
    new = _tier2_rollup(ctx.tier2_tasks(new_entry), ctx.tier2_raw(new_entry))
    return [
        "Tier 2 reports three different cost measures. `payload_tokens_char4` is the total "
        "length of the MCP tool responses in characters divided by 4 (server-side telemetry); "
        "it measures what the tools returned, not what the model consumed. "
        "`model_total_tokens` is the sum of the harness-reported `usage.total_tokens` over all "
        "tasks in the raw results file. `agent_duration_s` is the sum of the per-task "
        "`duration_seconds`.",
        "",
        _table(
            ["Measure", params["from"], params["to"], "Δ"],
            [":---", "---:", "---:", "---:"],
            [
                ["`payload_tokens_char4`", _int(old["payload"]), _int(new["payload"]), _pct(new["payload"], old["payload"])],
                [
                    "`model_total_tokens`",
                    _int(old["model_tokens"]),
                    _int(new["model_tokens"]),
                    _pct(new["model_tokens"], old["model_tokens"]),
                ],
                ["`agent_duration_s`", _num(old["duration"]), _num(new["duration"]), _pct(new["duration"], old["duration"])],
            ],
        ),
    ]


RENDERERS: dict[str, Callable[[Context, dict[str, Any]], list[Any]]] = {
    "tier1_table": render_tier1_table,
    "tier2_overall": render_tier2_overall,
    "tier2_by_repo": render_tier2_by_repo,
    "tier2_by_archetype": render_tier2_by_archetype,
    "tier2_tool_attribution": render_tier2_tool_attribution,
    "tier2_task_detail": render_tier2_task_detail,
    "sync_table": render_sync_table,
    "gates": render_gates,
    "token_units": render_token_units,
}


def _flatten(lines: list[Any]) -> str:
    out: list[str] = []
    for item in lines:
        if isinstance(item, list):
            out.extend(item)
        else:
            out.append(item)
    return "\n".join(out)


# ---------------------------------------------------------------------------
# Document rewriting
# ---------------------------------------------------------------------------


def _block_re(block_id: str) -> re.Pattern[str]:
    return re.compile(
        r"(<!-- BEGIN GENERATED: " + re.escape(block_id) + r" -->)\n(.*?)(<!-- END GENERATED: "
        + re.escape(block_id)
        + r" -->)",
        re.DOTALL,
    )


def render_document(
    ctx: Context, text: str, blocks: list[dict[str, Any]], doc: str
) -> tuple[str, list[str]]:
    """Return (new_text, ids of blocks whose content changed)."""
    changed: list[str] = []
    for block in blocks:
        block_id = block["id"]
        renderer_name = block.get("renderer", block_id)
        renderer = RENDERERS.get(renderer_name)
        if renderer is None:
            raise ReportError(f"{doc}: unknown renderer {renderer_name!r} for block {block_id!r}")
        pattern = _block_re(block_id)
        matches = pattern.findall(text)
        if len(matches) != 1:
            raise ReportError(
                f"{doc}: expected exactly one marker pair for block {block_id!r}, "
                f"found {len(matches)}"
            )
        body = _flatten(renderer(ctx, block.get("params", {}))) + "\n"
        match = pattern.search(text)
        assert match is not None
        if match.group(2) != body:
            changed.append(block_id)
        text = text[: match.start(2)] + body + text[match.end(2) :]
    text = text.rstrip("\n") + "\n"
    return text, changed


def run(mode: str, manifest_path: Path, root: Path) -> int:
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"render_reports: cannot read manifest {manifest_path}: {exc}", file=sys.stderr)
        return 2
    ctx = Context(manifest, root)
    drift = False
    try:
        for target in manifest.get("targets", []):
            doc_path = root / target["doc"]
            if target.get("optional") and not doc_path.exists():
                print(f"render_reports: skipped {target['doc']} (optional, not present)", file=sys.stderr)
                continue
            try:
                current = doc_path.read_text(encoding="utf-8")
            except OSError as exc:
                raise ReportError(f"cannot read {target['doc']}: {exc}") from exc
            new_text, changed = render_document(ctx, current, target["blocks"], target["doc"])
            if new_text == current:
                continue
            if mode == "write":
                doc_path.write_text(new_text, encoding="utf-8")
                print(f"render_reports: wrote {target['doc']}", file=sys.stderr)
                continue
            drift = True
            for block_id in changed or ["(whitespace)"]:
                print(f"render_reports: block {block_id} in {target['doc']} differs", file=sys.stderr)
            sys.stdout.writelines(
                difflib.unified_diff(
                    current.splitlines(keepends=True),
                    new_text.splitlines(keepends=True),
                    fromfile=f"{target['doc']} (current)",
                    tofile=f"{target['doc']} (rendered)",
                )
            )
    except ReportError as exc:
        print(f"render_reports: {exc}", file=sys.stderr)
        return 2
    return 1 if drift else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Render GENERATED benchmark blocks.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--write", action="store_true", help="rewrite blocks in place")
    group.add_argument("--check", action="store_true", help="exit 1 if any block drifted")
    parser.add_argument("--manifest", default=None, help="manifest path (default: <root>/benchmarks/report_manifest.json)")
    parser.add_argument("--root", default=str(REPO_ROOT), help="repository root (default: this repo)")
    args = parser.parse_args(argv)
    root = Path(args.root)
    manifest = Path(args.manifest) if args.manifest else root / "benchmarks" / "report_manifest.json"
    return run("write" if args.write else "check", manifest, root)


if __name__ == "__main__":
    raise SystemExit(main())
