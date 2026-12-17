"""Stdio-safe, opt-in JSONL tool-call telemetry and summary analyzer for kg-mcp."""

from __future__ import annotations

import argparse
import json
import logging
import logging.handlers
import math
import os
import re
import sys
import threading
import uuid
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from kg_mcp.limits import TELEMETRY_MIN_BACKUP_COUNT, TELEMETRY_MIN_MAX_BYTES

EVENT_VERSION = 2

DEFAULT_LOG_MAX_BYTES = 5_242_880
DEFAULT_LOG_BACKUP_COUNT = 3
MAX_ARGS_PREVIEW_CHARS = 256
#: Free-text / bulk argument keys whose values are never written to the telemetry log.
_REDACTED_ARG_KEYS = frozenset({"description", "query", "metadata", "nodes", "edges"})

_STR_ERROR_RE = re.compile(r"^Error \((?P<etype>[A-Za-z0-9_]+)\):")
_EXPORT_NODES_RE = re.compile(r"^## Nodes \((\d+)\)", re.MULTILINE)
_EXPORT_TRIPLES_RE = re.compile(r"^## Triples \((\d+)\)", re.MULTILINE)

_SCALAR_SUMMARY_KEYS = (
    "changed",
    "dry_run",
    "files_scanned",
    "nodes_created",
    "nodes_updated",
    "edges_created",
    "edges_updated",
    "nodes_pruned",
    "edges_pruned",
    "count",
    "depth",
    "total_all_depths",
    "complete",
    "total_matches",
    "symbols_total",
    "symbols_omitted",
    "total_nodes",
    "total_edges",
    "total_affected",
    "coverage_percent",
    "is_fully_covered",
    "require_tests",
    "removed_edges_count",
    "edges_removed",
    "batch_item_kind",
    "batch_item_index",
    "found",
    "shortest_hops",
    "exhausted",
    "visited_count",
    "reverse_reachable",
    "total_qualifying",
    "edges_total",
)


class _FlushingRotatingFileHandler(logging.handlers.RotatingFileHandler):
    """RotatingFileHandler that flushes every event and fails open on I/O errors."""

    def emit(self, record: logging.LogRecord) -> None:
        try:
            super().emit(record)
            self.flush()
        except Exception:
            # Fail-open: never allow logging I/O issues to disrupt MCP tool execution.
            pass

    def handleError(self, record: logging.LogRecord) -> None:
        # Suppress default stderr traceback dumps on logging errors.
        pass


class TelemetryLogger:
    """Opt-in, fail-open JSONL telemetry writer backed by RotatingFileHandler."""

    def __init__(
        self,
        log_path: str | Path | None = None,
        *,
        max_bytes: int = DEFAULT_LOG_MAX_BYTES,
        backup_count: int = DEFAULT_LOG_BACKUP_COUNT,
        verbose: bool = False,
        log_full_args: bool = False,
        session_id: str | None = None,
        profile: str = "full",
        run_id: str | None = None,
        server_version: str | None = None,
    ) -> None:
        self.session_id: str = (
            session_id.strip() if isinstance(session_id, str) and session_id.strip() else uuid.uuid4().hex[:8]
        )
        self.verbose: bool = bool(verbose)
        self.log_full_args: bool = bool(log_full_args)
        self.profile: str = profile.strip() if isinstance(profile, str) and profile.strip() else "full"
        env_run_id = os.environ.get("KG_MCP_RUN_ID")
        raw_run_id = run_id if run_id is not None else env_run_id
        self.run_id: str | None = (
            raw_run_id.strip() if isinstance(raw_run_id, str) and raw_run_id.strip() else None
        )
        if server_version is not None:
            self.server_version: str = server_version
        else:
            from kg_mcp import __version__

            self.server_version = __version__
        self._seq_lock = threading.Lock()
        self._seq: int = 0
        self.max_bytes: int = max(TELEMETRY_MIN_MAX_BYTES, int(max_bytes))
        self.backup_count: int = max(TELEMETRY_MIN_BACKUP_COUNT, int(backup_count))
        if self.max_bytes != int(max_bytes) or self.backup_count != int(backup_count):
            logging.getLogger("kg_mcp").warning(
                "Telemetry rotation raised to its floor (max_bytes=%d, backup_count=%d) so the "
                "log stays bounded.",
                self.max_bytes,
                self.backup_count,
            )
        self.log_path: Path | None = None
        #: Called for every event; its result (counts and state, no file names) goes in "refresh".
        self.refresh_info: Callable[[], dict[str, Any]] | None = None
        self.enabled: bool = False
        self._logger: logging.Logger | None = None
        self._handler: _FlushingRotatingFileHandler | None = None

        if log_path is None:
            return
        raw_path = str(log_path).strip()
        if not raw_path:
            return

        resolved = Path(raw_path)
        self.log_path = resolved
        try:
            resolved.parent.mkdir(parents=True, exist_ok=True)
            handler = _FlushingRotatingFileHandler(
                filename=str(resolved),
                maxBytes=self.max_bytes,
                backupCount=self.backup_count,
                encoding="utf-8",
                delay=False,
            )
            handler.setFormatter(logging.Formatter("%(message)s"))
            logger = logging.getLogger(f"kg_mcp.telemetry.{self.session_id}.{id(self)}")
            logger.setLevel(logging.INFO)
            logger.propagate = False
            logger.handlers.clear()
            logger.addHandler(handler)
            self._handler = handler
            self._logger = logger
            self.enabled = True
        except Exception:
            # Fail-open guarantee: disable telemetry cleanly if the log path is invalid/unwritable.
            self.enabled = False
            self._handler = None
            self._logger = None

    def _next_seq(self) -> int:
        with self._seq_lock:
            self._seq += 1
            return self._seq

    def log_event(
        self,
        *,
        tool: str,
        duration_ms: float,
        ok: bool,
        error_type: str | None,
        response_chars: int,
        summary: dict[str, Any] | None = None,
        args: dict[str, Any] | None = None,
        items_returned: int | None = None,
        empty: bool = False,
        truncated: bool = False,
        corrections: list[str] | None = None,
        resolved_from: str | None = None,
    ) -> None:
        """Append a single-line JSON telemetry record without raising exceptions."""
        if not self.enabled or self._logger is None:
            return
        try:
            ts = datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")
            event: dict[str, Any] = {
                "event_version": EVENT_VERSION,
                "server_version": self.server_version,
                "profile": self.profile,
                "run_id": self.run_id,
                "seq": self._next_seq(),
                "ts": ts,
                "session_id": self.session_id,
                "tool": tool,
                "duration_ms": round(max(0.0, float(duration_ms)), 2),
                "ok": bool(ok),
                "error_type": error_type,
                "response_chars": int(response_chars),
                "items_returned": items_returned,
                "empty": bool(empty),
                "truncated": bool(truncated),
                "corrections": list(corrections) if corrections else [],
                "resolved_from": resolved_from,
                "summary": summary if summary is not None else {},
            }
            if self.refresh_info is not None:
                try:
                    event["refresh"] = self.refresh_info()
                except Exception:
                    pass
            if self.log_full_args:
                event["args"] = args if args is not None else {}
            elif self.verbose:
                event["args_preview"] = _truncate_args_preview(args or {})
            line = json.dumps(event, separators=(",", ":"), ensure_ascii=False, default=str)
            self._logger.info(line)
        except Exception:
            return

    def close(self) -> None:
        """Flush and close the underlying rotating file handler safely."""
        if self._handler is not None:
            try:
                self._handler.flush()
            except Exception:
                pass
            try:
                self._handler.close()
            except Exception:
                pass
            if self._logger is not None:
                try:
                    self._logger.removeHandler(self._handler)
                except Exception:
                    pass
            self._handler = None
        self._logger = None


def _redact_arg(value: Any) -> Any:
    if isinstance(value, str):
        return f"<redacted:{len(value)} chars>"
    if isinstance(value, dict):
        return f"<redacted:{len(value)} keys>"
    if isinstance(value, list):
        return f"<list:{len(value)} items>"
    return value


def _truncate_args_preview(args: dict[str, Any]) -> str:
    """Serialize tool arguments (free text redacted) to compact JSON of at most MAX_ARGS_PREVIEW_CHARS."""
    redacted = {
        key: (_redact_arg(value) if key in _REDACTED_ARG_KEYS else value)
        for key, value in args.items()
    }
    raw = json.dumps(redacted, separators=(",", ":"), ensure_ascii=False, default=str)
    if len(raw) <= MAX_ARGS_PREVIEW_CHARS:
        return raw
    return raw[: MAX_ARGS_PREVIEW_CHARS - 3] + "..."


def estimate_response_chars(result: Any) -> int:
    """Return the serialized character length of a tool response."""
    if isinstance(result, str):
        return len(result)
    try:
        return len(json.dumps(result, ensure_ascii=False, default=str))
    except Exception:
        return len(str(result))


def classify_tool_outcome(result: Any) -> tuple[bool, str | None]:
    """Infer `(ok, error_type)` from a tool's return value."""
    if isinstance(result, dict):
        ok = bool(result.get("ok", True))
        if ok:
            return True, None
        raw_type = result.get("error_type")
        return False, str(raw_type) if raw_type else "ToolError"

    if isinstance(result, str):
        if result.lstrip().startswith("{"):
            try:
                parsed = json.loads(result)
            except (ValueError, TypeError):
                parsed = None
            if isinstance(parsed, dict) and parsed.get("ok") is False:
                raw_type = parsed.get("error_type")
                return False, str(raw_type) if raw_type else "ToolError"
        match = _STR_ERROR_RE.match(result)
        if match is not None:
            return False, match.group("etype")
        return True, None

    return True, None


def extract_tool_summary(tool_name: str, args: dict[str, Any], result: Any) -> dict[str, Any]:
    """Extract a compact, low-cardinality scalar summary dict from a tool outcome."""
    summary: dict[str, Any] = {}

    if isinstance(result, dict):
        relation = result.get("relation")
        if not isinstance(relation, str):
            edge_obj = result.get("edge") or result.get("removed_edge")
            if isinstance(edge_obj, dict) and isinstance(edge_obj.get("relation"), str):
                relation = edge_obj["relation"]
            elif isinstance(args.get("relation"), str):
                relation = args["relation"]
        if isinstance(relation, str) and relation:
            summary["relation"] = relation

        node_type: Any = None
        node_obj = result.get("node")
        if isinstance(node_obj, dict) and isinstance(node_obj.get("type"), str):
            node_type = node_obj["type"]
        elif isinstance(args.get("node_type"), str):
            node_type = args["node_type"]
        if isinstance(node_type, str) and node_type:
            summary["node_type"] = node_type

        for key in _SCALAR_SUMMARY_KEYS:
            if key in result and isinstance(result[key], (bool, int, float, str)):
                summary[key] = result[key]

        list_counts = (
            ("warnings", "warnings_count"),
            ("orphan_nodes", "orphan_count"),
            ("unimplemented_gaps", "unimplemented_gaps_count"),
            ("untested_gaps", "untested_gaps_count"),
            ("paths", "paths_count"),
        )
        for src_key, dst_key in list_counts:
            val = result.get(src_key)
            if isinstance(val, list):
                summary[dst_key] = len(val)

        cycle_path = result.get("cycle_path")
        if isinstance(cycle_path, list) and cycle_path:
            summary["cycle_length"] = len(cycle_path)

        return summary

    if isinstance(result, str):
        is_ok, _ = classify_tool_outcome(result)
        if is_ok and tool_name == "kg_export_context":
            summary["truncated"] = "Truncated at max_nodes=" in result
            nodes_match = _EXPORT_NODES_RE.search(result)
            if nodes_match:
                summary["nodes_exported"] = int(nodes_match.group(1))
            triples_match = _EXPORT_TRIPLES_RE.search(result)
            if triples_match:
                summary["triples_exported"] = int(triples_match.group(1))
            if isinstance(args.get("direction"), str):
                summary["direction"] = args["direction"]
            if isinstance(args.get("max_hops"), int):
                summary["max_hops"] = args["max_hops"]
            if isinstance(args.get("ranking_mode"), str):
                summary["ranking_mode"] = args["ranking_mode"]
            if isinstance(args.get("focus"), str):
                summary["focus"] = args["focus"]
        return summary

    return summary


def extract_tool_metrics(
    result: Any,
    *,
    ok: bool,
    summary: dict[str, Any],
) -> dict[str, Any]:
    """Extract v2 telemetry fields (items_returned, empty, truncated, corrections, resolved_from)."""
    items_returned: int | None = None
    truncated = False
    corrections: list[str] = []
    resolved_from: str | None = None

    if isinstance(result, dict):
        if result.get("ok") is False or not ok:
            items_returned = 0
        elif isinstance(result.get("count"), int) and not isinstance(result.get("count"), bool):
            items_returned = result["count"]
            if isinstance(result.get("symbols_total"), int) and isinstance(
                result.get("symbols"), list
            ):  # kg_search_nodes: symbols are answers too, so this search was not empty
                items_returned += len(result["symbols"]) + len(result.get("more_symbols", ()))
        elif isinstance(result.get("total_affected"), int) and not isinstance(
            result.get("total_affected"), bool
        ):
            items_returned = result["total_affected"]
        elif isinstance(result.get("paths"), list):
            items_returned = len(result["paths"])
        elif isinstance(result.get("results"), list):
            items_returned = len(result["results"])
        elif isinstance(result.get("nodes"), list):
            items_returned = len(result["nodes"])
        elif isinstance(result.get("edges"), list):
            items_returned = len(result["edges"])
        elif isinstance(result.get("by_depth"), dict):
            items_returned = sum(
                len(v) for v in result["by_depth"].values() if isinstance(v, list)
            )

        truncated = bool(result.get("truncated", False)) or (result.get("complete") is False)
        raw_corr = result.get("input_corrections")
        if isinstance(raw_corr, list):
            corrections = [str(item) for item in raw_corr]
        raw_res = result.get("resolved_from")
        if isinstance(raw_res, str) and raw_res:
            resolved_from = raw_res
    elif isinstance(result, str):
        if isinstance(summary.get("nodes_exported"), int):
            items_returned = summary["nodes_exported"]
        truncated = bool(summary.get("truncated", False))

    if not ok:
        empty = False
    elif items_returned is not None:
        empty = items_returned == 0
    elif isinstance(result, dict) and result.get("found") is False:
        empty = True
    else:
        empty = False

    return {
        "items_returned": items_returned,
        "empty": empty,
        "truncated": truncated,
        "corrections": corrections,
        "resolved_from": resolved_from,
    }


def _collect_log_files(path: Path, include_backups: bool) -> list[Path]:
    """Return active log file and optionally rotated backup files in chronological order."""
    if not include_backups:
        return [path]

    backups: list[tuple[int, Path]] = []
    prefix = f"{path.name}."
    for candidate in path.parent.iterdir():
        if candidate.is_file() and candidate.name.startswith(prefix):
            suffix = candidate.name[len(prefix) :]
            if suffix.isdigit():
                backups.append((int(suffix), candidate))
    backups.sort(key=lambda item: item[0], reverse=True)
    return [item[1] for item in backups] + [path]


def _nearest_rank_p95(values: list[float]) -> float:
    """Compute nearest-rank 95th percentile rounded to 2 decimal places."""
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = max(0, min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1))
    return round(ordered[idx], 2)


def summarize_telemetry(log_path: str | Path, *, include_backups: bool = False) -> dict[str, Any]:
    """Read a JSONL telemetry log and return aggregated session, error, and latency statistics."""
    resolved = Path(log_path)
    if not resolved.exists():
        raise FileNotFoundError(f"Telemetry log file not found: {resolved}")

    files = _collect_log_files(resolved, include_backups=include_backups)
    total_calls = 0
    ok_calls = 0
    error_calls = 0
    empty_calls = 0
    total_response_chars = 0
    malformed_lines = 0
    sessions: set[str] = set()
    errors_by_type: dict[str, int] = {}
    corrections_by_kind: dict[str, int] = {}
    tool_buckets: dict[str, dict[str, Any]] = {}
    seen_calls: set[tuple[str, str, str, str]] = set()
    repeated_identical_calls = 0
    longest_same_tool_streak = 0
    current_streak = 0
    prev_tool: str | None = None
    prev_session: str | None = None
    tool_pairs: dict[str, int] = {}

    for file_path in files:
        with file_path.open("r", encoding="utf-8") as handle:
            for raw_line in handle:
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    malformed_lines += 1
                    continue
                if not isinstance(record, dict):
                    malformed_lines += 1
                    continue

                total_calls += 1
                session_id = record.get("session_id")
                session_key = session_id if isinstance(session_id, str) and session_id else ""
                if session_key:
                    sessions.add(session_key)
                run_id = record.get("run_id")
                run_key = run_id if isinstance(run_id, str) and run_id else ""

                is_ok = bool(record.get("ok", True))
                if is_ok:
                    ok_calls += 1
                else:
                    error_calls += 1
                    err_type = str(record.get("error_type") or "UnknownError")
                    errors_by_type[err_type] = errors_by_type.get(err_type, 0) + 1

                if bool(record.get("empty", False)):
                    empty_calls += 1

                raw_corrections = record.get("corrections")
                if isinstance(raw_corrections, list):
                    for corr in raw_corrections:
                        text = str(corr).strip()
                        if not text:
                            continue
                        kind = text.split(None, 1)[0].rstrip(":")
                        corrections_by_kind[kind] = corrections_by_kind.get(kind, 0) + 1

                resp_chars = int(record.get("response_chars") or 0)
                total_response_chars += resp_chars
                duration_ms = float(record.get("duration_ms") or 0.0)

                tool_name = str(record.get("tool") or "unknown")
                if "args" in record and isinstance(record["args"], dict):
                    call_key = (
                        session_key,
                        run_key,
                        tool_name,
                        json.dumps(record["args"], sort_keys=True, separators=(",", ":"), default=str),
                    )
                    if call_key in seen_calls:
                        repeated_identical_calls += 1
                    else:
                        seen_calls.add(call_key)
                elif (
                    "args_preview" in record
                    and isinstance(record["args_preview"], str)
                    and "<redacted:" not in record["args_preview"]
                ):
                    call_key = (session_key, run_key, tool_name, record["args_preview"])
                    if call_key in seen_calls:
                        repeated_identical_calls += 1
                    else:
                        seen_calls.add(call_key)

                if prev_session is not None and session_key != prev_session:
                    current_streak = 1
                    prev_tool = tool_name
                else:
                    if prev_tool is not None:
                        pair_key = f"{prev_tool} -> {tool_name}"
                        tool_pairs[pair_key] = tool_pairs.get(pair_key, 0) + 1
                    current_streak = current_streak + 1 if prev_tool == tool_name else 1
                    prev_tool = tool_name
                prev_session = session_key
                if current_streak > longest_same_tool_streak:
                    longest_same_tool_streak = current_streak

                bucket = tool_buckets.get(tool_name)
                if bucket is None:
                    bucket = {
                        "calls": 0,
                        "errors": 0,
                        "durations": [],
                        "response_chars_sum": 0,
                    }
                    tool_buckets[tool_name] = bucket
                bucket["calls"] += 1
                if not is_ok:
                    bucket["errors"] += 1
                bucket["durations"].append(duration_ms)
                bucket["response_chars_sum"] += resp_chars

    error_rate_percent = round((error_calls / total_calls) * 100.0, 2) if total_calls else 0.0
    empty_rate_percent = round((empty_calls / total_calls) * 100.0, 2) if total_calls else 0.0
    sorted_errors = dict(
        sorted(errors_by_type.items(), key=lambda item: (-item[1], item[0]))
    )
    sorted_corrections = dict(
        sorted(corrections_by_kind.items(), key=lambda item: (-item[1], item[0]))
    )
    sorted_pairs = dict(
        sorted(tool_pairs.items(), key=lambda item: (-item[1], item[0]))
    )

    per_tool: dict[str, dict[str, Any]] = {}
    for tool_name in sorted(tool_buckets):
        bucket = tool_buckets[tool_name]
        calls = bucket["calls"]
        durations: list[float] = bucket["durations"]
        per_tool[tool_name] = {
            "calls": calls,
            "errors": bucket["errors"],
            "avg_ms": round(sum(durations) / calls, 2) if calls else 0.0,
            "p95_ms": _nearest_rank_p95(durations),
            "avg_response_chars": round(bucket["response_chars_sum"] / calls, 2) if calls else 0.0,
        }

    return {
        "log_path": str(resolved),
        "total_calls": total_calls,
        "sessions_count": len(sessions),
        "ok_calls": ok_calls,
        "error_calls": error_calls,
        "error_rate_percent": error_rate_percent,
        "empty_calls": empty_calls,
        "empty_rate_percent": empty_rate_percent,
        "total_response_chars": total_response_chars,
        "total_response_tokens_char4": round(total_response_chars / 4),
        "errors_by_type": sorted_errors,
        "corrections_by_kind": sorted_corrections,
        "repeated_identical_calls": repeated_identical_calls,
        "longest_same_tool_streak": longest_same_tool_streak,
        "tool_pairs": sorted_pairs,
        "per_tool": per_tool,
        "malformed_lines": malformed_lines,
    }


def format_telemetry_markdown(summary: dict[str, Any]) -> str:
    """Format a telemetry summary dict into a concise Markdown report."""
    lines = [
        f"# Telemetry Summary (`{summary['log_path']}`)",
        "",
        f"- **Total calls:** {summary['total_calls']}",
        f"- **Sessions:** {summary['sessions_count']}",
        f"- **OK / Errors:** {summary['ok_calls']} / {summary['error_calls']} ({summary['error_rate_percent']}% error rate)",
        f"- **Empty results:** {summary.get('empty_calls', 0)} ({summary.get('empty_rate_percent', 0.0)}% empty rate)",
        f"- **Repeated identical calls:** {summary.get('repeated_identical_calls', 0)} | **Longest same-tool streak:** {summary.get('longest_same_tool_streak', 0)}",
        (
            f"- **Response volume:** {summary['total_response_chars']} chars "
            f"(~{summary['total_response_tokens_char4']} tokens @ 4 chars/token)"
        ),
    ]

    errors_by_type = summary.get("errors_by_type") or {}
    if errors_by_type:
        err_items = ", ".join(f"`{k}`: {v}" for k, v in errors_by_type.items())
        lines.append(f"- **Errors by type:** {err_items}")

    corrections_by_kind = summary.get("corrections_by_kind") or {}
    if corrections_by_kind:
        corr_items = ", ".join(f"`{k}`: {v}" for k, v in corrections_by_kind.items())
        lines.append(f"- **Corrections by kind:** {corr_items}")

    tool_pairs = summary.get("tool_pairs") or {}
    if tool_pairs:
        pair_items = ", ".join(f"`{k}`: {v}" for k, v in list(tool_pairs.items())[:10])
        lines.append(f"- **Top tool pairs:** {pair_items}")

    lines.extend([
        "",
        "| Tool | Calls | Errors | Avg ms | P95 ms | Avg chars |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for tool_name, stats in (summary.get("per_tool") or {}).items():
        lines.append(
            f"| `{tool_name}` | {stats['calls']} | {stats['errors']} | "
            f"{stats['avg_ms']:.2f} | {stats['p95_ms']:.2f} | {stats['avg_response_chars']:.2f} |"
        )
    return "\n".join(lines)


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kg-mcp-telemetry",
        description="Read-only JSONL telemetry summary analyzer for kg-mcp.",
    )
    parser.add_argument(
        "--log-path",
        required=True,
        help="Path to the JSONL telemetry file to summarize.",
    )
    parser.add_argument(
        "--format",
        choices=("json", "markdown"),
        default="json",
        help="Output format (default: json).",
    )
    parser.add_argument(
        "--include-backups",
        action="store_true",
        help="Also include rotated backup files (<log_path>.1, .2, ...).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for summarizing a kg-mcp JSONL telemetry log."""
    parser = _build_arg_parser()
    args = parser.parse_args(argv)
    try:
        summary = summarize_telemetry(args.log_path, include_backups=args.include_backups)
    except OSError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if args.format == "markdown":
        print(format_telemetry_markdown(summary))
    else:
        print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "DEFAULT_LOG_BACKUP_COUNT",
    "DEFAULT_LOG_MAX_BYTES",
    "EVENT_VERSION",
    "MAX_ARGS_PREVIEW_CHARS",
    "TelemetryLogger",
    "classify_tool_outcome",
    "estimate_response_chars",
    "extract_tool_metrics",
    "extract_tool_summary",
    "format_telemetry_markdown",
    "main",
    "summarize_telemetry",
]
