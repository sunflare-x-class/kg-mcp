"""Stdio-safe, opt-in JSONL tool-call telemetry and summary analyzer for kg-mcp."""

from __future__ import annotations

import argparse
import json
import logging
import logging.handlers
import math
import re
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from kg_mcp.limits import TELEMETRY_MIN_BACKUP_COUNT, TELEMETRY_MIN_MAX_BYTES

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
    "total_matches",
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
        session_id: str | None = None,
    ) -> None:
        self.session_id: str = (
            session_id.strip() if isinstance(session_id, str) and session_id.strip() else uuid.uuid4().hex[:8]
        )
        self.verbose: bool = bool(verbose)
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
    ) -> None:
        """Append a single-line JSON telemetry record without raising exceptions."""
        if not self.enabled or self._logger is None:
            return
        try:
            ts = datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")
            event: dict[str, Any] = {
                "ts": ts,
                "session_id": self.session_id,
                "tool": tool,
                "duration_ms": round(max(0.0, float(duration_ms)), 2),
                "ok": bool(ok),
                "error_type": error_type,
                "response_chars": int(response_chars),
                "summary": summary if summary is not None else {},
            }
            if self.verbose:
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
    total_response_chars = 0
    malformed_lines = 0
    sessions: set[str] = set()
    errors_by_type: dict[str, int] = {}
    tool_buckets: dict[str, dict[str, Any]] = {}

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
                if isinstance(session_id, str) and session_id:
                    sessions.add(session_id)

                is_ok = bool(record.get("ok", True))
                if is_ok:
                    ok_calls += 1
                else:
                    error_calls += 1
                    err_type = str(record.get("error_type") or "UnknownError")
                    errors_by_type[err_type] = errors_by_type.get(err_type, 0) + 1

                resp_chars = int(record.get("response_chars") or 0)
                total_response_chars += resp_chars
                duration_ms = float(record.get("duration_ms") or 0.0)

                tool_name = str(record.get("tool") or "unknown")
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
    sorted_errors = dict(
        sorted(errors_by_type.items(), key=lambda item: (-item[1], item[0]))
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
        "total_response_chars": total_response_chars,
        "total_response_tokens_char4": round(total_response_chars / 4),
        "errors_by_type": sorted_errors,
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
        (
            f"- **Response volume:** {summary['total_response_chars']} chars "
            f"(~{summary['total_response_tokens_char4']} tokens @ 4 chars/token)"
        ),
    ]

    errors_by_type = summary.get("errors_by_type") or {}
    if errors_by_type:
        err_items = ", ".join(f"`{k}`: {v}" for k, v in errors_by_type.items())
        lines.append(f"- **Errors by type:** {err_items}")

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
    "MAX_ARGS_PREVIEW_CHARS",
    "TelemetryLogger",
    "classify_tool_outcome",
    "estimate_response_chars",
    "extract_tool_summary",
    "format_telemetry_markdown",
    "main",
    "summarize_telemetry",
]
