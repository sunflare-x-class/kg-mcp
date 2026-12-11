"""Tests for opt-in stdio-safe JSONL tool-call telemetry and summary CLI."""

from __future__ import annotations

import asyncio
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

from kg_mcp.server import create_server
from kg_mcp.telemetry import MAX_ARGS_PREVIEW_CHARS, TelemetryLogger, summarize_telemetry


def _extract_tool_payload(result: Any) -> Any:
    """Parse JSON or plain text from an MCP CallToolResult or in-process return."""
    if getattr(result, "structuredContent", None) is not None:
        structured = result.structuredContent
        if isinstance(structured, dict) and set(structured.keys()) == {"result"}:
            return structured["result"]
        return structured

    texts = [
        block.text
        for block in getattr(result, "content", [])
        if getattr(block, "type", None) == "text"
    ]
    joined = "\n".join(texts)
    try:
        return json.loads(joined)
    except json.JSONDecodeError:
        return joined


async def _call_tool_in_process(mcp: Any, name: str, arguments: dict[str, Any] | None = None) -> Any:
    """Invoke a registered tool directly on MCPServer without spawning a subprocess."""
    raw = await mcp.call_tool(name, arguments or {})
    if isinstance(raw, tuple):
        content_blocks = raw[0]
        if len(raw) > 1 and isinstance(raw[1], dict):
            return raw[1].get("result", raw[1])
        text = "\n".join(getattr(b, "text", str(b)) for b in content_blocks)
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return text
    if isinstance(raw, list):
        text = "\n".join(getattr(b, "text", str(b)) for b in raw)
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return text
    return _extract_tool_payload(raw)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def test_telemetry_disabled_by_default(tmp_path: Path) -> None:
    async def _run() -> None:
        db_path = tmp_path / "disabled_state.json"
        mcp, ctx = create_server(db_path=db_path)
        assert ctx.telemetry.enabled is False

        res1 = await _call_tool_in_process(
            mcp,
            "kg_add_node",
            {"node_id": "a.py", "node_type": "file", "description": "Module A"},
        )
        res2 = await _call_tool_in_process(mcp, "kg_graph_stats")
        assert res1["ok"] is True
        assert res2["ok"] is True
        assert res2["total_nodes"] == 1

        jsonl_files = list(tmp_path.glob("*.jsonl*"))
        assert jsonl_files == []

    asyncio.run(_run())


def test_valid_jsonl_schema_and_metrics(tmp_path: Path) -> None:
    async def _run() -> None:
        db_path = tmp_path / "schema_state.json"
        log_path = tmp_path / "telemetry.jsonl"
        mcp, ctx = create_server(db_path=db_path, log_path=log_path)
        try:
            assert ctx.telemetry.enabled is True

            assert (
                await _call_tool_in_process(
                    mcp,
                    "kg_add_node",
                    {"node_id": "a.py", "node_type": "file", "description": "A"},
                )
            )["ok"] is True
            assert (
                await _call_tool_in_process(
                    mcp,
                    "kg_add_node",
                    {"node_id": "b.py", "node_type": "file", "description": "B"},
                )
            )["ok"] is True
            assert (
                await _call_tool_in_process(
                    mcp,
                    "kg_add_edge",
                    {"source": "a.py", "target": "b.py", "relation": "depends_on"},
                )
            )["ok"] is True

            cycle_err = await _call_tool_in_process(
                mcp,
                "kg_add_edge",
                {"source": "b.py", "target": "a.py", "relation": "depends_on"},
            )
            assert cycle_err["ok"] is False
            assert cycle_err["error_type"] == "CycleDetectedError"

            exported = await _call_tool_in_process(
                mcp,
                "kg_export_context",
                {"seed_node_id": "a.py", "max_hops": 2, "max_nodes": 1},
            )
            assert isinstance(exported, str)
            assert "Truncated at max_nodes=1" in exported

            missing_export = await _call_tool_in_process(
                mcp,
                "kg_export_context",
                {"seed_node_id": "missing.py"},
            )
            assert isinstance(missing_export, dict)
            assert missing_export["ok"] is False
            assert missing_export["error_type"] == "NodeNotFoundError"
        finally:
            ctx.telemetry.close()

        events = _read_jsonl(log_path)
        assert len(events) == 6

        iso_utc_re = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z$")
        session_ids = {event["session_id"] for event in events}
        assert len(session_ids) == 1
        session_id = next(iter(session_ids))
        assert re.fullmatch(r"[0-9a-f]{8}", session_id)

        for event in events:
            assert iso_utc_re.match(event["ts"])
            assert isinstance(event["tool"], str)
            assert isinstance(event["duration_ms"], (int, float)) and event["duration_ms"] >= 0
            assert isinstance(event["ok"], bool)
            assert isinstance(event["response_chars"], int) and event["response_chars"] > 0
            assert isinstance(event["summary"], dict)
            assert "args_preview" not in event

        assert [e["tool"] for e in events] == [
            "kg_add_node",
            "kg_add_node",
            "kg_add_edge",
            "kg_add_edge",
            "kg_export_context",
            "kg_export_context",
        ]
        assert events[2]["ok"] is True
        assert events[2]["error_type"] is None
        assert events[2]["summary"]["relation"] == "depends_on"

        assert events[3]["ok"] is False
        assert events[3]["error_type"] == "CycleDetectedError"
        assert events[3]["summary"]["relation"] == "depends_on"
        assert events[3]["summary"]["cycle_length"] == 3

        assert events[4]["ok"] is True
        assert events[4]["error_type"] is None
        assert events[4]["summary"]["truncated"] is True
        assert events[4]["summary"]["nodes_exported"] == 1

        assert events[5]["ok"] is False
        assert events[5]["error_type"] == "NodeNotFoundError"

    asyncio.run(_run())


def test_verbose_vs_default_privacy(tmp_path: Path) -> None:
    async def _run() -> None:
        quiet_log = tmp_path / "quiet.jsonl"
        mcp_quiet, ctx_quiet = create_server(
            db_path=tmp_path / "quiet.json",
            log_path=quiet_log,
            log_verbose=False,
        )
        try:
            await _call_tool_in_process(
                mcp_quiet,
                "kg_add_node",
                {"node_id": "secret.py", "node_type": "file", "description": "Sensitive text"},
            )
        finally:
            ctx_quiet.telemetry.close()

        quiet_events = _read_jsonl(quiet_log)
        assert len(quiet_events) == 1
        assert "args_preview" not in quiet_events[0]

        verbose_log = tmp_path / "verbose.jsonl"
        mcp_verbose, ctx_verbose = create_server(
            db_path=tmp_path / "verbose.json",
            log_path=verbose_log,
            log_verbose=True,
        )
        try:
            long_desc = "X" * 600
            await _call_tool_in_process(
                mcp_verbose,
                "kg_add_node",
                {"node_id": "big.py", "node_type": "file", "description": long_desc},
            )
            # A long non-free-text argument is still capped at MAX_ARGS_PREVIEW_CHARS.
            long_id = "d/" + "y" * 400 + ".py"
            await _call_tool_in_process(
                mcp_verbose,
                "kg_add_node",
                {"node_id": long_id, "node_type": "file"},
            )
        finally:
            ctx_verbose.telemetry.close()

        verbose_events = _read_jsonl(verbose_log)
        assert len(verbose_events) == 2
        preview = verbose_events[0]["args_preview"]
        assert isinstance(preview, str)
        assert "big.py" in preview
        assert "<redacted:600 chars>" in preview
        assert "XXX" not in preview
        capped = verbose_events[1]["args_preview"]
        assert len(capped) == MAX_ARGS_PREVIEW_CHARS
        assert capped.endswith("...")

    asyncio.run(_run())


def test_log_rotation_without_corruption(tmp_path: Path) -> None:
    log_path = tmp_path / "rotate.jsonl"
    telemetry = TelemetryLogger(
        log_path=log_path,
        max_bytes=512,  # raised to the TELEMETRY_MIN_MAX_BYTES floor (64 KiB)
        backup_count=2,
        session_id="deadbeef",
    )
    try:
        for idx in range(1500):
            telemetry.log_event(
                tool="kg_search_nodes",
                duration_ms=0.25 + idx * 0.01,
                ok=True,
                error_type=None,
                response_chars=120 + idx,
                summary={"count": idx, "total_matches": idx},
            )
    finally:
        telemetry.close()

    backup_1 = tmp_path / "rotate.jsonl.1"
    backup_2 = tmp_path / "rotate.jsonl.2"
    assert log_path.exists()
    assert backup_1.exists()
    assert backup_2.exists()

    parsed_count = 0
    for path in (backup_2, backup_1, log_path):
        lines = [raw for raw in path.read_text(encoding="utf-8").splitlines() if raw.strip()]
        assert len(lines) >= 1
        for raw in lines:
            record = json.loads(raw)
            assert record["session_id"] == "deadbeef"
            assert record["tool"] == "kg_search_nodes"
            parsed_count += 1
    assert parsed_count >= 3

    full_summary = summarize_telemetry(log_path, include_backups=True)
    assert full_summary["malformed_lines"] == 0
    assert full_summary["total_calls"] == parsed_count


def test_fail_open_resilience(tmp_path: Path) -> None:
    async def _run() -> None:
        blocker = tmp_path / "not_a_directory"
        blocker.write_text("file-blocking-mkdir", encoding="utf-8")

        mcp_bad, ctx_bad = create_server(
            db_path=tmp_path / "fail_open_1.json",
            log_path=blocker / "telemetry.jsonl",
        )
        assert ctx_bad.telemetry.enabled is False
        res = await _call_tool_in_process(
            mcp_bad,
            "kg_add_node",
            {"node_id": "ok.py", "node_type": "file", "description": "Still works"},
        )
        assert res["ok"] is True

        # Simulate runtime failure inside an already-enabled TelemetryLogger.
        mcp_rt, ctx_rt = create_server(
            db_path=tmp_path / "fail_open_2.json",
            log_path=tmp_path / "rt.jsonl",
        )
        try:
            def _boom(*_args: Any, **_kwargs: Any) -> None:
                raise OSError("Simulated disk full")

            assert ctx_rt.telemetry._handler is not None
            ctx_rt.telemetry._handler.emit = _boom  # type: ignore[method-assign]
            res2 = await _call_tool_in_process(
                mcp_rt,
                "kg_add_node",
                {"node_id": "resilient.py", "node_type": "file", "description": "Never crashes"},
            )
            assert res2["ok"] is True
        finally:
            ctx_rt.telemetry.close()

    asyncio.run(_run())


def test_live_stdio_framing_safety(tmp_path: Path) -> None:
    async def _run() -> None:
        db_path = tmp_path / "stdio_state.json"
        log_path = tmp_path / "stdio_telemetry.jsonl"
        repo_root = Path(__file__).resolve().parents[1]

        server_params = StdioServerParameters(
            command=sys.executable,
            args=[
                "-m",
                "kg_mcp.server",
                "--db-path",
                str(db_path),
                "--log-path",
                str(log_path),
                "--strict-types",
            ],
            cwd=str(repo_root),
        )

        async with stdio_client(server_params) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()

                r1 = _extract_tool_payload(
                    await session.call_tool(
                        "kg_add_node",
                        {"node_id": "src/a.py", "node_type": "file", "description": "Mod A"},
                    )
                )
                r2 = _extract_tool_payload(
                    await session.call_tool(
                        "kg_add_node",
                        {"node_id": "src/b.py", "node_type": "file", "description": "Mod B"},
                    )
                )
                r3 = _extract_tool_payload(
                    await session.call_tool(
                        "kg_add_edge",
                        {"source": "src/a.py", "target": "src/b.py", "relation": "depends_on"},
                    )
                )
                r4 = _extract_tool_payload(
                    await session.call_tool(
                        "kg_add_edge",
                        {"source": "src/b.py", "target": "src/a.py", "relation": "depends_on"},
                    )
                )
                r5 = _extract_tool_payload(
                    await session.call_tool(
                        "kg_find_path",
                        {"source": "src/a.py", "target": "src/b.py", "relations": ["depends_on"]},
                    )
                )

                r6 = _extract_tool_payload(
                    await session.call_tool(
                        "kg_find_path",
                        {"source": "src/b.py", "target": "src/a.py", "relations": ["depends_on"]},
                    )
                )

                assert r1["ok"] is True
                assert r2["ok"] is True
                assert r3["ok"] is True
                assert r4["ok"] is False
                assert r4["error_type"] == "CycleDetectedError"
                assert r5["ok"] is True
                assert r5["found"] is True
                assert r6["ok"] is True
                assert r6["found"] is False
                assert r6["reverse_reachable"] is True

        events = _read_jsonl(log_path)
        assert len(events) == 6
        assert {e["session_id"] for e in events} == {events[0]["session_id"]}
        assert [e["tool"] for e in events] == [
            "kg_add_node",
            "kg_add_node",
            "kg_add_edge",
            "kg_add_edge",
            "kg_find_path",
            "kg_find_path",
        ]
        assert [e["ok"] for e in events] == [True, True, True, False, True, True]
        assert events[3]["error_type"] == "CycleDetectedError"
        assert events[4]["summary"]["found"] is True
        assert events[4]["summary"]["shortest_hops"] == 1
        assert events[4]["summary"]["paths_count"] == 1
        assert "paths" not in events[4]["summary"]
        assert events[5]["summary"]["found"] is False
        assert events[5]["summary"]["visited_count"] == 1
        assert events[5]["summary"]["reverse_reachable"] is True

    asyncio.run(_run())


def test_summary_analyzer_and_cli_accuracy(tmp_path: Path) -> None:
    log_path = tmp_path / "summary_sample.jsonl"
    records = [
        {
            "ts": "2026-12-06T12:00:00.000Z",
            "session_id": "aaaa1111",
            "tool": "kg_add_edge",
            "duration_ms": 1.0,
            "ok": True,
            "error_type": None,
            "response_chars": 100,
            "summary": {"relation": "depends_on"},
        },
        {
            "ts": "2026-12-06T12:00:01.000Z",
            "session_id": "aaaa1111",
            "tool": "kg_add_edge",
            "duration_ms": 3.0,
            "ok": False,
            "error_type": "CycleDetectedError",
            "response_chars": 200,
            "summary": {"relation": "depends_on"},
        },
        {
            "ts": "2026-12-06T12:01:00.000Z",
            "session_id": "bbbb2222",
            "tool": "kg_add_edge",
            "duration_ms": 10.0,
            "ok": False,
            "error_type": "CycleDetectedError",
            "response_chars": 300,
            "summary": {"relation": "depends_on"},
        },
        {
            "ts": "2026-12-06T12:01:05.000Z",
            "session_id": "bbbb2222",
            "tool": "kg_export_context",
            "duration_ms": 4.5,
            "ok": True,
            "error_type": None,
            "response_chars": 400,
            "summary": {"truncated": False},
        },
        {
            "ts": "2026-12-06T12:01:06.000Z",
            "session_id": "bbbb2222",
            "tool": "kg_export_context",
            "duration_ms": 2.5,
            "ok": False,
            "error_type": "NodeNotFoundError",
            "response_chars": 60,
            "summary": {},
        },
    ]
    log_path.write_text(
        "\n".join(json.dumps(r) for r in records[:2])
        + "\n\n"
        + "\n".join(json.dumps(r) for r in records[2:])
        + "\n",
        encoding="utf-8",
    )

    summary = summarize_telemetry(log_path)
    assert summary["total_calls"] == 5
    assert summary["sessions_count"] == 2
    assert summary["ok_calls"] == 2
    assert summary["error_calls"] == 3
    assert summary["error_rate_percent"] == 60.0
    assert summary["total_response_chars"] == 1060
    assert summary["total_response_tokens_char4"] == 265
    assert summary["errors_by_type"] == {
        "CycleDetectedError": 2,
        "NodeNotFoundError": 1,
    }
    assert summary["per_tool"]["kg_add_edge"] == {
        "calls": 3,
        "errors": 2,
        "avg_ms": 4.67,
        "p95_ms": 10.0,
        "avg_response_chars": 200.0,
    }
    assert summary["per_tool"]["kg_export_context"] == {
        "calls": 2,
        "errors": 1,
        "avg_ms": 3.5,
        "p95_ms": 4.5,
        "avg_response_chars": 230.0,
    }

    cli_json = subprocess.run(
        [sys.executable, "-m", "kg_mcp.telemetry", "--log-path", str(log_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert cli_json.stderr == ""
    assert json.loads(cli_json.stdout) == summary

    cli_md = subprocess.run(
        [
            sys.executable,
            "-m",
            "kg_mcp.telemetry",
            "--log-path",
            str(log_path),
            "--format",
            "markdown",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert cli_md.stderr == ""
    assert "kg_add_edge" in cli_md.stdout
    assert "CycleDetectedError" in cli_md.stdout


def test_telemetry_rotation_floor(tmp_path: Path) -> None:
    log_path = tmp_path / "floor.jsonl"
    telemetry = TelemetryLogger(log_path=log_path, max_bytes=0, backup_count=0)
    try:
        assert telemetry.max_bytes == 65536
        assert telemetry.backup_count == 1
        written = 0
        idx = 0
        while written <= 70 * 1024:
            telemetry.log_event(
                tool="kg_search_nodes",
                duration_ms=0.5,
                ok=True,
                error_type=None,
                response_chars=100 + idx,
                summary={"count": idx, "total_matches": idx},
            )
            written = log_path.stat().st_size + (
                (tmp_path / "floor.jsonl.1").stat().st_size
                if (tmp_path / "floor.jsonl.1").exists()
                else 0
            )
            idx += 1
    finally:
        telemetry.close()
    assert (tmp_path / "floor.jsonl.1").exists()
    assert not (tmp_path / "floor.jsonl.2").exists()


def test_args_preview_redacts_free_text(tmp_path: Path) -> None:
    async def _run() -> None:
        log = tmp_path / "redact.jsonl"
        mcp, ctx = create_server(db_path=tmp_path / "r.json", log_path=log, log_verbose=True)
        try:
            await _call_tool_in_process(
                mcp,
                "kg_add_node",
                {"node_id": "a.py", "node_type": "file", "description": "SECRET token abc"},
            )
            await _call_tool_in_process(
                mcp, "kg_get_node", {"node_id": "a.py", "edge_limit": 500}
            )
        finally:
            ctx.telemetry.close()
        events = _read_jsonl(log)
        assert len(events) == 2
        add_preview = events[0]["args_preview"]
        assert "<redacted:" in add_preview
        assert "SECRET" not in add_preview
        assert '"edge_limit":500' in events[1]["args_preview"]

    asyncio.run(_run())


def test_telemetry_v2_fields_and_validation_errors(tmp_path: Path, monkeypatch: Any) -> None:
    monkeypatch.setenv("KG_MCP_RUN_ID", "bench-run-42")

    async def _run() -> None:
        log = tmp_path / "v2.jsonl"
        mcp, ctx = create_server(db_path=tmp_path / "v2.json", log_path=log)
        try:
            await _call_tool_in_process(
                mcp,
                "kg_add_node",
                {"node_id": "a.py", "node_type": "file", "description": "Mod A"},
            )
            await _call_tool_in_process(
                mcp,
                "kg_search_nodes",
                {"query": "nonexistent_xyz"},
            )
            # Argument validation failure (bad type for limit)
            try:
                await _call_tool_in_process(
                    mcp,
                    "kg_search_nodes",
                    {"limit": "not_an_int"},
                )
            except Exception:
                pass
            # Unknown tool name
            try:
                await _call_tool_in_process(mcp, "kg_nonexistent_tool", {"foo": "bar"})
            except Exception:
                pass
        finally:
            ctx.telemetry.close()

        events = _read_jsonl(log)
        assert len(events) == 4
        assert [e["seq"] for e in events] == [1, 2, 3, 4]
        for e in events:
            assert e["event_version"] == 2
            assert isinstance(e["server_version"], str) and e["server_version"]
            assert e["profile"] == "full"
            assert e["run_id"] == "bench-run-42"
            assert "args" not in e

        assert events[1]["ok"] is True
        assert events[1]["items_returned"] == 0
        assert events[1]["empty"] is True
        assert events[1]["truncated"] is False

        assert events[2]["tool"] == "kg_search_nodes"
        assert events[2]["ok"] is False
        assert events[2]["error_type"] == "ValidationError"

        assert events[3]["tool"] == "kg_nonexistent_tool"
        assert events[3]["ok"] is False
        assert events[3]["error_type"] == "UnknownToolError"

    asyncio.run(_run())


def test_log_full_args_flag(tmp_path: Path) -> None:
    async def _run() -> None:
        log_default = tmp_path / "default_args.jsonl"
        mcp_def, ctx_def = create_server(db_path=tmp_path / "d.json", log_path=log_default)
        try:
            await _call_tool_in_process(
                mcp_def,
                "kg_add_node",
                {"node_id": "a.py", "node_type": "file", "description": "Secret desc"},
            )
        finally:
            ctx_def.telemetry.close()
        def_events = _read_jsonl(log_default)
        assert "args" not in def_events[0]
        assert "args_preview" not in def_events[0]

        log_full = tmp_path / "full_args.jsonl"
        mcp_full, ctx_full = create_server(
            db_path=tmp_path / "f.json",
            log_path=log_full,
            log_full_args=True,
        )
        try:
            await _call_tool_in_process(
                mcp_full,
                "kg_add_node",
                {"node_id": "a.py", "node_type": "file", "description": "Secret desc"},
            )
        finally:
            ctx_full.telemetry.close()
        full_events = _read_jsonl(log_full)
        assert full_events[0]["args"] == {
            "node_id": "a.py",
            "node_type": "file",
            "description": "Secret desc",
            "metadata": None,
        }
        assert "args_preview" not in full_events[0]

    asyncio.run(_run())


def test_summary_v2_metrics(tmp_path: Path) -> None:
    log_path = tmp_path / "v2_summary.jsonl"
    records = [
        {
            "event_version": 2,
            "seq": 1,
            "ts": "2026-12-10T00:00:00.000Z",
            "session_id": "s1",
            "tool": "kg_search_nodes",
            "duration_ms": 1.0,
            "ok": True,
            "error_type": None,
            "response_chars": 50,
            "items_returned": 0,
            "empty": True,
            "truncated": False,
            "corrections": ["node_type 'Class' -> 'class'"],
            "args": {"node_type": "Class", "query": "Foo"},
            "summary": {},
        },
        {
            "event_version": 2,
            "seq": 2,
            "ts": "2026-12-10T00:00:01.000Z",
            "session_id": "s1",
            "tool": "kg_search_nodes",
            "duration_ms": 1.0,
            "ok": True,
            "error_type": None,
            "response_chars": 50,
            "items_returned": 0,
            "empty": True,
            "truncated": False,
            "corrections": ["node_type 'Class' -> 'class'"],
            "args": {"node_type": "Class", "query": "Foo"},
            "summary": {},
        },
        {
            "event_version": 2,
            "seq": 3,
            "ts": "2026-12-10T00:00:02.000Z",
            "session_id": "s1",
            "tool": "kg_search_nodes",
            "duration_ms": 2.0,
            "ok": True,
            "error_type": None,
            "response_chars": 120,
            "items_returned": 3,
            "empty": False,
            "truncated": False,
            "corrections": ["limit 500 -> 100"],
            "args": {"limit": 500},
            "summary": {},
        },
        {
            "event_version": 2,
            "seq": 4,
            "ts": "2026-12-10T00:00:03.000Z",
            "session_id": "s1",
            "tool": "kg_get_node",
            "duration_ms": 1.5,
            "ok": True,
            "error_type": None,
            "response_chars": 200,
            "items_returned": None,
            "empty": False,
            "truncated": False,
            "corrections": [],
            "args": {"node_id": "a.py"},
            "summary": {},
        },
    ]
    log_path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

    summary = summarize_telemetry(log_path)
    assert summary["empty_calls"] == 2
    assert summary["empty_rate_percent"] == 50.0
    assert summary["corrections_by_kind"] == {"node_type": 2, "limit": 1}
    assert summary["repeated_identical_calls"] == 1
    assert summary["longest_same_tool_streak"] == 3
    assert summary["tool_pairs"] == {
        "kg_search_nodes -> kg_search_nodes": 2,
        "kg_search_nodes -> kg_get_node": 1,
    }

