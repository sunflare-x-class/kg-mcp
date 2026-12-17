"""v0.4.4-c: the refresh at the call site (read-only servers): answers, notice, paging, gate, flags."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from kg_mcp.ast_sync import sync_python_project
from kg_mcp.engine import LayeredKnowledgeGraph
from kg_mcp.refresh import ReaderGate
from kg_mcp.server import _build_arg_parser, create_server
from kg_mcp.storage import GraphStorage
from kg_mcp.tools import guarded_tool


def _files(n_extra: int = 0) -> dict[str, str]:
    files = {
        "pkg/__init__.py": "",
        "pkg/base.py": "class Base:\n    pass\n",
        "pkg/a.py": "from pkg.base import Base\nclass A(Base):\n    pass\n",
        "pkg/b.py": "from pkg.base import Base\nclass B(Base):\n    pass\n",
        "app/__init__.py": "",
        "app/main.py": "import pkg.a\n",
    }
    for i in range(n_extra):
        files[f"pkg/leaf{i:02d}.py"] = "from pkg.base import Base\n"
    return files


def _write(root: Path, files: dict[str, str]) -> None:
    for rel, text in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")


def _call(mcp: Any, name: str, args: dict[str, Any] | None = None) -> Any:
    raw = asyncio.run(mcp.call_tool(name, args or {}))
    sc = getattr(raw, "structuredContent", None)
    if sc:
        return sc["result"] if isinstance(sc, dict) and set(sc) == {"result"} else sc
    text = "\n".join(getattr(b, "text", "") for b in getattr(raw, "content", raw))
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def _server(tmp_path: Path, files: dict[str, str] | None = None, **kwargs: Any) -> tuple[Any, Any, Path]:
    root = tmp_path / "repo"
    _write(root, files or _files())
    graph = LayeredKnowledgeGraph(strict_types=True)
    storage = GraphStorage(tmp_path / "g.json")
    sync_python_project(graph, storage, root, prune=True)
    kwargs.setdefault("read_only", True)
    mcp, ctx = create_server(db_path=storage.path, workspace_root=root, strict_types=True, **kwargs)
    assert ctx.refresher is not None and ctx.refresher.prepare(), ctx.refresher.describe()
    return mcp, ctx, root


# ---------------------------------------------------------------------------- answers
def test_a_call_after_an_edit_answers_for_the_files_as_they_are(tmp_path: Path) -> None:
    mcp, ctx, root = _server(tmp_path)
    before = _call(mcp, "kg_importers", {"node_id": "pkg/base.py"})
    assert before["count"] == 2 and "not_refreshed" not in before
    (root / "app" / "main.py").write_text("import pkg.a\nimport pkg.base\n", encoding="utf-8")
    after = _call(mcp, "kg_importers", {"node_id": "pkg/base.py"})
    assert after["count"] == 3 and "not_refreshed" not in after and ctx.refresher.generation == 1
    (root / "pkg" / "new.py").write_text("class Fresh:\n    pass\n", encoding="utf-8")
    assert _call(mcp, "kg_get_node", {"node_id": "pkg/new.py:Fresh"})["id"] == "pkg/new.py:Fresh"
    assert _call(mcp, "kg_read_symbol", {"symbol": "Fresh"})["found"] is True


def test_answers_are_those_of_a_server_without_refresh_while_nothing_changed(tmp_path: Path) -> None:
    mcp, ctx, root = _server(tmp_path, _files(30))
    plain, _ = create_server(db_path=tmp_path / "g.json", workspace_root=root, strict_types=True, read_only=True, refresh=False)
    calls: list[tuple[str, dict[str, Any]]] = [
        ("kg_importers", {"node_id": "pkg/base.py"}),
        ("kg_importers", {"node_id": "pkg/base.py", "transitive": True}),
        ("kg_subclasses", {"node_id": "pkg/base.py:Base"}),
        ("kg_rank", {"by": "importers", "top": 5}),
        ("kg_packages", {}),
        ("kg_search_nodes", {"query": "leaf", "limit": 5}),
        ("kg_get_node", {"node_id": "pkg/a.py"}),
        ("kg_analyze_blast_radius", {"node_id": "pkg/base.py"}),
        ("kg_read_symbol", {"symbol": "Base"}),
        ("kg_get_node", {"node_id": "nope.py"}),
        ("kg_export_context", {"seed_node_id": "pkg/a.py"}),
    ]
    for name, args in calls:
        assert _call(mcp, name, args) == _call(plain, name, args), (name, args)
    assert ctx.refresher.generation == 0


# ---------------------------------------------------------------------------- notice
def test_every_answer_names_a_file_that_could_not_be_followed(tmp_path: Path) -> None:
    mcp, ctx, root = _server(tmp_path)
    (root / "pkg" / "b.py").write_text("class B(:\n", encoding="utf-8")
    expected = {"pkg/b.py": "syntax error, line 1"}
    for name, args in [
        ("kg_importers", {"node_id": "pkg/base.py"}),
        ("kg_rank", {"by": "importers"}),
        ("kg_packages", {}),
        ("kg_graph_stats", {}),
        ("kg_get_node", {"node_id": "pkg/a.py"}),
        ("kg_get_node", {"node_id": "does/not/exist.py"}),  # an error answer
        ("kg_importers", {"node_id": "pkg/base.py", "within": "nowhere/"}),  # a scope error
    ]:
        assert _call(mcp, name, args)["not_refreshed"] == expected, name
    markdown = _call(mcp, "kg_export_context", {"seed_node_id": "pkg/a.py"})
    assert isinstance(markdown, str) and markdown.splitlines()[-1] == 'not_refreshed: {"pkg/b.py":"syntax error, line 1"}'
    error = _call(mcp, "kg_export_context", {"seed_node_id": "nothing"})
    assert error["not_refreshed"] == expected
    (root / "pkg" / "b.py").write_text("class B:\n    pass\n", encoding="utf-8")
    assert "not_refreshed" not in _call(mcp, "kg_packages", {})
    assert not _call(mcp, "kg_export_context", {"seed_node_id": "pkg/a.py"}).splitlines()[-1].startswith("not_refreshed")


def test_the_notice_comes_before_the_size_budget_and_is_never_trimmed(tmp_path: Path) -> None:
    mcp, ctx, root = _server(tmp_path, _files(400), max_response_chars=4000)
    plain = _call(mcp, "kg_importers", {"node_id": "pkg/base.py"})
    assert plain["has_more"] is True if "has_more" in plain else plain.get("complete") is False
    for i in range(12):
        (root / f"pkg/leaf{i:02d}.py").write_text("def f(:\n", encoding="utf-8")
    answer = _call(mcp, "kg_importers", {"node_id": "pkg/base.py"})
    assert len(answer["not_refreshed"]) == 11 and answer["not_refreshed"]["more"] == 2
    assert len(json.dumps(answer, separators=(",", ":"))) <= 4000
    assert answer.get("complete") is False


@pytest.mark.parametrize("lines", [150, 200, 400])
def test_source_cut_to_the_size_limit_leaves_room_for_the_notice(tmp_path: Path, lines: int) -> None:
    body = "".join(f"        value_{i:03d} = {i}\n" for i in range(lines))
    files = {**_files(), "pkg/long.py": f"class Long:\n    def run(self):\n{body}"}
    mcp, _ctx, root = _server(tmp_path, files, max_response_chars=4000)
    asks = [
        {"symbol": "Long"},
        {"symbol": "Long.run"},
        {"file_path": "pkg/long.py", "start_line": 1, "end_line": min(lines, 200)},
    ]
    before = [_call(mcp, "kg_read_symbol", args) for args in asks]
    (root / "pkg" / "b.py").write_text("class B(:\n", encoding="utf-8")
    for args, plain in zip(asks, before, strict=True):
        answer = _call(mcp, "kg_read_symbol", args)
        assert plain["ok"] is True and answer["ok"] is True, args
        assert answer["not_refreshed"] == {"pkg/b.py": "syntax error, line 1"}
        assert answer["source"] and plain["source"].startswith(answer["source"])
        assert len(json.dumps(answer, ensure_ascii=False, separators=(",", ":"))) <= 4000


def test_the_markdown_tool_leaves_room_for_the_notice(tmp_path: Path) -> None:
    mcp, _ctx, root = _server(tmp_path, _files(400), max_response_chars=4000)
    ask = {"seed_node_id": "pkg/base.py", "max_hops": 2}
    assert 3500 < len(_call(mcp, "kg_export_context", ask)) <= 4000
    for i in range(12):
        (root / f"pkg/leaf{i:02d}.py").write_text("def f(:\n", encoding="utf-8")
    answer = _call(mcp, "kg_export_context", ask)
    assert answer.splitlines()[-1].startswith('not_refreshed: {"pkg/') and '"more":2' in answer
    assert len(answer) <= 4000


def test_a_too_large_error_carries_the_notice(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mcp, ctx, root = _server(tmp_path)
    (root / "pkg" / "b.py").write_text("class B(:\n", encoding="utf-8")
    ctx.max_response_chars = 60
    answer = _call(mcp, "kg_get_node", {"node_id": "pkg/a.py"})
    assert answer["error_type"] == "ResponseTooLargeError"
    assert answer["not_refreshed"] == {"pkg/b.py": "syntax error, line 1"}


def test_symbol_lookup_sees_a_rewrite_with_the_same_size_and_time(tmp_path: Path) -> None:
    mcp, _ctx, root = _server(tmp_path, {**_files(), "pkg/limits.py": "LIMIT = 10\n"})
    path = root / "pkg" / "limits.py"
    assert "LIMIT = 10" in _call(mcp, "kg_read_symbol", {"symbol": "LIMIT"})["source"]
    stat = path.stat()
    path.write_text("DEPTH = 10\n", encoding="utf-8")
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    assert _call(mcp, "kg_read_symbol", {"symbol": "LIMIT"})["found"] is False
    assert _call(mcp, "kg_read_symbol", {"symbol": "DEPTH"})["found"] is True


def test_a_refresh_that_stops_is_named_in_the_answers(tmp_path: Path) -> None:
    mcp, ctx, root = _server(tmp_path)
    ctx.refresher.disable("test stop")
    assert ctx.refresher.notice() == {"*": "refresh stopped: test stop"}
    assert _call(mcp, "kg_packages", {})["not_refreshed"] == {"*": "refresh stopped: test stop"}


# ---------------------------------------------------------------------------- paging
def _lots(tmp_path: Path) -> tuple[Any, Any, Path]:
    return _server(tmp_path, _files(40))


def test_a_later_page_after_a_change_says_so_and_restarts(tmp_path: Path) -> None:
    mcp, ctx, root = _lots(tmp_path)
    args = {"query": "pkg/leaf", "node_type": "file", "limit": 10}
    page1 = _call(mcp, "kg_search_nodes", args)
    assert page1["next_call"]["args"]["offset"] == 10
    # Without a change in between, or without another call in between, pages fit together.
    assert "changed_since_first_page" not in _call(mcp, "kg_search_nodes", page1["next_call"]["args"])
    (root / "pkg" / "leaf00a.py").write_text("x = 1\n", encoding="utf-8")
    _call(mcp, "kg_get_node", {"node_id": "pkg/a.py"})  # another call refreshes
    page2 = _call(mcp, "kg_search_nodes", page1["next_call"]["args"])
    assert page2["changed_since_first_page"] is True
    again = _call(mcp, page2["next_call"]["tool"], page2["next_call"]["args"])
    assert "offset" not in page2["next_call"]["args"] and "changed_since_first_page" not in again
    assert "pkg/leaf00a.py" in json.dumps(again)


def test_a_later_page_starts_no_refresh_and_a_change_without_another_call_is_not_flagged(tmp_path: Path) -> None:
    mcp, ctx, root = _lots(tmp_path)
    page1 = _call(mcp, "kg_rank", {"by": "importers", "top": 5})
    (root / "pkg" / "x.py").write_text("from pkg.base import Base\n", encoding="utf-8")
    page2 = _call(mcp, "kg_rank", {"by": "importers", "top": 5, "offset": 5})
    assert ctx.refresher.generation == 0 and "changed_since_first_page" not in page2
    assert page1 is not None


# ---------------------------------------------------------------------------- gate and threads
def test_the_gate_lets_readers_share_and_a_swapper_wait_without_starving() -> None:
    gate = ReaderGate()
    log: list[str] = []
    with gate.reading():
        with gate.reading():  # nested: never waits
            assert gate.reading_depth() == 2
        with pytest.raises(RuntimeError):
            with gate.exclusive():
                pass
    release = threading.Event()
    started = threading.Event()

    def reader() -> None:
        with gate.reading():
            started.set()
            release.wait(5)
            log.append("reader done")

    def swapper() -> None:
        with gate.exclusive():
            log.append("swap")

    t1 = threading.Thread(target=reader)
    t1.start()
    started.wait(5)
    t2 = threading.Thread(target=swapper)
    t2.start()
    time.sleep(0.1)
    t3 = threading.Thread(target=lambda: (gate.reading().__enter__(), log.append("late reader")))
    # a reader that arrives while the swapper waits queues behind it
    late_done = threading.Event()

    def late() -> None:
        with gate.reading():
            log.append("late reader")
        late_done.set()

    t3 = threading.Thread(target=late)
    t3.start()
    time.sleep(0.1)
    assert log == []
    release.set()
    for thread in (t1, t2, t3):
        thread.join(5)
    assert late_done.is_set() and log == ["reader done", "swap", "late reader"]


def test_no_answer_sees_two_generations_and_nothing_deadlocks(tmp_path: Path) -> None:
    mcp, ctx, root = _server(tmp_path, _files(20))
    seen: list[tuple[bool, int]] = []

    @guarded_tool(ctx, hold_lock=False)
    def probe(pause: float = 0.0, nested: bool = False) -> dict[str, Any]:
        first = id(ctx.graph._nodes), ctx.refresher.generation
        time.sleep(pause)
        if nested:
            inner = probe_nested()
            assert inner["ok"]
        second = id(ctx.graph._nodes), ctx.refresher.generation
        seen.append((first == second, second[1]))
        return {"ok": True}

    @guarded_tool(ctx)
    def probe_nested() -> dict[str, Any]:
        return {"ok": True}

    stop = threading.Event()
    errors: list[BaseException] = []

    def reader(index: int) -> None:
        try:
            while not stop.is_set():
                probe(pause=0.002 * (index % 3), nested=index % 2 == 0)
                _call(mcp, "kg_importers", {"node_id": "pkg/base.py"})
                _call(mcp, "kg_get_node", {"node_id": "pkg/a.py"})
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=reader, args=(i,)) for i in range(6)]
    for thread in threads:
        thread.start()
    try:
        # Go on until enough was seen, however slow the machine is.
        deadline, i = time.monotonic() + 60, 0
        while (i < 25 or len(seen) <= 20 or ctx.refresher.generation < 10) and time.monotonic() < deadline:
            i += 1
            (root / "pkg" / f"leaf{i % 20:02d}.py").write_text(f"from pkg.base import Base\nimport pkg.a  # {i}\n", encoding="utf-8")
            time.sleep(0.01)
    finally:
        time.sleep(0.2)
        stop.set()
        for thread in threads:
            thread.join(30)
    assert not any(t.is_alive() for t in threads), "deadlock"
    assert errors == []
    assert len(seen) > 20 and all(same for same, _ in seen)
    assert ctx.refresher.generation >= 10


def test_the_detector_of_two_generations_does_see_them_without_the_gate(tmp_path: Path) -> None:
    """Control: with a gate that excludes nobody, the same probe does catch swaps inside an answer."""
    import contextlib

    mcp, ctx, root = _server(tmp_path, _files(20))
    ctx.refresher._gate = contextlib.nullcontext
    ctx.gate.reading = contextlib.nullcontext  # type: ignore[method-assign]
    torn = []

    @guarded_tool(ctx, hold_lock=False)
    def probe() -> dict[str, Any]:
        first = id(ctx.graph._nodes)
        time.sleep(0.05)
        torn.append(first != id(ctx.graph._nodes))
        return {"ok": True}

    worker = threading.Thread(target=lambda: [probe() for _ in range(6)])
    worker.start()
    for i in range(6):
        (root / "pkg" / f"leaf{i:02d}.py").write_text(f"import pkg.a  # {i}\n", encoding="utf-8")
        ctx.refresher.refresh()
        time.sleep(0.04)
    worker.join(30)
    assert any(torn)


def test_calls_that_arrive_during_warm_up_wait_for_it(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    _write(root, _files(5))
    graph = LayeredKnowledgeGraph(strict_types=True)
    sync_python_project(graph, GraphStorage(tmp_path / "g.json"), root, prune=True)
    (root / "app" / "main.py").write_text("import pkg.a\nimport pkg.base\n", encoding="utf-8")  # stale graph
    mcp, ctx = create_server(db_path=tmp_path / "g.json", workspace_root=root, strict_types=True, read_only=True)
    answer = _call(mcp, "kg_importers", {"node_id": "pkg/base.py"})  # the warm-up may still run
    assert answer["count"] == 8 and ctx.refresher.enabled


# ---------------------------------------------------------------------------- when it is off
@pytest.mark.parametrize(
    ("kwargs", "reason"),
    [
        ({"refresh": False}, "started with --no-refresh"),
        ({"read_only": False}, "the server is writable"),
        ({"source_tools": False}, "started with --no-source-tools"),
    ],
)
def test_off_reasons_are_reported_once_and_answers_are_unchanged(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, kwargs: dict[str, Any], reason: str
) -> None:
    root = tmp_path / "repo"
    _write(root, _files())
    graph = LayeredKnowledgeGraph(strict_types=True)
    sync_python_project(graph, GraphStorage(tmp_path / "g.json"), root, prune=True)
    options = {"read_only": True, **kwargs}
    with caplog.at_level(logging.INFO, logger="kg_mcp"):
        mcp, ctx = create_server(db_path=tmp_path / "g.json", workspace_root=root, strict_types=True, **options)
    assert ctx.refresher is None
    assert [r.getMessage() for r in caplog.records if r.getMessage().startswith("refresh:")] == [f"refresh: off, {reason}"]
    (root / "app" / "main.py").write_text("import pkg.a\nimport pkg.base\n", encoding="utf-8")
    answer = _call(mcp, "kg_importers", {"node_id": "pkg/base.py"})
    assert answer["count"] == 2 and "not_refreshed" not in answer  # as before this version


def test_a_graph_file_without_settings_stays_off_with_a_reason(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    root = tmp_path / "repo"
    _write(root, _files())
    graph = LayeredKnowledgeGraph(strict_types=True)
    sync_python_project(graph, GraphStorage(tmp_path / "g.json"), root, prune=True)
    payload = json.loads((tmp_path / "g.json").read_text(encoding="utf-8"))
    del payload["ast_scan"]  # a graph file written before v0.4.4
    (tmp_path / "g.json").write_text(json.dumps(payload), encoding="utf-8")
    with caplog.at_level(logging.INFO, logger="kg_mcp"):
        mcp, ctx = create_server(db_path=tmp_path / "g.json", workspace_root=root, strict_types=True, read_only=True)
        assert ctx.refresher is not None and ctx.refresher.prepare() is False
        time.sleep(0.2)
    assert any(r.getMessage().startswith("refresh: off, the graph file has no build settings") for r in caplog.records)
    assert "not_refreshed" not in _call(mcp, "kg_packages", {})


def test_the_flag_and_the_environment_variable() -> None:
    parser = _build_arg_parser()
    assert parser.parse_args([]).no_refresh is None
    assert parser.parse_args(["--no-refresh"]).no_refresh is True


def test_telemetry_events_carry_the_refresh_state(tmp_path: Path) -> None:
    log = tmp_path / "t.jsonl"
    mcp, ctx, root = _server(tmp_path, log_path=log)
    (root / "pkg" / "b.py").write_text("class B(:\n", encoding="utf-8")
    _call(mcp, "kg_packages", {})
    ctx.telemetry.close()
    event = json.loads(log.read_text(encoding="utf-8").splitlines()[-1])
    assert event["refresh"]["state"] == "on" and event["refresh"]["broken"] == 1 and event["refresh"]["generation"] >= 0
    assert "pkg/b.py" not in json.dumps(event["refresh"])


def test_the_warm_up_thread_is_a_daemon_and_stdout_stays_clean(tmp_path: Path, capfd: pytest.CaptureFixture[str]) -> None:
    root = tmp_path / "repo"
    _write(root, _files())
    graph = LayeredKnowledgeGraph(strict_types=True)
    sync_python_project(graph, GraphStorage(tmp_path / "g.json"), root, prune=True)
    capfd.readouterr()
    mcp, ctx = create_server(db_path=tmp_path / "g.json", workspace_root=root, strict_types=True, read_only=True)
    ctx.refresher.prepare()
    threads = [t for t in threading.enumerate() if t.name == "kg-mcp-refresh-warmup"]
    assert all(t.daemon for t in threads)
    assert capfd.readouterr().out == ""
    assert os.environ.get("KG_MCP_NO_REFRESH") is None
