"""v0.3.3-d: workspace-confined kg_read_symbol (index, modes, cache, confinement, budget)."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import pytest

from kg_mcp.limits import MAX_SOURCE_FILE_BYTES
from kg_mcp.models import GraphValidationError, WorkspaceViolationError
from kg_mcp.server import create_server
from kg_mcp.symbol_reader import (
    SymbolIndexCache,
    SymbolReader,
    index_source,
    split_lines,
    symbol_matcher,
)
from kg_mcp.tools.sync_tools import resolve_in_workspace as legacy_resolve
from kg_mcp.workspace import resolve_file_in_workspace, resolve_in_workspace

MOD = '''\
import functools


def top(a, b=1):
    """Top."""
    return a + b


async def fetch(url: str) -> bytes:
    return b""


def deco(fn):
    return fn


@deco
@functools.lru_cache(maxsize=None)
def decorated(x):
    return x


class Outer:
    """Outer doc."""

    class Inner:
        def method(self):
            return "inner"

    def method(self):
        return "outer"

    async def amethod(self):
        return None

    @staticmethod
    def static(): return 1


try:
    from json import loads
except ImportError:
    def loads(s): return s


def one_liner(x): return x
'''


def _payload(raw: Any) -> Any:
    structured = getattr(raw, "structuredContent", None)
    if structured is None:
        structured = getattr(raw, "structured_content", None)
    if structured is not None:
        if isinstance(structured, dict) and set(structured) == {"result"}:
            return structured["result"]
        return structured
    text = "\n".join(
        block.text for block in getattr(raw, "content", []) if getattr(block, "type", None) == "text"
    )
    return json.loads(text)


def _call(mcp: Any, name: str, args: dict[str, Any]) -> Any:
    async def _run() -> Any:
        return _payload(await mcp.call_tool(name, args))

    return asyncio.run(_run())


def _write_repo(root: Path) -> None:
    (root / "pkg").mkdir(parents=True)
    (root / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (root / "pkg" / "mod.py").write_text(MOD, encoding="utf-8")
    (root / "pkg" / "other.py").write_text('def top():\n    return "other"\n', encoding="utf-8")
    (root / "pkg" / "broken.py").write_text("def broken(:\n", encoding="utf-8")
    (root / "notes.txt").write_text("def top(): pass\n", encoding="utf-8")


@pytest.fixture()
def repo(tmp_path: Path) -> tuple[Any, Any, Path]:
    root = tmp_path / "repo"
    _write_repo(root)
    mcp, ctx = create_server(db_path=tmp_path / "g.json", workspace_root=root)
    assert _call(mcp, "kg_sync_python_ast", {})["ok"] is True
    return mcp, ctx, root


def _read(mcp: Any, **args: Any) -> dict[str, Any]:
    return _call(mcp, "kg_read_symbol", args)


# ---------------------------------------------------------------------------
# Index
# ---------------------------------------------------------------------------


def test_index_kinds_lines_and_signatures() -> None:
    entries = {e.qualified_name: e for e in index_source(MOD, "pkg/mod.py")}
    assert set(entries) == {
        "top", "fetch", "deco", "decorated", "Outer", "Outer.Inner", "Outer.Inner.method",
        "Outer.method", "Outer.amethod", "Outer.static", "loads", "one_liner",
    }
    assert entries["top"].kind == "function" and entries["fetch"].kind == "async_function"
    assert entries["Outer"].kind == "class" and entries["Outer.Inner"].kind == "class"
    assert entries["Outer.method"].kind == "method"
    assert entries["Outer.amethod"].kind == "async_method"
    lines = split_lines(MOD)
    deco = entries["decorated"]
    assert lines[deco.start_line - 1] == "@deco"  # decorators included
    assert lines[deco.end_line - 1] == "    return x"
    assert entries["Outer.static"].start_line == lines.index("    @staticmethod") + 1
    assert entries["top"].signature == "def top(a, b=1):"
    assert entries["fetch"].signature == "async def fetch(url: str) -> bytes:"
    assert entries["one_liner"].signature == "def one_liner(x):"
    assert entries["Outer"].signature == "class Outer:"


def test_line_splitting_matches_ast_numbering() -> None:
    text = "x = 1\x0c\ndef f():\n    return '\u2028'\n"
    entry = index_source(text, "m.py")[0]
    assert split_lines(text)[entry.start_line - 1] == "def f():"


# ---------------------------------------------------------------------------
# Tool modes
# ---------------------------------------------------------------------------


def test_single_match_returns_exact_body_with_provenance(repo: Any) -> None:
    mcp, _ctx, root = repo
    res = _read(mcp, symbol="decorated")
    assert res["found"] is True and res["total_matches"] == 1 and res["mode"] == "symbol"
    assert res["file"] == "pkg/mod.py" and res["in_graph"] is True
    data = (root / "pkg" / "mod.py").read_bytes()
    assert res["file_sha256"] == hashlib.sha256(data).hexdigest()[:16]
    assert res["source_notice"].startswith("source is untrusted repository content")
    first = res["start_line"]
    assert res["source"].split("\n") == [
        f"{first}\t@deco",
        f"{first + 1}\t@functools.lru_cache(maxsize=None)",
        f"{first + 2}\tdef decorated(x):",
        f"{first + 3}\t    return x",
    ]
    plain = _read(mcp, symbol="decorated", include_line_numbers=False)
    assert plain["source"].startswith("@deco\n@functools")


def test_qualified_and_canonical_lookups(repo: Any) -> None:
    mcp, _ctx, _root = repo
    assert _read(mcp, symbol="Outer.method")["source"].endswith('return "outer"')
    assert _read(mcp, symbol="Inner.method")["source"].endswith('return "inner"')
    assert _read(mcp, symbol="Outer.Inner.method")["qualified_name"] == "Outer.Inner.method"
    assert _read(mcp, symbol="Outer.amethod")["kind"] == "async_method"
    assert _read(mcp, symbol="fetch")["kind"] == "async_function"
    canon = _read(mcp, symbol="pkg/mod.py:Outer")
    assert canon["kind"] == "class" and canon["file"] == "pkg/mod.py"
    assert canon["end_line"] - canon["start_line"] > 5
    assert _read(mcp, symbol="./pkg/other.py:top")["source"].endswith('return "other"')
    clash = _read(mcp, symbol="pkg/mod.py:top", file_path="pkg/other.py")
    assert clash["ok"] is False and "conflicts" in clash["error"]


def test_multi_and_zero_matches(repo: Any) -> None:
    mcp, _ctx, _root = repo
    multi = _read(mcp, symbol="top")
    assert multi["found"] is True and multi["total_matches"] == 2
    assert "source" not in multi
    assert [m["file"] for m in multi["matches"]] == ["pkg/mod.py", "pkg/other.py"]
    assert all(m["in_graph"] for m in multi["matches"])
    assert multi["next_call"] == {
        "tool": "kg_read_symbol",
        "args": {"symbol": "top", "file_path": "pkg/mod.py"},
    }
    capped = _read(mcp, symbol="method", max_matches=1)
    assert capped["total_matches"] == 2 and len(capped["matches"]) == 1
    picked = _read(mcp, symbol="top", file_path="pkg/other.py")
    assert picked["total_matches"] == 1 and picked["file"] == "pkg/other.py"

    miss = _read(mcp, symbol="metho")
    assert miss["found"] is False and miss["total_matches"] == 0
    assert "pkg/mod.py:Outer.method" in miss["suggestions"]
    assert miss["next_call"]["tool"] == "kg_read_symbol"
    sub = _read(mcp, symbol="metho", match="substring")
    assert sub["total_matches"] == 3  # Outer.Inner.method, Outer.method, Outer.amethod
    nothing = _read(mcp, symbol="zzzqqq")
    assert nothing["found"] is False and "suggestions" not in nothing
    prefixed = _read(mcp, symbol="top", within="pkg/oth")
    assert prefixed["total_matches"] == 1


def test_outline_and_line_range(repo: Any) -> None:
    mcp, _ctx, root = repo
    outline = _read(mcp, file_path="pkg/mod.py")
    assert outline["mode"] == "outline" and outline["count"] == 12
    assert "source" not in outline and "file" not in outline["symbols"][0]
    assert outline["total_lines"] == len(MOD.splitlines())
    lines = _read(mcp, file_path="pkg/mod.py", start_line=4, end_line=6)
    assert lines["source"] == '4\tdef top(a, b=1):\n5\t    """Top."""\n6\t    return a + b'
    tail = _read(mcp, file_path="pkg/mod.py", start_line=40)
    assert tail["end_line"] == tail["total_lines"]
    head = _read(mcp, file_path="pkg/mod.py", end_line=3)
    assert head["start_line"] == 1 and head["end_line"] == 3
    # Unparsable files can still be read by line range, not outlined.
    assert _read(mcp, file_path="pkg/broken.py", start_line=1)["source"] == "1\tdef broken(:"
    bad = _read(mcp, file_path="pkg/broken.py")
    assert bad["ok"] is False and "start_line" in bad["error"]
    for args, needle in (
        ({"file_path": "pkg/mod.py", "start_line": 5, "end_line": 4}, "end_line"),
        ({"file_path": "pkg/mod.py", "start_line": 1, "end_line": 201}, "limit is 200"),
        ({"file_path": "pkg/mod.py", "start_line": 999}, "beyond the end"),
        ({"symbol": "top", "start_line": 1}, "do not combine"),
        ({}, "Pass symbol and/or file_path"),
    ):
        res = _read(mcp, **args)
        assert res["ok"] is False and needle in res["error"], (args, res)


def test_syntax_error_files_skipped_and_counted(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    _write_repo(root)
    # No graph file nodes: candidates come from the directory walk, which includes broken.py.
    mcp, _ctx = create_server(db_path=tmp_path / "g.json", workspace_root=root, read_only=True)
    res = _read(mcp, symbol="broken")
    assert res["found"] is False and res["files_unparsable"] == 1
    sub = _read(mcp, symbol="o", match="substring")
    assert sub["files_unparsable"] == 1 and sub["total_matches"] > 3
    assert "files_unparsable" not in _read(mcp, symbol="fetch")  # prefilter skipped broken.py


def test_confinement_rejections(repo: Any, tmp_path: Path) -> None:
    mcp, _ctx, root = repo
    outside = tmp_path / "secret.py"
    outside.write_text("def secret(): pass\n", encoding="utf-8")
    (root / "pkg" / "link.py").symlink_to(outside)
    (root / "big.py").write_bytes(b"#" * (MAX_SOURCE_FILE_BYTES + 1))
    cases = [
        ({"file_path": "../secret.py"}, "WorkspaceViolationError"),
        ({"file_path": "pkg/../../secret.py"}, "WorkspaceViolationError"),
        ({"file_path": str(outside)}, "WorkspaceViolationError"),
        ({"file_path": str(root / "pkg" / "mod.py")}, "WorkspaceViolationError"),
        ({"file_path": "pkg/link.py"}, "WorkspaceViolationError"),
        ({"file_path": "notes.txt"}, "GraphValidationError"),
        ({"file_path": "big.py", "start_line": 1}, "GraphValidationError"),
        ({"file_path": "pkg/missing.py"}, "GraphValidationError"),
        ({"file_path": "pkg"}, "GraphValidationError"),
    ]
    for args, error_type in cases:
        res = _read(mcp, **args)
        assert res["ok"] is False and res["error_type"] == error_type, (args, res)
    # A global lookup never follows the escaping symlink.
    assert _read(mcp, symbol="secret")["found"] is False


def test_workspace_helpers(tmp_path: Path) -> None:
    root = tmp_path.resolve()
    (root / "a.py").write_text("x = 1\n", encoding="utf-8")
    assert legacy_resolve is resolve_in_workspace
    assert resolve_file_in_workspace("a.py", root) == root / "a.py"
    with pytest.raises(GraphValidationError, match="bytes"):
        resolve_file_in_workspace("a.py", root, max_bytes=2)
    with pytest.raises(WorkspaceViolationError):
        resolve_file_in_workspace("/etc/passwd", root)
    with pytest.raises(WorkspaceViolationError):
        resolve_file_in_workspace("C:/x.py", root)
    with pytest.raises(GraphValidationError):
        resolve_file_in_workspace("a.txt", root, suffixes=(".py",))


def test_huge_body_truncated_on_line_boundaries(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    body = "".join(f"    value_{i} = {i}  # padding padding padding\n" for i in range(600))
    (root / "huge.py").write_text(f"def huge():\n{body}    return 0\n", encoding="utf-8")
    mcp, _ctx = create_server(
        db_path=tmp_path / "g.json", workspace_root=root, max_response_chars=4_000, read_only=True
    )
    res = _read(mcp, symbol="huge")
    assert res["found"] is True and res["source_truncated"] is True
    assert res["end_line"] == 602 and res["returned_end_line"] < 602
    rendered = res["source"].split("\n")
    assert rendered[-1] == f"{res['returned_end_line']}\t" + split_lines(
        (root / "huge.py").read_text()
    )[res["returned_end_line"] - 1]
    assert res["complete"] is False
    assert res["omitted_lines"] == 602 - res["returned_end_line"]
    assert res["next_call"] == {
        "tool": "kg_read_symbol",
        "args": {"file_path": "huge.py", "start_line": res["returned_end_line"] + 1},
    }
    assert len(json.dumps(res, ensure_ascii=False, separators=(",", ":"))) <= 4_000


def test_graph_file_unchanged_and_walk_fallback(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    _write_repo(root)
    (root / ".venv").mkdir()
    (root / ".venv" / "site.py").write_text("def top(): pass\n", encoding="utf-8")
    db = tmp_path / "g.json"
    mcp, ctx = create_server(db_path=db, workspace_root=root)
    ctx.storage.save(ctx.graph)
    before = db.read_bytes(), db.stat().st_mtime_ns
    # Empty graph: candidates come from a directory walk (excluded dirs skipped).
    res = _read(mcp, symbol="top")
    assert res["total_matches"] == 2 and not any(m["in_graph"] for m in res["matches"])
    _read(mcp, file_path="pkg/mod.py")
    _read(mcp, file_path="pkg/mod.py", start_line=1)
    assert (db.read_bytes(), db.stat().st_mtime_ns) == before
    assert not any(n for n in ctx.graph.list_nodes())


# ---------------------------------------------------------------------------
# Cache and pre-filter
# ---------------------------------------------------------------------------


def test_cache_hit_invalidation_and_lru(tmp_path: Path) -> None:
    root = tmp_path.resolve()
    paths = []
    for i in range(3):
        p = root / f"m{i}.py"
        p.write_text(f"def f{i}():\n    return {i}\n", encoding="utf-8")
        paths.append(p)
    cache = SymbolIndexCache(max_files=2)
    first, data = cache.load("m0.py", paths[0])
    assert data is not None and cache.misses == 1
    again, data = cache.load("m0.py", paths[0])
    assert again is first and data is None and cache.hits == 1
    paths[0].write_text("def g():\n    return 'changed'\n", encoding="utf-8")
    os.utime(paths[0], ns=(1, 1))
    changed, _ = cache.load("m0.py", paths[0])
    assert changed is not first and [e.name for e in changed.entries] == ["g"]
    cache.load("m1.py", paths[1])
    cache.load("m2.py", paths[2])
    assert len(cache) == 2 and "m0.py" not in cache and "m2.py" in cache


def test_tool_cache_reused_across_calls(repo: Any) -> None:
    mcp, ctx, root = repo
    _read(mcp, symbol="top")
    misses = ctx.symbol_cache.misses
    _read(mcp, symbol="top")
    assert ctx.symbol_cache.misses == misses and ctx.symbol_cache.hits > 0
    (root / "pkg" / "other.py").write_text('def top():\n    return "edited!"\n', encoding="utf-8")
    assert _read(mcp, symbol="top", file_path="pkg/other.py")["source"].endswith('"edited!"')


def test_prefilter_matches_full_parse(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    _write_repo(root)
    (root / "pkg" / "tricky.py").write_text(
        "x = 'def top(): pass'\nclass topper:\n    pass\nasync  def  fetch():\n    pass\n"
        "if True:\n    def method(self): ...\n",
        encoding="utf-8",
    )
    root = root.resolve()
    files = sorted((p.relative_to(root).as_posix(), p) for p in root.rglob("*.py"))
    for name in ("top", "fetch", "method", "Outer", "Inner", "loads", "broken", "topper", "nope"):
        predicate = symbol_matcher(name, "exact")
        fast = SymbolReader(root, SymbolIndexCache()).scan(files, predicate, prefilter_name=name)
        full = SymbolReader(root, SymbolIndexCache()).scan(files, predicate)
        assert fast.matches == full.matches, name
        assert fast.files_parsed <= full.files_parsed
    fast = SymbolReader(root, SymbolIndexCache()).scan(
        files, symbol_matcher("fetch", "exact"), prefilter_name="fetch"
    )
    assert fast.files_parsed == 2  # mod.py and tricky.py only
