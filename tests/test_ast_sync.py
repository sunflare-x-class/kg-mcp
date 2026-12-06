"""Comprehensive unit, edge-case, and integration tests for Python AST auto-syncer."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from kg_mcp.ast_sync import main as ast_sync_cli_main
from kg_mcp.ast_sync import scan_python_project, sync_python_project
from kg_mcp.engine import LayeredKnowledgeGraph
from kg_mcp.models import NodeType
from kg_mcp.server import create_server
from kg_mcp.storage import GraphStorage


def _write_files(root: Path, files: dict[str, str]) -> None:
    for rel_path, content in files.items():
        full = root / rel_path
        full.parent.mkdir(parents=True, exist_ok=True)
        full.write_text(content, encoding="utf-8")


def _extract_in_process(raw: Any) -> Any:
    if getattr(raw, "structuredContent", None) is not None:
        sc = raw.structuredContent
        if isinstance(sc, dict) and set(sc.keys()) == {"result"}:
            return sc["result"]
        return sc
    if isinstance(raw, tuple):
        if len(raw) > 1 and isinstance(raw[1], dict):
            return raw[1].get("result", raw[1])
        text = "\n".join(getattr(b, "text", str(b)) for b in raw[0])
        return json.loads(text)
    if isinstance(raw, list):
        text = "\n".join(getattr(b, "text", str(b)) for b in raw)
        return json.loads(text)
    if getattr(raw, "content", None) is not None:
        text = "\n".join(getattr(b, "text", str(b)) for b in raw.content)
        return json.loads(text)
    return raw


def test_hierarchy_docstrings_and_class_collision_safety(tmp_path: Path) -> None:
    _write_files(
        tmp_path,
        {
            ".venv/lib/ignored.py": "class Ignored:\n    pass\n",
            "src/demo/__init__.py": '"""Demo package root."""\n',
            "src/demo/sub/__init__.py": '"""Subpackage."""\n',
            "src/demo/sub/alpha.py": (
                '"""Alpha module docstring.\n\nSecond line.\n"""\n'
                "class Config:\n"
                '    """Alpha config."""\n'
                "    pass\n"
            ),
            "src/demo/sub/beta.py": (
                "class Config:\n"
                "    pass\n"
            ),
            "tests/test_alpha.py": "class TestAlpha:\n    pass\n",
        },
    )

    scan = scan_python_project(tmp_path)
    assert scan.files_scanned == 5  # .venv ignored

    nodes = {n["node_id"]: n for n in scan.nodes}
    assert nodes["demo"]["node_type"] == "module"
    assert nodes["demo.sub"]["node_type"] == "module"
    assert nodes["tests"]["node_type"] == "module"

    assert nodes["src/demo/sub/alpha.py"]["description"] == "Alpha module docstring."
    assert nodes["src/demo/sub/beta.py"]["description"] == "Python module src/demo/sub/beta.py"

    # Colliding Config classes are qualified instead of colliding
    assert "alpha.Config" in nodes
    assert "beta.Config" in nodes
    assert nodes["alpha.Config"]["description"] == "Alpha config."
    assert any(w["kind"] == "class_name_collision" for w in scan.warnings)

    edge_set = {(e["source"], e["target"], e["relation"]) for e in scan.edges}
    assert ("demo.sub", "demo", "part_of") in edge_set
    assert ("src/demo/sub/alpha.py", "demo.sub", "part_of") in edge_set
    assert ("tests/test_alpha.py", "tests", "part_of") in edge_set
    assert ("alpha.Config", "src/demo/sub/alpha.py", "part_of") in edge_set
    assert ("TestAlpha", "tests/test_alpha.py", "part_of") in edge_set


def test_import_resolution_absolute_init_and_relative(tmp_path: Path) -> None:
    _write_files(
        tmp_path,
        {
            "src/app/__init__.py": "from .core import Base\n",
            "src/app/core.py": "class Base:\n    pass\n",
            "src/app/helpers.py": "def helper():\n    return 1\n",
            "src/app/sub/__init__.py": "",
            "src/app/sub/worker.py": (
                "import app.helpers\n"
                "from . import task\n"
                "from ..core import Base\n"
                "from app import Base as RootBase\n"
                "def scoped():\n"
                "    with open('/dev/null') as _:\n"
                "        pass\n"
            ),
            "src/app/sub/task.py": "VALUE = 42\n",
        },
    )

    scan = scan_python_project(tmp_path)
    deps = {
        (e["source"], e["target"])
        for e in scan.edges
        if e["relation"] == "depends_on"
    }
    assert ("src/app/__init__.py", "src/app/core.py") in deps
    assert ("src/app/sub/worker.py", "src/app/helpers.py") in deps
    assert ("src/app/sub/worker.py", "src/app/sub/task.py") in deps
    assert ("src/app/sub/worker.py", "src/app/core.py") in deps
    assert ("src/app/sub/worker.py", "src/app/__init__.py") in deps


def test_external_stdlib_and_third_party_filtering(tmp_path: Path) -> None:
    _write_files(
        tmp_path,
        {
            "src/svc/__init__.py": "",
            "src/svc/models.py": (
                "import json\n"
                "from pathlib import Path\n"
                "from enum import Enum\n"
                "from pydantic import BaseModel\n"
                "import pytest\n\n"
                "class Status(str, Enum):\n"
                "    OK = 'ok'\n\n"
                "class Item(BaseModel):\n"
                "    name: str\n"
            ),
        },
    )

    scan = scan_python_project(tmp_path)
    node_ids = {n["node_id"] for n in scan.nodes}
    assert "json" not in node_ids
    assert "pydantic" not in node_ids
    assert "BaseModel" not in node_ids
    assert "Enum" not in node_ids
    assert not [e for e in scan.edges if e["relation"] in {"depends_on", "inherits_from"}]


def test_internal_inheritance_same_file_and_cross_file(tmp_path: Path) -> None:
    _write_files(
        tmp_path,
        {
            "src/lib/__init__.py": "from .base import CoreError\n",
            "src/lib/base.py": (
                "class CoreError(Exception):\n"
                "    pass\n\n"
                "class ValidationError(CoreError):\n"
                "    pass\n"
            ),
            "src/lib/derived.py": (
                "from lib import CoreError\n"
                "import lib.base as base_mod\n\n"
                "class CustomError(CoreError):\n"
                "    pass\n\n"
                "class SpecificValidationError(base_mod.ValidationError):\n"
                "    pass\n"
            ),
        },
    )

    scan = scan_python_project(tmp_path)
    inherits = {
        (e["source"], e["target"])
        for e in scan.edges
        if e["relation"] == "inherits_from"
    }
    assert inherits == {
        ("ValidationError", "CoreError"),
        ("CustomError", "CoreError"),
        ("SpecificValidationError", "ValidationError"),
    }


def test_type_checking_guard_prevents_false_cycles(tmp_path: Path) -> None:
    _write_files(
        tmp_path,
        {
            "src/typed/__init__.py": "",
            "src/typed/a.py": (
                "from typing import TYPE_CHECKING\n"
                "from typed.b import B\n"
                "if TYPE_CHECKING:\n"
                "    import typing\n"
            ),
            "src/typed/b.py": (
                "import typing\n"
                "if typing.TYPE_CHECKING:\n"
                "    from typed.a import A\n\n"
                "class B:\n"
                "    pass\n"
            ),
        },
    )

    graph = LayeredKnowledgeGraph(strict_types=True)
    res = sync_python_project(graph, None, tmp_path, include_type_checking=False)
    assert res["ok"] is True
    assert res["warnings"] == []
    assert any(
        e.source == "src/typed/a.py" and e.target == "src/typed/b.py" and e.relation == "depends_on"
        for e in graph.list_edges()
    )
    assert not any(
        e.source == "src/typed/b.py" and e.target == "src/typed/a.py"
        for e in graph.list_edges()
    )


def test_runtime_circular_import_resilience(tmp_path: Path) -> None:
    _write_files(
        tmp_path,
        {
            "src/circ/__init__.py": "",
            "src/circ/a.py": "from circ.b import B\nclass A:\n    pass\n",
            "src/circ/b.py": "from circ.a import A\nclass B:\n    pass\n",
        },
    )

    db_path = tmp_path / "circ.json"
    storage = GraphStorage(db_path)
    graph = LayeredKnowledgeGraph(strict_types=True)

    res = sync_python_project(graph, storage, tmp_path)
    assert res["ok"] is True
    assert len(res["warnings"]) == 1
    warning = res["warnings"][0]
    assert warning["kind"] == "cycle_skipped"
    assert warning["relation"] == "depends_on"
    assert warning["cycle_path"] == [
        "src/circ/b.py",
        "src/circ/a.py",
        "src/circ/b.py",
    ]
    assert db_path.exists()
    # One direction persisted, the cyclic back-edge skipped
    depends = [e for e in graph.list_edges() if e.relation == "depends_on"]
    assert len(depends) == 1


def test_syntax_error_resilience(tmp_path: Path) -> None:
    _write_files(
        tmp_path,
        {
            "src/pkg/__init__.py": "",
            "src/pkg/valid.py": "class Healthy:\n    pass\n",
            "src/pkg/broken.py": "def broken(:\n    pass\n",
        },
    )

    graph = LayeredKnowledgeGraph()
    res = sync_python_project(graph, None, tmp_path)
    assert res["ok"] is True
    assert res["files_scanned"] == 3
    assert any(
        w["kind"] == "syntax_error" and w["file"] == "src/pkg/broken.py"
        for w in res["warnings"]
    )
    assert graph.get_node("src/pkg/valid.py").type == NodeType.FILE
    assert graph.get_node("Healthy").type == NodeType.CLASS


def test_sync_idempotency(tmp_path: Path) -> None:
    _write_files(
        tmp_path,
        {
            "src/idem/__init__.py": "",
            "src/idem/a.py": "class A:\n    pass\n",
            "src/idem/b.py": "from idem.a import A\nclass B(A):\n    pass\n",
        },
    )

    db_path = tmp_path / "idem.json"
    storage = GraphStorage(db_path)
    graph = LayeredKnowledgeGraph(strict_types=True)

    first = sync_python_project(graph, storage, tmp_path)
    assert first["nodes_created"] > 0
    assert first["edges_created"] > 0
    first_stats = graph.graph_stats()

    second = sync_python_project(graph, storage, tmp_path)
    assert second["nodes_created"] == 0
    assert second["edges_created"] == 0
    assert second["nodes_updated"] == first["nodes_created"]
    assert second["edges_updated"] == first["edges_created"]
    assert graph.graph_stats() == first_stats


def test_hybrid_preservation_and_pruning(tmp_path: Path) -> None:
    _write_files(
        tmp_path,
        {
            "src/hyb/__init__.py": "",
            "src/hyb/auth.py": "from hyb.obsolete import helper\nclass AuthService:\n    pass\n",
            "src/hyb/obsolete.py": "def helper():\n    return True\n",
        },
    )

    db_path = tmp_path / "hybrid.json"
    storage = GraphStorage(db_path)
    graph = LayeredKnowledgeGraph(strict_types=True)
    sync_python_project(graph, storage, tmp_path)

    # Agent-authored semantic knowledge
    graph.add_node("Req_Auth", "requirement", description="Authentication requirement")
    graph.add_edge("src/hyb/auth.py", "Req_Auth", "implements")
    storage.save(graph)

    # Delete obsolete.py and remove import from auth.py
    (tmp_path / "src/hyb/obsolete.py").unlink()
    (tmp_path / "src/hyb/auth.py").write_text("class AuthService:\n    pass\n", encoding="utf-8")

    pruned_res = sync_python_project(graph, storage, tmp_path, prune=True)
    assert pruned_res["nodes_pruned"] == 1
    assert pruned_res["edges_pruned"] >= 2  # depends_on + part_of on obsolete.py

    # Semantic node and implements edge remain 100% intact
    assert graph.get_node("Req_Auth").description == "Authentication requirement"
    cov = graph.trace_requirement_coverage("Req_Auth")
    assert cov["is_fully_covered"] is True

    # Deleted file is gone
    remaining_ids = {n.id for n in graph.list_nodes()}
    assert "src/hyb/obsolete.py" not in remaining_ids


def test_dry_run_isolation(tmp_path: Path) -> None:
    _write_files(
        tmp_path,
        {
            "src/dry/__init__.py": "",
            "src/dry/mod.py": "class Thing:\n    pass\n",
        },
    )

    db_path = tmp_path / "never_created.json"
    storage = GraphStorage(db_path)
    graph = LayeredKnowledgeGraph()

    report = sync_python_project(graph, storage, tmp_path, dry_run=True)
    assert report["ok"] is True
    assert report["dry_run"] is True
    assert report["nodes_created"] == 4  # dry, __init__.py, mod.py, Thing
    assert report["edges_created"] == 3
    assert graph.list_nodes() == []
    assert graph.list_edges() == []
    assert not db_path.exists()


def test_mcp_tool_and_cli_integration(tmp_path: Path) -> None:
    _write_files(
        tmp_path,
        {
            "src/toolpkg/__init__.py": "",
            "src/toolpkg/core.py": '"""Core module."""\nclass Core:\n    pass\n',
        },
    )
    db_path = tmp_path / "tool_sync.json"

    async def _run() -> None:
        mcp, _ctx = create_server(db_path=db_path, strict_types=True)
        raw = await mcp.call_tool(
            "kg_sync_python_ast",
            {"root_dir": str(tmp_path), "prune": False, "dry_run": False},
        )
        res = _extract_in_process(raw)
        assert res["ok"] is True
        assert res["files_scanned"] == 2
        assert res["nodes_created"] == 4
        assert db_path.exists()

    asyncio.run(_run())

    # CLI execution idempotency check
    exit_code = ast_sync_cli_main(
        ["--root", str(tmp_path), "--db-path", str(db_path), "--strict-types", "--dry-run"]
    )
    assert exit_code == 0


def test_sync_preserves_existing_non_empty_descriptions(tmp_path: Path) -> None:
    _write_files(
        tmp_path,
        {
            "src/pres/__init__.py": "",
            "src/pres/engine.py": (
                '"""AST module docstring."""\n'
                "class Engine:\n"
                '    """AST class docstring."""\n'
                "    pass\n"
            ),
            "src/pres/blank.py": '"""Filled from AST."""\n',
        },
    )

    graph = LayeredKnowledgeGraph(strict_types=True)
    graph.add_node("pres", "module", description="Curated package description")
    graph.add_node("src/pres/engine.py", "file", description="Curated file description")
    graph.add_node("Engine", "class", description="Curated class description")
    graph.add_node("src/pres/blank.py", "file", description="   ")

    res = sync_python_project(graph, None, tmp_path)
    assert res["ok"] is True
    assert graph.get_node("pres").description == "Curated package description"
    assert graph.get_node("src/pres/engine.py").description == "Curated file description"
    assert graph.get_node("Engine").description == "Curated class description"
    assert graph.get_node("src/pres/blank.py").description == "Filled from AST."


def test_sync_noop_does_not_rewrite_disk_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_files(
        tmp_path,
        {
            "src/noop/__init__.py": "",
            "src/noop/mod.py": '"""No-op module."""\nclass Noop:\n    pass\n',
        },
    )

    db_path = tmp_path / "noop_graph.json"
    storage = GraphStorage(db_path)
    graph = LayeredKnowledgeGraph(strict_types=True)

    first = sync_python_project(graph, storage, tmp_path, prune=True)
    assert first["changed"] is True
    assert db_path.exists()
    first_content = db_path.read_text(encoding="utf-8")
    first_mtime_ns = db_path.stat().st_mtime_ns

    # Comment-only edit should not alter AST structure or trigger a disk write
    (tmp_path / "src/noop/mod.py").write_text(
        '"""No-op module."""\n# harmless comment\nclass Noop:\n    pass\n',
        encoding="utf-8",
    )

    save_calls = 0
    original_save = storage.save

    def spy_save(g: LayeredKnowledgeGraph) -> Path:
        nonlocal save_calls
        save_calls += 1
        return original_save(g)

    monkeypatch.setattr(storage, "save", spy_save)

    second = sync_python_project(graph, storage, tmp_path, prune=True)
    assert second["ok"] is True
    assert second["changed"] is False
    assert second["nodes_created"] == 0
    assert second["edges_created"] == 0
    assert second["nodes_pruned"] == 0
    assert second["edges_pruned"] == 0
    assert save_calls == 0
    assert db_path.read_text(encoding="utf-8") == first_content
    assert db_path.stat().st_mtime_ns == first_mtime_ns


def test_pre_commit_hook_end_to_end(tmp_path: Path) -> None:
    hooks_dir = Path(__file__).resolve().parent.parent / "scripts"
    repo = tmp_path / "git_repo"
    repo.mkdir()

    env = dict(os.environ)
    env["KG_MCP_PYTHON"] = sys.executable

    def run_git(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["git", *args],
            cwd=repo,
            env=env,
            text=True,
            capture_output=True,
            check=True,
        )

    run_git("init", "-b", "main")
    run_git("config", "user.name", "Test Agent")
    run_git("config", "user.email", "agent@example.com")
    run_git("config", "core.hooksPath", str(hooks_dir))

    # (a) Non-Python commit skips hook and exits 0 without creating graph JSON
    (repo / "notes.md").write_text("# Notes\n", encoding="utf-8")
    run_git("add", "notes.md")
    run_git("commit", "-m", "docs: add notes")
    graph_path = repo / "self_audit_graph.json"
    assert not graph_path.exists()

    # (b) Committing a new .py file with a class updates and stages self_audit_graph.json
    _write_files(
        repo,
        {
            "src/sample/__init__.py": "",
            "src/sample/widget.py": '"""Widget module."""\nclass Widget:\n    pass\n',
        },
    )
    run_git("add", "src/sample/__init__.py", "src/sample/widget.py")
    run_git("commit", "-m", "feat: add Widget")

    committed_files = set(
        run_git("show", "--name-only", "--pretty=", "HEAD").stdout.splitlines()
    )
    assert "self_audit_graph.json" in committed_files
    assert graph_path.exists()
    persisted = json.loads(graph_path.read_text(encoding="utf-8"))
    node_ids = {n["id"] for n in persisted["nodes"]}
    assert "src/sample/widget.py" in node_ids
    assert "Widget" in node_ids

    # (c) Re-running hook on a comment-only edit leaves self_audit_graph.json untouched
    before_text = graph_path.read_text(encoding="utf-8")
    before_mtime_ns = graph_path.stat().st_mtime_ns

    (repo / "src/sample/widget.py").write_text(
        '"""Widget module."""\n# comment-only formatting edit\nclass Widget:\n    pass\n',
        encoding="utf-8",
    )
    run_git("add", "src/sample/widget.py")
    run_git("commit", "-m", "style: add comment")

    assert graph_path.read_text(encoding="utf-8") == before_text
    assert graph_path.stat().st_mtime_ns == before_mtime_ns
    comment_commit_files = set(
        run_git("show", "--name-only", "--pretty=", "HEAD").stdout.splitlines()
    )
    assert comment_commit_files == {"src/sample/widget.py"}
