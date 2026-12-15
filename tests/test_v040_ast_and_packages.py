"""v0.4.0-d: kg_packages and AST module-name collision safety."""

from __future__ import annotations

import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from kg_mcp.ast_sync import scan_python_project, sync_python_project
from kg_mcp.engine import LayeredKnowledgeGraph
from kg_mcp.models import GraphValidationError
from kg_mcp.storage import GraphStorage
from kg_mcp.tools._budget import payload_size
from tests._v040_helpers import FB_META, REPOS_DIR, add_files, call, server, write_tree


def _scan(root: Path, files: dict[str, str | bytes]) -> Any:
    write_tree(root, files)
    return scan_python_project(root)


def _imports(scan: Any) -> set[tuple[str, str]]:
    return {(e["source"], e["target"]) for e in scan.edges if e["relation"] == "depends_on"}


def _ambiguous(scan: Any) -> dict[str, int]:
    return {
        w["module"]: w["file_count"]
        for w in scan.warnings
        if w["kind"] == "ambiguous_module_name"
    }


# ---------------------------------------------------------------------------
# AST collision safety
# ---------------------------------------------------------------------------

#: Two unrelated "tests" and "pkg" packages, as in pytest's example_scripts.
COLLIDING = {
    "src/app/__init__.py": "",
    "src/app/core.py": "X = 1\n",
    "src/app/main.py": "from app import core\nfrom .core import X\n",
    "ex/one/tests/__init__.py": "",
    "ex/one/tests/sub/__init__.py": "",
    "ex/one/tests/sub/a.py": "import tests\n",
    "ex/two/tests/__init__.py": "",
    "ex/two/tests/sub/__init__.py": "",
    "ex/two/tests/only_two.py": "from tests.sub import nothing\n",
    "ex/a/pkg/__init__.py": "",
    "ex/b/pkg/__init__.py": "",
    "ex/use.py": "import pkg\nfrom app import core\nfrom tests import only_two\n",
}


def test_duplicate_module_names_share_one_node(tmp_path: Path) -> None:
    scan = _scan(tmp_path / "repo", COLLIDING)
    ids = Counter(n["node_id"] for n in scan.nodes)
    assert max(ids.values()) == 1
    modules = {n["node_id"] for n in scan.nodes if n["node_type"] == "module"}
    assert modules == {"app", "tests", "tests.sub", "pkg"}  # names are not renamed
    edges = Counter((e["source"], e["relation"], e["target"]) for e in scan.edges)
    assert max(edges.values()) == 1
    assert ("tests.sub", "part_of", "tests") in edges
    for directory in ("one", "two"):
        assert (f"ex/{directory}/tests/__init__.py", "part_of", "tests") in edges


def test_ambiguous_names_make_no_edge_and_one_warning(tmp_path: Path) -> None:
    scan = _scan(tmp_path / "repo", COLLIDING)
    assert _imports(scan) == {
        ("src/app/main.py", "src/app/core.py"),
        ("ex/use.py", "src/app/core.py"),
        ("ex/use.py", "ex/two/tests/only_two.py"),  # claimed by one file only
        # Claimed twice, but one claim is on the importer's own import root:
        ("ex/one/tests/sub/a.py", "ex/one/tests/__init__.py"),
        ("ex/two/tests/only_two.py", "ex/two/tests/sub/__init__.py"),
    }
    assert _ambiguous(scan) == {"pkg": 2, "tests": 2, "tests.sub": 2}


def test_bare_stem_collisions(tmp_path: Path) -> None:
    scan = _scan(
        tmp_path / "repo",
        {
            "scripts/a/helper.py": "class H: pass\n",
            "scripts/b/helper.py": "class H: pass\n",
            "scripts/b/unique.py": "U = 1\n",
            "tool.py": "import helper\nimport unique\nclass T(helper.H): pass\n",
        },
    )
    assert _imports(scan) == {("tool.py", "scripts/b/unique.py")}
    assert not [e for e in scan.edges if e["relation"] == "inherits_from"]
    assert _ambiguous(scan) == {"helper": 2}
    message = next(w["message"] for w in scan.warnings)
    assert "scripts/a/helper.py" in message and "no edge" in message


def test_ambiguous_name_prefers_the_importers_own_root(tmp_path: Path) -> None:
    files: dict[str, str | bytes] = {}
    for side in ("a", "b"):
        files |= {
            f"{side}/utils.py": "class U: pass\n",
            f"{side}/main.py": "import utils\nclass M(utils.U): pass\n",
            f"{side}/star.py": "from utils import *\nclass S(U): pass\n",
            f"{side}/lib/__init__.py": "",
            f"{side}/lib/mod.py": "class C: pass\n",
            f"{side}/lib/sub/__init__.py": "",
            f"{side}/lib/sub/deep.py": "from lib.mod import C\nfrom ..mod import C as D\n",
            f"{side}/dotted.py": "import lib.mod\nclass X(lib.mod.C): pass\n",
        }
    files["other/use.py"] = "import utils\nfrom lib import mod\n"
    scan = _scan(tmp_path / "repo", files)
    expected = set()
    for side in ("a", "b"):
        expected |= {
            (f"{side}/main.py", f"{side}/utils.py"),
            (f"{side}/star.py", f"{side}/utils.py"),
            (f"{side}/lib/sub/deep.py", f"{side}/lib/mod.py"),
            (f"{side}/dotted.py", f"{side}/lib/mod.py"),
        }
    assert _imports(scan) == expected  # other/use.py stays without a guess
    bases = {(e["source"], e["target"]) for e in scan.edges if e["relation"] == "inherits_from"}
    assert bases == {
        (f"{side}/{child}", f"{side}/{base}")
        for side in ("a", "b")
        for child, base in (
            ("main.py:M", "utils.py:U"), ("star.py:S", "utils.py:U"), ("dotted.py:X", "lib/mod.py:C"),
        )
    }


def test_package_shadows_sibling_module(tmp_path: Path) -> None:
    """Python imports pkg/x/__init__.py over pkg/x.py, so this pair is not ambiguous."""
    scan = _scan(
        tmp_path / "repo",
        {
            "pkg/__init__.py": "",
            "pkg/x.py": "",
            "pkg/x/__init__.py": "",
            "pkg/use.py": "from pkg import x\nimport pkg.x\n",
        },
    )
    assert _imports(scan) == {("pkg/use.py", "pkg/x/__init__.py")} and scan.warnings == []


def test_unclear_submodule_does_not_fall_back_to_the_package(tmp_path: Path) -> None:
    scan = _scan(
        tmp_path / "repo",
        {
            "tests/__init__.py": "",
            "tests/util.py": "",
            "vendor/tests/__init__.py": "",
            "vendor/tests/util.py": "",
            "tests/test_a.py": "from tests import util\n",
            "tools/use.py": "from tests import util\n",
        },
    )
    assert _imports(scan) == {("tests/test_a.py", "tests/util.py")}  # tools/use.py: unclear
    assert set(_ambiguous(scan)) == {"tests", "tests.util"}


def _count_calls(
    monkeypatch: pytest.MonkeyPatch, graph: LayeredKnowledgeGraph, storage: GraphStorage
) -> dict[str, int]:
    calls = {"clone": 0, "save": 0}
    for obj, name in ((graph, "clone"), (storage, "save")):
        original = getattr(obj, name)

        def counted(*args: Any, _original: Any = original, _name: str = name, **kw: Any) -> Any:
            calls[_name] += 1
            return _original(*args, **kw)

        monkeypatch.setattr(obj, name, counted)
    return calls


def _assert_warm_noop(root: Path, db: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    graph, storage = LayeredKnowledgeGraph(), GraphStorage(db)
    assert sync_python_project(graph, storage, root)["changed"] is True
    calls = _count_calls(monkeypatch, graph, storage)
    revision, data = graph.revision, db.read_bytes()
    for prune in (False, True):
        warm = sync_python_project(graph, storage, root, prune=prune)
        assert warm["changed"] is False
    assert calls == {"clone": 0, "save": 0}
    assert graph.revision == revision and db.read_bytes() == data
    return warm


def test_warm_noop_with_collisions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path / "repo"
    write_tree(root, COLLIDING)
    warm = _assert_warm_noop(root, tmp_path / "g.json", monkeypatch)
    assert {w["kind"] for w in warm["warnings"]} == {"ambiguous_module_name"}


@pytest.mark.parametrize("repo", ["fastapi", "pytest", "rich"])
def test_warm_noop_on_benchmark_repos(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, repo: str
) -> None:
    if not (REPOS_DIR / repo).is_dir():
        pytest.skip("benchmarks/repos not present")
    scan = scan_python_project(REPOS_DIR / repo)
    assert max(Counter(n["node_id"] for n in scan.nodes).values()) == 1
    _assert_warm_noop(REPOS_DIR / repo, tmp_path / "g.json", monkeypatch)


def test_sync_module_entry_point_still_runs(tmp_path: Path) -> None:
    write_tree(tmp_path / "repo", {"pkg/__init__.py": "", "pkg/a.py": "import pkg\n"})
    proc = subprocess.run(
        [sys.executable, "-m", "kg_mcp.ast_sync", "--root", str(tmp_path / "repo"),
         "--db-path", str(tmp_path / "g.json")],
        capture_output=True, text=True, check=False,
        env={"PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")},
    )
    assert proc.returncode == 0 and (tmp_path / "g.json").exists(), proc.stderr


# ---------------------------------------------------------------------------
# kg_packages
# ---------------------------------------------------------------------------


@pytest.fixture()
def packages(tmp_path: Path) -> tuple[Any, Any]:
    mcp, ctx = server(tmp_path)
    add_files(
        ctx.graph,
        [
            ("src/app/ui/a.py", "src/app/css/x.py"),
            ("src/app/ui/b.py", "src/app/css/x.py"),
            ("src/app/ui/b.py", "src/app/ui/a.py"),
            ("src/app/css/y.py", "src/app/css/x.py"),
            ("src/app/main.py", "src/app/ui/a.py"),
            ("tests/t.py", "src/app/ui/a.py"),
            ("setup.py", "src/app/main.py"),
        ],
    )
    ctx.graph.add_edge("src/app/css/x.py", "src/app/ui/a.py", "related_to", metadata=FB_META)
    ctx.graph.add_node("src/app/ui/a.py:Widget", "class")
    ctx.graph.add_node("REQ-1", "requirement")
    ctx.graph.add_node("app", "module")
    return mcp, ctx


def _rows(res: dict[str, Any]) -> dict[str, tuple[int, ...]]:
    return {
        p["package"]: (p["files"], p["classes"], p["internal"], p["in"], p["out"])
        for p in res["packages"]
    }


def _edges(res: dict[str, Any]) -> list[tuple[Any, ...]]:
    return [(e["from"], e["to"], e["n"], e.get("fallback", 0)) for e in res["edges"]]


def test_packages_default_skips_src(packages: Any) -> None:
    mcp, _ctx = packages
    res = call(mcp, "kg_packages", {})
    assert _rows(res) == {"src/app/": (5, 1, 6, 2, 0), ".": (1, 0, 0, 0, 1), "tests/": (1, 0, 0, 0, 1)}
    assert _edges(res) == [(".", "src/app/", 1, 0), ("tests/", "src/app/", 1, 0)]
    assert res["count"] == 3 and res["complete"] is True and "within" not in res


def test_packages_within_is_relative_and_counts_fallback(packages: Any) -> None:
    mcp, _ctx = packages
    res = call(mcp, "kg_packages", {"within": "src/app"})
    assert res["within"] == "src/app/" and res["input_corrections"]
    assert _rows(res) == {
        "src/app/css/": (2, 0, 1, 2, 1),
        "src/app/ui/": (2, 1, 1, 3, 2),
        "src/app/*": (1, 0, 0, 1, 1),  # only the file directly in src/app/
    }
    assert _edges(res) == [
        ("src/app/ui/", "src/app/css/", 2, 0),
        ("<outside>", "src/app/*", 1, 0),
        ("<outside>", "src/app/ui/", 1, 0),
        ("src/app/*", "src/app/ui/", 1, 0),
        ("src/app/css/", "src/app/ui/", 1, 1),
    ]
    # A package ending in "/" is a scope holding exactly the files it counts.
    for package in res["packages"]:
        if package["package"].endswith("/"):
            files = call(
                mcp, "kg_search_nodes", {"node_type": "file", "within": package["package"]}
            )
            assert files["total_matches"] == package["files"]


def test_packages_agree_with_the_graph(packages: Any) -> None:
    mcp, ctx = packages
    for args in ({}, {"depth": 4}, {"within": "src/"}, {"within": "src/app/", "depth": 2}):
        res = call(mcp, "kg_packages", args)
        rows = _rows(res)
        assert sum(r[3] for r in rows.values()) == sum(
            n for _f, to, n, _fb in _edges(res) if to != "<outside>"
        )
        assert sum(r[4] for r in rows.values()) == sum(
            n for source, _t, n, _fb in _edges(res) if source != "<outside>"
        )
        scope = args.get("within", "")
        files = [n.id for n in ctx.graph.list_nodes() if n.type.value == "file"]
        assert sum(r[0] for r in rows.values()) == sum(f.startswith(scope) for f in files)


def test_packages_validation_and_empty(packages: Any) -> None:
    mcp, ctx = packages
    for bad in (0, True, "2"):
        with pytest.raises(GraphValidationError):
            ctx.graph.summarize_packages(depth=bad)  # type: ignore[arg-type]
    clamped = call(mcp, "kg_packages", {"depth": 9})
    assert clamped["depth"] == 4 and clamped["input_corrections"]
    empty = ctx.graph.summarize_packages(within="nope/")
    assert empty["packages"] == [] and empty["edges"] == [] and empty["count"] == 0


def test_packages_edge_cap_and_budget(tmp_path: Path) -> None:
    mcp, ctx = server(tmp_path, max_response_chars=4_000)
    names = [f"package_with_a_long_name_{i:02d}" for i in range(12)]
    add_files(ctx.graph, [(f"{a}/m.py", f"{b}/m.py") for i, a in enumerate(names) for b in names[:i]])
    engine = ctx.graph.summarize_packages()
    assert engine["edges_total"] == 66 and len(engine["edges"]) == 40
    assert engine["edges_omitted"] == 26 and engine["complete"] is False
    res = call(mcp, "kg_packages", {})
    assert payload_size(res) <= 4_000
    assert res["truncated"] is True and res["complete"] is False
    assert len(res["packages"]) == 12 and res["edges_total"] == 66  # edges go first


def test_packages_only_reads(packages: Any) -> None:
    mcp, ctx = packages
    revision = ctx.graph.revision
    call(mcp, "kg_packages", {"within": "src/app/"})
    assert ctx.graph.revision == revision and not ctx.storage.path.exists()
