"""v0.4.1-d and -d2: imports of folders without __init__.py, and classes a package exports lazily."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from kg_mcp.ast_sync import scan_python_project, sync_python_project
from kg_mcp.engine import LayeredKnowledgeGraph
from kg_mcp.storage import GraphStorage
from tests._v040_helpers import write_tree

#: prep/repro/ns and prep/repro/lazy of the textual preparation.
NAMESPACE = {
    "src/pkg/__init__.py": "",
    "src/pkg/a.py": "from pkg.sub.leaf import X\n",
    "src/pkg/b.py": "from pkg.sub import leaf\nimport pkg.sub.leaf\n",
    "src/pkg/sub/c.py": "from .leaf import X\n",
    "src/pkg/sub/leaf.py": "X=1\n",
}
LAZY = {
    "src/pkg/__init__.py": (
        "from typing import TYPE_CHECKING\n"
        "if TYPE_CHECKING:\n"
        "    from pkg._button import Button\n"
        "def __getattr__(name):\n"
        "    from importlib import import_module\n"
        '    return getattr(import_module("pkg._button"), name)\n'
    ),
    "src/pkg/_button.py": "class Button: ...\n",
    "src/pkg/direct.py": "from pkg._button import Button\nclass Direct(Button): ...\n",
    "src/pkg/user.py": "from pkg import Button\nclass Mine(Button): ...\n",
}


def _scan(root: Path, files: dict[str, str]) -> Any:
    write_tree(root, files)  # type: ignore[arg-type]
    return scan_python_project(root)


def _edges(scan: Any, relation: str) -> set[tuple[str, str]]:
    return {(e["source"], e["target"]) for e in scan.edges if e["relation"] == relation}


# ---------------------------------------------------------------------------
# Folders without __init__.py below a package
# ---------------------------------------------------------------------------


def test_namespace_folder_below_a_package(tmp_path: Path) -> None:
    scan = _scan(tmp_path, NAMESPACE)
    leaf = "src/pkg/sub/leaf.py"
    assert _edges(scan, "depends_on") == {
        ("src/pkg/a.py", leaf), ("src/pkg/b.py", leaf), ("src/pkg/sub/c.py", leaf),
    }
    # No module node for the folder, and its files stay part of the package around it.
    assert [n["node_id"] for n in scan.nodes if n["node_type"] == "module"] == ["pkg"]
    assert (leaf, "pkg") in _edges(scan, "part_of")
    assert scan.warnings == []


def test_relative_imports_use_the_folder_itself(tmp_path: Path) -> None:
    scan = _scan(
        tmp_path,
        {
            "pkg/__init__.py": "",
            "pkg/page.py": "",  # what "from . import page" in demo/ used to mean
            "pkg/demo/page.py": "class Page: ...\n",
            "pkg/demo/home.py": "from . import page\nclass Home(page.Page): ...\n",
            "pkg/demo/up.py": "from .. import page\n",
            "pkg/demo/deep/x.py": "from ..page import Page\nclass X(Page): ...\n",
        },
    )
    assert _edges(scan, "depends_on") == {
        ("pkg/demo/home.py", "pkg/demo/page.py"),
        ("pkg/demo/up.py", "pkg/page.py"),
        ("pkg/demo/deep/x.py", "pkg/demo/page.py"),
    }
    assert _edges(scan, "inherits_from") == {
        ("pkg/demo/home.py:Home", "pkg/demo/page.py:Page"),
        ("pkg/demo/deep/x.py:X", "pkg/demo/page.py:Page"),
    }


def test_bare_name_means_a_sibling_only(tmp_path: Path) -> None:
    scan = _scan(
        tmp_path,
        {
            "src/pkg/__init__.py": "",
            "src/pkg/core.py": "import json\nimport leaf\n",
            "src/pkg/sub/leaf.py": "X = 1\n",
            "src/pkg/sub/json.py": "",
            "src/pkg/sub/run.py": "import leaf\nfrom tool import T\nfrom pkg.core import y\n",
            "src/pkg/sub/tool.py": "T = 1\n",
            "elsewhere/use.py": "import leaf\nimport json\n",
            "elsewhere/tool.py": "T = 2\n",  # the only file that claims the bare name "tool"
            "tests/unit/helper.py": "",
            "tests/unit/test_a.py": "import helper\n",
        },
    )
    assert _edges(scan, "depends_on") == {
        ("src/pkg/sub/run.py", "src/pkg/sub/leaf.py"),
        ("src/pkg/sub/run.py", "src/pkg/sub/tool.py"),
        ("src/pkg/sub/run.py", "src/pkg/core.py"),
        ("tests/unit/test_a.py", "tests/unit/helper.py"),
    }


def test_package_below_a_namespace_folder(tmp_path: Path) -> None:
    scan = _scan(
        tmp_path,
        {
            "pkg/__init__.py": "",
            "pkg/use.py": "from pkg.ns.inner.mod import M\nfrom pkg.ns import inner\n",
            "pkg/ns/side.py": "",
            "pkg/ns/inner/__init__.py": "",
            "pkg/ns/inner/mod.py": "from ..side import s\nfrom . import other\nimport side\n",
            "pkg/ns/inner/other.py": "",
            "script.py": "import inner.mod\n",  # works with pkg/ns on sys.path, as before
        },
    )
    assert _edges(scan, "depends_on") == {
        ("pkg/use.py", "pkg/ns/inner/mod.py"),
        ("pkg/use.py", "pkg/ns/inner/__init__.py"),
        ("pkg/ns/inner/mod.py", "pkg/ns/side.py"),
        ("pkg/ns/inner/mod.py", "pkg/ns/inner/other.py"),
        ("script.py", "pkg/ns/inner/mod.py"),
    }
    modules = {n["node_id"] for n in scan.nodes if n["node_type"] == "module"}
    assert modules == {"pkg", "inner"}  # node names are unchanged


def test_test_folder_named_like_the_package_does_not_shadow_it(tmp_path: Path) -> None:
    scan = _scan(
        tmp_path,
        {
            "src/app/__init__.py": "class App: ...\n",
            "src/app/core.py": "",
            "tests/app/__init__.py": "",  # no tests/__init__.py
            "tests/app/test_core.py": "import app\nfrom app import core, App\n",
            "tests/support/__init__.py": "",
            "tests/test_a.py": "import app\nimport support\n",  # support exists only in tests/
        },
    )
    assert _edges(scan, "depends_on") == {
        ("tests/app/test_core.py", "src/app/__init__.py"),
        ("tests/app/test_core.py", "src/app/core.py"),
        ("tests/test_a.py", "src/app/__init__.py"),
        ("tests/test_a.py", "tests/support/__init__.py"),
    }


def test_dotted_name_claimed_twice(tmp_path: Path) -> None:
    files = {
        f"{side}/pkg/{rel}": text
        for side in ("a", "b")
        for rel, text in {
            "__init__.py": "",
            "ns/leaf.py": "class L: ...\n",
            "ns/c.py": "from .leaf import L\nclass C(L): ...\n",
            "d.py": "from pkg.ns.leaf import L\n",
        }.items()
    }
    files["other/use.py"] = "import pkg.ns.leaf\nfrom pkg.ns import leaf\n"
    scan = _scan(tmp_path, files)
    expected = {
        (f"{s}/pkg/{f}", f"{s}/pkg/ns/leaf.py") for s in ("a", "b") for f in ("ns/c.py", "d.py")
    }
    assert _edges(scan, "depends_on") == expected  # other/use.py: no guess
    claimed = [w["module"] for w in scan.warnings if w["kind"] == "ambiguous_module_name"]
    assert len(claimed) == len(set(claimed)) and claimed.count("pkg.ns.leaf") == 1


# ---------------------------------------------------------------------------
# Top folders without __init__.py (Nemotron finding NF-01)
# ---------------------------------------------------------------------------


def test_top_folder_without_init(tmp_path: Path) -> None:
    scan = _scan(
        tmp_path,
        {
            "docs_src/topic/__init__.py": "",
            "docs_src/topic/tut.py": "class App: ...\n",
            "docs_src/flat/one.py": "from . import two\nfrom .two import x\n",
            "docs_src/flat/two.py": "",
            "scripts/tool.py": "",
            "src/nspkg/mod.py": "",
            "tests/test_a.py": (
                "from docs_src.topic.tut import App\nclass Mine(App): ...\n"
            ),
            "tests/test_b.py": "from docs_src.topic import tut\n",
            "tests/test_c.py": "from scripts.tool import cli\nimport scripts.missing\n",
            "tests/test_d.py": "import docs_src.flat.one\nimport nspkg.mod\n",
        },
    )
    assert _edges(scan, "depends_on") == {
        ("docs_src/flat/one.py", "docs_src/flat/two.py"),
        ("tests/test_a.py", "docs_src/topic/tut.py"),
        ("tests/test_b.py", "docs_src/topic/tut.py"),
        ("tests/test_c.py", "scripts/tool.py"),
        ("tests/test_d.py", "docs_src/flat/one.py"),
        ("tests/test_d.py", "src/nspkg/mod.py"),
    }
    assert _edges(scan, "inherits_from") == {("tests/test_a.py:Mine", "docs_src/topic/tut.py:App")}
    assert scan.warnings == []
    modules = {n["node_id"] for n in scan.nodes if n["node_type"] == "module"}
    assert modules == {"topic", "tests"}  # no node for docs_src or scripts


def test_path_lookup_never_overrides_a_claimed_name(tmp_path: Path) -> None:
    """Only names nobody claims are looked up as paths: ambiguous ones still give no edge."""
    scan = _scan(
        tmp_path,
        {
            "a/pkg/__init__.py": "",
            "a/pkg/x.py": "",
            "b/pkg/__init__.py": "",
            "b/pkg/x.py": "",
            "pkg/x.py": "",
            "use/one.py": "import pkg.x\n",
            "lib/tool/__init__.py": "",
            "lib/tool/run.py": "",
            "tool/run.py": "",
            "use/two.py": "import tool.run\n",
        },
    )
    assert _edges(scan, "depends_on") == {("use/two.py", "lib/tool/run.py")}


# ---------------------------------------------------------------------------
# Lazy exports
# ---------------------------------------------------------------------------


def test_lazy_export_gives_the_base_class_and_no_import_edge(tmp_path: Path) -> None:
    scan = _scan(tmp_path, LAZY)
    button = "src/pkg/_button.py"
    assert _edges(scan, "inherits_from") == {
        ("src/pkg/direct.py:Direct", f"{button}:Button"),
        ("src/pkg/user.py:Mine", f"{button}:Button"),
    }
    assert _edges(scan, "depends_on") == {
        ("src/pkg/direct.py", button),
        ("src/pkg/user.py", "src/pkg/__init__.py"),
    }


@pytest.mark.parametrize(
    "use",
    [
        "import pkg\nclass Mine(pkg.Button): ...\n",
        "import pkg as p\nclass Mine(p.Button): ...\n",
        "from pkg import Button as B\nclass Mine(B): ...\n",
        "from again import Button\nclass Mine(Button): ...\n",
    ],
)
def test_lazy_export_spellings(tmp_path: Path, use: str) -> None:
    files = {
        "pkg/__init__.py": (
            "import typing\n"
            "if typing.TYPE_CHECKING:\n"
            "    from ._button import _Button as Button\n"
            "def __getattr__(name): ...\n"
        ),
        "pkg/_button.py": "class _Button: ...\n",
        "again.py": "from pkg import Button\n",
        "use.py": use,
    }
    scan = _scan(tmp_path, files)
    assert _edges(scan, "inherits_from") == {("use.py:Mine", "pkg/_button.py:_Button")}


@pytest.mark.parametrize(
    ("runtime", "base"),
    [
        ("from pkg._real import Button\n", "pkg/_real.py:Button"),  # run-time import wins
        ("try:\n    from pkg._real import Button\nexcept ImportError:\n    Button = None\n",
         "pkg/_real.py:Button"),
        ("class Button: ...\n", "pkg/__init__.py:Button"),
        ("Button = object\n", None),
        ("Button: type = object\n", None),
        ("from outside import Button\n", None),  # external, so unknown: not the typing name
        ("def Button(): ...\n", None),
        ("Button: type\n", "pkg/_typed.py:Button"),  # an annotation alone binds nothing
    ],
)
def test_run_time_binding_wins(tmp_path: Path, runtime: str, base: str | None) -> None:
    guard = "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    from pkg._typed import Button\n"
    indented = "".join(f"    {line}\n" for line in runtime.splitlines())
    for name, init in {"after": guard + runtime, "else": f"{guard}else:\n{indented}"}.items():
        if name == "else" and runtime.startswith("class"):
            continue  # classes inside if/else are not indexed
        scan = _scan(
            tmp_path / name,
            {
                "pkg/__init__.py": init,
                "pkg/_real.py": "class Button: ...\n",
                "pkg/_typed.py": "class Button: ...\n",
                "use.py": "from pkg import Button\nclass Mine(Button): ...\n",
            },
        )
        found = {t for s, t in _edges(scan, "inherits_from") if s == "use.py:Mine"}
        assert found == ({base} if base else set()), name
        assert ("pkg/__init__.py", "pkg/_typed.py") not in _edges(scan, "depends_on")


def test_own_type_checking_name_is_not_a_base(tmp_path: Path) -> None:
    """In its own file the name does not exist at run time, so it cannot be the base class."""
    scan = _scan(
        tmp_path,
        {
            "a.py": "class Base: ...\n",
            "b.py": (
                "from typing import TYPE_CHECKING\n"
                "if TYPE_CHECKING:\n    from a import Base\n"
                "else:\n    Base = object\n"
                "class Child(Base): ...\n"
            ),
        },
    )
    assert _edges(scan, "inherits_from") == set() and _edges(scan, "depends_on") == set()


# ---------------------------------------------------------------------------
# Sync
# ---------------------------------------------------------------------------


def test_warm_sync_is_still_a_no_op(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = tmp_path / "repo"
    write_tree(repo / "one", NAMESPACE)  # type: ignore[arg-type]
    write_tree(repo / "two", LAZY)  # type: ignore[arg-type]
    graph = LayeredKnowledgeGraph()
    storage = GraphStorage(tmp_path / "g.json")
    assert sync_python_project(graph, storage, repo)["changed"] is True
    calls: list[str] = []
    for owner, name in ((LayeredKnowledgeGraph, "clone"), (GraphStorage, "save")):
        original = getattr(owner, name)

        def spy(self: Any, *args: Any, _name: str = name, _original: Any = original) -> Any:
            calls.append(_name)
            return _original(self, *args)

        monkeypatch.setattr(owner, name, spy)
    assert sync_python_project(graph, storage, repo)["changed"] is False
    assert sync_python_project(graph, storage, repo, prune=True)["changed"] is False
    assert calls == []
