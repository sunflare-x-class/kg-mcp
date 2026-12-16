"""v0.4.0-c: kg_read_symbol constants/attributes/re-exports, substring pre-filter, scope_boundary."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest

from kg_mcp.models import is_non_python_filename
from kg_mcp.symbol_reader import (
    SymbolIndexCache,
    SymbolReader,
    index_module,
    substring_filter,
    symbol_matcher,
)
from tests._v040_helpers import call, follow, server, write_tree

SRC = Path(__file__).resolve().parents[1] / "src"


def _repo(tmp_path: Path, files: dict[str, str | bytes]) -> Any:
    root = tmp_path / "repo"
    write_tree(root, files)
    mcp, _ctx = server(root)
    return mcp


def _read(mcp: Any, **args: Any) -> dict[str, Any]:
    return call(mcp, "kg_read_symbol", args)


# ---------------------------------------------------------------------------
# Constants and class attributes
# ---------------------------------------------------------------------------

ATTRS = '''\
LIMIT: int = 5
TABLE = {
    "a": 1,
}
if LIMIT:
    GUARDED = 1


class Env:
    FLAG = "x"
    size: int

    def limit(self):
        LOCAL = 1
        return LOCAL


def shared():
    return 1


class Other:
    shared = 2
'''


def test_constants_and_attributes(tmp_path: Path) -> None:
    mcp = _repo(tmp_path, {"pkg/env.py": ATTRS, "pkg/b.py": "def use():\n    pass\n"})
    const = _read(mcp, symbol="LIMIT")
    assert const["kind"] == "constant" and const["file"] == "pkg/env.py"
    assert const["source"] == "1\tLIMIT: int = 5"
    table = _read(mcp, symbol="TABLE", file_path="pkg/env.py")
    assert (table["start_line"], table["end_line"]) == (2, 4)
    attr = _read(mcp, symbol="Env.FLAG")
    assert attr["kind"] == "attribute" and attr["qualified_name"] == "Env.FLAG"
    assert _read(mcp, symbol="FLAG", file_path="pkg/env.py")["qualified_name"] == "Env.FLAG"
    assert _read(mcp, symbol="GUARDED")["found"] is True
    assert _read(mcp, symbol="flag", match="substring")["qualified_name"] == "Env.FLAG"
    assert _read(mcp, symbol="LOCAL")["found"] is False  # function locals are not indexed


def test_definition_and_attribute_are_both_listed_and_outlines_stay_unchanged(
    tmp_path: Path,
) -> None:
    # v0.4.3: a function no longer hides a class attribute of the same name (it used to win).
    mcp = _repo(tmp_path, {"pkg/env.py": ATTRS})
    for args in ({}, {"file_path": "pkg/env.py"}):
        hit = _read(mcp, symbol="shared", **args)
        assert hit["total_matches"] == 2
        assert [(m["qualified_name"], m["kind"]) for m in hit["matches"]] == [
            ("shared", "function"), ("Other.shared", "attribute"),
        ]
    outline = _read(mcp, file_path="pkg/env.py")
    assert [s["qualified_name"] for s in outline["symbols"]] == [
        "Env", "Env.limit", "shared", "Other",
    ]
    assert outline["count"] == 4 and outline["attributes_count"] == 6


def test_repeated_definition_points_at_the_last_one(tmp_path: Path) -> None:
    text = "import sys\nif sys:\n    def f():\n        return 1\nelse:\n    def f():\n        return 2\n"
    mcp = _repo(tmp_path, {"m.py": text})
    res = _read(mcp, symbol="f")
    assert res["total_matches"] == 2
    assert follow(mcp, res)["source"].endswith("return 2")


# ---------------------------------------------------------------------------
# Re-exports
# ---------------------------------------------------------------------------

ENVIRON = 'class envs:\n    FLAG = "on"\n\n\ndef helper():\n    return 1\n'


@pytest.mark.parametrize("prefix", ["", "src/", "lib/"])
@pytest.mark.parametrize("statement", ["from .environ import envs", "from pkg.environ import envs"])
def test_relative_and_absolute_reexports(tmp_path: Path, prefix: str, statement: str) -> None:
    mcp = _repo(
        tmp_path,
        {
            f"{prefix}pkg/__init__.py": f"{statement}\n",
            f"{prefix}pkg/environ.py": ENVIRON,
            f"{prefix}pkg/sub/__init__.py": "",
            f"{prefix}pkg/sub/user.py": "from pkg.environ import envs as settings\n",
        },
    )
    origin = f"{prefix}pkg/__init__.py"
    res = _read(mcp, symbol="envs", file_path=origin)
    assert res["found"] is True and res["file"] == f"{prefix}pkg/environ.py"
    assert res["reexported_from"] == origin and res["source"].startswith("1\tclass envs:")
    assert "via" not in res and "type_checking_only" not in res

    flag = _read(mcp, symbol=f"{origin}:envs.FLAG")
    assert flag["qualified_name"] == "envs.FLAG" and '"on"' in flag["source"]
    aliased = _read(mcp, symbol="settings.FLAG", file_path=f"{prefix}pkg/sub/user.py")
    assert aliased["qualified_name"] == "envs.FLAG"

    missing = _read(mcp, symbol="envs.NOPE", file_path=origin)
    assert missing["found"] is False and missing["unresolved_in"] == f"{prefix}pkg/environ.py"
    assert follow(mcp, missing)["mode"] == "outline"


def test_chain_length_and_cycles(tmp_path: Path) -> None:
    mcp = _repo(
        tmp_path,
        {
            "pkg/__init__.py": "from .a import thing\nfrom .x import loop\n",
            "pkg/a.py": "from .b import thing\n",
            "pkg/b.py": "from .c import thing\n",
            "pkg/c.py": "def thing():\n    return 3\n",
            "top.py": "from pkg import thing\n",
            "pkg/x.py": "from .y import loop\n",
            "pkg/y.py": "from .x import loop\n",
        },
    )
    three = _read(mcp, symbol="thing", file_path="pkg/__init__.py")
    assert three["file"] == "pkg/c.py" and three["via"] == ["pkg/a.py", "pkg/b.py"]
    four = _read(mcp, symbol="thing", file_path="top.py")  # one hop too many: say where it stopped
    assert four["found"] is False and four["unresolved_in"] == "pkg/b.py"
    loop = _read(mcp, symbol="loop", file_path="pkg/__init__.py")
    assert loop["ok"] is True and loop["found"] is False and "unresolved_in" in loop


@pytest.mark.skipif(not hasattr(os, "symlink"), reason="symlinks unsupported")
def test_symlink_escape_is_rejected(tmp_path: Path) -> None:
    mcp = _repo(tmp_path, {"pkg/__init__.py": "from .link import secret\nfrom . import link\n"})
    (tmp_path / "secret.py").write_text('def secret():\n    return "LEAKED"\n', encoding="utf-8")
    (tmp_path / "repo" / "pkg" / "link.py").symlink_to(tmp_path / "secret.py")
    outside = tmp_path / "outside"
    write_tree(outside, {"inner.py": "X = 1\n"})
    (tmp_path / "repo" / "ext").symlink_to(outside)
    (tmp_path / "repo" / "use.py").write_text("import ext\nfrom ...up import y\n", encoding="utf-8")
    for symbol in ("secret", "link"):
        res = _read(mcp, symbol=symbol, file_path="pkg/__init__.py")
        assert res["ok"] is False and res["error_type"] == "WorkspaceViolationError"
        assert "LEAKED" not in str(res)
    linked_dir = _read(mcp, symbol="ext", file_path="use.py")
    assert linked_dir["found"] is False and linked_dir["external"] == "ext"
    above = _read(mcp, symbol="y", file_path="use.py")
    assert above["found"] is False and above["external"] == "...up"


def test_type_checking_bindings_are_followed_and_flagged(tmp_path: Path) -> None:
    mcp = _repo(
        tmp_path,
        {
            "pkg/__init__.py": (
                "import typing\nfrom typing import TYPE_CHECKING\n"
                "if typing.TYPE_CHECKING:\n    from ._button import Button\n"
                "if TYPE_CHECKING:\n    from ._both import Both\nelse:\n    from ._both import Both\n"
            ),
            "pkg/_button.py": "class Button:\n    pass\n",
            "pkg/_both.py": "class Both:\n    pass\n",
            "app.py": "from pkg import Button\n",
        },
    )
    button = _read(mcp, symbol="Button", file_path="pkg/__init__.py")
    assert button["file"] == "pkg/_button.py" and button["type_checking_only"] is True
    assert _read(mcp, symbol="Button", file_path="app.py")["type_checking_only"] is True
    both = _read(mcp, symbol="Both", file_path="pkg/__init__.py")
    assert both["found"] is True and "type_checking_only" not in both


def test_module_bindings(tmp_path: Path) -> None:
    mcp = _repo(
        tmp_path,
        {
            "src/pkg/__init__.py": "from pkg import constants\nimport pkg.deep.mod\nimport pkg.deep.mod as m\n",
            "src/pkg/constants.py": "MAX_FPS = 60\n",
            "src/pkg/deep/mod.py": "def run():\n    return 1\n",  # namespace package: no __init__
            "src/pkg/sibling.py": "from . import constants as c\nfrom . import deep\n",
        },
    )
    fps = _read(mcp, symbol="constants.MAX_FPS", file_path="src/pkg/__init__.py")
    assert fps["file"] == "src/pkg/constants.py" and fps["source"] == "1\tMAX_FPS = 60"
    assert _read(mcp, symbol="c.MAX_FPS", file_path="src/pkg/sibling.py")["found"] is True
    module = _read(mcp, symbol="constants", file_path="src/pkg/__init__.py")
    assert module["kind"] == "module" and module["file"] == "src/pkg/constants.py"
    assert follow(mcp, module)["mode"] == "outline"
    for symbol in ("m.run", "pkg.deep.mod.run"):
        assert _read(mcp, symbol=symbol, file_path="src/pkg/__init__.py")["file"] == (
            "src/pkg/deep/mod.py"
        )
    namespace = _read(mcp, symbol="deep", file_path="src/pkg/sibling.py")
    assert namespace["file"] == "src/pkg/deep/"
    assert "next_call" not in namespace  # nothing synced: searching the graph there would fail
    call(mcp, "kg_sync_python_ast", {"root_dir": str(tmp_path / "repo")})
    namespace = _read(mcp, symbol="deep", file_path="src/pkg/sibling.py")
    assert follow(mcp, namespace)["matches"][0]["id"] == "src/pkg/deep/mod.py"


def test_read_symbol_scope_without_files_is_an_error(tmp_path: Path) -> None:
    mcp = _repo(tmp_path, {"src/pkg/a.py": "def run(): pass\n"})
    assert _read(mcp, symbol="run", within="src/pkg/")["found"] is True  # from disk, no sync
    missing = call(mcp, "kg_read_symbol", {"symbol": "run", "within": "pkg/"})
    assert missing["ok"] is False and missing["error_type"] == "ScopeNotFoundError"
    call(mcp, "kg_sync_python_ast", {"root_dir": str(tmp_path / "repo")})
    missing = call(mcp, "kg_read_symbol", {"symbol": "run", "within": "pkg/"})
    assert missing["candidates"] == ["src/pkg/"]
    assert follow(mcp, missing)["qualified_name"] == "run"


def test_star_imports_resolve_only_when_decidable(tmp_path: Path) -> None:
    mcp = _repo(
        tmp_path,
        {
            "one.py": "from lit import *\nfrom plain import *\n",
            "lit.py": "__all__ = ['shown']\ndef shown(): pass\ndef hidden(): pass\n",
            "plain.py": "def open_(): pass\ndef _private(): pass\n",
            "two.py": "from plain import *\nfrom dyn import *\n",
            "dyn.py": "__all__ = [n for n in ()]\ndef maybe(): pass\n",
            "three.py": "from plain import *\nfrom plain2 import *\n",
            "plain2.py": "def open_(): pass\n",
            "four.py": "from plain import *\nfrom os.path import *\n",
        },
    )
    shown = _read(mcp, symbol="shown", file_path="one.py")
    assert shown["file"] == "lit.py" and shown["reexported_from"] == "one.py"
    assert _read(mcp, symbol="open_", file_path="one.py")["file"] == "plain.py"
    for name in ("hidden", "_private"):  # not exported by either source
        res = _read(mcp, symbol=name, file_path="one.py")
        assert res["found"] is False and "star_sources" not in res
    for file, symbol, sources in (
        ("two.py", "open_", ["plain.py", "dyn.py"]),
        ("three.py", "open_", ["plain.py", "plain2.py"]),
        ("four.py", "open_", ["plain.py", "os.path"]),
    ):
        res = _read(mcp, symbol=symbol, file_path=file)
        assert res["found"] is False and res["star_sources"] == sources, file


def test_ambiguous_fallback_external_and_local_precedence(tmp_path: Path) -> None:
    mcp = _repo(
        tmp_path,
        {
            "pkg/__init__.py": "",
            "pkg/fast.py": "def go(): return 'fast'\n",
            "pkg/slow.py": "def go(): return 'slow'\n",
            "pkg/pick.py": "try:\n    from .fast import go\nexcept ImportError:\n    from .slow import go\n",
            "pkg/ext.py": (
                "import build\nfrom os.path import join as j\n"
                "try:\n    from speedups import go\nexcept ImportError:\n    from .slow import go\n"
            ),
            "pkg/own.py": "try:\n    from .fast import go\nexcept ImportError:\n    def go(): return 'own'\n",
            "pkg/over.py": (
                "from typing import overload\n@overload\ndef f(a: int): ...\n"
                "def f(a):\n    return a\n"
            ),
            "pkg/use.py": "from .over import f\n",
            "build/notes.txt": "not a package",
        },
    )
    both = _read(mcp, symbol="go", file_path="pkg/pick.py")
    assert both["ambiguous"] is True and both["total_matches"] == 2
    assert [m["file"] for m in both["matches"]] == ["pkg/fast.py", "pkg/slow.py"]
    assert "source" not in both and "next_call" not in both
    half = _read(mcp, symbol="go", file_path="pkg/ext.py")
    assert half["ambiguous"] is True and half["external"] == "speedups"
    assert [m["file"] for m in half["matches"]] == ["pkg/slow.py"]
    for symbol, module in (("j", "os.path"), ("build", "build"), ("build.env", "build")):
        res = _read(mcp, symbol=symbol, file_path="pkg/ext.py")
        assert res["ok"] is True and res["found"] is False and res["external"] == module
        assert "next_call" not in res
    own = _read(mcp, symbol="go", file_path="pkg/own.py")
    assert own["file"] == "pkg/own.py" and "reexported_from" not in own
    overloads = _read(mcp, symbol="f", file_path="pkg/use.py")
    assert "ambiguous" not in overloads and overloads["reexported_from"] == "pkg/use.py"
    assert "return a" in follow(mcp, overloads)["source"]


def test_binding_collection_handles_with_blocks() -> None:
    index = index_module(
        "with ctx():\n    from a import b\n    C = 1\nasync def f():\n    from x import y\n", "m.py"
    )
    assert [b.local for b in index.bindings] == ["b"]
    assert [a.name for a in index.attrs] == ["C"]


# ---------------------------------------------------------------------------
# Substring pre-filter
# ---------------------------------------------------------------------------


def _files(root: Path) -> list[tuple[str, Path]]:
    return sorted((p.relative_to(root).as_posix(), p) for p in root.rglob("*.py"))


def _assert_parity(root: Path, needles: tuple[str, ...]) -> None:
    files = _files(root)
    for needle in needles:
        for group in ("entries", "attrs", "nested"):
            predicate = symbol_matcher(needle, "substring")
            full = SymbolReader(root, SymbolIndexCache()).scan(files, predicate, group=group)
            cache = SymbolIndexCache()
            cold = SymbolReader(root, cache).scan(
                files, predicate, substring_prefilter=needle, group=group
            )
            assert cold.matches == full.matches, (needle, group)
            warm = SymbolReader(root, full_cache(root, files)).scan(
                files, predicate, substring_prefilter=needle, group=group
            )
            assert warm.matches == full.matches
            assert warm.files_unparsable == cold.files_unparsable <= full.files_unparsable, needle


def full_cache(root: Path, files: list[tuple[str, Path]]) -> SymbolIndexCache:
    cache = SymbolIndexCache()
    SymbolReader(root, cache).all_entries(files)
    return cache


def test_substring_prefilter_parity_on_own_source() -> None:
    root = (SRC / "kg_mcp").resolve()
    _assert_parity(
        root, ("blast", "SymbolReader.scan", "to", "_", "LayeredKnowledgeGraph.", "nope_zz", "MAX")
    )
    files = _files(root)
    scan = SymbolReader(root, SymbolIndexCache()).scan(
        files, symbol_matcher("stage_relink", "substring"), substring_prefilter="stage_relink"
    )
    assert scan.matches and scan.files_parsed < 0.15 * len(files)


def test_substring_prefilter_parity_with_other_encodings(tmp_path: Path) -> None:
    root = tmp_path.resolve()
    write_tree(
        root,
        {
            "nfkc.py": "def ﬁnd_café():\n    pass\n",  # 'fi' ligature normalizes to f+i
            "latin.py": "# -*- coding: latin-1 -*-\ndef début(): pass\n".encode("latin-1"),
            "sigma.py": "class ΑΣ:\n    def run(self): pass\n",
            "utf7.py": "# coding: utf-7\ndef ".encode() + "été".encode("utf-7") + b"(): pass\n",
            "plain.py": "def find(): pass\n",
            "broken.py": "def find(:\n",
            "broken2.py": "def other(:\n",
        },
    )
    _assert_parity(
        root,
        ("find", "find_café", "DÉBUT", "déb", "é", "ΑΣ.run", "run",
         "ασ", "caf", "té", "zzz"),
    )
    reader = SymbolReader(root, SymbolIndexCache())
    hit = reader.scan(
        _files(root), symbol_matcher("find", "substring"), substring_prefilter="find"
    )
    assert {e.file for e in hit.matches} == {"nfkc.py", "plain.py"} and hit.files_unparsable == 1
    exact = reader.scan(
        _files(root), symbol_matcher("début", "exact"), prefilter_name="début"
    )
    assert [e.file for e in exact.matches] == ["latin.py"]


def test_substring_filter_never_parses_plain_misses() -> None:
    assert substring_filter("abc")(b"def xABCx(): pass") is True
    assert substring_filter("abc")(b"def ab(): pass") is False
    assert substring_filter("Cls.meth")(b"class Cls:\n  def method(self): ...") is True
    assert substring_filter("é")(b"plain ascii") is False


# ---------------------------------------------------------------------------
# scope_boundary
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("requirements.txt", True), ("pyproject.toml", True), ("docs/Makefile", True),
        ("Dockerfile", True), ("a\\b\\App.TCSS", True), ("pkg/api.pyi", True),
        ("pkg/a.py", False), ("pkg/a.py:Config", False), ("Config", False), ("", False),
        ("see notes.md please", False), ("toml", False),
    ],
)
def test_is_non_python_filename(text: str, expected: bool) -> None:
    assert is_non_python_filename(text) is expected


def test_scope_boundary_everywhere(tmp_path: Path) -> None:
    mcp = _repo(
        tmp_path, {"requirements.txt": "x==1\n", "pkg/a.py": "def f(): pass\n"}
    )
    call(mcp, "kg_sync_python_ast", {})
    for tool, args in (
        ("kg_get_node", {"node_id": "requirements.txt"}),
        ("kg_importers", {"node_id": "pyproject.toml"}),
        ("kg_analyze_blast_radius", {"node_id": "config.yaml"}),
        ("kg_find_path", {"source": "pkg/a.py", "target": "Dockerfile"}),
        ("kg_read_symbol", {"file_path": "requirements.txt"}),
    ):
        res = call(mcp, tool, args)
        assert res["ok"] is False and res["scope_boundary"] == "python_only", tool
    stub = call(mcp, "kg_get_node", {"node_id": "pkg/a.pyi"})
    assert "excludes stubs" in stub["error"] and stub["scope_boundary"] == "python_only"

    batch = call(mcp, "kg_get_node", {"node_ids": ["pkg/a.py", "setup.cfg", "pkg/nope.py"]})
    assert [r.get("scope_boundary") for r in batch["results"]] == [None, "python_only", None]

    search = call(mcp, "kg_search_nodes", {"query": "pyproject.toml"})
    assert search["total_matches"] == 0 and search["scope_boundary"] == "python_only"
    for query in ("nothing_here", "a.py"):
        assert "scope_boundary" not in call(mcp, "kg_search_nodes", {"query": query})
    plain = call(mcp, "kg_get_node", {"node_id": "pkg/nope.py"})
    assert plain["ok"] is False and "scope_boundary" not in plain


def test_manual_non_python_nodes_still_resolve(tmp_path: Path) -> None:
    mcp, ctx = server(tmp_path)
    ctx.graph.add_node("docs/spec.md", "artifact", "Spec")
    for node_id in ("docs/spec.md", "spec.md"):
        assert call(mcp, "kg_get_node", {"node_id": node_id})["id"] == "docs/spec.md"
    found = call(mcp, "kg_search_nodes", {"query": "spec.md"})
    assert found["total_matches"] == 1 and "scope_boundary" not in found
