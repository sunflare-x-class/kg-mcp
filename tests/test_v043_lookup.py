"""v0.4.3-a: one name lookup for kg_read_symbol and kg_search_nodes (synthetic names only)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from kg_mcp.symbol_reader import (
    SymbolEntry,
    SymbolIndexCache,
    SymbolReader,
    code_area,
    is_nested,
    order_key,
)
from tests._v040_helpers import call, follow, server, write_tree

FILES = {
    "pkg/__init__.py": "",
    "pkg/core.py": (
        "ALPHA = 1\n"
        "\n"
        "\n"
        "def alpha():\n"
        "    return ALPHA\n"
        "\n"
        "\n"
        "class Box:\n"
        "    alpha = 2\n"
        "\n"
        "    def run(self):\n"
        "        return 1\n"
        "\n"
        "\n"
        "def run():\n"
        "    return 2\n"
        "\n"
        "\n"
        "def make():\n"
        "    def alpha():\n"
        "        return 3\n"
        "\n"
        "    return alpha\n"
    ),
    "pkg/extra.py": "def alpha_two():\n    return 1\n\n\nALPHA_THREE = 3\n",
    "tests/test_core.py": "alpha = 5\n\n\ndef test_alpha():\n    assert alpha\n",
    "docs_src/demo.py": "ALPHA = 'doc'\n",
}


@pytest.fixture()
def mcp(tmp_path: Path) -> Any:
    write_tree(tmp_path, FILES)
    built, _ctx = server(tmp_path)
    assert call(built, "kg_sync_python_ast", {"root_dir": "."})["ok"] is True
    return built


def entry(file: str, qualified: str, line: int = 1) -> SymbolEntry:
    return SymbolEntry(file, qualified.rsplit(".", 1)[-1], qualified, "function", line, line, "")


# -- order -----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("path", "area"),
    [
        ("pkg/core.py", 0),
        ("src/pkg/util.py", 0),
        ("tests/test_core.py", 1),
        ("pkg/tests/helpers.py", 1),
        ("pkg/t/x.py", 1),
        ("pkg/test/x.py", 1),
        ("pkg/test_core.py", 1),
        ("pkg/core_test.py", 1),
        ("pkg/conftest.py", 1),
        ("conftest.py", 1),
        ("pkg/testing.py", 0),  # not a test file
        ("pkg/contest.py", 0),
        ("docs/conf.py", 2),
        ("docs_src/demo.py", 2),
        ("examples/run.py", 2),
        ("samples/run.py", 2),
        ("benchmarks/run.py", 2),
        ("pkg/docs/run.py", 0),  # docs counts only as the first folder
        ("docs/tests/x.py", 2),  # both: the later (less central) one
        ("document.py", 0),  # a file, not a folder
    ],
)
def test_code_area(path: str, area: int) -> None:
    assert code_area(path) == area


def test_order_is_case_then_area_then_level_then_place() -> None:
    items = [
        entry("docs/a.py", "Name"),
        entry("tests/test_a.py", "Name"),
        entry("pkg/z.py", "name"),  # other case: after every same-case match
        entry("pkg/z.py", "Box.Name", 9),
        entry("pkg/z.py", "make.<locals>.Name", 3),
        entry("pkg/z.py", "Name", 7),
        entry("pkg/a.py", "Name", 2),
    ]
    ordered = sorted(items, key=lambda e: order_key(e, "Name"))
    assert [(e.file, e.qualified_name) for e in ordered] == [
        ("pkg/a.py", "Name"),
        ("pkg/z.py", "Name"),
        ("pkg/z.py", "Box.Name"),
        ("pkg/z.py", "make.<locals>.Name"),
        ("tests/test_a.py", "Name"),
        ("docs/a.py", "Name"),
        ("pkg/z.py", "name"),
    ]
    assert order_key(items[0], "Name") == order_key(entry("docs/a.py", "Name"), "Name")


def test_substring_order_puts_exact_names_before_longer_ones() -> None:
    names = ["alpha_two", "ALPHA", "alpha", "my_alpha", "Alpha"]
    ordered = sorted((entry("m.py", n) for n in names), key=lambda e: order_key(e, "alpha"))
    assert [e.qualified_name for e in ordered] == [
        "alpha", "ALPHA", "Alpha", "alpha_two", "my_alpha",
    ]


# -- the lookup ------------------------------------------------------------------------------


def _reader(root: Path) -> tuple[SymbolReader, list[tuple[str, Path]]]:
    files = [(p.relative_to(root).as_posix(), p) for p in sorted(root.rglob("*.py"))]
    return SymbolReader(root, SymbolIndexCache()), files


def test_lookup_finds_every_kind_in_the_fixed_order(tmp_path: Path) -> None:
    write_tree(tmp_path, FILES)
    reader, files = _reader(tmp_path)
    found = reader.lookup(files, "alpha")
    assert [(e.file, e.qualified_name, e.kind) for e in found.matches] == [
        ("pkg/core.py", "alpha", "function"),
        ("pkg/core.py", "Box.alpha", "attribute"),
        ("pkg/core.py", "make.<locals>.alpha", "function"),
        ("tests/test_core.py", "alpha", "constant"),
    ]
    assert [is_nested(e) for e in found.matches] == [False, False, True, False]
    upper = reader.lookup(files, "ALPHA")
    assert [(e.file, e.kind) for e in upper.matches] == [
        ("pkg/core.py", "constant"),
        ("docs_src/demo.py", "constant"),
    ]
    assert reader.lookup(files, "ALPHA", case_sensitive=False).matches[-1].qualified_name == "alpha"


def test_lookup_ignores_the_order_of_candidates(tmp_path: Path) -> None:
    write_tree(tmp_path, FILES)
    reader, files = _reader(tmp_path)
    forward = reader.lookup(files, "alpha", "substring").matches
    backward = reader.lookup(list(reversed(files)), "alpha", "substring").matches
    assert forward == backward


NASTY = {
    "a.py": "# -*- coding: latin-1 -*-\nCAFÉ = 1\ndef naïve():\n    pass\n",
    "b.py": "ＡＰＰ = 1\n",  # full-width letters: Python reads this identifier as APP
    "c.py": "\ufeffBOMNAME = 1\r\ndef crlf():\r\n    pass\r\n",
    "d.py": "class Ünï:\n    CONST_X = 1\n\n\ndef f():\n    def Ünï2():\n        pass\n",
    "e.py": "APP: int = 2\nAPP2 = APP\n",
    "f.py": "def broken(:\n    pass\n",
}


@pytest.mark.parametrize("match", ["exact", "substring"])
@pytest.mark.parametrize("case_sensitive", [True, False])
@pytest.mark.parametrize(
    "name", ["APP", "app", "CAFÉ", "café", "naïve", "BOMNAME", "crlf", "Ünï", "ünï", "CONST_X", "x"]
)
def test_prefilter_never_drops_a_file_with_a_match(
    tmp_path: Path, name: str, match: str, case_sensitive: bool
) -> None:
    write_tree(tmp_path, {k: v.encode("latin-1") if k == "a.py" else v for k, v in NASTY.items()})
    reader, candidates = _reader(tmp_path)
    fast = reader.lookup(candidates, name, match, case_sensitive=case_sensitive)
    full = SymbolReader(tmp_path, SymbolIndexCache()).lookup(
        candidates, name, match, case_sensitive=case_sensitive, prefilter=False
    )
    assert fast.matches == full.matches
    assert full.files_unparsable == 1


def test_lookup_counts_files_it_could_not_read(tmp_path: Path) -> None:
    write_tree(tmp_path, {"ok.py": "X = 1\n", "bad.py": "def f(:\n"})
    reader, files = _reader(tmp_path)
    files.append(("gone.py", tmp_path / "gone.py"))
    found = reader.lookup(files, "X", prefilter=False)
    assert [e.name for e in found.matches] == ["X"]
    assert (found.files_scanned, found.files_unparsable, found.files_unreadable) == (3, 1, 1)
    assert found.files_not_read == 2


# -- kg_read_symbol --------------------------------------------------------------------------


def test_read_symbol_lists_definition_constant_and_attribute_together(mcp: Any) -> None:
    result = call(mcp, "kg_read_symbol", {"symbol": "alpha"})
    assert [(m["file"], m["qualified_name"], m["kind"]) for m in result["matches"]] == [
        ("pkg/core.py", "alpha", "function"),
        ("pkg/core.py", "Box.alpha", "attribute"),
        ("tests/test_core.py", "alpha", "constant"),
    ]
    assert result["total_matches"] == 3 and result["complete"] is True
    assert result["also_inside_functions"] == 1
    assert "note" not in result  # that note belongs to the fallback


def test_a_constant_is_no_longer_hidden_by_a_definition(mcp: Any) -> None:
    result = call(mcp, "kg_read_symbol", {"symbol": "ALPHA"})
    assert {m["kind"] for m in result["matches"]} == {"constant"}
    both = call(mcp, "kg_read_symbol", {"symbol": "alpha", "file_path": "pkg/core.py"})
    assert [m["qualified_name"] for m in both["matches"]] == ["alpha", "Box.alpha"]
    assert both["also_inside_functions"] == 1


def test_nested_definitions_remain_a_fallback(tmp_path: Path) -> None:
    write_tree(tmp_path, {"m.py": "def make():\n    def inner():\n        return 1\n"})
    built, _ctx = server(tmp_path)
    call(built, "kg_sync_python_ast", {"root_dir": "."})
    only_nested = call(built, "kg_read_symbol", {"symbol": "inner"})
    assert only_nested["qualified_name"] == "make.<locals>.inner"
    assert "inside a function" in only_nested["note"]
    assert "also_inside_functions" not in only_nested


def test_substring_lists_exact_names_first_so_the_limit_cannot_cut_them(tmp_path: Path) -> None:
    many = {f"m{i:02d}.py": f"def alphabet_{i}():\n    pass\n" for i in range(30)}
    many["z_last.py"] = "ALPHA = 1\n\n\ndef alpha():\n    pass\n"
    write_tree(tmp_path, many)
    built, _ctx = server(tmp_path)
    call(built, "kg_sync_python_ast", {"root_dir": "."})
    result = call(built, "kg_read_symbol", {"symbol": "alpha", "match": "substring"})
    assert result["total_matches"] == 32 and result["complete"] is False
    assert [m["qualified_name"] for m in result["matches"][:2]] == ["alpha", "ALPHA"]


def test_suggestions_also_cover_constants(tmp_path: Path) -> None:
    write_tree(tmp_path, {"m.py": "TIMEOUT_SECONDS = 3\n"})
    built, _ctx = server(tmp_path)
    call(built, "kg_sync_python_ast", {"root_dir": "."})
    result = call(built, "kg_read_symbol", {"symbol": "TIMEOUT_SECOND"})
    assert result["found"] is False
    assert result["suggestions"] == ["m.py:TIMEOUT_SECONDS"]


MIXED = {
    "m.py": (
        "class Holder:\n"
        "    def go(self):\n"
        "        return 1\n"
        "\n"
        "\n"
        "def go():\n"
        "    return 2\n"
        "\n"
        "\n"
        "go_alias = go\n"
        "\n"
        "\n"
        "def same():\n"
        "    return 3\n"
        "\n"
        "\n"
        "same = 4\n"
    ),
}


def test_every_next_call_of_a_listing_reaches_source_and_never_repeats_the_list(
    tmp_path: Path,
) -> None:
    write_tree(tmp_path, MIXED)
    built, _ctx = server(tmp_path)
    call(built, "kg_sync_python_ast", {"root_dir": "."})
    for symbol in ("go", "same"):
        listing = call(built, "kg_read_symbol", {"symbol": symbol})
        assert listing["total_matches"] >= 2
        step = follow(built, listing)
        assert "matches" not in step, (symbol, step)
        assert "source" in step
    # a function and a method named alike: the module-level one is listed first and opens alone
    first = follow(built, call(built, "kg_read_symbol", {"symbol": "go"}))
    assert first["source"].strip().startswith("6\tdef go")
    # a function and a constant with one name in one file: Python keeps the last binding
    assert follow(built, call(built, "kg_read_symbol", {"symbol": "same"}))["start_line"] == 17


def test_file_mode_next_call_does_not_loop_on_class_attribute_twins(tmp_path: Path) -> None:
    write_tree(tmp_path, {"m.py": "level = 1\n\n\nclass K:\n    level = 2\n"})
    built, _ctx = server(tmp_path)
    call(built, "kg_sync_python_ast", {"root_dir": "."})
    listing = call(built, "kg_read_symbol", {"symbol": "level", "file_path": "m.py"})
    assert [m["qualified_name"] for m in listing["matches"]] == ["level", "K.level"]
    assert "source" in follow(built, listing)
