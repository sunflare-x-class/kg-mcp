"""v0.4.2: an empty answer says where to look, and "everything" patterns are not names."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from kg_mcp.symbol_reader import index_module
from kg_mcp.workspace import normalize_scope_argument
from tests._v040_helpers import call, follow, server, write_tree

FILES = {
    "pkg/__init__.py": "",
    "pkg/a.py": (
        "LOCK_TIMEOUT = 60\n"
        "\n"
        "\n"
        "class Base:\n"
        "    def run(self):\n"
        "        return 1\n"
        "\n"
        "\n"
        "def make():\n"
        "    if LOCK_TIMEOUT:\n"
        "\n"
        "        @staticmethod\n"
        "        def helper():\n"
        "            return 2\n"
        "\n"
        "    class Local(Base):\n"
        "        def go(self):\n"
        "            return helper()\n"
        "\n"
        "    return Local\n"
    ),
    "pkg/b.py": "from pkg.a import Base\n\n\nclass Leaf(Base):\n    pass\n",
    "tools/t.py": "def one():\n    class Twin: ...\n\n\ndef two():\n    class Twin: ...\n",
}


@pytest.fixture()
def mcp(tmp_path: Path) -> Any:
    write_tree(tmp_path, FILES)
    built, _ctx = server(tmp_path)
    assert call(built, "kg_sync_python_ast", {"root_dir": "."})["ok"] is True
    return built


# -- a search for a name that is not a graph node answers from the source (v0.4.3) ----------


@pytest.mark.parametrize(
    ("args", "kind", "line"),
    [
        ({"query": "LOCK_TIMEOUT"}, "constant", 1),
        ({"query": " make "}, "function", 9),
        ({"query": "Base.run"}, "method", 5),
        ({"query": "Local", "node_type": "class"}, "class", 16),
        ({"query": "make", "within": "pkg"}, "function", 9),
        ({"query": "make", "within": "pkg/a.py"}, "function", 9),
        ({"query": "make", "node_type": "function"}, "function", 9),
        ({"query": "make", "node_type": "file"}, "function", 9),  # no file matches
    ],
)
def test_search_for_a_symbol_answers_with_its_definition(
    mcp: Any, args: Any, kind: str, line: int
) -> None:
    result = call(mcp, "kg_search_nodes", args)
    assert (result["total_matches"], result["complete"]) == (0, True)
    assert "next_call" not in result and "note" not in result
    assert result["symbols_total"] == 1
    [symbol] = result["symbols"]
    assert (symbol["kind"], symbol["file"], symbol["line"]) == (kind, "pkg/a.py", line)
    assert symbol["name"].split(".")[-1] == args["query"].strip().split(".")[-1]


@pytest.mark.parametrize(
    "args",
    [
        {"query": "Leaf"},  # found
        {"query": "nothing_here.py"},  # a file name
        {"query": "pkg/nothing"},  # a path
        {"query": "two words"},
        {"query": "make", "node_type": "requirement"},
        {"query": "make", "has_relation": "inherits_from"},
        {"query": "Leaf", "missing_relation": "inherits_from"},  # exists, filtered out
        {"query": "make", "offset": 1},  # a later page
        {"query": "pkg", "node_type": "class"},  # matches paths: description_only_matches
    ],
)
def test_other_searches_get_no_symbol_answer(mcp: Any, args: dict[str, Any]) -> None:
    result = call(mcp, "kg_search_nodes", args)
    for key in ("note", "next_call", "symbols", "symbols_total", "similar_symbols"):
        assert key not in result, (key, result)


def test_a_name_that_exists_nowhere_says_what_was_searched_and_what_is_not(mcp: Any) -> None:
    result = call(mcp, "kg_search_nodes", {"query": "no_such_name"})
    assert (result["total_matches"], result["complete"]) == (0, True)
    assert "next_call" not in result
    assert "4 Python files searched" in result["note"]
    for kind in ("local variables", "parameters", "self.x attributes", "imported names"):
        assert kind in result["note"]
    assert "could not be read" not in result["note"]


def test_without_source_files_the_note_says_zero_files_were_searched(tmp_path: Path) -> None:
    built, ctx = server(tmp_path)
    ctx.graph.add_node("R1", "requirement", description="x")
    result = call(built, "kg_search_nodes", {"query": "make"})
    assert "0 Python files searched" in result["note"]
    assert "next_call" not in result


def test_without_source_tools_the_note_only_says_what_the_graph_holds(tmp_path: Path) -> None:
    write_tree(tmp_path, FILES)
    built, _ctx = server(tmp_path, source_tools=False)
    call(built, "kg_sync_python_ast", {"root_dir": "."})
    result = call(built, "kg_search_nodes", {"query": "make"})
    assert result["note"].startswith("No node matches. Only files and classes are indexed")
    assert "constants" in result["note"] and "are not" in result["note"]
    assert not {"next_call", "symbols", "similar_symbols"} & set(result)


# -- a query that means "everything" ---------------------------------------------------------


@pytest.mark.parametrize("query", [".", "*", ".*", " * ", "^.*$", "%"])
def test_wildcard_query_lists_everything_and_says_so(mcp: Any, query: str) -> None:
    for scope in ({"node_type": "class"}, {"node_type": "file", "within": "pkg/"}):
        result = call(mcp, "kg_search_nodes", {**scope, "query": query})
        plain = call(mcp, "kg_search_nodes", scope)
        assert plain["count"] > 0
        assert any("ignored" in text for text in result.pop("input_corrections"))
        assert result == plain


def test_wildcard_query_pages_to_the_end(mcp: Any) -> None:
    page = call(mcp, "kg_search_nodes", {"query": "*", "node_type": "file", "limit": 3})
    seen = [item["id"] for item in page["matches"]]
    assert page["has_more"] is True
    assert "query" not in page["next_call"]["args"]
    while "next_call" in page:
        page = follow(mcp, page)
        seen += [item["id"] for item in page["matches"]]
    assert seen == sorted(FILES)


@pytest.mark.parametrize("query", ["_", "a.", ":", "/"])
def test_queries_that_can_match_names_are_kept(mcp: Any, query: str) -> None:
    assert "input_corrections" not in call(mcp, "kg_search_nodes", {"query": query})


# -- definitions inside functions ------------------------------------------------------------


@pytest.mark.parametrize(
    "symbol", ["Local", "make.Local", "make.<locals>.Local", "pkg/a.py:Local"]
)
@pytest.mark.parametrize("extra", [{}, {"match": "substring"}, {"file_path": "pkg/a.py"}])
def test_class_inside_a_function_is_read(mcp: Any, symbol: str, extra: dict[str, Any]) -> None:
    result = call(mcp, "kg_read_symbol", {"symbol": symbol, **extra})
    if result.get("total_matches") == 2:  # substring: Local and Local.go
        result = follow(mcp, result)
    assert result["qualified_name"] == "make.<locals>.Local"
    assert (result["start_line"], result["end_line"]) == (16, 18)
    assert "class Local(Base):" in result["source"]
    assert "inside a function" in result["note"]


def test_nested_definitions_use_python_names_and_decorator_lines() -> None:
    index = index_module(FILES["pkg/a.py"], "pkg/a.py")
    assert [(e.qualified_name, e.kind, e.start_line) for e in index.nested] == [
        ("make.<locals>.helper", "function", 12),
        ("make.<locals>.Local", "class", 16),
        ("make.<locals>.Local.go", "method", 17),
    ]
    assert not {e.name for e in index.entries} & {"helper", "Local", "go"}


def test_module_level_definitions_win_over_nested_ones(tmp_path: Path) -> None:
    write_tree(tmp_path, {
        "a.py": "def f():\n    def target():\n        pass\n",
        "b.py": "def target():\n    return 1\n",
        "c.py": "def g():\n    def LIMIT():\n        pass\n\n\nLIMIT = 3\n",
    })
    built, _ctx = server(tmp_path)
    call(built, "kg_sync_python_ast", {"root_dir": "."})
    found = call(built, "kg_read_symbol", {"symbol": "target"})
    assert (found["file"], found["total_matches"]) == ("b.py", 1)
    assert "note" not in found
    for args in ({"symbol": "LIMIT"}, {"symbol": "LIMIT", "file_path": "c.py"}):
        assert call(built, "kg_read_symbol", args)["kind"] == "constant"


def test_several_nested_definitions_are_listed_and_can_be_opened(mcp: Any) -> None:
    result = call(mcp, "kg_read_symbol", {"symbol": "Twin"})
    assert [m["qualified_name"] for m in result["matches"]] == [
        "one.<locals>.Twin", "two.<locals>.Twin",
    ]
    assert "inside a function" in result["note"]
    assert follow(mcp, result)["qualified_name"] == "one.<locals>.Twin"


def test_imported_name_is_followed_before_nested_ones(tmp_path: Path) -> None:
    write_tree(tmp_path, {
        "m.py": "class Real:\n    pass\n",
        "n.py": "from m import Real\n\n\ndef f():\n    class Real:\n        pass\n",
    })
    built, _ctx = server(tmp_path)
    call(built, "kg_sync_python_ast", {"root_dir": "."})
    result = call(built, "kg_read_symbol", {"symbol": "Real", "file_path": "n.py"})
    assert (result["file"], result["reexported_from"]) == ("m.py", "n.py")


def test_outline_counts_classes_it_leaves_out(mcp: Any) -> None:
    assert call(mcp, "kg_read_symbol", {"file_path": "pkg/a.py"})["classes_inside_functions"] == 1
    assert "classes_inside_functions" not in call(mcp, "kg_read_symbol", {"file_path": "pkg/b.py"})


def test_nested_definitions_stay_out_of_the_graph(mcp: Any) -> None:
    classes = call(mcp, "kg_search_nodes", {"node_type": "class"})
    assert [m["id"] for m in classes["matches"]] == ["pkg/a.py:Base", "pkg/b.py:Leaf"]


# -- within="/" ------------------------------------------------------------------------------


@pytest.mark.parametrize("value", ["/", "//", "/.", "/./"])
def test_slash_means_the_whole_project(mcp: Any, tmp_path: Path, value: str) -> None:
    assert normalize_scope_argument(value, tmp_path)[0] is None
    result = call(mcp, "kg_packages", {"within": value})
    assert any("whole project" in text for text in result.pop("input_corrections"))
    assert result == call(mcp, "kg_packages", {})


def test_other_absolute_scopes_are_still_errors(mcp: Any) -> None:
    for value in ("/nowhere/", "/pkg/"):
        assert call(mcp, "kg_packages", {"within": value})["error_type"] == "ScopeNotFoundError"
