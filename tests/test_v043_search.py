"""v0.4.3-b: kg_search_nodes answers from the name lookup (synthetic names only)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from kg_mcp.symbol_reader import SymbolReader
from kg_mcp.telemetry import extract_tool_metrics
from kg_mcp.tools._budget import apply_response_budget
from tests._v040_helpers import call, server, write_tree

LONG_ARGS = ", ".join(f"argument_number_{i}: int = {i}" for i in range(30))
FILES = {
    "pkg/__init__.py": "",
    "pkg/core.py": (
        "PREFIX = '#/'\n"
        "\n"
        "\n"
        "class Gadget:\n"
        "    size = 1\n"
        "\n"
        "    def spin(self):\n"
        "        pass\n"
        "\n"
        "\n"
        "def build_gadget():\n"
        "    local_only_var = 1\n"
        "    return local_only_var\n"
    ),
    "pkg/other.py": "def spin():\n    pass\n\n\nclass Holder:\n    def __init__(self):\n        self.attr_only = 1\n",
    "tests/test_core.py": "PREFIX = 'test'\n\n\ndef test_spin():\n    pass\n",
    "docs_src/tut.py": "PREFIX = 'doc'\n\n\ndef spin():\n    pass\n",
}


def build(tmp_path: Path, files: dict[str, str] | None = None, **kwargs: Any) -> tuple[Any, Any]:
    write_tree(tmp_path, files or FILES)
    built, ctx = server(tmp_path, **kwargs)
    assert call(built, "kg_sync_python_ast", {"root_dir": "."})["ok"] is True
    return built, ctx


@pytest.fixture()
def mcp(tmp_path: Path) -> Any:
    return build(tmp_path)[0]


# -- exact names -----------------------------------------------------------------------------


def test_exact_name_lists_every_kind_with_total(mcp: Any) -> None:
    result = call(mcp, "kg_search_nodes", {"query": "spin"})
    assert result["symbols_total"] == 3  # test_spin is another name
    assert "symbols_omitted" not in result and "symbols_by_package" not in result
    first = result["symbols"][0]
    assert set(first) == {"name", "kind", "file", "line", "end_line", "source"}
    assert (first["line"], first["end_line"], first["source"]) == (1, 2, "def spin():")
    method = next(s for s in result["symbols"] if s["name"] == "Gadget.spin")
    assert (method["kind"], method["line"], method["end_line"]) == ("method", 7, 8)


def test_symbols_follow_the_fixed_order(mcp: Any) -> None:
    result = call(mcp, "kg_search_nodes", {"query": "PREFIX"})
    assert [s["file"] for s in result["symbols"]] == [
        "pkg/core.py", "tests/test_core.py", "docs_src/tut.py",
    ]
    assert result["symbols"][0] == {
        "name": "PREFIX", "kind": "constant", "file": "pkg/core.py", "line": 1,
        "source": "PREFIX = '#/'",
    }
    assert "end_line" not in result["symbols"][0]  # one line only
    methods = call(mcp, "kg_search_nodes", {"query": "spin"})["symbols"]
    # module level first, then members; package code, then tests, then docs
    assert [(s["file"], s["name"]) for s in methods] == [
        ("pkg/other.py", "spin"), ("pkg/core.py", "Gadget.spin"), ("docs_src/tut.py", "spin"),
    ]


def test_same_case_comes_first_when_case_is_ignored(tmp_path: Path) -> None:
    built, _ = build(tmp_path, {"a.py": "Level = 1\n", "b.py": "level = 2\n"})
    both = call(built, "kg_search_nodes", {"query": "level"})
    assert [s["name"] for s in both["symbols"]] == ["level", "Level"]
    exact = call(built, "kg_search_nodes", {"query": "level", "case_sensitive": True})
    assert [s["name"] for s in exact["symbols"]] == ["level"]


def test_a_graph_node_is_not_repeated_among_the_symbols(mcp: Any) -> None:
    result = call(mcp, "kg_search_nodes", {"query": "Gadget"})
    assert result["total_matches"] == 1 and "symbols" not in result
    assert "symbols_total" not in result
    # asked as a function, the class is not among the nodes searched, so it is listed
    as_function = call(mcp, "kg_search_nodes", {"query": "Gadget", "node_type": "function"})
    assert [(s["name"], s["kind"]) for s in as_function["symbols"]] == [("Gadget", "class")]


def test_exact_symbols_show_with_any_graph_type_that_could_hide_them(mcp: Any) -> None:
    for node_type in (None, "class", "function", "method"):
        args = {"query": "build_gadget", **({"node_type": node_type} if node_type else {})}
        result = call(mcp, "kg_search_nodes", args)
        assert [s["name"] for s in result["symbols"]] == ["build_gadget"], node_type
    # with "file" only when no file matches; with other node types never
    assert call(mcp, "kg_search_nodes", {"query": "build_gadget", "node_type": "file"})["symbols"]
    assert "symbols" not in call(
        mcp, "kg_search_nodes", {"query": "build_gadget", "node_type": "requirement"}
    )


def test_with_node_type_file_symbols_show_only_when_no_file_matches(tmp_path: Path) -> None:
    built, _ = build(tmp_path, {"m.py": "def m():\n    pass\n", "n.py": "def m2():\n    pass\n"})
    hit = call(built, "kg_search_nodes", {"query": "m", "node_type": "file"})
    assert hit["total_matches"] == 1 and "symbols" not in hit
    miss = call(built, "kg_search_nodes", {"query": "m2", "node_type": "file"})
    assert miss["total_matches"] == 0 and [s["name"] for s in miss["symbols"]] == ["m2"]


def test_symbols_show_next_to_unrelated_node_matches(tmp_path: Path) -> None:
    built, _ = build(tmp_path, {"a.py": "def target():\n    pass\n", "b.py": "def other():\n    pass\n"})
    call(built, "kg_add_node", {"node_id": "R1", "node_type": "requirement", "description": "mentions target"})
    result = call(built, "kg_search_nodes", {"query": "target"})
    assert result["total_matches"] == 1 and result["matches"][0]["id"] == "R1"
    assert [s["name"] for s in result["symbols"]] == ["target"]


def test_within_scopes_the_symbols(mcp: Any) -> None:
    result = call(mcp, "kg_search_nodes", {"query": "PREFIX", "within": "tests/"})
    assert [s["file"] for s in result["symbols"]] == ["tests/test_core.py"]


# -- many symbols ----------------------------------------------------------------------------


def test_more_than_five_names_the_rest_up_to_twenty(tmp_path: Path) -> None:
    files = {f"pkg/m{i}.py": "ITEM = 1\n" for i in range(4)}
    files |= {f"tests/test_{i}.py": "ITEM = 2\n" for i in range(3)}
    files |= {f"docs_src/d{i}.py": "ITEM = 3\n" for i in range(2)}
    built, _ = build(tmp_path, files)
    result = call(built, "kg_search_nodes", {"query": "ITEM"})
    assert result["symbols_total"] == 9 and len(result["symbols"]) == 5
    assert result["more_symbols"] == [
        "tests/test_1.py:ITEM", "tests/test_2.py:ITEM", "docs_src/d0.py:ITEM", "docs_src/d1.py:ITEM",
    ]
    assert "symbols_omitted" not in result and "symbols_by_package" not in result
    assert [s["file"] for s in result["symbols"]] == [f"pkg/m{i}.py" for i in range(4)] + [
        "tests/test_0.py"
    ]
    assert "next_call" not in result
    assert (result["complete"], result["has_more"]) == (True, False)  # about nodes only
    scoped = call(built, "kg_search_nodes", {"query": "ITEM", "within": "tests/"})
    assert scoped["symbols_total"] == 3 and "symbols_omitted" not in scoped
    assert "more_symbols" not in scoped


def test_complete_and_paging_describe_nodes_only(tmp_path: Path) -> None:
    files = {f"pkg/m{i}.py": "ITEM = 1\n" for i in range(8)}
    built, _ = build(tmp_path, files)
    first = call(built, "kg_search_nodes", {"query": "ITEM", "limit": 3})
    assert first["has_more"] is False or first["total_matches"] > 3
    assert first["symbols_total"] == 8
    later = call(built, "kg_search_nodes", {"query": "m", "limit": 3, "offset": 3})
    assert "symbols" not in later  # not the first page
    page = call(built, "kg_search_nodes", {"query": "pkg/m1.py"})
    assert "symbols" not in page


# -- skipped searches ------------------------------------------------------------------------


@pytest.mark.parametrize(
    "args",
    [
        {"query": "pkg/core.py"},
        {"query": "two words"},
        {"query": "spin", "has_relation": "depends_on"},
        {"query": "spin", "missing_relation": "depends_on"},
        {"query": "spin", "offset": 2},
        {"query": "*"},
        {},
    ],
)
def test_searches_that_are_not_name_lookups_read_no_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, args: dict[str, Any]
) -> None:
    built, _ = build(tmp_path)

    def boom(*_a: Any, **_k: Any) -> Any:
        raise AssertionError("source was read")

    monkeypatch.setattr(SymbolReader, "lookup", boom)
    result = call(built, "kg_search_nodes", args)
    assert result["ok"] is True
    for key in ("symbols", "similar_symbols"):
        assert key not in result


# -- similar names and "nothing found" -------------------------------------------------------


def test_similar_names_appear_unless_the_name_or_a_wanted_node_is_found(mcp: Any) -> None:
    result = call(mcp, "kg_search_nodes", {"query": "gadg"})  # the class merely contains it
    assert [m["id"] for m in result["matches"]] == ["pkg/core.py:Gadget"]
    similar = result["similar_symbols"]["names"]
    assert "pkg/core.py:build_gadget" in similar
    assert "pkg/core.py:Gadget" not in similar  # already in matches
    assert "note" not in result and result["complete"] is True

    # the model asked for a class and got one, or the name itself is there: nothing to add
    for args in ({"query": "gadg", "node_type": "class"}, {"query": "Gadget"}):
        result = call(mcp, "kg_search_nodes", args)
        assert result["total_matches"] == 1
        assert not {"similar_symbols", "note", "symbols"} & set(result)

    result = call(mcp, "kg_search_nodes", {"query": "build"})  # no node, no exact symbol
    assert result["total_matches"] == 0 and "note" not in result
    assert result["similar_symbols"] == {"total": 1, "names": ["pkg/core.py:build_gadget"]}


def test_an_exact_class_beyond_the_first_page_is_still_mentioned(tmp_path: Path) -> None:
    files = {f"a{i}.py": f"class MyWidget{i}:\n    pass\n" for i in range(4)}
    files["z.py"] = "class Widget:\n    pass\n"
    built, _ = build(tmp_path, files)
    for node_type in ({}, {"node_type": "class"}):
        page = call(built, "kg_search_nodes", {"query": "Widget", "limit": 2, **node_type})
        assert page["has_more"] is True
        assert "z.py:Widget" not in [m["id"] for m in page["matches"]]
        assert [(s["name"], s["kind"], s["file"]) for s in page["symbols"]] == [("Widget", "class", "z.py")]
        full = call(built, "kg_search_nodes", {"query": "Widget", **node_type})
        assert "z.py:Widget" in [m["id"] for m in full["matches"]]
        assert "symbols" not in full  # not repeated


def test_similar_names_are_distinct_and_limited_to_five(tmp_path: Path) -> None:
    files = {f"m{i}.py": f"def part_{i}():\n    pass\n" for i in range(7)}
    files["dup.py"] = "def part_0():\n    pass\n"
    built, _ = build(tmp_path, files)
    result = call(built, "kg_search_nodes", {"query": "part"})
    assert result["similar_symbols"]["total"] == 7
    assert len(result["similar_symbols"]["names"]) == 5


def test_a_missing_name_gets_the_note_within_400_characters(mcp: Any) -> None:
    long = call(mcp, "kg_search_nodes", {"query": "nothing_has_this_name"})
    assert len(long["note"]) <= 400
    assert not {"symbols", "similar_symbols"} & set(long)
    assert long["note"].startswith("No file, class, function, method or constant has this name")
    assert "5 Python files searched" in long["note"]


def test_the_note_counts_files_it_could_not_read(tmp_path: Path) -> None:
    built, ctx = build(tmp_path, {"ok.py": "def fine():\n    pass\n"})
    write_tree(tmp_path, {
        "broken.py": "def ghost_name(:\n    pass\n",  # mentions the name but cannot be parsed
        "unrelated_broken.py": "def (:\n",  # cannot hold the name, so it is not counted
    })
    for fid in ("broken.py", "unrelated_broken.py", "gone.py"):  # gone.py: missing on disk
        ctx.graph.add_node(fid, "file")
    result = call(built, "kg_search_nodes", {"query": "ghost_name"})
    assert "2 files could not be read" in result["note"]  # broken.py and gone.py
    assert "2 Python files searched" in result["note"]  # ok.py and unrelated_broken.py
    clean = call(built, "kg_search_nodes", {"query": "fine_not"})
    assert "1 file could not be read" in clean["note"]  # only gone.py now


def test_names_in_source_that_are_not_indexed_are_not_denied(mcp: Any) -> None:
    for name in ("local_only_var", "attr_only"):
        result = call(mcp, "kg_search_nodes", {"query": name})
        assert "symbols" not in result  # the index does not hold them
        note = result["note"]
        assert "local variables" in note and "self.x attributes" in note
        assert "No file, class, function, method or constant has this name" in note


# -- locks, source tools, budget, telemetry --------------------------------------------------


def test_source_is_read_after_the_graph_lock_is_released(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    built, ctx = build(tmp_path)
    real = SymbolReader.lookup
    held: list[bool] = []

    def watch(self: Any, *args: Any, **kwargs: Any) -> Any:
        held.append(ctx.graph.lock._is_owned())
        return real(self, *args, **kwargs)

    monkeypatch.setattr(SymbolReader, "lookup", watch)
    call(built, "kg_search_nodes", {"query": "spin"})
    call(built, "kg_search_nodes", {"query": "nothing_here_at_all"})
    assert held and not any(held)


def test_no_source_tools_never_reads_a_source_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    built, _ = build(tmp_path, source_tools=False)

    def boom(*_a: Any, **_k: Any) -> Any:
        raise AssertionError("source was read")

    monkeypatch.setattr(SymbolReader, "lookup", boom)
    monkeypatch.setattr(SymbolReader, "scan", boom)
    monkeypatch.setattr(Path, "read_bytes", boom)
    for args in ({"query": "spin"}, {"query": "spin", "node_type": "function"}, {"query": "zz_none"}):
        result = call(built, "kg_search_nodes", args)
        assert result["ok"] is True and "symbols" not in result


def _search_payload(matches: int, symbol_chars: int) -> dict[str, Any]:
    items = [{"id": f"f{i}.py", "type": "file", "total_degree": 0} for i in range(matches)]
    symbols = [
        {"name": "n", "kind": "constant", "file": f"p{i}.py", "line": 1, "source": "x" * symbol_chars}
        for i in range(5)
    ]
    return {
        "ok": True, "matches": items, "count": matches, "total_matches": matches,
        "complete": True, "has_more": False, "symbols_total": 5, "symbols": symbols,
    }


def _size(payload: dict[str, Any]) -> int:
    return len(json.dumps(payload, separators=(",", ":")))


def test_the_budget_cuts_matches_first_and_leaves_symbols_whole() -> None:
    cut = apply_response_budget("kg_search_nodes", _search_payload(60, 300), 3000, {"query": "n"})
    assert 0 < len(cut["matches"]) < 60 and len(cut["symbols"]) == 5
    assert "symbols_omitted" not in cut
    assert (cut["complete"], cut["has_more"]) == (False, True)  # nodes were cut
    assert cut["next_call"]["args"]["offset"] == len(cut["matches"])
    assert _size(cut) <= 3000


def test_the_budget_cuts_symbols_only_when_matches_are_not_enough() -> None:
    cut = apply_response_budget("kg_search_nodes", _search_payload(60, 400), 1500, {"query": "n"})
    assert cut["matches"] == [] and 0 < len(cut["symbols"]) < 5
    assert cut["symbols_omitted"] == 5 - len(cut["symbols"]) and cut["symbols_total"] == 5
    assert cut["truncation"]["omitted"] == {"matches": 60}  # symbols are not nodes
    assert _size(cut) <= 1500


def test_cutting_only_symbols_leaves_complete_and_paging_alone() -> None:
    payload = _search_payload(0, 600)  # e.g. node_type="function": there are no node matches
    cut = apply_response_budget("kg_search_nodes", payload, 1500, {"query": "n"})
    assert 0 < len(cut["symbols"]) < 5
    assert cut["symbols_omitted"] == 5 - len(cut["symbols"]) and cut["symbols_total"] == 5
    assert (cut["complete"], cut["has_more"]) == (True, False)
    assert not {"truncated", "truncation", "next_call"} & set(cut)
    assert _size(cut) <= 1500


def test_extra_size_of_an_answer_with_symbols_and_of_the_note(tmp_path: Path) -> None:
    files = {f"pkg/m{i}.py": f"def spin({LONG_ARGS}):\n    pass\n" for i in range(9)}
    built, _ = build(tmp_path, files)
    result = call(built, "kg_search_nodes", {"query": "spin"})
    extra = {k: v for k, v in result.items() if k.startswith("symbols") or k == "more_symbols"}
    assert len(json.dumps(extra, separators=(",", ":"))) <= 4000
    assert len(result["symbols"]) == 5 and len(result["more_symbols"]) == 4


def test_an_answer_with_symbols_is_not_empty_for_telemetry() -> None:
    answer = {"ok": True, "count": 0, "total_matches": 0, "symbols_total": 1,
              "symbols": [{"name": "a"}]}
    metrics = extract_tool_metrics(answer, ok=True, summary={})
    assert metrics["empty"] is False and metrics["items_returned"] == 1
    plain = extract_tool_metrics({"ok": True, "count": 0, "total_matches": 0}, ok=True, summary={})
    assert plain["empty"] is True
    # a file outline also has "symbols" and "count", and is counted once
    outline = {"ok": True, "count": 3, "symbols": [1, 2, 3]}
    assert extract_tool_metrics(outline, ok=True, summary={})["items_returned"] == 3


def test_a_non_python_file_name_gets_no_not_found_note(tmp_path: Path) -> None:
    built, _ = build(tmp_path, {"m.py": "class Response:\n    def json(self):\n        pass\n"})
    result = call(built, "kg_search_nodes", {"query": "settings.cfg"})
    assert result["scope_boundary"] == "python_only"
    assert not {"note", "symbols", "similar_symbols"} & set(result)
    # a real name that looks like a file name is still found
    method = call(built, "kg_search_nodes", {"query": "Response.json"})
    assert [(s["name"], s["kind"]) for s in method["symbols"]] == [("Response.json", "method")]


def test_definitions_inside_functions_are_counted_not_listed_when_anything_else_matches(
    tmp_path: Path,
) -> None:
    files = {
        "a.py": "TOKEN = 1\n\n\ndef make():\n    def TOKEN():\n        pass\n\n    return TOKEN\n",
        "b.py": "def only():\n    def inner_only():\n        pass\n",
    }
    built, _ = build(tmp_path, files)
    both = call(built, "kg_search_nodes", {"query": "TOKEN"})
    assert both["symbols_total"] == 1 and both["also_inside_functions"] == 1
    assert [s["kind"] for s in both["symbols"]] == ["constant"]
    read = call(built, "kg_read_symbol", {"symbol": "TOKEN"})  # the same total in both tools
    assert read["qualified_name"] == "TOKEN" and read["also_inside_functions"] == 1
    nested_only = call(built, "kg_search_nodes", {"query": "inner_only"})
    assert [s["name"] for s in nested_only["symbols"]] == ["only.<locals>.inner_only"]
    assert "also_inside_functions" not in nested_only


def test_the_note_claims_only_what_was_checked(tmp_path: Path) -> None:
    built, _ = build(tmp_path, {"pkg/gadgetfile.py": "X = 1\n", "other/m.py": "Y = 2\n"})
    # no node type, or "file": the graph search covered file nodes
    for args in ({"query": "no_such_thing"}, {"query": "no_such_thing", "node_type": "file"}):
        note = call(built, "kg_search_nodes", args)["note"]
        assert note.startswith("No file, class, function, method or constant has this name (")
    # classes, functions and methods: no file node was looked at, so a file is not denied
    for node_type in ("class", "function", "method"):
        note = call(built, "kg_search_nodes", {"query": "gadgetfile_x", "node_type": node_type})["note"]
        assert note.startswith("No class, function, method or constant has this name (")
        assert "file," not in note.split("(")[0]
    # the file itself is found when it matches and the type allows it
    assert call(built, "kg_search_nodes", {"query": "gadgetfile"})["total_matches"] == 1
    # a scope is named
    scoped = call(built, "kg_search_nodes", {"query": "no_such_thing", "within": "pkg/"})["note"]
    assert "has this name under pkg/ (1 Python file searched)" in scoped
    assert len(scoped) <= 400


def test_also_inside_functions_counts_in_the_size_cap() -> None:
    from kg_mcp.symbol_reader import SymbolEntry, answer_symbols

    sig = "def f(" + ", ".join(f"argument_number_{i}: int = {i}" for i in range(30)) + "):"
    entries = [
        SymbolEntry(f"pkg/m{i}.py", "f", "f", "function", 1, 2, sig[:300]) for i in range(9)
    ]
    answer = answer_symbols(entries, None, also_inside_functions=12)
    assert answer["also_inside_functions"] == 12
    assert len(json.dumps(answer, separators=(",", ":"))) <= 2500
