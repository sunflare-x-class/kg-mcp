"""v0.4.3-c: lineage tools explain functions and constants; NF-05 (synthetic names only)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from kg_mcp.symbol_reader import SymbolReader
from tests._v040_helpers import call, follow, server, write_tree

FILES = {
    "pkg/__init__.py": "",
    "pkg/core.py": (
        "LIMIT = 3\n"
        "\n"
        "\n"
        "class Base:\n"
        "    size = 1\n"
        "\n"
        "    def run(self):\n"
        "        return 1\n"
        "\n"
        "\n"
        "def build():\n"
        "    class Hidden(Base):\n"
        "        pass\n"
        "\n"
        "    return Hidden\n"
    ),
    "pkg/user.py": "from pkg.core import Base\n\n\nclass Leaf(Base):\n    pass\n\n\ndef build():\n    return 1\n",
    "pkg/lonely.py": "def only_here():\n    return 1\n",
}
FILE_TOOLS = ("kg_importers", "kg_imports")
CLASS_TOOLS = ("kg_subclasses", "kg_bases")


@pytest.fixture()
def built(tmp_path: Path) -> Any:
    write_tree(tmp_path, FILES)
    mcp, ctx = server(tmp_path)
    assert call(mcp, "kg_sync_python_ast", {"root_dir": "."})["ok"] is True
    return mcp, ctx


# -- a function or constant given to a lineage tool -----------------------------------------


@pytest.mark.parametrize("tool", FILE_TOOLS)
def test_file_tools_say_what_the_name_is_and_offer_the_file(built: Any, tool: str) -> None:
    mcp, _ = built
    for raw, kind_text in (
        ("only_here", "a function defined at pkg/lonely.py:1"),
        ("LIMIT", "a module-level constant defined at pkg/core.py:1"),
        ("Base.size", "a class attribute defined at pkg/core.py:5"),
        ("Base.run", "a method defined at pkg/core.py:7"),
        ("pkg/lonely.py:only_here", "a function defined at pkg/lonely.py:1"),
    ):
        result = call(mcp, tool, {"node_id": raw})
        assert result["ok"] is False, raw
        assert kind_text in result["error"], (raw, result["error"])
        assert f"{tool} takes a file" in result["error"]
        file = kind_text.rsplit(" at ", 1)[1].split(":")[0]
        assert result["next_call"] == {"tool": tool, "args": {"node_id": file}}
        assert "the whole file" in result["error"] and "not " in result["error"]
        assert follow(mcp, result)["ok"] is True


def test_the_next_call_text_says_it_is_about_the_file(built: Any) -> None:
    mcp, _ = built
    importers = call(mcp, "kg_importers", {"node_id": "LIMIT"})["error"]
    assert "which files import pkg/core.py, not who uses 'LIMIT'" in importers
    imports = call(mcp, "kg_imports", {"node_id": "LIMIT"})["error"]
    assert "which files pkg/core.py imports, not what 'LIMIT' uses" in imports


@pytest.mark.parametrize("tool", CLASS_TOOLS)
def test_class_tools_explain_without_a_next_call(built: Any, tool: str) -> None:
    mcp, _ = built
    result = call(mcp, tool, {"node_id": "only_here"})
    assert result["ok"] is False
    assert "a function defined at pkg/lonely.py:1" in result["error"]
    assert f"{tool} takes a class" in result["error"]
    assert "next_call" not in result
    hidden = call(mcp, tool, {"node_id": "Hidden"})  # a class that is not a graph node
    assert "a class that is not a graph node defined at pkg/core.py:12" in hidden["error"]


def test_several_definitions_are_listed_up_to_five_without_a_next_call(
    tmp_path: Path,
) -> None:
    files = {f"m{i}.py": "def many():\n    pass\n" for i in range(7)}
    write_tree(tmp_path, files)
    mcp, _ = server(tmp_path)
    call(mcp, "kg_sync_python_ast", {"root_dir": "."})
    for tool in FILE_TOOLS + CLASS_TOOLS:
        result = call(mcp, tool, {"node_id": "many"})
        assert result["ok"] is False and "next_call" not in result
        assert "defined 7 times" in result["error"] and "and 2 more" in result["error"]
        assert result["error"].count("(function)") == 5


def test_a_name_defined_in_two_files_lists_both(built: Any) -> None:
    mcp, _ = built
    result = call(mcp, "kg_importers", {"node_id": "build"})
    assert "defined 2 times in the source: pkg/core.py:11 (function), pkg/user.py:8 (function)" in result["error"]
    assert "next_call" not in result


def test_a_file_that_is_not_a_graph_node_gets_no_next_call(tmp_path: Path) -> None:
    write_tree(tmp_path, {"pkg/m.py": "def loose():\n    pass\n"})
    mcp, ctx = server(tmp_path)  # never synced: the lookup walks the workspace instead
    ctx.graph.add_node("R1", "requirement", description="x")
    result = call(mcp, "kg_importers", {"node_id": "loose"})
    assert "a function defined at pkg/m.py:1" in result["error"]
    assert "next_call" not in result and "the whole file" not in result["error"]


def test_the_file_part_of_a_file_name_pair_limits_the_lookup(built: Any) -> None:
    mcp, _ = built
    result = call(mcp, "kg_importers", {"node_id": "pkg/lonely.py:LIMIT"})
    assert result["error_type"] == "NodeNotFoundError"  # LIMIT is not in lonely.py
    assert result["error"].endswith("does not exist.")


# -- node_ids ---------------------------------------------------------------------------------


def test_each_unknown_item_gets_its_own_explanation_from_one_scan(
    built: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    mcp, _ = built
    real = SymbolReader.scan
    scans: list[int] = []

    def counting(self: Any, *args: Any, **kwargs: Any) -> Any:
        scans.append(1)
        return real(self, *args, **kwargs)

    monkeypatch.setattr(SymbolReader, "scan", counting)
    result = call(mcp, "kg_importers", {"node_ids": ["only_here", "pkg/user.py", "LIMIT", "zzz_none"]})
    assert len(scans) == 1
    by_id = {item["node_id"]: item for item in result["results"]}
    assert "a function defined at pkg/lonely.py:1" in by_id["only_here"]["error"]
    assert by_id["only_here"]["next_call"] == {
        "tool": "kg_importers", "args": {"node_id": "pkg/lonely.py"},
    }
    assert "a module-level constant defined at pkg/core.py:1" in by_id["LIMIT"]["error"]
    assert by_id["pkg/user.py"]["ok"] is True
    assert by_id["zzz_none"]["error"].endswith("does not exist.")
    assert by_id["zzz_none"]["error_type"] == "NodeNotFoundError"
    assert result["complete"] is False and result["errors_count"] == 3

    combined = call(mcp, "kg_importers", {"node_ids": ["only_here", "pkg/user.py"], "combine": "all"})
    assert "a function defined" in combined["errors"][0]["error"]
    assert combined["complete"] is False


# -- when the lookup does not run -------------------------------------------------------------


@pytest.mark.parametrize(
    "raw", ["pkg/missing.py", "pkg/zzz", "two words", "Base.", "not-a-name", "a.py:"],
)
def test_other_missing_ids_keep_their_error(built: Any, raw: str) -> None:
    mcp, _ = built
    result = call(mcp, "kg_importers", {"node_id": raw})
    assert result["ok"] is False and result["error_type"] == "NodeNotFoundError"
    assert "not a node" not in result["error"]


def test_an_ambiguous_id_keeps_its_error(tmp_path: Path) -> None:
    write_tree(tmp_path, {"a/util.py": "def util():\n    pass\n", "b/util.py": "x = 1\n"})
    mcp, _ = server(tmp_path)
    call(mcp, "kg_sync_python_ast", {"root_dir": "."})
    result = call(mcp, "kg_importers", {"node_id": "util.py"})
    assert result["error_type"] == "NodeNotFoundError" and "ambiguous" in result["error"]
    assert result["candidates"] == ["a/util.py", "b/util.py"]


def test_a_scope_error_is_not_replaced(built: Any) -> None:
    mcp, _ = built
    result = call(mcp, "kg_importers", {"node_id": "only_here", "within": "nowhere/"})
    assert result["error_type"] == "ScopeNotFoundError"


def test_the_lookup_runs_without_the_graph_lock(
    built: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    mcp, ctx = built
    real = SymbolReader.scan
    held: list[bool] = []

    def watch(self: Any, *args: Any, **kwargs: Any) -> Any:
        held.append(ctx.graph.lock._is_owned())
        return real(self, *args, **kwargs)

    monkeypatch.setattr(SymbolReader, "scan", watch)
    call(mcp, "kg_importers", {"node_id": "only_here"})
    call(mcp, "kg_bases", {"node_ids": ["only_here", "LIMIT"]})
    assert held and not any(held)


def test_no_source_tools_never_reads_source_for_a_lineage_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_tree(tmp_path, FILES)
    mcp, _ = server(tmp_path, source_tools=False)
    call(mcp, "kg_sync_python_ast", {"root_dir": "."})

    def boom(*_a: Any, **_k: Any) -> Any:
        raise AssertionError("source was read")

    monkeypatch.setattr(SymbolReader, "scan", boom)
    monkeypatch.setattr(Path, "read_bytes", boom)
    for tool in FILE_TOOLS + CLASS_TOOLS:
        result = call(mcp, tool, {"node_id": "only_here"})
        assert result["error_type"] == "NodeNotFoundError"
        assert call(mcp, tool, {"node_ids": ["only_here"]})["results"][0]["error"].endswith(
            "does not exist."
        )


# -- NF-05 ------------------------------------------------------------------------------------


def test_a_finished_empty_answer_offers_no_opposite_question(built: Any) -> None:
    mcp, _ = built
    # pkg/core.py is imported by pkg/user.py and imports nothing; Leaf has a base, no subclass
    for tool, node in (
        ("kg_imports", "pkg/core.py"),
        ("kg_importers", "pkg/user.py"),
        ("kg_subclasses", "pkg/user.py:Leaf"),
        ("kg_bases", "pkg/core.py:Base"),
    ):
        for extra in ({}, {"transitive": True}):
            result = call(mcp, tool, {"node_id": node, **extra})
            assert result["ok"] is True and result["complete"] is True
            assert result["count"] == 0, (tool, node)
            assert "next_call" not in result, (tool, node, extra)
    # an answer with content is unchanged
    filled = call(mcp, "kg_importers", {"node_id": "pkg/core.py"})
    assert filled["results"] == ["pkg/user.py"] and "next_call" not in filled
