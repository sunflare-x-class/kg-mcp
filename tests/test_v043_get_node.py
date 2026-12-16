"""v0.4.3-d: kg_get_node says what a function or constant is (synthetic names only)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from kg_mcp.symbol_reader import SymbolReader
from tests._v040_helpers import call, server, write_tree

FILES = {
    "pkg/__init__.py": "",
    "pkg/engine.py": (
        "SPEED = 3\n"
        "\n"
        "\n"
        "class Rotor:\n"
        "    turns = 1\n"
        "\n"
        "    def spin(self):\n"
        "        return 1\n"
        "\n"
        "\n"
        "def assemble():\n"
        "    class Hidden:\n"
        "        pass\n"
        "\n"
        "    return Hidden\n"
        "\n"
        "\n"
        "async def pump():\n"
        "    return 1\n"
    ),
    "pkg/other.py": "def assemble():\n    return 1\n\n\ndef lonely_helper():\n    return 2\n",
    "docs/readme.md": "text\n",
}


@pytest.fixture()
def built(tmp_path: Path) -> Any:
    write_tree(tmp_path, FILES)
    mcp, ctx = server(tmp_path)
    assert call(mcp, "kg_sync_python_ast", {"root_dir": "."})["ok"] is True
    return mcp, ctx


def read_back(mcp: Any, result: dict[str, Any]) -> dict[str, Any]:
    nc = result["next_call"]
    assert set(nc) == {"tool", "args"} and nc["tool"] == "kg_read_symbol"
    answer = call(mcp, nc["tool"], nc["args"])
    assert answer["ok"] is True and answer["total_matches"] == 1, answer
    return answer


@pytest.mark.parametrize(
    ("raw", "label", "where", "qualified"),
    [
        ("lonely_helper", "a function", "pkg/other.py:5", "lonely_helper"),
        ("pump", "an async function", "pkg/engine.py:18", "pump"),
        ("SPEED", "a module-level constant", "pkg/engine.py:1", "SPEED"),
        ("Rotor.spin", "a method", "pkg/engine.py:7", "Rotor.spin"),
        ("Rotor.turns", "a class attribute", "pkg/engine.py:5", "Rotor.turns"),
        ("Hidden", "a class that is not a graph node", "pkg/engine.py:12", "assemble.<locals>.Hidden"),
        ("pkg/engine.py:SPEED", "a module-level constant", "pkg/engine.py:1", "SPEED"),
        ("pkg/other.py:assemble", "a function", "pkg/other.py:1", "assemble"),
        ("pkg/engine.py:Rotor.spin", "a method", "pkg/engine.py:7", "Rotor.spin"),
    ],
)
def test_a_definition_is_named_with_a_call_that_reads_exactly_it(
    built: Any, raw: str, label: str, where: str, qualified: str
) -> None:
    mcp, _ = built
    result = call(mcp, "kg_get_node", {"node_id": raw})
    assert result["ok"] is False and result["error_type"] == "GraphValidationError"
    assert f"'{raw}' is {label} defined at {where}, not a node" in result["error"]
    assert "kg_get_node takes a file or a class that is a graph node" in result["error"]
    answer = read_back(mcp, result)
    assert answer["qualified_name"] == qualified
    assert f"{answer['file']}:{answer['start_line']}" == where


def test_a_name_shared_inside_one_file_still_reads_exactly_one(tmp_path: Path) -> None:
    files = {"pkg/m.py": "def run():\n    pass\n\n\nclass Box:\n    def run(self):\n        pass\n"}
    write_tree(tmp_path, files)
    mcp, _ = server(tmp_path)
    call(mcp, "kg_sync_python_ast", {"root_dir": "."})
    result = call(mcp, "kg_get_node", {"node_id": "pkg/m.py:Box.run"})
    assert "a method defined at pkg/m.py:6" in result["error"]
    assert read_back(mcp, result)["start_line"] == 6


def test_several_definitions_are_listed_up_to_five_without_a_next_call(tmp_path: Path) -> None:
    files = {f"pkg/m{i}.py": "def twin():\n    pass\n" for i in range(7)}
    files["pkg/p1.py"] = files["pkg/p2.py"] = "def pair():\n    pass\n"
    write_tree(tmp_path, files)
    mcp, _ = server(tmp_path)
    call(mcp, "kg_sync_python_ast", {"root_dir": "."})
    result = call(mcp, "kg_get_node", {"node_id": "twin"})
    assert result["error_type"] == "GraphValidationError" and "next_call" not in result
    assert "defined 7 times" in result["error"] and "and 2 more" in result["error"]
    assert result["error"].count(".py:1 (function)") == 5
    two = call(mcp, "kg_get_node", {"node_id": "pair"})
    assert "defined 2 times" in two["error"] and "pkg/p1.py:1" in two["error"]
    assert "next_call" not in two
    one = call(mcp, "kg_get_node", {"node_id": "pkg/m3.py:twin"})
    assert "a function defined at pkg/m3.py:1" in one["error"] and "next_call" in one


def test_batch_items_are_explained_from_one_scan(built: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    mcp, _ = built
    real = SymbolReader.scan
    scans: list[int] = []

    def counting(self: Any, *args: Any, **kwargs: Any) -> Any:
        scans.append(1)
        return real(self, *args, **kwargs)

    monkeypatch.setattr(SymbolReader, "scan", counting)
    ids = ["lonely_helper", "pkg/engine.py", "SPEED", "assemble", "zzz_none", "docs/readme.md"]
    result = call(mcp, "kg_get_node", {"node_ids": ids})
    assert len(scans) == 1
    by_id = {item["id"]: item for item in result["results"] if "id" in item}
    assert "a function defined at pkg/other.py:5" in by_id["lonely_helper"]["error"]
    assert by_id["lonely_helper"]["error_type"] == "GraphValidationError"
    assert read_back(mcp, by_id["lonely_helper"])["qualified_name"] == "lonely_helper"
    assert read_back(mcp, by_id["SPEED"])["qualified_name"] == "SPEED"
    assert "defined 2 times" in by_id["assemble"]["error"] and "next_call" not in by_id["assemble"]
    assert by_id["zzz_none"]["error_type"] == "NodeNotFoundError"
    assert by_id["zzz_none"]["error"].endswith("does not exist.")
    assert "next_call" not in by_id["zzz_none"]
    assert by_id["docs/readme.md"]["error_type"] == "NodeNotFoundError"
    assert "scope_boundary" in by_id["docs/readme.md"] or "not a node" not in by_id["docs/readme.md"]["error"]
    assert result["errors_count"] == 5 and result["complete"] is False
    assert sum(1 for item in result["results"] if item.get("ok") is False) == 5


def test_a_batch_without_failures_does_not_scan(built: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    mcp, _ = built

    def boom(*_a: Any, **_k: Any) -> Any:
        raise AssertionError("source was read")

    monkeypatch.setattr(SymbolReader, "scan", boom)
    result = call(mcp, "kg_get_node", {"node_ids": ["pkg/engine.py", "pkg/engine.py:Rotor"]})
    assert result["complete"] is True and result["count"] == 2


# -- what stays as it was -------------------------------------------------------------------------


@pytest.mark.parametrize("raw", ["pkg/missing.py", "pkg/zzz", "two words", "Rotor.", "a.py:", "zzz_none"])
def test_other_missing_ids_keep_their_error(built: Any, raw: str) -> None:
    mcp, _ = built
    result = call(mcp, "kg_get_node", {"node_id": raw})
    assert result["ok"] is False and result["error_type"] == "NodeNotFoundError"
    assert "not a node" not in result["error"] and "next_call" not in result


def test_a_non_python_file_and_an_ambiguous_id_keep_their_error(tmp_path: Path) -> None:
    write_tree(tmp_path, {"a/util.py": "def util():\n    pass\n", "b/util.py": "x = 1\n", "n.md": "t\n"})
    mcp, _ = server(tmp_path)
    call(mcp, "kg_sync_python_ast", {"root_dir": "."})
    ambiguous = call(mcp, "kg_get_node", {"node_id": "util.py"})
    assert ambiguous["error_type"] == "NodeNotFoundError" and "ambiguous" in ambiguous["error"]
    assert ambiguous["candidates"] == ["a/util.py", "b/util.py"]
    other = call(mcp, "kg_get_node", {"node_id": "n.md"})
    assert other["error_type"] == "NodeNotFoundError" and "not a node" not in other["error"]


def test_answers_for_existing_nodes_and_resolved_names_are_unchanged(built: Any) -> None:
    mcp, _ = built
    plain = call(mcp, "kg_get_node", {"node_id": "pkg/engine.py"})
    assert plain["ok"] is True and plain["id"] == "pkg/engine.py"
    cls = call(mcp, "kg_get_node", {"node_id": "pkg/engine.py:Rotor"})
    assert cls["ok"] is True and cls["id"] == "pkg/engine.py:Rotor"
    batch = call(mcp, "kg_get_node", {"node_ids": ["pkg/engine.py", "pkg/engine.py:Rotor"]})
    assert batch["complete"] is True and "errors_count" not in batch
    both = call(mcp, "kg_get_node", {"node_id": "pkg/engine.py", "node_ids": ["x"]})
    assert both["error_type"] == "GraphValidationError" and "Pass either" in both["error"]


# -- locks and source tools -----------------------------------------------------------------------


def test_the_files_are_read_after_the_graph_lock_is_released(
    built: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    mcp, ctx = built
    real = SymbolReader.scan
    held: list[bool] = []

    def watch(self: Any, *args: Any, **kwargs: Any) -> Any:
        held.append(ctx.graph.lock._is_owned())
        return real(self, *args, **kwargs)

    monkeypatch.setattr(SymbolReader, "scan", watch)
    call(mcp, "kg_get_node", {"node_id": "lonely_helper"})
    call(mcp, "kg_get_node", {"node_ids": ["lonely_helper", "SPEED"]})
    assert len(held) == 2 and not any(held)


def test_no_source_tools_never_reads_source_for_a_missing_node(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_tree(tmp_path, FILES)
    mcp, _ = server(tmp_path, source_tools=False)
    call(mcp, "kg_sync_python_ast", {"root_dir": "."})

    def boom(*_a: Any, **_k: Any) -> Any:
        raise AssertionError("source was read")

    monkeypatch.setattr(SymbolReader, "scan", boom)
    monkeypatch.setattr(Path, "read_bytes", boom)
    single = call(mcp, "kg_get_node", {"node_id": "lonely_helper"})
    assert single["error_type"] == "NodeNotFoundError" and single["error"].endswith("does not exist.")
    batch = call(mcp, "kg_get_node", {"node_ids": ["lonely_helper"]})
    assert batch["results"][0]["error"].endswith("does not exist.")
    assert batch["results"][0]["error_type"] == "NodeNotFoundError"
