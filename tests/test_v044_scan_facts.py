"""v0.4.4-a: reading one file into facts and linking all facts (the scan uses both)."""

from __future__ import annotations

from pathlib import Path

import pytest

from kg_mcp import ast_sync
from kg_mcp.ast_sync import (
    FileFacts,
    FileOutcome,
    build_package_hierarchy,
    link_project,
    parse_source_facts,
    read_failure_warning,
    read_outcome,
    scan_python_project,
    walk_python_files,
)


def _write(root: Path, files: dict[str, str | bytes]) -> None:
    for rel, content in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, bytes):
            path.write_bytes(content)
        else:
            path.write_text(content, encoding="utf-8")


_PROJECT: dict[str, str | bytes] = {
    "app/__init__.py": '"""App package."""\n',
    "app/core.py": '"""Core."""\nfrom app.util import Helper\nclass Engine(Helper):\n    """Runs."""\n',
    "app/util.py": "class Helper:\n    pass\nclass Helper:\n    pass\n",
    "app/broken.py": "def f(:\n",
    "app/latin.py": b"x = '\xe9'\n",
    "tools/run.py": "import app.core\nfrom app import core\n",
}


def test_facts_of_equal_content_are_equal_and_hold_no_path() -> None:
    data = b'"""Doc line."""\nfrom . import sib\nimport os\nclass A(sib.B, Generic[T]):\n    """Adoc."""\n'
    first = parse_source_facts(data, "a.py")
    second = parse_source_facts(data, "very/deep/dir/z.py")
    assert first == second
    assert first.doc == "Doc line."
    assert first.classes[0].bases == (("sib", "B"), ("Generic",))
    assert "a.py" not in repr(first) and "deep" not in repr(second)


def test_fallback_descriptions_are_added_where_the_path_is_known(tmp_path: Path) -> None:
    _write(tmp_path, {"one.py": "", "two/inner.py": "", "two/__init__.py": ""})
    scan = scan_python_project(tmp_path)
    descriptions = {n["node_id"]: n["description"] for n in scan.nodes}
    assert descriptions["one.py"] == "Python module one.py"
    assert descriptions["two/inner.py"] == "Python module two/inner.py"
    assert parse_source_facts(b"", "one.py") == parse_source_facts(b"", "two/inner.py")


def test_scan_is_reading_every_file_then_linking(tmp_path: Path) -> None:
    _write(tmp_path, _PROJECT)
    scanned = scan_python_project(tmp_path)
    rels = [rel for _abs, rel in ast_sync._discover_python_files(tmp_path, set(ast_sync.DEFAULT_EXCLUDE_DIRS))]
    outcomes = {rel: read_outcome(tmp_path / rel, rel) for rel in rels}
    linked = link_project(rels, outcomes)
    assert (linked.nodes, linked.edges, linked.warnings, linked.failed_files) == (
        scanned.nodes,
        scanned.edges,
        scanned.warnings,
        scanned.failed_files,
    )
    assert linked.files_scanned == scanned.files_scanned == len(rels)
    # Reusing the hierarchy of the same file set changes nothing.
    again = link_project(rels, outcomes, hierarchy=build_package_hierarchy(rels))
    assert (again.nodes, again.edges, again.warnings) == (scanned.nodes, scanned.edges, scanned.warnings)


def test_failures_are_warnings_in_file_order_and_keep_the_stock_text(tmp_path: Path) -> None:
    _write(tmp_path, _PROJECT)
    scan = scan_python_project(tmp_path)
    assert scan.failed_files == ["app/broken.py", "app/latin.py"]
    by_kind = {w["kind"]: w for w in scan.warnings}
    assert by_kind["syntax_error"]["message"] == "invalid syntax (broken.py, line 1)"
    assert by_kind["syntax_error"]["line"] == 1
    assert "codec can't decode byte 0xe9" in by_kind["read_error"]["message"]
    assert [w["file"] for w in scan.warnings] == ["app/broken.py", "app/latin.py"]
    assert scan.stale_files == []


def test_too_large_unreadable_and_resource_failures(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _write(tmp_path, {"big.py": "x = 1\n" * 10, "gone.py": ""})
    monkeypatch.setattr(ast_sync, "MAX_SOURCE_FILE_BYTES", 20)
    too_large = read_outcome(tmp_path / "big.py", "big.py")
    assert too_large.facts is None and too_large.warning is not None
    assert too_large.warning["kind"] == "file_too_large" and too_large.warning["size_bytes"] == 60
    missing = read_outcome(tmp_path / "nope.py", "nope.py")
    assert missing.warning is not None and missing.warning["kind"] == "read_error"
    assert read_failure_warning("x.py", RecursionError("deep"))["kind"] == "parse_resource_error"
    assert read_failure_warning("x.py", MemoryError())["kind"] == "parse_resource_error"
    nul = read_outcome(tmp_path / "gone.py", "gone.py")
    assert nul.facts is not None


def test_deep_import_extraction_and_base_errors_stay_warnings(tmp_path: Path) -> None:
    _write(tmp_path, {"deep.py": "class Z(" + "a." * 3000 + "b):\n    pass\n"})
    scan = scan_python_project(tmp_path)
    assert scan.failed_files == ["deep.py"]
    if [w["kind"] for w in scan.warnings] == ["parse_resource_error"]:
        return  # older Pythons (3.11) already give up in ast.parse: also one warning, no crash
    assert [w["kind"] for w in scan.warnings] == ["analysis_error"]
    assert "Class base resolution failed for Z (RecursionError" in scan.warnings[0]["message"]
    assert {n["node_id"] for n in scan.nodes} >= {"deep.py", "deep.py:Z"}


def test_stale_facts_take_part_in_linking_but_are_not_failures(tmp_path: Path) -> None:
    _write(tmp_path, {"a.py": "class A:\n    pass\n", "b.py": "from a import A\nclass B(A):\n    pass\n"})
    good = {rel: read_outcome(tmp_path / rel, rel) for rel in ("a.py", "b.py")}
    stale_a = FileOutcome(good["a.py"].facts, {"kind": "syntax_error", "file": "a.py"}, stale=True)
    linked = link_project(["a.py", "b.py"], {"a.py": stale_a, "b.py": good["b.py"]})
    assert linked.stale_files == ["a.py"] and linked.failed_files == []
    assert any(e["relation"] == "inherits_from" for e in linked.edges)
    never_valid = FileOutcome(None, {"kind": "syntax_error", "file": "a.py"})
    linked = link_project(["a.py", "b.py"], {"a.py": never_valid, "b.py": good["b.py"]})
    assert linked.failed_files == ["a.py"] and linked.stale_files == []
    assert not any(e["relation"] == "inherits_from" for e in linked.edges)


def test_walk_applies_the_exclusion_rules(tmp_path: Path) -> None:
    _write(
        tmp_path,
        {
            "keep.py": "",
            "pkg/m.py": "",
            "build/gen.py": "",
            "pkg/build/real.py": "",
            "dist/d.py": "",
            ".venv/v.py": "",
            "x.egg-info/e.py": "",
            "skipme/s.py": "",
            "notes.txt": "",
        },
    )
    default = [rel for _abs, rel in walk_python_files(str(tmp_path), set(ast_sync.DEFAULT_EXCLUDE_DIRS))]
    assert default == ["keep.py", "pkg/m.py", "pkg/build/real.py", "skipme/s.py"]
    extra = {*ast_sync.DEFAULT_EXCLUDE_DIRS, "skipme"}
    assert "skipme/s.py" not in [rel for _abs, rel in walk_python_files(str(tmp_path), extra)]


def test_scan_records_how_it_was_made(tmp_path: Path) -> None:
    _write(tmp_path, {"a.py": ""})
    assert scan_python_project(tmp_path).settings == {"exclude_dirs": [], "include_type_checking": False}
    scan = scan_python_project(tmp_path, exclude_dirs={"zz", "aa"}, include_type_checking=True)
    assert scan.settings == {"exclude_dirs": ["aa", "zz"], "include_type_checking": True}
    assert isinstance(parse_source_facts(b"", "a.py"), FileFacts)
