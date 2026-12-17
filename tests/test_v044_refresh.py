"""v0.4.4-b: the refresh library (facts store, change check, refresh, guards, notice)."""

from __future__ import annotations

import os
import shutil
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

import pytest

from kg_mcp import refresh as refresh_module
from kg_mcp.ast_sync import apply_sync_scan, scan_python_project, sync_python_project
from kg_mcp.engine import LayeredKnowledgeGraph
from kg_mcp.refresh import MAX_NOTICE_FILES, FactsStore, GraphRefresher
from kg_mcp.storage import GraphStorage
from tests._v044_refresh_helpers import dump_graph, differences, objects_unchanged, object_snapshot

A = '"""Module a."""\nfrom pkg import b\n'
B = "class Base:\n    pass\n"
C = "from pkg.b import Base\nclass Child(Base):\n    pass\n"
FILES = {"pkg/__init__.py": "", "pkg/a.py": A, "pkg/b.py": B, "pkg/c.py": C, "tools/run.py": "import pkg.a\n"}


def _write(root: Path, files: dict[str, str]) -> None:
    for rel, text in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")


def _fresh_dump(root: Path, exclude: set[str] | None = None) -> dict[str, Any]:
    graph = LayeredKnowledgeGraph(strict_types=True)
    apply_sync_scan(graph, None, scan_python_project(root, exclude_dirs=exclude), prune=True, dry_run=False)
    return dump_graph(graph)


def _later() -> int:
    """A clock an hour ahead: files written by a test are never "just written" (racy)."""
    return time.time_ns() + 3_600_000_000_000


def _start(
    tmp_path: Path, files: dict[str, str] | None = None, *, exclude: set[str] | None = None, **kwargs: Any
) -> tuple[LayeredKnowledgeGraph, GraphStorage, GraphRefresher, Path]:
    root = tmp_path / "repo"
    _write(root, files or FILES)
    graph = LayeredKnowledgeGraph(strict_types=True)
    storage = GraphStorage(tmp_path / "g.json")
    sync_python_project(graph, storage, root, prune=True, exclude_dirs=exclude)
    kwargs.setdefault("clock", _later)
    refresher = GraphRefresher(graph, root, **kwargs)
    assert refresher.prepare(), refresher.describe()
    return graph, storage, refresher, root


def _same_as_fresh(graph: LayeredKnowledgeGraph, root: Path, exclude: set[str] | None = None) -> None:
    assert differences(dump_graph(graph), _fresh_dump(root, exclude)) == []


# ---------------------------------------------------------------- facts store and the check
def test_nothing_changed_costs_a_walk_and_touches_nothing(tmp_path: Path) -> None:
    graph, storage, refresher, root = _start(tmp_path)
    store = refresher.facts
    assert store is not None
    reads, revision, generation = store.reads, graph.revision, refresher.generation
    disk = storage.path.read_bytes()
    for _ in range(3):
        assert refresher.refresh() is False
    assert (store.reads, graph.revision, refresher.generation) == (reads, revision, generation)
    assert storage.path.read_bytes() == disk and refresher.describe() == "refresh: on"


def test_a_change_reads_only_the_changed_file_and_matches_a_fresh_build(tmp_path: Path) -> None:
    graph, _storage, refresher, root = _start(tmp_path)
    store = refresher.facts
    assert store is not None
    reads = store.reads
    (root / "pkg" / "c.py").write_text(C + "import pkg.a\n", encoding="utf-8")
    os.utime(root / "pkg" / "c.py", ns=(1, 2_000_000_000_000))  # not recent: no racy re-read
    assert refresher.refresh() is True
    assert store.reads == reads + 1 and refresher.generation == 1
    assert ("pkg/c.py", "pkg/a.py", "depends_on") in {(e.source, e.target, e.relation) for e in graph.list_edges()}
    _same_as_fresh(graph, root)


def test_switching_back_to_an_earlier_content_parses_nothing(tmp_path: Path) -> None:
    graph, _storage, refresher, root = _start(tmp_path)
    store = refresher.facts
    assert store is not None
    path = root / "pkg" / "a.py"
    path.write_text(A + "import tools.run\n", encoding="utf-8")
    refresher.refresh()
    parses = store.parses
    path.write_text(A, encoding="utf-8")
    refresher.refresh()
    path.write_text(A + "import tools.run\n", encoding="utf-8")
    refresher.refresh()
    assert store.parses == parses  # both contents were known
    assert store.hash_hits >= 2
    _same_as_fresh(graph, root)


def test_a_touch_without_a_new_content_changes_nothing(tmp_path: Path) -> None:
    graph, _storage, refresher, root = _start(tmp_path)
    store = refresher.facts
    assert store is not None
    parses, generation = store.parses, refresher.generation
    path = root / "pkg" / "a.py"
    stat = path.stat()
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 7_000_000_000))
    assert refresher.refresh() is False
    path.write_bytes(path.read_bytes())  # rewritten with the same bytes
    assert refresher.refresh() is False
    assert (store.parses, refresher.generation) == (parses, generation)


def test_old_versions_are_kept_in_bounded_number(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    _write(root, {f"m{i}.py": f"class C{i}:\n    pass\n" for i in range(8)})
    store = FactsStore(root.resolve(), set())
    walked = store.walk()
    for rel, (path, stamp) in walked.items():
        store.read(rel, path, stamp)
    for version in range(400):  # one file takes 400 different contents
        (root / "m0.py").write_text(f"class V{version}:\n    pass\n", encoding="utf-8")
        walked = store.walk()
        path, stamp = walked["m0.py"]
        store.read("m0.py", path, (stamp[0], stamp[1], stamp[2], version))  # distinct stamp each time
    assert len(store.by_hash) <= len(store.entries) + max(128, len(store.entries) // 4)
    assert store.parses == 8 + 400


def test_racy_files_are_compared_by_content(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    now = [10_000_000_000_000]
    graph, _storage, refresher, root = _start(tmp_path, clock=lambda: now[0])
    path = root / "pkg" / "b.py"

    written = now[0] - 10  # "written 10 ns ago", whatever is inside, for ever

    def same_stamp(abs_path: str) -> tuple[int, int, int, int]:
        size = os.stat(abs_path).st_size
        if abs_path.endswith("pkg/b.py"):
            return (written, size, written, 99)
        return (1, size, 1, hash(abs_path) & 0xFFFF)

    monkeypatch.setattr(refresh_module, "_stamp_of", same_stamp)
    path.write_text(B, encoding="utf-8")
    refresher.refresh()  # stamps now come from the patched function: everything reads once
    path.write_text("class Bass:\n    pass\n", encoding="utf-8")  # same size, same stamp
    assert len(B) == len("class Bass:\n    pass\n")
    assert refresher.refresh() is True
    assert "pkg/b.py:Bass" in {n.id for n in graph.list_nodes()}
    now[0] += 5_000_000_000  # five seconds later the stamp can be trusted
    assert refresher.refresh() is False
    path.write_text("class Bast:\n    pass\n", encoding="utf-8")
    assert refresher.refresh() is False  # same stamp, no longer racy: not looked at (the rule's price)
    assert "pkg/b.py:Bass" in {n.id for n in graph.list_nodes()}


def test_same_size_rewrite_with_restored_mtime_is_seen_through_ctime(tmp_path: Path) -> None:
    graph, _storage, refresher, root = _start(tmp_path)
    path = root / "pkg" / "b.py"
    old = path.stat()
    os.utime(path, ns=(old.st_atime_ns, 1_000_000_000))  # old enough to be trusted
    refresher.refresh()
    stat = path.stat()
    path.write_text("class Bxse:\n    pass\n", encoding="utf-8")
    assert path.stat().st_size == stat.st_size
    os.utime(path, ns=(stat.st_atime_ns, 1_000_000_000))
    assert refresher.refresh() is True
    assert "pkg/b.py:Bxse" in {n.id for n in graph.list_nodes()}


# ---------------------------------------------------------------- guards and state
def test_off_without_build_settings_and_with_a_reason(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    _write(root, FILES)
    graph = LayeredKnowledgeGraph(strict_types=True)
    sync_python_project(graph, None, root)  # no prune... still stored when nothing is left over
    graph.seal_ast_scan(None)
    refresher = GraphRefresher(graph, root)
    assert refresher.refresh() is False and not refresher.enabled
    assert refresher.describe().startswith("refresh: off, the graph file has no build settings")
    assert refresher.reason is not None and refresher.notice() == {}


@pytest.mark.parametrize("what", ["empty", "other", "sub", "parent"])
def test_wrong_folders_never_change_the_graph(tmp_path: Path, what: str) -> None:
    graph, _storage, _refresher, root = _start(tmp_path)
    before = dump_graph(graph)
    if what == "empty":
        other = tmp_path / "empty"
        other.mkdir()
    elif what == "other":
        other = tmp_path / "other"
        _write(other, {"zzz/__init__.py": "", "zzz/q.py": "class Q:\n    pass\n"})
    elif what == "sub":
        other = root / "pkg"
    else:
        other = tmp_path
    refresher = GraphRefresher(graph, other)
    assert refresher.refresh() is False
    assert not refresher.enabled and refresher.describe().startswith("refresh: off")
    assert dump_graph(graph) == before and graph.revision == graph.revision


def test_a_graph_without_ast_files_and_a_missing_folder_stay_off(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    _write(root, FILES)
    graph = LayeredKnowledgeGraph(strict_types=True)
    graph.add_node("note", "requirement", "manual only")
    graph.seal_ast_scan({"exclude_dirs": [], "include_type_checking": False, "record_cycle_fallbacks": True})
    refresher = GraphRefresher(graph, root)
    assert refresher.prepare() is False and "no AST-managed file nodes" in refresher.describe()
    assert {n.id for n in graph.list_nodes()} == {"note"}
    gone = GraphRefresher(graph, tmp_path / "nowhere")
    assert gone.prepare() is False and "does not exist" in gone.describe()


def test_half_of_the_graph_files_must_exist_at_start(tmp_path: Path) -> None:
    files = {f"m{i}.py": f"class C{i}:\n    pass\n" for i in range(10)}
    root = tmp_path / "repo"
    _write(root, files)
    graph = LayeredKnowledgeGraph(strict_types=True)
    sync_python_project(graph, GraphStorage(tmp_path / "g.json"), root, prune=True)
    for i in range(5, 10):  # exactly half left: still fine
        (root / f"m{i}.py").unlink()
    assert GraphRefresher(graph.clone(), root).prepare() is True
    (root / "m4.py").unlink()  # fewer than half
    refresher = GraphRefresher(graph, root)
    assert refresher.prepare() is False and "only 4 of 10 graph files" in refresher.describe()


def test_too_many_files_keep_refresh_off(tmp_path: Path) -> None:
    graph, _s, _r, root = _start(tmp_path)
    refresher = GraphRefresher(graph, root, max_files=3)
    assert refresher.prepare() is False and "more than 3 Python files" in refresher.describe()
    graph, _s, refresher, root = _start(tmp_path / "second", max_files=6)
    _write(root, {f"extra{i}.py": "" for i in range(3)})
    assert refresher.refresh() is False and not refresher.enabled
    assert "more than 6 Python files" in refresher.describe()


def test_bare_class_ids_that_a_sync_would_migrate_keep_refresh_off(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    _write(root, FILES)
    graph = LayeredKnowledgeGraph(strict_types=False)
    graph.add_node("Base", "class", "manual bare class")
    graph.add_node("pkg/b.py", "file", "")
    graph.add_edge("Base", "pkg/b.py", "part_of")
    sync_python_project(graph, None, root, prune=True, migrate_legacy_class_ids=False)
    graph.seal_ast_scan({"exclude_dirs": [], "include_type_checking": False, "record_cycle_fallbacks": True})
    refresher = GraphRefresher(graph, root)
    assert refresher.prepare() is False and "bare class IDs" in refresher.describe()
    assert "Base" in {n.id for n in graph.list_nodes()}
    # The same condition can arise later: a manual bare class appears, then a file changes.
    graph, _s, refresher, root = _start(tmp_path / "later")
    graph.add_node("Child", "class", "manual")
    graph.add_edge("Child", "pkg/c.py", "part_of")
    graph.seal_ast_scan(graph.ast_scan)  # a manual change to a non-AST node keeps the settings
    (root / "pkg" / "a.py").write_text(A + "import tools.run\n", encoding="utf-8")
    assert refresher.refresh() is False and not refresher.enabled and "bare class IDs" in refresher.describe()
    assert ("pkg/a.py", "tools/run.py", "depends_on") not in {(e.source, e.target, e.relation) for e in graph.list_edges()}


def test_excluded_folders_stay_out_and_stored_settings_are_used(tmp_path: Path) -> None:
    files = {**FILES, "scratch/s.py": "import pkg.a\n"}
    graph, _s, refresher, root = _start(tmp_path, files, exclude={"scratch"})
    assert "scratch/s.py" not in {n.id for n in graph.list_nodes()}
    _write(root, {"scratch/t.py": "class T:\n    pass\n", "pkg/d.py": "class D:\n    pass\n"})
    assert refresher.refresh() is True
    assert {n.id for n in graph.list_nodes()} >= {"pkg/d.py"}
    assert not {n.id for n in graph.list_nodes() if n.id.startswith("scratch")}
    _same_as_fresh(graph, root, {"scratch"})


def test_most_files_missing_keeps_the_last_state_and_says_so(tmp_path: Path) -> None:
    files = {f"m{i}.py": f"class C{i}:\n    pass\n" for i in range(10)}
    graph, _s, refresher, root = _start(tmp_path, files)
    before = dump_graph(graph)
    hidden = tmp_path / "hidden"
    shutil.move(str(root), str(hidden))
    root.mkdir()
    (root / "m0.py").write_text("class C0:\n    pass\n", encoding="utf-8")
    assert refresher.refresh() is False and refresher.enabled
    assert refresher.notice() == {"*": "most source files are missing"}
    assert dump_graph(graph) == before
    shutil.rmtree(root)
    shutil.move(str(hidden), str(root))
    (root / "m1.py").write_text("class C1:\n    pass\nclass Extra:\n    pass\n", encoding="utf-8")
    assert refresher.refresh() is True and refresher.notice() == {}
    assert "m1.py:Extra" in {n.id for n in graph.list_nodes()}
    _same_as_fresh(graph, root)


def test_disable_and_describe(tmp_path: Path) -> None:
    graph, _s, refresher, root = _start(tmp_path)
    assert refresher.describe() == "refresh: on" and refresher.reason is None
    refresher.disable("the server is writable")
    assert refresher.describe() == "refresh: off, the server is writable"
    (root / "pkg" / "x.py").write_text("", encoding="utf-8")
    assert refresher.refresh() is False and "pkg/x.py" not in {n.id for n in graph.list_nodes()}


# ---------------------------------------------------------------- broken and odd files
def test_a_broken_file_keeps_its_last_facts_and_is_named_until_fixed(tmp_path: Path) -> None:
    graph, _s, refresher, root = _start(tmp_path)
    path = root / "pkg" / "b.py"
    path.write_text(B + "\ndef broken(:\n", encoding="utf-8")
    (root / "pkg" / "d.py").write_text("from pkg.b import Base\nclass Other(Base):\n    pass\n", encoding="utf-8")
    assert refresher.refresh() is True
    assert refresher.notice() == {"pkg/b.py": "syntax error, line 4"}
    assert ("pkg/d.py:Other", "pkg/b.py:Base", "inherits_from") in {(e.source, e.target, e.relation) for e in graph.list_edges()}
    assert refresher.refresh() is False and refresher.notice() == {"pkg/b.py": "syntax error, line 4"}
    path.write_text(B, encoding="utf-8")
    assert refresher.refresh() is False and refresher.notice() == {}  # the graph never changed
    _same_as_fresh(graph, root)


def test_the_notice_is_capped_and_uses_fixed_words(tmp_path: Path) -> None:
    graph, _s, refresher, root = _start(tmp_path)
    for i in range(13):
        _write(root, {f"pkg/ok{i}.py": "x = 1\n"})
    refresher.refresh()
    for i in range(13):
        (root / f"pkg/ok{i}.py").write_text("def f(:\n", encoding="utf-8")
    refresher.refresh()
    notice = refresher.notice()
    assert len([k for k in notice if k != "more"]) == MAX_NOTICE_FILES and notice["more"] == 3
    assert set(notice.values()) <= {"syntax error, line 1", 3}
    assert str(tmp_path) not in repr(notice)
    assert list(notice)[:10] == sorted(list(notice)[:10])


def test_files_broken_at_start_are_silent_unless_they_are_in_the_graph(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    _write(root, FILES)
    (root / "never.py").write_bytes(b"\xef\xbb\xbfx = 1\n")  # BOM: never parses in a scan
    graph = LayeredKnowledgeGraph(strict_types=True)
    storage = GraphStorage(tmp_path / "g.json")
    sync_python_project(graph, storage, root, prune=True)
    # A file that was good when the graph was built and is broken now: named at once.
    (root / "pkg" / "c.py").write_text("def f(:\n", encoding="utf-8")
    refresher = GraphRefresher(graph, root)
    assert refresher.prepare()
    assert refresher.notice() == {"pkg/c.py": "syntax error, line 1"}
    (root / "never.py").write_text("x = 2\n", encoding="utf-8")
    refresher.refresh()
    (root / "never.py").write_bytes(b"\xef\xbb\xbfx = 3\n")  # newly broken after the start: named
    refresher.refresh()
    assert set(refresher.notice()) == {"pkg/c.py", "never.py"}


def test_odd_files_follow_the_scans_rules(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    graph, _s, refresher, root = _start(tmp_path)
    odd = {
        "latin.py": b"# -*- coding: latin-1 -*-\nx = '\xe9'\n",
        "nul.py": b"x = 1\x00\n",
        "crlf.py": b"class Crlf:\r\n    pass\r\n",
        "big.py": b"x = 1\n" * 20,
    }
    for name, data in odd.items():
        (root / name).write_bytes(data)
    monkeypatch.setattr(refresh_module, "MAX_SOURCE_FILE_BYTES", 100)
    assert refresher.refresh() is True
    assert refresher.notice() == {
        "big.py": "file too large",
        "latin.py": "cannot be read",
        "nul.py": "syntax error",
    }
    assert "crlf.py:Crlf" in {n.id for n in graph.list_nodes()}
    assert not {n.id for n in graph.list_nodes()} & {"latin.py", "nul.py", "big.py"}
    (root / "big.py").write_bytes(b"x = 2\n")
    refresher.refresh()
    assert "big.py" in {n.id for n in graph.list_nodes()} and "big.py" not in refresher.notice()
    monkeypatch.undo()


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads everything")
def test_an_unreadable_file_keeps_its_facts_until_it_can_be_read(tmp_path: Path) -> None:
    graph, _s, refresher, root = _start(tmp_path)
    path = root / "pkg" / "c.py"
    path.chmod(0)
    try:
        assert refresher.refresh() is False  # the facts it had still stand
        assert refresher.notice() == {"pkg/c.py": "cannot be read"}
        assert "pkg/c.py:Child" in {n.id for n in graph.list_nodes()}
    finally:
        path.chmod(0o644)
    refresher.refresh()
    assert refresher.notice() == {}
    _same_as_fresh(graph, root)


def test_a_file_that_vanishes_between_the_walk_and_the_read(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    graph, _s, refresher, root = _start(tmp_path)
    target = root / "pkg" / "a.py"
    target.write_text(A + "# changed\n", encoding="utf-8")
    original = refresh_module._stamp_of

    def stamp_then_delete(path: str) -> tuple[int, int, int, int]:
        stamp = original(path)
        if path.endswith("pkg/a.py") and target.exists():
            target.unlink()
        return stamp

    monkeypatch.setattr(refresh_module, "_stamp_of", stamp_then_delete)
    (root / "pkg" / "new.py").write_text("class New:\n    pass\n", encoding="utf-8")
    refresher.refresh()
    assert refresher.notice() == {"pkg/a.py": "cannot be read"}
    monkeypatch.undo()
    refresher.refresh()  # the second look heals
    assert refresher.notice() == {} and "pkg/a.py" not in {n.id for n in graph.list_nodes()}
    _same_as_fresh(graph, root)


def test_links_are_checked_when_a_file_changes(tmp_path: Path) -> None:
    graph, _s, refresher, root = _start(tmp_path)
    outside = tmp_path / "outside.py"
    outside.write_text("class OutsideSecret:\n    pass\n", encoding="utf-8")
    victim = root / "pkg" / "b.py"
    victim.unlink()
    os.symlink(outside, victim)  # swapped for a link out of the tree
    assert refresher.refresh() is True
    ids = {n.id for n in graph.list_nodes()}
    assert "pkg/b.py" not in ids and not any("OutsideSecret" in i for i in ids)
    assert refresher.notice() == {}
    victim.unlink()  # back to a file
    victim.write_text(B, encoding="utf-8")
    refresher.refresh()
    inner = root / "alias.py"
    os.symlink(root / "pkg" / "c.py", inner)  # a link inside the tree is a second file
    refresher.refresh()
    assert "alias.py" in {n.id for n in graph.list_nodes()}
    _same_as_fresh(graph, root)


# ---------------------------------------------------------------- swapping
def test_a_change_made_by_someone_else_is_not_overwritten(tmp_path: Path) -> None:
    graph, _s, refresher, root = _start(tmp_path)
    fired = []

    class Gate:
        def __enter__(self) -> None:
            if not fired:  # somebody writes to the graph between the read and the swap
                fired.append(1)
                graph.add_node("REQ-1", "requirement", "added while refreshing")

        def __exit__(self, *exc: object) -> None:
            return None

    refresher._gate = Gate
    (root / "pkg" / "c.py").write_text(C + "import tools.run\n", encoding="utf-8")
    assert refresher.refresh() is True
    ids = {n.id for n in graph.list_nodes()}
    assert "REQ-1" in ids  # kept
    assert ("pkg/c.py", "tools/run.py", "depends_on") in {(e.source, e.target, e.relation) for e in graph.list_edges()}
    assert refresher.generation == 1


def test_a_graph_that_keeps_changing_is_retried_at_the_next_call(tmp_path: Path) -> None:
    graph, _s, refresher, root = _start(tmp_path)
    counter = [0]

    class Gate:
        def __enter__(self) -> None:
            counter[0] += 1
            graph.add_node(f"N{counter[0]}", "requirement", "x")

        def __exit__(self, *exc: object) -> None:
            return None

    refresher._gate = Gate
    (root / "pkg" / "c.py").write_text(C + "import tools.run\n", encoding="utf-8")
    assert refresher.refresh() is False and counter[0] == refresh_module.MAX_SWAP_ATTEMPTS
    assert ("pkg/c.py", "tools/run.py", "depends_on") not in {(e.source, e.target, e.relation) for e in graph.list_edges()}
    refresher._gate = lambda: __import__("contextlib").nullcontext()
    assert refresher.refresh() is True  # nothing changed on disk, but the graph is behind
    assert ("pkg/c.py", "tools/run.py", "depends_on") in {(e.source, e.target, e.relation) for e in graph.list_edges()}
    assert refresher.refresh() is False


def test_an_empty_difference_swaps_nothing(tmp_path: Path) -> None:
    graph, _s, refresher, root = _start(tmp_path)
    revision = graph.revision
    (root / "pkg" / "a.py").write_text(A + "from pkg import b\n", encoding="utf-8")  # same import again
    assert refresher.refresh() is False
    assert graph.revision == revision and refresher.generation == 0
    assert refresher.refresh() is False


def test_the_old_generation_is_not_edited_in_place(tmp_path: Path) -> None:
    graph, _s, refresher, root = _start(tmp_path)
    snapshot = object_snapshot(graph)
    (root / "pkg" / "c.py").write_text(C + "import tools.run\nclass Extra(Child):\n    pass\n", encoding="utf-8")
    (root / "pkg" / "d.py").write_text("x = 1\n", encoding="utf-8")
    (root / "tools" / "run.py").unlink()
    assert refresher.refresh() is True
    assert objects_unchanged(snapshot) == []


# ---------------------------------------------------------------- descriptions and manual content
def test_hand_written_descriptions_come_back_with_their_node(tmp_path: Path) -> None:
    graph, _s, refresher, root = _start(tmp_path)
    graph.update_node("pkg/c.py", description="Hand-written text about c")
    graph.update_node("pkg/c.py:Child", description="Hand-written about Child")
    graph.update_node("pkg/b.py", description="Hand-written about b")
    graph.seal_ast_scan(graph.ast_scan)
    saved = (root / "pkg" / "c.py").read_text(encoding="utf-8")
    (root / "pkg" / "c.py").unlink()
    assert refresher.refresh() is True
    assert not {"pkg/c.py", "pkg/c.py:Child"} & {n.id for n in graph.list_nodes()}
    (root / "pkg" / "c.py").write_text(saved, encoding="utf-8")
    refresher.refresh()
    assert graph.get_node("pkg/c.py").description == "Hand-written text about c"
    assert graph.get_node("pkg/c.py:Child").description == "Hand-written about Child"
    assert graph.get_node("pkg/b.py").description == "Hand-written about b"
    # A description the scan itself wrote comes from the docstring again, as in a fresh build.
    (root / "pkg" / "a.py").write_text('"""New first line."""\n' + A, encoding="utf-8")
    refresher.refresh()
    assert graph.get_node("pkg/a.py").description == "Module a."  # sticky
    (root / "pkg" / "a.py").unlink()
    refresher.refresh()
    (root / "pkg" / "a.py").write_text('"""Third line."""\n' + A, encoding="utf-8")
    refresher.refresh()
    assert graph.get_node("pkg/a.py").description == "Third line."


def test_parked_descriptions_are_bounded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(refresh_module, "MAX_PARKED_DESCRIPTIONS", 3)
    files = {f"m{i}.py": "x = 1\n" for i in range(8)}
    graph, _s, refresher, root = _start(tmp_path, files)
    for i in range(8):
        graph.update_node(f"m{i}.py", description=f"hand {i}")
    graph.seal_ast_scan(graph.ast_scan)
    for i in range(6):
        (root / f"m{i}.py").unlink()
    refresher.refresh()
    assert len(refresher._parked) == 3


def test_manual_nodes_edges_tombstones_and_dormant_edges_survive(tmp_path: Path) -> None:
    graph, _s, refresher, root = _start(tmp_path)
    graph.add_node("REQ-1", "requirement", "manual")
    graph.add_edge("pkg/c.py:Child", "REQ-1", "implements")
    graph.add_edge("pkg/a.py", "pkg/c.py", "related_to")
    graph.seal_ast_scan(graph.ast_scan)
    (root / "pkg" / "c.py").write_text("class Renamed:\n    pass\n", encoding="utf-8")
    assert refresher.refresh() is True
    assert graph.get_node("pkg/c.py:Child").metadata["status"] == "missing_on_disk"
    assert ("pkg/c.py:Child", "REQ-1", "implements") in {(e.source, e.target, e.relation) for e in graph.list_edges()}
    (root / "pkg" / "c.py").write_text(C, encoding="utf-8")
    refresher.refresh()
    assert "status" not in graph.get_node("pkg/c.py:Child").metadata
    assert ("pkg/a.py", "pkg/c.py", "related_to") in {(e.source, e.target, e.relation) for e in graph.list_edges()}
    _same_as_fresh_with_manual = dump_graph(graph)
    assert "REQ-1" in _same_as_fresh_with_manual["nodes"]


# ---------------------------------------------------------------- start with another cycle choice
def _cycle_files() -> list[dict[str, str]]:
    # b -> c -> a first; then a -> b closes the cycle. A sync refuses the new edge (a -> b); a fresh
    # build adds edges in sorted order and refuses c -> a instead.
    base = {"p/__init__.py": "", "p/a.py": "x = 1\n", "p/b.py": "import p.c\n", "p/c.py": "import p.a\n"}
    return [base, {**base, "p/a.py": "import p.b\n"}]


def test_a_graph_that_differs_only_in_the_cycle_choice_stays_until_a_real_change(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    graph = LayeredKnowledgeGraph(strict_types=True)
    storage = GraphStorage(tmp_path / "g.json")
    first, second = _cycle_files()
    _write(root, first)
    sync_python_project(graph, storage, root, prune=True)
    _write(root, second)
    sync_python_project(graph, storage, root, prune=True)
    loaded = dump_graph(graph)
    assert loaded["edges"] != _fresh_dump(root)["edges"], "history decides here: sync and fresh build differ"
    reloaded = LayeredKnowledgeGraph(strict_types=True)
    storage.load(reloaded)
    refresher = GraphRefresher(reloaded, root, clock=_later)
    assert refresher.prepare() is True
    assert refresher.accepted_loaded_resolution is True and refresher.generation == 0
    assert dump_graph(reloaded) == loaded  # an unchanged tree changes no answer
    assert refresher.refresh() is False
    with (root / "p" / "c.py").open("a", encoding="utf-8") as handle:
        handle.write("# a comment is no real change\n")
    assert refresher.refresh() is False and dump_graph(reloaded) == loaded
    (root / "p" / "x.py").write_text("import p.a\n", encoding="utf-8")  # a real change
    assert refresher.refresh() is True
    _same_as_fresh(reloaded, root)


def test_a_loaded_graph_that_is_stale_is_brought_up_to_date_at_start(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    _write(root, FILES)
    graph = LayeredKnowledgeGraph(strict_types=True)
    storage = GraphStorage(tmp_path / "g.json")
    sync_python_project(graph, storage, root, prune=True)
    (root / "pkg" / "c.py").write_text(C + "import tools.run\n", encoding="utf-8")  # server was down
    reloaded = LayeredKnowledgeGraph(strict_types=True)
    storage.load(reloaded)
    refresher = GraphRefresher(reloaded, root)
    assert refresher.prepare() is True and refresher.generation == 1
    assert refresher.accepted_loaded_resolution is False
    _same_as_fresh(reloaded, root)


def test_the_fingerprint_is_resealed_after_a_refresh(tmp_path: Path) -> None:
    graph, storage, refresher, root = _start(tmp_path)
    (root / "pkg" / "c.py").write_text(C + "import tools.run\n", encoding="utf-8")
    assert refresher.refresh() is True
    assert graph.current_ast_scan() == refresher._settings
    assert isinstance(OrderedDict(), OrderedDict)


# ---------------------------------------------------------------- locks and threads
def test_heavy_work_runs_without_the_graph_lock_and_the_swap_holds_it_briefly(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import threading

    graph, _s, refresher, root = _start(tmp_path)
    held_in: list[str] = []

    def watch(name: str, original: Any) -> Any:
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            if graph.lock._is_owned():
                held_in.append(name)
            return original(*args, **kwargs)

        return wrapper

    monkeypatch.setattr(refresh_module, "link_project", watch("link", refresh_module.link_project))
    monkeypatch.setattr(refresh_module.ast_sync, "_compute_sync_diff", watch("diff", refresh_module.ast_sync._compute_sync_diff))
    monkeypatch.setattr(refresh_module.FactsStore, "read", watch("read", refresh_module.FactsStore.read))
    monkeypatch.setattr(refresh_module, "split_acyclic_edges", watch("cycles", refresh_module.split_acyclic_edges))
    (root / "pkg" / "c.py").write_text(C + "import tools.run\n", encoding="utf-8")
    assert refresher.refresh() is True
    assert held_in == []

    # Another thread can use the graph while the refresh is reading and linking.
    entered, release, done = threading.Event(), threading.Event(), threading.Event()
    original_link = refresh_module.link_project

    def slow_link(*args: Any, **kwargs: Any) -> Any:
        entered.set()
        assert release.wait(10)
        return original_link(*args, **kwargs)

    monkeypatch.setattr(refresh_module, "link_project", slow_link)
    (root / "pkg" / "c.py").write_text(C, encoding="utf-8")
    worker = threading.Thread(target=lambda: (refresher.refresh(), done.set()))
    worker.start()
    assert entered.wait(10)
    with graph.lock:  # would block if the refresh held it while linking
        graph.add_node("REQ-9", "requirement", "added during the refresh")
    release.set()
    worker.join(10)
    assert done.is_set() and "REQ-9" in {n.id for n in graph.list_nodes()}
    assert ("pkg/c.py", "tools/run.py", "depends_on") not in {(e.source, e.target, e.relation) for e in graph.list_edges()}


def test_parallel_calls_share_one_refresh(tmp_path: Path) -> None:
    import threading

    graph, _s, refresher, root = _start(tmp_path)
    (root / "pkg" / "c.py").write_text(C + "import tools.run\n", encoding="utf-8")
    results: list[bool] = []
    barrier = threading.Barrier(6)

    def call() -> None:
        barrier.wait()
        results.append(refresher.refresh())

    threads = [threading.Thread(target=call) for _ in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(30)
    assert sorted(results) == [False] * 5 + [True] and refresher.generation == 1
    _same_as_fresh(graph, root)


# ---------------------------------------------------------------- refresh that stops later
def test_a_refresh_that_stops_after_running_says_so_in_every_notice(tmp_path: Path) -> None:
    graph, _s, refresher, root = _start(tmp_path, max_files=6)
    assert refresher.notice() == {}
    _write(root, {f"extra{i}.py": "" for i in range(3)})
    assert refresher.refresh() is False and not refresher.enabled
    assert refresher.notice() == {"*": "refresh stopped: more than 6 Python files"}
    assert refresher.refresh() is False and refresher.notice()["*"].startswith("refresh stopped")
    # A reason found at start stays silent.
    other = GraphRefresher(graph, tmp_path / "nowhere")
    assert other.prepare() is False and other.notice() == {}


def test_an_internal_error_stops_refresh_loudly(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    graph, _s, refresher, root = _start(tmp_path)

    def boom(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("boom")

    monkeypatch.setattr(refresh_module, "link_project", boom)
    (root / "pkg" / "c.py").write_text(C + "import tools.run\n", encoding="utf-8")
    assert refresher.refresh() is False
    assert refresher.notice() == {"*": "refresh stopped: internal error (RuntimeError)"}


def test_changed_settings_stop_refresh_loudly(tmp_path: Path) -> None:
    graph, _s, refresher, root = _start(tmp_path)
    graph.seal_ast_scan({"exclude_dirs": ["x"], "include_type_checking": False, "record_cycle_fallbacks": True})
    (root / "pkg" / "c.py").write_text(C + "import tools.run\n", encoding="utf-8")
    assert refresher.refresh() is False
    assert refresher.notice() == {"*": "refresh stopped: the build settings of the graph changed"}


def test_a_swap_that_never_succeeds_is_named_and_retried(tmp_path: Path) -> None:
    import contextlib

    graph, _s, refresher, root = _start(tmp_path)
    counter = [0]

    class Gate:
        def __enter__(self) -> None:
            counter[0] += 1
            graph.add_node(f"N{counter[0]}", "requirement", "x")

        def __exit__(self, *exc: object) -> None:
            return None

    refresher._gate = Gate
    (root / "pkg" / "c.py").write_text(C + "import tools.run\n", encoding="utf-8")
    assert refresher.refresh() is False
    assert refresher.enabled and refresher.notice() == {"*": "refresh is behind: the graph kept changing"}
    refresher._gate = contextlib.nullcontext
    assert refresher.refresh() is True and refresher.notice() == {}
