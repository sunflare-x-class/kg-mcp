"""Keep the in-memory graph equal to the Python files on disk (library of v0.4.4; nothing uses it yet).

``GraphRefresher`` turns the AST layer of a loaded graph into what a fresh build of the source
folder would give, in memory only (nothing is written to disk), and does so again whenever the
files change. The build settings come from the graph file (``ast_scan``, see ``ast_sync``).

How it works
------------
* ``FactsStore`` remembers, per file, its stamp ``(mtime_ns, size, ctime_ns, inode)`` and the small
  ``FileFacts`` of its content, and the facts of recent contents by content hash, so that
  switching back to an old version parses nothing. Its size is bounded.
* ``GraphRefresher.refresh`` walks the folder with the scan's own rules, compares stamps (a file
  written less than two seconds before it was read is compared by content), reads only what
  changed, links all facts again and applies the difference to a shallow copy of the graph.
* Heavy work (reading, linking, diffing) holds no graph lock. The graph is copied under
  ``graph.lock``; the finished copy is swapped in with one short step under the lock, and only
  if nobody changed the graph in between (``graph.revision``); else it starts again.

Locking rules for callers
-------------------------
* ``GraphRefresher.lock`` serialises ``prepare`` and ``refresh`` (parallel callers share one
  refresh: the second finds nothing to do). Order of locks: refresh lock, then the reader gate,
  then ``graph.lock``. Never take the refresh lock while holding either of the others.
* The swap runs inside ``with gate():`` (default: no gate) and then ``with graph.lock:``. A caller
  that must not see two graph generations in one answer passes a gate that waits for readers.
* ``generation`` counts swaps. ``notice`` and the properties are plain reads, safe at any time.
* Nodes and edges are never edited in place (the shallow copy shares them), see
  ``LayeredKnowledgeGraph.clone_shallow``.
"""

from __future__ import annotations

import contextlib
import hashlib
import logging
import os
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from kg_mcp import ast_sync
from kg_mcp._engine_cycles import split_acyclic_edges
from kg_mcp.ast_sync import (
    READ_ERRORS,
    FileFacts,
    FileOutcome,
    PackageHierarchy,
    SourceTooLarge,
    build_package_hierarchy,
    exclude_patterns_for,
    link_project,
    parse_source_facts,
    read_failure_warning,
    resolves_inside,
    walk_python_files,
)
from kg_mcp.engine import (
    CYCLE_FALLBACK_REASON,
    LayeredKnowledgeGraph,
    is_ast_managed,
    is_tombstone,
)
from kg_mcp.limits import MAX_SOURCE_FILE_BYTES
from kg_mcp.models import MANAGED_BY_AST, MANAGED_BY_KEY, NodeType, normalize_node_id

logger = logging.getLogger("kg_mcp")

Stamp = tuple[int, int, int, int]  # (mtime_ns, size, ctime_ns, inode)
_GONE: Stamp = (-1, -1, -1, -1)

#: A file written less than this long before it was read may change without a new stamp.
RACY_NS = 2_000_000_000
#: More Python files than this: refresh stays off.
MAX_PYTHON_FILES = 10_000
#: At start, at least this share of the graph's files must exist under the source folder.
MIN_START_OVERLAP = 0.5
#: Later, fewer than this share of the last known files left means a wrong folder, not an edit.
MIN_KEPT_SHARE = 0.2
#: ``notice`` names at most this many files.
MAX_NOTICE_FILES = 10
#: Hand-written descriptions kept for nodes that went away (they return with the node).
MAX_PARKED_DESCRIPTIONS = 5_000
#: Swaps tried when somebody else keeps changing the graph.
MAX_SWAP_ATTEMPTS = 3

_REASONS = {
    "syntax_error": "syntax error",
    "read_error": "cannot be read",
    "file_too_large": "file too large",
    "parse_resource_error": "too complex to parse",
}
_FLIP_RELATIONS = frozenset({"depends_on", "related_to", "inherits_from"})


def _stamp_of(path: str) -> Stamp:
    try:
        st = os.stat(path)
    except OSError:
        return _GONE
    return (st.st_mtime_ns, st.st_size, st.st_ctime_ns, st.st_ino)


def failure_reason(warning: dict[str, Any]) -> str:
    """Short fixed text for a read failure (never the exception text: it holds absolute paths)."""
    kind = warning.get("kind", "")
    text = _REASONS.get(kind, "not analysed")
    line = warning.get("line")
    return f"{text}, line {line}" if kind == "syntax_error" and isinstance(line, int) else text


# ----------------------------------------------------------------------------------------------
# Reader gate
# ----------------------------------------------------------------------------------------------


class ReaderGate:
    """Many readers or one swapper, so that no answer sees two graph generations.

    A tool call runs inside ``reading()`` from its first to its last graph read; the swap of a
    refresh runs inside ``exclusive()``. A waiting swapper keeps new readers out (so it cannot be
    starved), a thread that already reads may enter again (nested calls never wait for a swapper
    that waits for them), and a reader that asks for ``exclusive()`` gets an error instead of a
    deadlock. Lock order: refresh lock, then this gate, then ``graph.lock``.
    """

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._readers = 0
        self._writer = False
        self._writers_waiting = 0
        self._local = threading.local()

    def reading_depth(self) -> int:
        """How many times the calling thread is inside ``reading()``."""
        return int(getattr(self._local, "depth", 0))

    @contextlib.contextmanager
    def reading(self) -> Iterator[None]:
        depth = self.reading_depth()
        if depth == 0:
            with self._cond:
                while self._writer or self._writers_waiting:
                    self._cond.wait()
                self._readers += 1
        self._local.depth = depth + 1
        try:
            yield
        finally:
            self._local.depth = depth
            if depth == 0:
                with self._cond:
                    self._readers -= 1
                    self._cond.notify_all()

    @contextlib.contextmanager
    def exclusive(self) -> Iterator[None]:
        if self.reading_depth():
            raise RuntimeError("a reader cannot swap the graph (it would wait for itself)")
        with self._cond:
            self._writers_waiting += 1
            try:
                while self._readers or self._writer:
                    self._cond.wait()
            finally:
                self._writers_waiting -= 1
            self._writer = True
        try:
            yield
        finally:
            with self._cond:
                self._writer = False
                self._cond.notify_all()


# ----------------------------------------------------------------------------------------------
# Facts store
# ----------------------------------------------------------------------------------------------


@dataclass(slots=True)
class _Entry:
    stamp: Stamp
    digest: bytes | None  # of the content last read (None: too large or unreadable)
    facts: FileFacts | None  # facts of that content, None when it does not parse
    warning: dict[str, Any] | None  # why not
    last_valid: FileFacts | None  # facts of the last good content, kept while the current is bad
    inside: bool  # the real path lies under the source folder (else the scan skips the file)
    racy: bool  # written too shortly before it was read for the stamp to be trusted

    def problem(self) -> tuple[str, Any] | None:
        w = self.warning
        return None if w is None else (w["kind"], w.get("line"))


def _same(old: _Entry | None, new: _Entry) -> bool:
    """Whether ``new`` means the same to the graph as ``old``."""
    return (
        old is not None
        and old.inside == new.inside
        and (old.facts is new.facts or old.facts == new.facts)
        and old.problem() == new.problem()
        and (old.last_valid is new.last_valid or old.last_valid == new.last_valid)
    )


class FactsStore:
    """Per-file facts by stamp and by content hash, with a bounded memory.

    ``entries`` holds one entry per file the walk found. ``by_hash`` also remembers the facts of
    contents no file has right now (an earlier version), at most ``max(128, files // 4)`` of them,
    oldest dropped first.
    """

    def __init__(
        self,
        root: Path,
        exclude_patterns: set[str],
        clock: Callable[[], int] = time.time_ns,
    ) -> None:
        self.root = root
        self._root_s = str(root)
        self._patterns = exclude_patterns
        self._clock = clock
        self.entries: dict[str, _Entry] = {}
        self.by_hash: dict[bytes, FileFacts] = {}
        self._refs: dict[bytes, int] = {}
        self._stale: OrderedDict[bytes, None] = OrderedDict()
        self._canon: dict[str, str] = {}
        self.reads = 0
        self.parses = 0
        self.hash_hits = 0

    # -- walking ---------------------------------------------------------------------------
    def walk(self) -> dict[str, tuple[str, Stamp]]:
        """Canonical id -> (absolute path, stamp) of every file the scan would look at."""
        found: dict[str, tuple[str, Stamp]] = {}
        canon = self._canon
        if len(canon) > 4 * len(self.entries) + 1_000:
            canon.clear()
        for abs_path, raw in walk_python_files(self._root_s, self._patterns):
            rel = canon.get(raw)
            if rel is None:
                rel = canon[raw] = normalize_node_id(raw, NodeType.FILE)
            found[rel] = (abs_path, _stamp_of(abs_path))
        return found

    def pending(self, walked: dict[str, tuple[str, Stamp]]) -> list[str]:
        """Files to read: new, with another stamp, or racy (stamp equal but content not trusted)."""
        entries = self.entries
        out = []
        for rel, (_path, stamp) in walked.items():
            entry = entries.get(rel)
            if entry is None or entry.stamp != stamp or entry.racy:
                out.append(rel)
        return out

    # -- reading ---------------------------------------------------------------------------
    def read(self, rel: str, abs_path: str, stamp: Stamp) -> bool:
        """Bring the entry of ``rel`` up to date with the file. True when it now means something else.

        ``stamp`` is the one taken before this read, so a file that changes meanwhile shows
        another stamp at the next check.
        """
        old = self.entries.get(rel)
        path = Path(abs_path)
        # A link can be swapped: look again wherever the stamp changed, not only for new files.
        inside = old.inside if old is not None and old.stamp == stamp else resolves_inside(path, self.root)
        if not inside:
            new = _Entry(stamp, None, None, None, None, False, False)
            return self._store(rel, old, new)
        digest: bytes | None = None
        facts: FileFacts | None = None
        warning: dict[str, Any] | None = None
        racy = False
        try:
            with open(abs_path, "rb") as handle:
                size = os.fstat(handle.fileno()).st_size
                if size > MAX_SOURCE_FILE_BYTES:
                    raise SourceTooLarge(size)
                data = handle.read()
            self.reads += 1
            digest = hashlib.blake2b(data, digest_size=16).digest()
            racy = self._clock() - max(stamp[0], stamp[2]) < RACY_NS
            if old is not None and old.digest == digest:
                facts, warning = old.facts, old.warning  # the same content: nothing to parse
            elif (hit := self.by_hash.get(digest)) is not None:
                self.hash_hits += 1
                facts = hit
            else:
                self.parses += 1
                facts = parse_source_facts(data, rel)
        except READ_ERRORS as exc:
            warning = read_failure_warning(rel, exc)
            facts = None
        last_valid = None
        if facts is None:
            last_valid = old.facts if old is not None and old.facts is not None else (
                old.last_valid if old is not None else None
            )
        new = _Entry(stamp, digest, facts, warning, last_valid, True, racy)
        return self._store(rel, old, new)

    def _store(self, rel: str, old: _Entry | None, new: _Entry) -> bool:
        if old is not None and old.facts is not None and old.digest is not None:
            self._unref(old.digest)
        if new.facts is not None and new.digest is not None:
            self.by_hash[new.digest] = new.facts
            self._ref(new.digest)
        self.entries[rel] = new
        self._trim()
        return not _same(old, new)

    def forget(self, rels: list[str]) -> None:
        """Drop files that are gone (a deleted file has no stale facts to serve)."""
        for rel in rels:
            old = self.entries.pop(rel, None)
            if old is not None and old.facts is not None and old.digest is not None:
                self._unref(old.digest)
        self._trim()

    # -- bounded memory --------------------------------------------------------------------
    def _ref(self, digest: bytes) -> None:
        self._refs[digest] = self._refs.get(digest, 0) + 1
        self._stale.pop(digest, None)

    def _unref(self, digest: bytes) -> None:
        count = self._refs.get(digest, 0) - 1
        if count > 0:
            self._refs[digest] = count
        else:
            self._refs.pop(digest, None)
            self._stale[digest] = None

    def _trim(self) -> None:
        limit = max(128, len(self.entries) // 4)
        while len(self._stale) > limit:
            digest, _ = self._stale.popitem(last=False)
            self.by_hash.pop(digest, None)

    # -- results ---------------------------------------------------------------------------
    def outcome(self, rel: str) -> FileOutcome:
        entry = self.entries[rel]
        if entry.facts is not None:
            return FileOutcome(entry.facts)
        warning = entry.warning or {"kind": "read_error", "file": rel}
        return FileOutcome(entry.last_valid, warning, stale=entry.last_valid is not None)


# ----------------------------------------------------------------------------------------------
# The refresher
# ----------------------------------------------------------------------------------------------


class _Off(Exception):
    """Refresh must stay off from now on (the text is the reason)."""


class GraphRefresher:
    """Keeps the AST layer of ``graph`` equal to the files under ``root``. See the module doc."""

    def __init__(
        self,
        graph: LayeredKnowledgeGraph,
        root: str | Path,
        *,
        gate: Callable[[], Any] | None = None,
        clock: Callable[[], int] = time.time_ns,
        max_files: int = MAX_PYTHON_FILES,
    ) -> None:
        self.graph = graph
        self.root = Path(root).resolve()
        self.lock = threading.RLock()
        self.generation = 0
        self.last: dict[str, Any] = {}
        self._gate: Callable[[], Any] = gate if gate is not None else contextlib.nullcontext
        self._clock = clock
        self._max_files = max_files
        self._prepared = False
        self._enabled = False
        self._reason: str | None = "not started"
        self._settings: dict[str, Any] = {}
        self._store: FactsStore | None = None
        self._hierarchy: tuple[tuple[str, ...], PackageHierarchy] | None = None
        self._dirty = False  # facts are ahead of the graph (a swap did not happen yet)
        self._missing = False  # most files vanished: last state is kept
        self._applied_files = 0
        self._auto: dict[str, str] = {}  # description of each node that is machine-made, not hand-written
        self._parked: OrderedDict[str, str] = OrderedDict()  # hand-written ones of removed nodes
        self._silent: dict[str, str] = {}  # files already broken at start: not worth a notice
        self._notice: dict[str, Any] = {}
        self._stopped: str | None = None  # reason refresh stopped after having been on
        self._behind = False  # the last swap never succeeded; tried again at the next call
        #: True from start until the first swap when the loaded graph, which differs from a fresh
        #: build only in which edges of a cycle are fallbacks, was kept as it was loaded.
        self.accepted_loaded_resolution = False

    # -- state -----------------------------------------------------------------------------
    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def reason(self) -> str | None:
        """Why refresh is off (None while it is on)."""
        return None if self._enabled else self._reason

    def describe(self) -> str:
        return "refresh: on" if self._enabled else f"refresh: off, {self._reason}"

    def disable(self, reason: str) -> None:
        """Switch off for good (guards the library cannot know, e.g. a writable server)."""
        with self.lock:
            self._switch_off(reason)

    def _switch_off(self, reason: str) -> None:
        if self._enabled:  # it was on and answers were refreshed: from now on they are not
            self._stopped = reason
            self._notice = {"*": f"refresh stopped: {reason}"}
        self._enabled = False
        self._reason = reason
        self._prepared = True

    @property
    def facts(self) -> FactsStore | None:
        return self._store

    # -- notice ----------------------------------------------------------------------------
    def notice(self) -> dict[str, Any]:
        """``{file: reason}`` of files whose graph data is not their current content, else ``{}``.

        At most ``MAX_NOTICE_FILES`` files, then ``"more": N``. Files that were already broken at
        start (and not in the graph) are left out, as is any file that has a good content now.
        ``"*"`` stands for a folder that lost most of its files. Takes no lock (it is a snapshot
        made at the end of the last ``prepare``/``refresh``), so a tool may call it while it
        holds the reader gate.
        """
        return dict(self._notice) if (self._enabled or self._stopped) else {}

    def _make_notice(self) -> dict[str, Any]:
        store = self._store
        assert store is not None
        out: dict[str, Any] = {}
        if self._missing:
            out["*"] = "most source files are missing"
        elif self._behind:
            out["*"] = "refresh is behind: the graph kept changing"
        listed = []
        for rel in sorted(store.entries):
            entry = store.entries[rel]
            if not entry.inside or entry.warning is None or entry.facts is not None:
                continue
            if entry.last_valid is None and self._silent.get(rel) == entry.warning["kind"]:
                continue
            listed.append((rel, failure_reason(entry.warning)))
        for rel, reason in listed[:MAX_NOTICE_FILES]:
            out[rel] = reason
        if len(listed) > MAX_NOTICE_FILES:
            out["more"] = len(listed) - MAX_NOTICE_FILES
        return out

    # -- start -----------------------------------------------------------------------------
    def prepare(self) -> bool:
        """Check the guards, read every file once and make the graph equal to the files.

        Safe to call from a warm-up thread; ``refresh`` calls it when it was not called. Returns
        whether refresh is on afterwards.
        """
        with self.lock:
            if self._prepared:
                return self._enabled
            self._prepared = True
            started = time.perf_counter()
            try:
                self._prepare()
            except _Off as off:
                self._switch_off(str(off))
            except Exception as exc:  # a bug must not take the server down: answers stay as they were
                logger.exception("refresh failed to start")
                self._switch_off(f"internal error ({type(exc).__name__})")
            self.last = {"phase": "prepare", "ms": round((time.perf_counter() - started) * 1000, 1)}
            return self._enabled

    def _prepare(self) -> None:
        settings = self.graph.current_ast_scan()
        if settings is None:
            raise _Off("the graph file has no build settings (sync once with this version)")
        self._settings = settings
        if not self.root.is_dir():
            raise _Off("the source folder does not exist")
        store = FactsStore(self.root, exclude_patterns_for(settings["exclude_dirs"]), self._clock)
        walked = store.walk()
        if len(walked) > self._max_files:
            raise _Off(f"more than {self._max_files} Python files")
        with self.graph.lock:
            file_ids = {
                node.id
                for node in self.graph._nodes.values()
                if node.type == NodeType.FILE and is_ast_managed(node.metadata) and not is_tombstone(node)
            }
        if not file_ids:
            raise _Off("the graph has no AST-managed file nodes")
        found = len(file_ids & walked.keys())
        if found < MIN_START_OVERLAP * len(file_ids):
            raise _Off(f"only {found} of {len(file_ids)} graph files exist under the source folder")
        for rel in walked:
            abs_path, stamp = walked[rel]
            store.read(rel, abs_path, stamp)
        self._store = store
        scan, protect = self._link()
        with self.graph.lock:
            graph_nodes = dict(self.graph._nodes)
        graph_files = graph_nodes.keys()
        # Files that fail now and are not in the graph were broken when the graph was built: silent.
        self._silent = {
            rel: entry.warning["kind"]
            for rel, entry in store.entries.items()
            if entry.inside and entry.facts is None and entry.warning is not None and rel not in graph_files
        }
        # A loaded description counts as machine-made when it is what the scan says today; any other
        # (hand-written, or from an older docstring) is kept like a hand-written one.
        self._auto = {
            item["node_id"]: item["description"]
            for item in scan.nodes
            if (node := graph_nodes.get(item["node_id"])) is not None and node.description == item["description"]
        }
        self._applied_files = sum(1 for e in store.entries.values() if e.inside)
        self._apply(scan, protect, baseline=True)
        self._enabled = True
        self._reason = None
        self._notice = self._make_notice()

    # -- refresh ---------------------------------------------------------------------------
    def refresh(self) -> bool:
        """Bring the graph up to date with the files. True when the graph was replaced.

        Cheap when nothing changed (one walk of the folder with a ``stat`` per file).
        """
        with self.lock:
            if not self._prepared:
                self.prepare()
            if not self._enabled:
                return False
            try:
                return self._refresh()
            except _Off as off:
                self._switch_off(str(off))
            except Exception as exc:
                logger.exception("refresh failed")
                self._switch_off(f"internal error ({type(exc).__name__})")
            return False

    def _refresh(self) -> bool:
        store = self._store
        assert store is not None
        started = time.perf_counter()
        walked = store.walk()
        walk_ms = (time.perf_counter() - started) * 1000
        if len(walked) > self._max_files:
            raise _Off(f"more than {self._max_files} Python files")
        pending = store.pending(walked)
        gone = [rel for rel in store.entries if rel not in walked]
        self.last = {"phase": "check", "ms": round(walk_ms, 1), "changed": 0}
        known = self._applied_files
        missing = bool(known) and len(walked) < MIN_KEPT_SHARE * known
        if missing != self._missing:
            self._missing = missing  # a wrong folder, a failed checkout: the last state is kept
            self._notice = self._make_notice()
        if missing or (not pending and not gone and not self._dirty):
            return False
        real = False
        for rel in pending:
            abs_path, stamp = walked[rel]
            if store.read(rel, abs_path, stamp):
                real = True
            if store.entries[rel].facts is not None:
                self._silent.pop(rel, None)
        if gone:
            store.forget(gone)
            real = True
            for rel in gone:
                self._silent.pop(rel, None)
        swapped = False
        if real or self._dirty:
            self._dirty = True
            scan, protect = self._link()
            swapped = self._apply(scan, protect, baseline=False)
            self._applied_files = sum(1 for e in store.entries.values() if e.inside)
        self._notice = self._make_notice()
        broken = sum(1 for e in store.entries.values() if e.inside and e.facts is None and e.warning)
        self.last = {
            "phase": "refresh",
            "ms": round((time.perf_counter() - started) * 1000, 1),
            "changed": len(pending) + len(gone),
            "broken": broken,
            "swapped": swapped,
        }
        return swapped

    # -- linking ---------------------------------------------------------------------------
    def _link(self) -> tuple[ast_sync.ScanResult, list[str]]:
        store = self._store
        assert store is not None
        rels = sorted(rel for rel, entry in store.entries.items() if entry.inside)
        key = tuple(rels)
        if self._hierarchy is None or self._hierarchy[0] != key:
            self._hierarchy = (key, build_package_hierarchy(rels))
        outcomes = {rel: store.outcome(rel) for rel in rels}
        scan = link_project(
            rels,
            outcomes,
            self._settings["include_type_checking"],
            hierarchy=self._hierarchy[1],
        )
        # Files with no facts at all keep whatever the graph holds for them (as in a sync).
        protect = [rel for rel in rels if outcomes[rel].facts is None]
        return scan, protect

    # -- applying --------------------------------------------------------------------------
    def _apply(self, scan: ast_sync.ScanResult, protect: list[str], *, baseline: bool) -> bool:
        graph = self.graph
        self._dirty = True
        for _attempt in range(MAX_SWAP_ATTEMPTS):
            with graph.lock:
                if graph.ast_scan != self._settings:
                    raise _Off("the build settings of the graph changed")
                base = graph.clone_shallow()
                token = graph.revision
            parked = OrderedDict(self._parked)
            auto = dict(self._auto)
            if not self._plan(base, scan, protect, parked, auto, baseline=baseline):
                self._finish(parked, auto)
                return False
            with self._gate():
                with graph.lock:
                    if graph.revision != token:
                        continue  # somebody changed the graph meanwhile: plan again on top of it
                    graph.commit_staged(base)
                    self.generation += 1
                    self.accepted_loaded_resolution = False  # the graph is a fresh build's now
            self._finish(parked, auto)
            return True
        logger.warning("refresh: the graph kept changing; will try again at the next call")
        self._behind = True
        self._notice = self._make_notice()
        return False

    def _finish(self, parked: OrderedDict[str, str], auto: dict[str, str]) -> None:
        self._parked = parked
        self._auto = auto
        self._dirty = False
        self._behind = False

    def _plan(
        self,
        base: LayeredKnowledgeGraph,
        scan: ast_sync.ScanResult,
        protect: list[str],
        parked: OrderedDict[str, str],
        auto: dict[str, str],
        *,
        baseline: bool,
    ) -> bool:
        """Change ``base`` (a private copy) to the scan. False: nothing to swap in."""
        if ast_sync._find_legacy_class_migrations(base, scan.nodes):
            raise _Off("the graph holds bare class IDs that a sync would migrate")
        active = [e for e in scan.edges if base.registry.is_relation_active(e["relation"])]
        fixed = self._protected_edge_keys(base, protect)
        kept, refused = split_acyclic_edges(base, active, fixed)
        record = self._settings["record_cycle_fallbacks"] and base.registry.is_relation_active("related_to")
        if record:
            kept.extend(
                {
                    "source": edge["source"],
                    "target": edge["target"],
                    "relation": "related_to",
                    "metadata": {
                        MANAGED_BY_KEY: MANAGED_BY_AST,
                        "reason": CYCLE_FALLBACK_REASON,
                        "original_relation": "depends_on",
                    },
                }
                for edge in refused.get("depends_on", ())
            )
        # Cycle fallbacks are explicit related_to edges in ``kept``; the diff must not invent any.
        diff = ast_sync._compute_sync_diff(
            graph=base,
            scan_nodes=scan.nodes,
            active_edges=kept,
            legacy_migrations={},
            prune=True,
            record_cycle_fallbacks=False,
            failed_files=protect,
        )
        if (
            baseline
            and (diff["edges_to_create"] or diff["edges_to_prune"])
            and self._only_cycle_choices_differ(base, scan, diff, record)
        ):
            self.accepted_loaded_resolution = True
            return False
        self._park_descriptions(base, diff, parked, auto)
        changes = [
            diff[key]
            for key in (
                "nodes_to_create",
                "nodes_to_update",
                "nodes_to_prune",
                "nodes_to_tombstone",
                "edges_to_create",
                "edges_to_update",
                "edges_to_prune",
            )
        ]
        if not any(changes):
            return False
        for src, tgt, rel in diff["edges_to_prune"]:
            if (src, tgt, rel) in base._edges:
                base.remove_edge(src, tgt, rel)
        ast_sync._apply_nodes_in_place(base, [*diff["nodes_to_create"], *diff["nodes_to_update"]])
        refused_while_adding: list[dict[str, Any]] = []
        ast_sync._apply_edges_with_cycle_resilience(
            base,
            [*diff["edges_to_create"], *diff["edges_to_update"]],
            refused_while_adding,
            record_cycle_fallbacks=False,
        )
        if refused_while_adding:
            raise RuntimeError("the cycle resolver and the graph disagree: " + refused_while_adding[0]["message"])
        for nid in sorted(diff["nodes_to_prune"]):
            if nid in base._nodes:
                base.remove_node(nid)
        for nid in diff["nodes_to_tombstone"]:
            node = base._nodes.get(nid)
            if node is not None:
                base.update_node(nid, metadata=ast_sync._tombstone_metadata(node.metadata), merge_metadata=False)
        base.seal_ast_scan(self._settings)
        return True

    @staticmethod
    def _protected_edge_keys(base: LayeredKnowledgeGraph, protect: list[str]) -> list[tuple[str, str, str]]:
        """AST edges of files without any facts: they stay, so they are fixed for cycle checks."""
        if not protect:
            return []
        files = set(protect)

        def touches(node_id: str) -> bool:
            return node_id in files or node_id.partition(":")[0] in files

        return [
            key
            for key, edge in base._edges.items()
            if is_ast_managed(edge.metadata) and (touches(key[0]) or touches(key[1]))
        ]

    @staticmethod
    def _park_descriptions(
        base: LayeredKnowledgeGraph,
        diff: dict[str, Any],
        parked: OrderedDict[str, str],
        auto: dict[str, str],
    ) -> None:
        """Hand-written descriptions of nodes that go away come back with the node.

        ``auto`` holds the description of every node whose text is machine-made (the scan's own,
        written when the node was created, or found equal to it at start). Any other non-empty
        description is hand-written: it is parked when its node is pruned and put on the node
        when the same ID is created again, so that it survives a file that is away for a while.
        Nodes with manual edges are tombstoned by sync and keep their text anyway. At most
        ``MAX_PARKED_DESCRIPTIONS`` texts are kept, the oldest go first.
        """
        for nid in diff["nodes_to_prune"]:
            node = base._nodes.get(nid)
            if node is not None and node.description.strip() and node.description != auto.get(nid):
                parked[nid] = node.description
                parked.move_to_end(nid)
            auto.pop(nid, None)
        while len(parked) > MAX_PARKED_DESCRIPTIONS:
            parked.popitem(last=False)
        for item in diff["nodes_to_create"]:
            text = parked.pop(item["node_id"], None)
            if text is not None:
                item["description"] = text
                auto.pop(item["node_id"], None)
            else:
                auto[item["node_id"]] = item["description"]
        for item in diff["nodes_to_update"]:
            if "description" in item and not item.get("_manual_fill"):
                auto[item["node_id"]] = item["description"]

    @staticmethod
    def _only_cycle_choices_differ(
        base: LayeredKnowledgeGraph, scan: ast_sync.ScanResult, diff: dict[str, Any], record: bool
    ) -> bool:
        """Whether the loaded graph is a valid alternative to a fresh build (start only).

        A graph made by small syncs may refuse another edge of a cycle than a fresh build (the
        first one in scan order). If that is the whole difference, the loaded graph stays until a
        real change. Stateless: every wanted edge is there, or is a recorded fallback, or would
        close a cycle among the edges that are there.
        """
        if any(diff[k] for k in ("nodes_to_create", "nodes_to_update", "nodes_to_prune", "nodes_to_tombstone", "edges_to_update")):
            return False
        keys = [(e["source"], e["target"], e["relation"]) for e in diff["edges_to_create"]]
        keys.extend(diff["edges_to_prune"])
        if any(rel not in _FLIP_RELATIONS for _s, _t, rel in keys):
            return False
        for rel in ("depends_on", "inherits_from"):
            wanted = {(e["source"], e["target"]) for e in scan.edges if e["relation"] == rel}
            have = {k[:2] for k, e in base._edges.items() if k[2] == rel and is_ast_managed(e.metadata)}
            fallbacks: set[tuple[str, str]] = set()
            if rel == "depends_on":
                fallbacks = {
                    k[:2]
                    for k, e in base._edges.items()
                    if k[2] == "related_to"
                    and is_ast_managed(e.metadata)
                    and e.metadata.get("reason") == CYCLE_FALLBACK_REASON
                }
            if not have <= wanted or not fallbacks <= wanted or have & fallbacks:
                return False
            for source, target in (wanted - have) | fallbacks:
                if rel == "depends_on" and (source, target) in fallbacks and not record:
                    return False
                if source == target or base._find_directed_path(target, source, rel) is None:
                    return False
            if rel == "depends_on" and record and (wanted - have) != fallbacks:
                return False
        return True
