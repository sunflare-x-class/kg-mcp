"""Helpers for the refresh tests and the big runs: random source edits, an oracle, graph dumps.

The oracle of a refreshed graph is a fresh build of a *shadow* of the tree: the working tree, except
that a file that cannot be read or parsed holds its last good content (the refresh keeps its last
good facts), and a file the scan skips (a link out of the tree) is absent.
"""

from __future__ import annotations

import ast
import json
import os
import random
import re
import shutil
import stat as statmod
from pathlib import Path
from typing import Any

from kg_mcp.engine import LayeredKnowledgeGraph
from kg_mcp.limits import MAX_SOURCE_FILE_BYTES

SKIP_DIRS = {".git", "__pycache__", ".venv", "node_modules"}


# ----------------------------------------------------------------------------------------------
# Trees
# ----------------------------------------------------------------------------------------------
def py_files(root: Path) -> list[str]:
    out = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS and not d.endswith(".egg-info"))
        for name in filenames:
            if name.endswith(".py"):
                out.append(os.path.relpath(os.path.join(dirpath, name), root).replace(os.sep, "/"))
    return sorted(out)


def classify(root: Path, rel: str) -> tuple[str, str | None]:
    """('ok', text) | ('outside', None) | ('bad', None): how a stock scan sees the file."""
    path = root / rel
    try:
        if not path.resolve().is_relative_to(root.resolve()):
            return "outside", None
        if path.stat().st_size > MAX_SOURCE_FILE_BYTES:
            return "bad", None
        data = path.read_bytes()
        text = data.decode("utf-8").replace("\r\n", "\n").replace("\r", "\n")
        ast.parse(text, filename=rel)
        return "ok", data.decode("utf-8")
    except Exception:  # noqa: BLE001 - any failure means "bad" to the scan
        return "bad", None


class Shadow:
    """Mirror of a working tree for the oracle (see the module doc)."""

    def __init__(self, work: Path, shadow: Path) -> None:
        self.work, self.shadow = work, shadow
        self.seen: dict[str, tuple[int, int, int, int]] = {}
        self.valid: set[str] = set()  # files whose shadow holds good content
        shadow.mkdir(parents=True, exist_ok=True)

    def sync(self) -> None:
        present = set(py_files(self.work))
        for rel in sorted(present):
            try:
                st = os.stat(self.work / rel)
                stamp = (st.st_mtime_ns, st.st_size, st.st_ctime_ns, st.st_ino)
            except OSError:
                stamp = (-1, -1, -1, -1)
            if self.seen.get(rel) == stamp:
                continue
            self.seen[rel] = stamp
            kind, text = classify(self.work, rel)
            target = self.shadow / rel
            if kind == "ok":
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes((text or "").encode("utf-8"))
            elif kind == "outside":
                target.unlink(missing_ok=True)
            elif rel not in self.valid:
                # Never valid: the scan still counts the file for packages and module names, but
                # it has no nodes. Any content that fails will do for the oracle.
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text("def never_valid(:\n", encoding="utf-8")
            if kind == "ok":
                self.valid.add(rel)
            elif kind == "outside" or not (self.work / rel).exists():
                self.valid.discard(rel)
        for rel in set(self.seen) - present:
            del self.seen[rel]
            self.valid.discard(rel)
            (self.shadow / rel).unlink(missing_ok=True)


# ----------------------------------------------------------------------------------------------
# Dumps and comparison
# ----------------------------------------------------------------------------------------------
def dump_graph(graph: LayeredKnowledgeGraph) -> dict[str, Any]:
    return {
        "nodes": {
            n.id: [n.type.value, n.description, json.dumps(n.metadata, sort_keys=True)]
            for n in graph.list_nodes()
        },
        "edges": {
            f"{e.source}|{e.target}|{e.relation}": json.dumps(e.metadata, sort_keys=True)
            for e in graph.list_edges()
        },
        "dormant": {
            f"{e.source}|{e.target}|{e.relation}": json.dumps(e.metadata, sort_keys=True)
            for e in graph.list_dormant_edges()
        },
    }


def differences(
    actual: dict[str, Any],
    expected: dict[str, Any],
    before: dict[str, Any] | None = None,
    hand: dict[str, str] | None = None,
    limit: int = 12,
) -> list[str]:
    """Differences of two dumps. A description that sync never overwrites is compared with what the
    graph had before the step (``before``), a hand-written one with ``hand``."""
    out: list[str] = []
    hand = hand or {}
    for kind in ("nodes", "edges", "dormant"):
        a, e = actual.get(kind, {}), expected.get(kind, {})
        for key in sorted(a.keys() - e.keys()):
            out.append(f"extra {kind[:-1]} {key}")
        for key in sorted(e.keys() - a.keys()):
            out.append(f"missing {kind[:-1]} {key}")
        for key in sorted(a.keys() & e.keys()):
            av, ev = a[key], e[key]
            if kind == "nodes":
                want_desc = ev[1]
                prev = (before or {}).get("nodes", {}).get(key)
                if prev is not None and prev[1].strip():
                    want_desc = prev[1]  # sticky: a non-empty description is never overwritten
                if key in hand:
                    want_desc = hand[key]
                if av[0] != ev[0] or av[2] != ev[2] or av[1] != want_desc:
                    out.append(f"node {key}: {av} != {[ev[0], want_desc, ev[2]]}")
            elif av != ev:
                out.append(f"{kind[:-1]} {key}: {av} != {ev}")
    return out[:limit]


def object_snapshot(graph: LayeredKnowledgeGraph) -> tuple[dict[str, Any], dict[Any, Any], dict[str, str], dict[Any, str]]:
    """The Node and Edge objects of this generation with a frozen copy of what they hold."""
    nodes, edges = dict(graph._nodes), dict(graph._edges)
    return nodes, edges, {k: v.model_dump_json() for k, v in nodes.items()}, {k: v.model_dump_json() for k, v in edges.items()}


def objects_unchanged(snapshot: tuple[dict[str, Any], dict[Any, Any], dict[str, str], dict[Any, str]]) -> list[str]:
    nodes, edges, node_json, edge_json = snapshot
    bad = [f"node {k}" for k, v in nodes.items() if v.model_dump_json() != node_json[k]]
    bad += [f"edge {k}" for k, v in edges.items() if v.model_dump_json() != edge_json[k]]
    return bad


# ----------------------------------------------------------------------------------------------
# Random project and edits
# ----------------------------------------------------------------------------------------------
def build_project(root: Path, rng: random.Random, files: int = 24) -> None:
    """A small project with packages, imports, classes, inheritance, and a few import cycles."""
    packages = ["core", "core/io", "app", "app/views", "util"]
    for pkg in packages:
        (root / pkg).mkdir(parents=True, exist_ok=True)
        (root / pkg / "__init__.py").write_text(f'"""Package {pkg}."""\n', encoding="utf-8")
    mods: list[str] = []
    for i in range(files):
        pkg = rng.choice(packages)
        mods.append(f"{pkg}/m{i}.py")
    names = {m: m[:-3].replace("/", ".") for m in mods}
    for i, mod in enumerate(mods):
        lines = [f'"""Module {i}."""']
        for _ in range(rng.randint(0, 3)):
            other = rng.choice(mods)
            if other != mod:
                lines.append(rng.choice([f"import {names[other]}", f"from {names[other]} import C{mods.index(other)}"]))
        bases = ""
        if i and rng.random() < 0.5:
            j = rng.randrange(i)
            bases = f"(C{j})"
            lines.append(f"from {names[mods[j]]} import C{j}")
        lines += [f"class C{i}{bases}:", f'    """Class {i}."""', f"class D{i}(C{i}):", "    pass"]
        (root / mod).write_text("\n".join(lines) + "\n", encoding="utf-8")
    (root / "main.py").write_text("import app.views.m0\n" if (root / "app/views").exists() else "", encoding="utf-8")


def _modname(rel: str) -> str:
    """Dotted module name of a file, or "" when it cannot be written in an import statement."""
    parts = rel[:-3].split("/")
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts) if all(part.isidentifier() for part in parts) else ""


def _read(root: Path, rel: str) -> str:
    return (root / rel).read_text(encoding="utf-8", errors="replace")


def _write(root: Path, rel: str, text: str) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


class _Skip(Exception):
    """An edit that would have broken a file by accident (breaking is its own edit)."""


def _parses(text: str) -> bool:
    try:
        ast.parse(text)
        return True
    except Exception:  # noqa: BLE001
        return False


class Mutator:
    """Random edits of a source tree. ``edges_fn(kind)`` gives graph edges for the cycle edits."""

    def __init__(self, root: Path, rng: random.Random, edges_fn: Any = None, outside: Path | None = None) -> None:
        self.root, self.rng, self.edges_fn = root, rng, edges_fn
        self.outside = outside
        self.counter = 0
        self.broken: dict[str, str] = {}  # rel -> text before it was broken
        self.history: dict[str, list[str]] = {}
        self.chmoded: set[str] = set()
        self.graveyard: dict[str, str] = {}  # rel -> text of a file that was deleted or moved away
        self.out_links: dict[str, str] = {}  # rel -> text before a link to a file outside replaced it

    # -- picking ---------------------------------------------------------------------------
    def files(self) -> list[str]:
        return [
            f
            for f in py_files(self.root)
            if f not in self.broken
            and not os.path.islink(self.root / f)
            and os.access(self.root / f, os.R_OK)
        ]

    def pick(self) -> str | None:
        files = self.files()
        return self.rng.choice(files) if files else None

    def _classes(self, rel: str) -> list[ast.ClassDef]:
        try:
            tree = ast.parse(_read(self.root, rel))
        except Exception:  # noqa: BLE001
            return []
        return [n for n in tree.body if isinstance(n, ast.ClassDef)]

    def _save(self, rel: str, text: str) -> None:
        if not _parses(text):
            raise _Skip
        self.history.setdefault(rel, []).append(_read(self.root, rel) if (self.root / rel).exists() else "")
        _write(self.root, rel, text)

    # -- edits that change facts -----------------------------------------------------------
    def add_import(self) -> str | None:
        f, g = self.pick(), self.pick()
        if not f or not g or f == g or not _modname(g):
            return None
        m = _modname(g)
        line = self.rng.choice([f"import {m}", f"from {m} import *", f"from {m} import thing_{self.counter}", f"from . import {m.split('.')[-1]}"])
        self._save(f, _read(self.root, f).rstrip("\n") + "\n" + line + "\n")
        return f"add_import {f} <- {line}"

    def remove_import(self) -> str | None:
        for _ in range(30):
            f = self.pick()
            if not f:
                return None
            lines = _read(self.root, f).split("\n")
            idx = [i for i, ln in enumerate(lines) if re.fullmatch(r"(from \S+ import [\w, *]+|import [\w., ]+)", ln)]
            if idx:
                gone = lines.pop(self.rng.choice(idx))
                self._save(f, "\n".join(lines))
                return f"remove_import {f}: {gone}"
        return None

    def type_checking_import(self) -> str | None:
        f, g = self.pick(), self.pick()
        if not f or not g or f == g or not _modname(g):
            return None
        self._save(f, _read(self.root, f).rstrip("\n") + f"\nfrom typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    import {_modname(g)}\n")
        return f"type_checking_import {f} <- {g}"

    def rename_class(self) -> str | None:
        for _ in range(40):
            f = self.pick()
            cs = self._classes(f) if f else []
            if f and cs:
                c = self.rng.choice(cs)
                lines = _read(self.root, f).split("\n")
                lines[c.lineno - 1] = lines[c.lineno - 1].replace(f"class {c.name}", f"class {c.name}R{self.counter}", 1)
                self._save(f, "\n".join(lines))
                return f"rename_class {f}:{c.name}"
        return None

    def add_class(self) -> str | None:
        f = self.pick()
        if not f:
            return None
        cs = self._classes(f)
        base = f"({self.rng.choice(cs).name})" if cs and self.rng.random() < 0.7 else ""
        self._save(f, _read(self.root, f).rstrip("\n") + f'\n\n\nclass Added{self.counter}{base}:\n    """Added."""\n')
        return f"add_class {f}:Added{self.counter}{base}"

    def remove_class(self) -> str | None:
        for _ in range(40):
            f = self.pick()
            cs = self._classes(f) if f else []
            if f and cs:
                c = self.rng.choice(cs)
                lines = _read(self.root, f).split("\n")
                start = (c.decorator_list[0].lineno if c.decorator_list else c.lineno) - 1
                del lines[start : c.end_lineno]
                self._save(f, "\n".join(lines))
                return f"remove_class {f}:{c.name}"
        return None

    def change_base(self) -> str | None:
        for _ in range(60):
            f = self.pick()
            cs = self._classes(f) if f else []
            if f and len(cs) >= 2:
                a, b = self.rng.sample(cs, 2)
                lines = _read(self.root, f).split("\n")
                new = re.sub(r"^(\s*class \w+)(\(.*\))?:", lambda m: f"{m.group(1)}({b.name}):", lines[a.lineno - 1])
                if new != lines[a.lineno - 1]:
                    lines[a.lineno - 1] = new
                    self._save(f, "\n".join(lines))
                    return f"change_base {f}:{a.name} -> {b.name}"
        return None

    def inherit_cycle(self) -> str | None:
        for _ in range(80):
            f = self.pick()
            cs = self._classes(f) if f else []
            if f and len(cs) >= 2:
                a, b = cs[0], cs[1]
                lines = _read(self.root, f).split("\n")
                for c, o in ((a, b), (b, a)):
                    lines[c.lineno - 1] = re.sub(r"^(\s*class \w+)(\(.*\))?:", lambda m: f"{m.group(1)}({o.name}):", lines[c.lineno - 1])
                self._save(f, "\n".join(lines))
                return f"inherit_cycle {f}:{a.name}<->{b.name}"
        return None

    def cycle_import(self) -> str | None:
        if self.edges_fn is None:
            return None
        edges = self.edges_fn("depends_on")
        if not edges:
            return None
        a, b = self.rng.choice(edges)
        present = set(py_files(self.root))
        if a not in present or b not in present or b not in set(self.files()) or not _modname(a):
            return None
        self._save(b, _read(self.root, b).rstrip("\n") + f"\nimport {_modname(a)}\n")
        return f"cycle_import {b} imports {a}"

    def break_cycle(self) -> str | None:
        if self.edges_fn is None:
            return None
        edges = self.edges_fn("related")
        if not edges:
            return None
        x, y = self.rng.choice(edges)
        if x not in set(self.files()):
            return None
        if not _modname(y):
            return None
        last = _modname(y).split(".")[-1]
        lines = _read(self.root, x).split("\n")
        keep = [
            ln
            for ln in lines
            if not (
                re.match(r"\s*(import|from)\s", ln)
                and re.search(rf"\b{re.escape(last)}\b", ln)
                and "(" not in ln
                and not ln.rstrip().endswith("\\")
            )
        ]
        if not _parses("\n".join(keep)):
            return None
        if keep == lines:
            return None
        self._save(x, "\n".join(keep))
        return f"break_cycle {x} drops imports of {y}"

    # -- structure -------------------------------------------------------------------------
    def add_file(self) -> str | None:
        dirs = sorted({os.path.dirname(f) for f in self.files()})
        if not dirs:
            return None
        d = self.rng.choice(dirs)
        rel = (d + "/" if d else "") + f"newmod_{self.counter}.py"
        g = self.pick()
        cs = self._classes(g) if g and _modname(g) else []
        head = f"from {_modname(g)} import {cs[0].name}\n" if g and cs else ""
        cls = f"class NewCls{self.counter}({cs[0].name}):\n    pass\n" if cs else f"class NewCls{self.counter}:\n    pass\n"
        _write(self.root, rel, '"""New module."""\n' + head + cls)
        return f"add_file {rel}"

    def delete_file(self) -> str | None:
        f = self.pick()
        if not f:
            return None
        self.graveyard[f] = _read(self.root, f)
        (self.root / f).unlink()
        return f"delete_file {f}"

    def move_file(self) -> str | None:
        f = self.pick()
        dirs = sorted({os.path.dirname(x) for x in self.files()})
        if not f or not dirs:
            return None
        d = self.rng.choice(dirs)
        new = (d + "/" if d else "") + f"moved_{self.counter}_" + os.path.basename(f)
        self.graveyard[f] = _read(self.root, f)
        (self.root / new).parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(self.root / f), str(self.root / new))
        return f"move_file {f} -> {new}"

    def add_init(self) -> str | None:
        dirs = {os.path.dirname(f) for f in self.files() if os.path.dirname(f)}
        cands = [d for d in sorted(dirs) if not (self.root / d / "__init__.py").exists()]
        if not cands:
            return None
        d = self.rng.choice(cands)
        _write(self.root, f"{d}/__init__.py", '"""Package."""\n')
        return f"add_init {d}"

    def remove_init(self) -> str | None:
        inits = [f for f in self.files() if f.endswith("/__init__.py")]
        if not inits:
            return None
        f = self.rng.choice(inits)
        (self.root / f).unlink()
        return f"remove_init {f}"

    def module_to_package(self) -> str | None:
        cands = [f for f in self.files() if not f.endswith("__init__.py") and "/" in f]
        if not cands:
            return None
        f = self.rng.choice(cands)
        base = f[:-3]
        if (self.root / base).exists():
            return None
        (self.root / base).mkdir()
        shutil.move(str(self.root / f), str(self.root / base / "__init__.py"))
        return f"module_to_package {f}"

    def package_to_module(self) -> str | None:
        cands = [f for f in self.files() if f.endswith("/__init__.py") and f.count("/") >= 1]
        for f in self.rng.sample(cands, len(cands)):
            d = os.path.dirname(f)
            if [x for x in os.listdir(self.root / d) if x != "__init__.py" and not x.startswith("__")] or (self.root / (d + ".py")).exists():
                continue
            shutil.move(str(self.root / f), str(self.root / (d + ".py")))
            shutil.rmtree(self.root / d, ignore_errors=True)
            return f"package_to_module {d}"
        return None

    def rename_dir(self) -> str | None:
        dirs = sorted({os.path.dirname(f) for f in self.files() if os.path.dirname(f)})
        top = [d for d in dirs if "/" not in d]
        if not top:
            return None
        d = self.rng.choice(top)
        new = f"{d}_r{self.counter}"
        shutil.move(str(self.root / d), str(self.root / new))
        return f"rename_dir {d} -> {new}"

    def delete_dir(self) -> str | None:
        dirs = sorted({os.path.dirname(f) for f in self.files() if os.path.dirname(f)})
        if len(dirs) < 3:
            return None
        d = self.rng.choice(dirs)
        for f in py_files(self.root / d):
            if os.access(self.root / d / f, os.R_OK) and not os.path.islink(self.root / d / f):
                self.graveyard[f"{d}/{f}"] = _read(self.root, f"{d}/{f}")
        shutil.rmtree(self.root / d)
        return f"delete_dir {d}"

    def restore_deleted(self) -> str | None:
        gone = sorted(f for f in self.graveyard if not (self.root / f).exists() and _parses(self.graveyard[f]))
        if not gone:
            return None
        f = self.rng.choice(gone)
        _write(self.root, f, self.graveyard.pop(f))
        return f"restore_deleted {f}"

    def add_tests_dir(self) -> str | None:
        if (self.root / "tests").exists():
            return None
        g = self.pick()
        if not g or not _modname(g):
            return None
        _write(self.root, "tests/test_gen.py", f"import {_modname(g)}\n")
        return "add_tests_dir"

    def duplicate_module(self) -> str | None:
        f = self.pick()
        if not f:
            return None
        rel = f"dup{self.counter}/" + os.path.basename(f)
        _write(self.root, rel, _read(self.root, f))
        return f"duplicate_module {rel}"

    # -- file-level states -----------------------------------------------------------------
    def break_syntax(self) -> str | None:
        f = self.pick()
        if not f:
            return None
        self.broken[f] = _read(self.root, f)
        _write(self.root, f, self.broken[f] + "\ndef broken(:\n")
        return f"break_syntax {f}"

    def repair(self) -> str | None:
        cands = sorted(f for f in self.broken if (self.root / f).exists() and not os.path.islink(self.root / f))
        if not cands:
            return None
        f = self.rng.choice(cands)
        if not (self.root / f).exists():
            self.broken.pop(f)
            return None
        _write(self.root, f, self.broken.pop(f))
        return f"repair {f}"

    def add_broken_file(self) -> str | None:
        kind = self.rng.choice(["bom", "latin1", "nul", "syntax", "huge"])
        rel = f"odd{self.counter}.py"
        data = {
            "bom": b"\xef\xbb\xbfclass Bom: pass\n",
            "latin1": b"x = '\xe9'\n",
            "nul": b"x = 1\x00\n",
            "syntax": b"class (:\n",
            "huge": b"x = 1\n" * 400_000,
        }[kind]
        (self.root / rel).write_bytes(data)
        self.broken[rel] = ""  # never valid: repair removes it
        return f"add_broken_file {rel} ({kind})"

    def fix_odd(self) -> str | None:
        odd = [f for f, t in self.broken.items() if t == "" and (self.root / f).exists() and not os.path.islink(self.root / f)]
        if not odd:
            return None
        f = self.rng.choice(sorted(odd))
        self.broken.pop(f)
        _write(self.root, f, f"class Fixed{self.counter}:\n    pass\n")
        return f"fix_odd {f}"

    def touch(self) -> str | None:
        f = self.pick()
        if not f:
            return None
        st = (self.root / f).stat()
        os.utime(self.root / f, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))
        return f"touch {f}"

    def rewrite_same(self) -> str | None:
        f = self.pick()
        if not f:
            return None
        (self.root / f).write_bytes((self.root / f).read_bytes())
        return f"rewrite_same {f}"

    def comment(self) -> str | None:
        f = self.pick()
        if not f:
            return None
        self._save(f, _read(self.root, f) + f"\n# comment {self.counter}\n")
        return f"comment {f}"

    def docstring(self) -> str | None:
        f = self.pick()
        if not f:
            return None
        text = _read(self.root, f)
        if not text.lstrip().startswith('"""'):
            text = f'"""Edited doc {self.counter}."""\n' + text
        else:
            text = re.sub(r'"""[^\n]*', f'"""Edited doc {self.counter}.', text, count=1)
        self._save(f, text)
        return f"docstring {f}"

    def revert(self) -> str | None:
        cands = [f for f, h in self.history.items() if h and f in set(self.files())]
        if not cands:
            return None
        f = self.rng.choice(sorted(cands))
        _write(self.root, f, self.history[f].pop())
        return f"revert {f}"

    def same_size_rewrite(self) -> str | None:
        """Change the content, keep size and mtime: only ctime (and the content hash) tells."""
        for _ in range(30):
            f = self.pick()
            if not f:
                return None
            text = _read(self.root, f)
            m = re.search(r"class (\w+)", text)
            if not m or m.group(1)[-1] == "Q":
                continue
            st = (self.root / f).stat()
            new = text[: m.end() - 1] + "Q" + text[m.end():]
            if not _parses(new) or len(new.encode()) != len(text.encode()):
                continue
            (self.root / f).write_text(new, encoding="utf-8")
            os.utime(self.root / f, ns=(st.st_atime_ns, st.st_mtime_ns))
            return f"same_size_rewrite {f}"
        return None

    def chmod_unreadable(self) -> str | None:
        if os.geteuid() == 0:
            return None
        f = self.pick()
        if not f:
            return None
        os.chmod(self.root / f, 0)
        self.chmoded.add(f)
        return f"chmod_unreadable {f}"

    def chmod_back(self) -> str | None:
        if not self.chmoded:
            return None
        f = self.rng.choice(sorted(self.chmoded))
        self.chmoded.discard(f)
        if (self.root / f).exists() and not os.path.islink(self.root / f):
            os.chmod(self.root / f, 0o644)
        return f"chmod_back {f}"

    def link_out(self) -> str | None:
        """Replace a file by a link to a file outside the tree (the scan skips it)."""
        if self.outside is None:
            return None
        f = self.pick()
        if not f:
            return None
        self.outside.mkdir(parents=True, exist_ok=True)
        target = self.outside / f"secret{self.counter}.py"
        target.write_text("class OutsideSecret:\n    pass\n", encoding="utf-8")
        self.out_links[f] = _read(self.root, f)
        (self.root / f).unlink()
        os.symlink(target, self.root / f)
        return f"link_out {f}"

    def link_back(self) -> str | None:
        live = sorted(f for f in self.out_links if os.path.islink(self.root / f))
        if not live:
            return None
        f = self.rng.choice(live)
        (self.root / f).unlink()
        _write(self.root, f, self.out_links.pop(f))
        return f"link_back {f}"

    def link_in(self) -> str | None:
        f = self.pick()
        if not f:
            return None
        rel = f"alias{self.counter}.py"
        os.symlink(self.root / f, self.root / rel)
        return f"link_in {rel} -> {f}"

    def truncate(self) -> str | None:
        f = self.pick()
        if not f:
            return None
        self._save(f, "")
        return f"truncate {f}"

    OPS = [
        "add_import", "remove_import", "type_checking_import", "rename_class", "add_class", "remove_class",
        "change_base", "inherit_cycle", "cycle_import", "break_cycle", "add_file", "delete_file", "move_file",
        "add_init", "remove_init", "module_to_package", "package_to_module", "rename_dir", "delete_dir",
        "add_tests_dir", "restore_deleted", "duplicate_module", "break_syntax", "repair", "add_broken_file", "fix_odd", "touch",
        "rewrite_same", "comment", "docstring", "revert", "same_size_rewrite", "chmod_unreadable", "chmod_back",
        "link_out", "link_back", "link_in", "truncate",
    ]
    WEIGHTS = {
        "add_import": 5, "remove_import": 4, "restore_deleted": 4, "delete_file": 3, "cycle_import": 6, "break_cycle": 4, "break_syntax": 2, "repair": 3,
        "rename_class": 2, "add_class": 2, "remove_class": 2, "change_base": 2, "add_file": 2, "comment": 1,
    }

    def step(self, n_ops: int, ops: list[str] | None = None) -> list[str]:
        done: list[str] = []
        pool = ops or self.OPS
        for _ in range(n_ops):
            for _try in range(10):
                self.counter += 1
                op = self.rng.choices(pool, [self.WEIGHTS.get(o, 1) for o in pool])[0]
                try:
                    text = getattr(self, op)()
                except _Skip:
                    continue
                if text:
                    done.append(text)
                    break
        return done


def restore_modes(root: Path) -> None:
    """Make every file readable again (before pytest removes a tmp tree)."""
    for dirpath, _dirs, files in os.walk(root):
        for name in files:
            path = os.path.join(dirpath, name)
            if not os.path.islink(path):
                try:
                    os.chmod(path, statmod.S_IMODE(os.stat(path).st_mode) | 0o600)
                except OSError:
                    pass
