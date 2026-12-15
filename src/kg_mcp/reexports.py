"""Follow import bindings from one file to the definition behind a name (stdlib ``ast`` data).

``from .environ import envs`` in ``pkg/__init__.py`` makes ``envs`` readable from that file although
it is defined elsewhere. :class:`ReexportResolver` walks such bindings (at most ``MAX_HOPS``), and
reports *what it knows* instead of guessing: several different targets are returned as candidates,
names from outside the workspace as ``external``, undecidable star imports as ``star_sources``.
"""

from __future__ import annotations

import posixpath
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from kg_mcp.symbol_reader import Binding, FileIndex, SymbolEntry
from kg_mcp.workspace import resolve_file_in_workspace

MAX_HOPS = 3


@dataclass(frozen=True)
class _Module:
    """A module inside the workspace: its file and/or package directory (repo-relative)."""

    file: str | None
    directory: str | None


@dataclass
class Resolution:
    """Outcome of following a name; empty when the file has no binding for it."""

    entries: list[SymbolEntry] = field(default_factory=list)
    #: Modules the name refers to: a file, or a directory ending in '/' for namespace packages.
    modules: list[str] = field(default_factory=list)
    external: list[str] = field(default_factory=list)
    star_sources: list[str] = field(default_factory=list)
    #: (file, name) pairs inside the workspace where the trail ends without a static definition.
    dead_ends: list[tuple[str, str]] = field(default_factory=list)
    via: list[str] = field(default_factory=list)
    type_checking_only: bool = False

    def targets(self) -> int:
        return len(self.entries) + len(self.modules)

    def __bool__(self) -> bool:
        return bool(
            self.entries or self.modules or self.external or self.star_sources or self.dead_ends
        )

    def merge(self, other: Resolution) -> None:
        for name in ("entries", "modules", "external", "star_sources", "dead_ends", "via"):
            mine = getattr(self, name)
            mine.extend(item for item in getattr(other, name) if item not in mine)


class ReexportResolver:
    """Resolves names through module-level import bindings, confined to one workspace."""

    def __init__(self, workspace_root: Path, load: Callable[[str, Path], FileIndex]) -> None:
        self._root = workspace_root
        self._load = load

    def resolve(self, fid: str, symbol: str) -> Resolution:
        """Follow ``symbol`` (``name`` or ``name.attr``) from ``fid``'s import bindings."""
        if symbol.partition(".")[0] in self._index(fid).top_level_names():
            return Resolution()  # defined here: a local definition always wins over an import
        result = self._lookup(fid, symbol, hops=0, seen=frozenset())
        result.via = [f for f in result.via if f != fid and not self._is_target(f, result)]
        return result

    @staticmethod
    def _is_target(fid: str, result: Resolution) -> bool:
        return any(e.file == fid for e in result.entries) or fid in result.modules

    # -- files and modules --------------------------------------------------------------------

    def _index(self, fid: str) -> FileIndex:
        # Raises WorkspaceViolationError when fid is a symlink leaving the workspace.
        return self._load(fid, resolve_file_in_workspace(fid, self._root))

    def _module_at(self, path: str) -> _Module | None:
        """The module at a repo-relative path without suffix; a package wins over a module."""
        init = posixpath.join(path, "__init__.py")
        if (self._root / init).is_file():
            return _Module(init, path)
        if path and (self._root / f"{path}.py").is_file():
            return _Module(f"{path}.py", None)
        directory = self._root / path
        if not directory.is_dir() or not directory.resolve().is_relative_to(self._root):
            return None
        # A namespace package holds modules or packages; any other directory is not importable.
        if any(directory.glob("*.py")) or any(directory.glob("*/__init__.py")):
            return _Module(None, path)
        return None

    def _import_roots(self, fid: str) -> list[str]:
        """Directories absolute imports may start from, most likely first."""
        top = posixpath.dirname(fid)
        while top and (self._root / top / "__init__.py").is_file():
            top = posixpath.dirname(top)
        return list(dict.fromkeys([top, "", "src", "lib"]))

    def _find_module(self, fid: str, module: str, level: int) -> _Module | None:
        parts = module.split(".") if module else []
        if level:
            base = posixpath.dirname(fid)
            for _ in range(level - 1):
                if not base:
                    return None  # above the workspace root
                base = posixpath.dirname(base)
            return self._module_at(posixpath.join(base, *parts) if parts else base)
        found = [self._module_at(posixpath.join(root, *parts)) for root in self._import_roots(fid)]
        with_file = [m for m in found if m is not None and m.file is not None]
        return next(iter(with_file or [m for m in found if m is not None]), None)

    # -- lookup -------------------------------------------------------------------------------

    def _lookup(
        self, fid: str, symbol: str, *, hops: int, seen: frozenset[tuple[str, str]]
    ) -> Resolution:
        """Resolve ``symbol`` inside ``fid``: own definitions, then bindings, then star imports."""
        result = Resolution(via=[fid])
        if (fid, symbol) in seen:
            return result
        seen = seen | {(fid, symbol)}
        index = self._index(fid)
        head, _, rest = symbol.partition(".")
        if head in index.top_level_names():
            result.entries = [e for e in index.entries if e.qualified_name == symbol] or [
                e for e in index.attrs if e.qualified_name == symbol
            ]
            if not result.entries:
                result.dead_ends = [(fid, symbol)]
            return result

        bindings = [b for b in index.bindings if b.local == head]
        if bindings:
            if hops >= MAX_HOPS:
                result.dead_ends = [(fid, symbol)]
                return result
            type_checking_only = True
            for target in dict.fromkeys(b.target() for b in bindings):
                inner = self._follow(fid, target, rest, hops=hops + 1, seen=seen)
                result.merge(inner)
                guarded = all(b.type_checking for b in bindings if b.target() == target)
                type_checking_only &= guarded or inner.type_checking_only
            result.type_checking_only = type_checking_only
            return result
        inner = self._star_lookup(fid, index, symbol, hops=hops, seen=seen)
        result.merge(inner)
        result.type_checking_only = inner.type_checking_only
        return result

    def _follow(
        self, fid: str, binding: Binding, rest: str, *, hops: int, seen: frozenset[tuple[str, str]]
    ) -> Resolution:
        module = self._find_module(fid, binding.module, binding.level)
        dotted = "." * binding.level + binding.module
        if module is None:
            return Resolution(external=[dotted])
        wanted = ".".join(part for part in (binding.name, rest) if part)
        found = self._in_module(module, wanted, hops=hops, seen=seen)
        if module.file is None and found.dead_ends and not found.targets():
            # A plain directory that merely shares the name of an installed package.
            return Resolution(external=[dotted])
        return found

    def _in_module(
        self, module: _Module, wanted: str, *, hops: int, seen: frozenset[tuple[str, str]]
    ) -> Resolution:
        """``wanted`` as an attribute of ``module``, else as one of its submodules."""
        if module.file is not None:
            resolve_file_in_workspace(module.file, self._root)  # confinement
        if not wanted:
            if module.file is not None:
                return Resolution(modules=[module.file])
            return Resolution(modules=[f"{module.directory}/"])
        found = Resolution()
        if module.file is not None:
            found = self._lookup(module.file, wanted, hops=hops, seen=seen)
            if found:
                return found
        if module.directory is not None:
            head, _, rest = wanted.partition(".")
            submodule = self._module_at(posixpath.join(module.directory, head))
            if submodule is not None:
                inner = self._in_module(submodule, rest, hops=hops, seen=seen)
                inner.via = [*found.via, *(f for f in inner.via if f not in found.via)]
                return inner
        found.dead_ends = [(module.file or f"{module.directory}/", wanted)]
        return found

    # -- star imports -------------------------------------------------------------------------

    def _star_lookup(
        self, fid: str, index: FileIndex, symbol: str, *, hops: int,
        seen: frozenset[tuple[str, str]],
    ) -> Resolution:
        """Resolve through ``from x import *`` only when exactly one source can define the name."""
        stars = list(dict.fromkeys(b.target() for b in index.bindings if b.local == "*"))
        if not stars or hops >= MAX_HOPS:
            return Resolution()
        head = symbol.partition(".")[0]
        hits: list[str] = []
        unknown: list[str] = []
        for star in stars:
            module = self._find_module(fid, star.module, star.level)
            if module is None or module.file is None:
                unknown.append("." * star.level + star.module)
                continue
            exported = self._exports(module.file, head, frozenset({fid}))
            if exported is None:
                unknown.append(module.file)
            elif exported:
                hits.append(module.file)
        sources = list(dict.fromkeys([*hits, *unknown]))
        if len(sources) != 1 or unknown:
            return Resolution(star_sources=sources)
        found = self._lookup(hits[0], symbol, hops=hops + 1, seen=seen)
        if not found:
            found.dead_ends = [(hits[0], symbol)]
        return found

    def _exports(self, fid: str, name: str, seen: frozenset[str]) -> bool | None:
        """Whether ``from fid import *`` provides ``name`` (None when it cannot be decided)."""
        if fid in seen:
            return False
        index = self._index(fid)
        if index.error is not None or index.exports_dynamic:
            return None
        if index.exports is not None:
            return name in index.exports
        if name.startswith("_"):
            return False
        if name in index.top_level_names() or any(b.local == name for b in index.bindings):
            return True
        undecided = False
        for star in dict.fromkeys(b.target() for b in index.bindings if b.local == "*"):
            module = self._find_module(fid, star.module, star.level)
            inner = (
                self._exports(module.file, name, seen | {fid})
                if module is not None and module.file is not None
                else None
            )
            if inner:
                return True
            undecided = undecided or inner is None
        return None if undecided else False


__all__ = ["MAX_HOPS", "ReexportResolver", "Resolution"]
