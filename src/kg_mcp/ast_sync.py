"""Deterministic Python AST scanner and non-destructive hybrid graph syncer."""

from __future__ import annotations

import argparse
import ast
import fnmatch
import functools
import json
import os
import posixpath
import sys
from collections import defaultdict
from collections.abc import Callable, Container
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from kg_mcp.engine import (
    STATUS_KEY,
    STATUS_MISSING_ON_DISK,
    LayeredKnowledgeGraph,
    is_ast_managed,
    is_tombstone,
)
from kg_mcp.limits import MAX_SOURCE_FILE_BYTES
from kg_mcp.models import (
    CycleDetectedError,
    Edge,
    GraphValidationError,
    NodeType,
    PersistenceError,
    normalize_node_id,
)
from kg_mcp.registry import LayerRegistry, parse_layers_spec
from kg_mcp.storage import GraphStorage

MANAGED_BY_KEY = "managed_by"
MANAGED_BY_VALUE = "ast_sync"
AST_METADATA: dict[str, Any] = {MANAGED_BY_KEY: MANAGED_BY_VALUE}

#: Directory names/patterns excluded at any depth.
DEFAULT_EXCLUDE_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        ".venv",
        "venv",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".tox",
        ".nox",
        ".hypothesis",
        ".eggs",
        "*.egg-info",
        "node_modules",
        "site-packages",
    }
)

#: Directory names excluded only directly under the scan root (build artefacts), so a real
#: source package named ``build`` deeper in the tree is still scanned.
DEFAULT_TOP_LEVEL_EXCLUDE_DIRS: frozenset[str] = frozenset({"build", "dist"})


@dataclass
class ScanResult:
    """Read-only result of scanning a Python codebase via AST."""

    files_scanned: int
    nodes: list[dict[str, Any]] = field(default_factory=list)
    edges: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[dict[str, Any]] = field(default_factory=list)
    failed_files: list[str] = field(default_factory=list)


@dataclass
class _ParsedFile:
    rel_posix: str
    parent_module: str | None
    package_name: str | None
    tree: ast.Module
    file_description: str


def _first_docstring_line(node: ast.AST, fallback: str) -> str:
    doc = ast.get_docstring(node, clean=True)
    if doc:
        for line in doc.splitlines():
            stripped = line.strip()
            if stripped:
                return stripped
    return fallback


def _is_excluded_dir(dirname: str, patterns: set[str]) -> bool:
    return any(fnmatch.fnmatch(dirname, pat) for pat in patterns)


def _discover_python_files(
    root_path: Path, exclude_patterns: set[str]
) -> list[tuple[Path, str]]:
    discovered: list[tuple[Path, str]] = []
    top_level_patterns = set(DEFAULT_TOP_LEVEL_EXCLUDE_DIRS)
    for dirpath, dirnames, filenames in os.walk(root_path, followlinks=False):
        at_root = Path(dirpath) == root_path
        dirnames[:] = sorted(
            d
            for d in dirnames
            if not _is_excluded_dir(d, exclude_patterns)
            and not (at_root and _is_excluded_dir(d, top_level_patterns))
        )
        for filename in sorted(filenames):
            if not filename.endswith(".py"):
                continue
            abs_path = Path(dirpath) / filename
            rel_raw = abs_path.relative_to(root_path).as_posix()
            canonical = normalize_node_id(rel_raw, NodeType.FILE)
            discovered.append((abs_path, canonical))
    discovered.sort(key=lambda item: item[1])
    return discovered


def _is_type_checking_guard(test: ast.expr) -> bool:
    if isinstance(test, ast.Name):
        return test.id == "TYPE_CHECKING"
    if isinstance(test, ast.Attribute):
        return test.attr == "TYPE_CHECKING"
    return False


def _collect_import_nodes(
    stmts: list[ast.stmt], include_type_checking: bool
) -> list[ast.Import | ast.ImportFrom]:
    collected: list[ast.Import | ast.ImportFrom] = []
    for stmt in stmts:
        if isinstance(stmt, (ast.Import, ast.ImportFrom)):
            collected.append(stmt)
        elif isinstance(stmt, ast.If):
            if include_type_checking or not _is_type_checking_guard(stmt.test):
                collected.extend(_collect_import_nodes(stmt.body, include_type_checking))
            collected.extend(_collect_import_nodes(stmt.orelse, include_type_checking))
        elif isinstance(stmt, (ast.For, ast.AsyncFor, ast.While)):
            collected.extend(_collect_import_nodes(stmt.body, include_type_checking))
            collected.extend(_collect_import_nodes(stmt.orelse, include_type_checking))
        elif isinstance(stmt, (ast.With, ast.AsyncWith)):
            collected.extend(_collect_import_nodes(stmt.body, include_type_checking))
        elif isinstance(stmt, ast.Try):
            collected.extend(_collect_import_nodes(stmt.body, include_type_checking))
            for handler in stmt.handlers:
                collected.extend(_collect_import_nodes(handler.body, include_type_checking))
            collected.extend(_collect_import_nodes(stmt.orelse, include_type_checking))
            collected.extend(_collect_import_nodes(stmt.finalbody, include_type_checking))
        elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            collected.extend(_collect_import_nodes(stmt.body, include_type_checking))
        elif hasattr(ast, "Match") and isinstance(stmt, ast.Match):
            for case in stmt.cases:
                collected.extend(_collect_import_nodes(case.body, include_type_checking))
    return collected


def _module_level_bindings(
    stmts: list[ast.stmt],
) -> tuple[set[str], list[ast.ImportFrom]]:
    """(names bound at run time, ``from`` imports under ``if TYPE_CHECKING:``) at module level.

    Run-time names come from imports (external ones too), assignments, functions and classes.
    """
    bound: set[str] = set()
    type_checking: list[ast.ImportFrom] = []

    def bind_target(target: ast.expr) -> None:
        if isinstance(target, ast.Name):
            bound.add(target.id)
        elif isinstance(target, ast.Starred):
            bind_target(target.value)
        elif isinstance(target, (ast.Tuple, ast.List)):
            for item in target.elts:
                bind_target(item)

    def visit(body: list[ast.stmt], guarded: bool) -> None:
        for stmt in body:
            if isinstance(stmt, ast.If):
                visit(stmt.body, guarded or _is_type_checking_guard(stmt.test))
                visit(stmt.orelse, guarded)
                continue
            if guarded:
                if isinstance(stmt, ast.ImportFrom):
                    type_checking.append(stmt)
            elif isinstance(stmt, (ast.Import, ast.ImportFrom)):
                bound.update(a.asname or a.name.split(".")[0] for a in stmt.names)
            elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                bound.add(stmt.name)
                continue
            elif isinstance(stmt, ast.Assign):
                for target in stmt.targets:
                    bind_target(target)
            elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
                bind_target(stmt.target)
            if isinstance(stmt, (ast.For, ast.AsyncFor, ast.While)):
                visit([*stmt.body, *stmt.orelse], guarded)
            elif isinstance(stmt, (ast.With, ast.AsyncWith)):
                visit(stmt.body, guarded)
            elif isinstance(stmt, ast.Try):
                visit(stmt.body, guarded)
                for handler in stmt.handlers:
                    visit(handler.body, guarded)
                visit([*stmt.orelse, *stmt.finalbody], guarded)

    visit(stmts, False)
    return bound, type_checking


def _resolve_relative_base(
    current_package: str | None, module: str | None, level: int
) -> str | None:
    if level == 0:
        return module
    if not current_package:
        return module
    parts = current_package.split(".")
    up = level - 1
    if up > len(parts):
        return None
    prefix_parts = parts[: len(parts) - up] if up > 0 else parts
    if module:
        return ".".join([*prefix_parts, module]) if prefix_parts else module
    return ".".join(prefix_parts) if prefix_parts else None


def _flatten_attr_chain(expr: ast.expr) -> list[str] | None:
    if isinstance(expr, ast.Subscript):
        return _flatten_attr_chain(expr.value)
    if isinstance(expr, ast.Name):
        return [expr.id]
    if isinstance(expr, ast.Attribute):
        prefix = _flatten_attr_chain(expr.value)
        if prefix is None:
            return None
        return [*prefix, expr.attr]
    return None


def _import_root(directory: Path, packages: Container[Path]) -> Path:
    """Parent of the topmost package at or above ``directory`` (itself when there is none)."""
    root = directory
    while directory != Path("."):
        if directory in packages:
            root = directory.parent
        directory = directory.parent
    return root


def _build_package_hierarchy(
    discovered_files: list[tuple[Path, str]],
) -> tuple[
    dict[Path, str],
    dict[str, str | None],
    dict[str, str],
    dict[str, str | None],
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, list[str]],
]:
    """Identify package/test modules, module->file map, and structural hierarchy edges.

    Module names are relative to their topmost package, so two unrelated directories can yield
    the same name. Such packages share one module node, and a dotted name claimed by several
    files is returned in the last mapping (name -> files) instead of the module->file map.

    A directory without ``__init__.py`` below a package (a namespace portion of it) gets no module
    node, but Python imports its files by their full dotted path, so that is the name they claim.
    """
    pkg_dirs: set[Path] = set()
    has_tests_dir = False

    for _abs_path, rel_posix in discovered_files:
        rel_path = Path(rel_posix)
        parent = rel_path.parent
        if rel_path.name == "__init__.py" and parent != Path("."):
            pkg_dirs.add(parent)
        if rel_path.parts and rel_path.parts[0] == "tests":
            has_tests_dir = True

    if has_tests_dir:
        pkg_dirs.add(Path("tests"))

    dir_to_module: dict[Path, str] = {}
    seen_modules: set[str] = set()
    module_nodes: list[dict[str, Any]] = []
    module_edges: list[dict[str, Any]] = []

    for pkg_dir in sorted(pkg_dirs, key=lambda p: (len(p.parts), p.as_posix())):
        parent_dir = pkg_dir.parent
        if parent_dir != Path(".") and parent_dir in dir_to_module:
            parent_mod = dir_to_module[parent_dir]
            mod_name = f"{parent_mod}.{pkg_dir.name}"
            if mod_name not in seen_modules:
                module_edges.append(
                    {
                        "source": mod_name,
                        "target": parent_mod,
                        "relation": "part_of",
                        "metadata": dict(AST_METADATA),
                    }
                )
        else:
            mod_name = pkg_dir.name

        dir_to_module[pkg_dir] = mod_name
        if mod_name in seen_modules:
            continue
        seen_modules.add(mod_name)
        module_nodes.append(
            {
                "node_id": mod_name,
                "node_type": NodeType.MODULE.value,
                "description": f"Python package/module {mod_name}",
                "metadata": dict(AST_METADATA),
            }
        )

    file_to_parent_module: dict[str, str | None] = {}
    claims: dict[str, list[str]] = defaultdict(list)
    file_to_package: dict[str, str | None] = {}

    for _abs_path, rel_posix in discovered_files:
        rel_path = Path(rel_posix)
        parent = rel_path.parent

        # Find nearest enclosing module directory
        parent_mod: str | None = None
        cursor = parent
        while cursor != Path("."):
            if cursor in dir_to_module:
                parent_mod = dir_to_module[cursor]
                break
            cursor = cursor.parent

        file_to_parent_module[rel_posix] = parent_mod
        root = _import_root(parent, dir_to_module)
        package = ".".join(parent.relative_to(root).parts) or None
        # Outside any package, relative imports still mean the directory ("from . import x").
        file_to_package[rel_posix] = package or ".".join(parent.parts) or None

        # A package below a namespace directory ("pkg/ns/inner/") also keeps the name of its module
        # node ("inner"), which scripts and tests that extend sys.path import.
        for name in dict.fromkeys([package, dir_to_module.get(parent)]):
            if name is not None and rel_path.name == "__init__.py" and parent in dir_to_module:
                claims[name].append(rel_posix)
            elif name is not None:
                claims[f"{name}.{rel_path.stem}"].append(rel_posix)
        if package is None:
            claims[rel_path.stem].append(rel_posix)

    module_to_file: dict[str, str] = {}
    ambiguous: dict[str, list[str]] = {}
    for name, files in claims.items():
        # "x.py" next to "x/__init__.py" is not ambiguous: Python imports the package.
        shadowed = {f"{f[: -len('/__init__.py')]}.py" for f in files if f.endswith("/__init__.py")}
        candidates = [f for f in files if f not in shadowed]
        if len(candidates) == 1:
            module_to_file[name] = candidates[0]
        else:
            ambiguous[name] = candidates

    return (
        dir_to_module,
        file_to_parent_module,
        module_to_file,
        file_to_package,
        module_nodes,
        module_edges,
        ambiguous,
    )


def scan_python_project(
    root_dir: str | Path,
    exclude_dirs: set[str] | None = None,
    include_type_checking: bool = False,
) -> ScanResult:
    """Scan a Python codebase via stdlib ast and return extracted nodes, edges, and warnings."""
    root_path = Path(root_dir).resolve()
    if not root_path.exists() or not root_path.is_dir():
        raise GraphValidationError(
            f"root_dir '{root_dir}' does not exist or is not a directory."
        )

    exclude_patterns = set(DEFAULT_EXCLUDE_DIRS)
    if exclude_dirs:
        exclude_patterns.update(exclude_dirs)

    discovered_all = _discover_python_files(root_path, exclude_patterns)
    symlink_warnings: list[dict[str, Any]] = []
    discovered: list[tuple[Path, str]] = []
    for abs_path, rel_posix in discovered_all:
        try:
            real = abs_path.resolve()
        except (OSError, RuntimeError):
            real = None
        if real is None or not real.is_relative_to(root_path):
            symlink_warnings.append(
                {
                    "kind": "symlink_outside_root",
                    "file": rel_posix,
                    "message": "File resolves outside the scan root (symlink); skipped.",
                }
            )
            continue
        discovered.append((abs_path, rel_posix))
    (
        dir_to_module,
        file_to_parent_module,
        module_to_file,
        file_to_package,
        module_nodes,
        module_edges,
        ambiguous_modules,
    ) = _build_package_hierarchy(discovered)

    warnings: list[dict[str, Any]] = list(symlink_warnings)
    for name, files in sorted(ambiguous_modules.items()):
        shown = ", ".join(files[:3]) + (", ..." if len(files) > 3 else "")
        warnings.append(
            {
                "kind": "ambiguous_module_name",
                "module": name,
                "file_count": len(files),
                "message": (
                    f"Imports of '{name}' could mean {len(files)} files ({shown}); no edge added "
                    "unless one is on the importer's own import root."
                ),
            }
        )
    known_files = {rel for _path, rel in discovered}

    @functools.cache
    def _roots(directory: str) -> tuple[str, str]:
        """(parent of the unbroken package chain around ``directory``, parent of its topmost
        package): they differ below a package when a directory in between has no __init__.py."""
        own = directory
        while own and f"{own}/__init__.py" in known_files:
            own = posixpath.dirname(own)
        top = _import_root(Path(directory), dir_to_module).as_posix()
        return own, "" if top == "." else top

    def _module_file(name: str, importer: str) -> str | None:
        """File that ``name`` means in ``importer``.

        A name claimed by several files resolves only to the one on the importer's own import
        root (its directory, or the parent of its topmost package), where Python looks first.
        Below a package, a directory without ``__init__.py`` is a second root: files in it import
        each other by bare name when run as scripts. A package in it ("tests/app/") gives way to a
        package of that name elsewhere ("src/app/"), which is what its tests import.

        A name nobody claims is looked up as a path from the importer's root, the repository root
        and ``src/``: a top folder without ``__init__.py`` ("scripts/") is importable from there.
        """

        def under(root: str) -> list[str]:
            stem = posixpath.join(root, *name.split("."))
            return [f for f in (f"{stem}/__init__.py", f"{stem}.py") if f in known_files]

        own, top = _roots(posixpath.dirname(importer))
        siblings = under(own) if own != top else []
        sibling = siblings[0] if siblings else None
        in_package = posixpath.join(own, name.split(".")[0], "__init__.py") in known_files
        if sibling is not None and not in_package:
            return sibling
        claimed = ambiguous_modules.get(name)
        if claimed is None:
            found = module_to_file.get(name, sibling)
            return found or next((f for r in (top, "", "src") for f in under(r)), None)
        return next((f for f in [*siblings, *under(top)] if f in claimed), None)

    parsed_files: list[_ParsedFile] = []
    failed_files: list[str] = []

    def _fail(rel: str, warning: dict[str, Any]) -> None:
        warnings.append(warning)
        if rel not in failed_files:
            failed_files.append(rel)

    for abs_path, rel_posix in discovered:
        try:
            size_bytes = abs_path.stat().st_size
            if size_bytes > MAX_SOURCE_FILE_BYTES:
                _fail(
                    rel_posix,
                    {
                        "kind": "file_too_large",
                        "file": rel_posix,
                        "size_bytes": size_bytes,
                        "message": (
                            f"File is {size_bytes} bytes, larger than the "
                            f"{MAX_SOURCE_FILE_BYTES}-byte scan limit; skipped."
                        ),
                    },
                )
                continue
            source_text = abs_path.read_text(encoding="utf-8")
            tree = ast.parse(source_text, filename=rel_posix)
            desc = _first_docstring_line(tree, fallback=f"Python module {rel_posix}")
        except (SyntaxError, ValueError) as exc:
            # ValueError covers source containing null bytes on older Pythons.
            # UnicodeDecodeError is a ValueError subclass: report it as a read error.
            if isinstance(exc, UnicodeDecodeError):
                _fail(rel_posix, {"kind": "read_error", "file": rel_posix, "message": str(exc)})
                continue
            _fail(
                rel_posix,
                {
                    "kind": "syntax_error",
                    "file": rel_posix,
                    "line": getattr(exc, "lineno", None),
                    "message": str(exc),
                },
            )
            continue
        except OSError as exc:
            _fail(rel_posix, {"kind": "read_error", "file": rel_posix, "message": str(exc)})
            continue
        except (MemoryError, RecursionError) as exc:
            _fail(
                rel_posix,
                {
                    "kind": "parse_resource_error",
                    "file": rel_posix,
                    "message": f"{type(exc).__name__}: {exc}",
                },
            )
            continue

        parsed_files.append(
            _ParsedFile(
                rel_posix=rel_posix,
                parent_module=file_to_parent_module[rel_posix],
                package_name=file_to_package[rel_posix],
                tree=tree,
                file_description=desc,
            )
        )

    # Extract top-level ClassDefs using always-canonical <file_path>:<ClassName> IDs
    raw_class_defs: list[tuple[_ParsedFile, ast.ClassDef]] = []
    for pf in parsed_files:
        for stmt in pf.tree.body:
            if isinstance(stmt, ast.ClassDef):
                raw_class_defs.append((pf, stmt))

    local_classes: dict[str, dict[str, str]] = defaultdict(dict)
    class_nodes: list[dict[str, Any]] = []
    class_part_of_edges: list[dict[str, Any]] = []

    for pf, cls_node in raw_class_defs:
        if cls_node.name in local_classes[pf.rel_posix]:
            continue
        cls_id = f"{pf.rel_posix}:{cls_node.name}"
        local_classes[pf.rel_posix][cls_node.name] = cls_id
        cls_desc = _first_docstring_line(
            cls_node, fallback=f"Class {cls_node.name} in {pf.rel_posix}"
        )
        class_nodes.append(
            {
                "node_id": cls_id,
                "node_type": NodeType.CLASS.value,
                "description": cls_desc,
                "metadata": dict(AST_METADATA),
            }
        )
        class_part_of_edges.append(
            {
                "source": cls_id,
                "target": pf.rel_posix,
                "relation": "part_of",
                "metadata": dict(AST_METADATA),
            }
        )

    # Collect file nodes, part_of edges, imports (depends_on), and symbol tables
    file_nodes: list[dict[str, Any]] = []
    file_part_of_edges: list[dict[str, Any]] = []
    depends_on_pairs: set[tuple[str, str]] = set()
    symbol_imports: dict[str, dict[str, tuple[str, str]]] = defaultdict(dict)
    module_aliases: dict[str, dict[str, str]] = defaultdict(dict)
    # Names a module only imports under TYPE_CHECKING and serves lazily (module __getattr__).
    # They say which class an importer of that module gets; they are never import edges.
    lazy_exports: dict[str, dict[str, tuple[str, str]]] = defaultdict(dict)

    for pf in parsed_files:
        file_nodes.append(
            {
                "node_id": pf.rel_posix,
                "node_type": NodeType.FILE.value,
                "description": pf.file_description,
                "metadata": dict(AST_METADATA),
            }
        )
        if pf.parent_module is not None:
            file_part_of_edges.append(
                {
                    "source": pf.rel_posix,
                    "target": pf.parent_module,
                    "relation": "part_of",
                    "metadata": dict(AST_METADATA),
                }
            )

        try:
            file_imports = _collect_import_nodes(pf.tree.body, include_type_checking)
            bound_names, type_checking_imports = _module_level_bindings(pf.tree.body)
        except RecursionError as exc:
            _fail(
                pf.rel_posix,
                {
                    "kind": "analysis_error",
                    "file": pf.rel_posix,
                    "message": f"Import extraction failed ({type(exc).__name__}: {exc}); file edges skipped.",
                },
            )
            continue

        for imp in file_imports:
            if isinstance(imp, ast.Import):
                for alias in imp.names:
                    target_file = _module_file(alias.name, pf.rel_posix)
                    if target_file is not None and target_file != pf.rel_posix:
                        depends_on_pairs.add((pf.rel_posix, target_file))
                        bind_name = alias.asname or alias.name.split(".")[0]
                        if alias.asname or "." not in alias.name:
                            module_aliases[pf.rel_posix][bind_name] = target_file
            elif isinstance(imp, ast.ImportFrom):
                base_mod = _resolve_relative_base(pf.package_name, imp.module, imp.level)
                if not base_mod:
                    continue
                for alias in imp.names:
                    if alias.name == "*":
                        target_file = _module_file(base_mod, pf.rel_posix)
                        if target_file is not None and target_file != pf.rel_posix:
                            depends_on_pairs.add((pf.rel_posix, target_file))
                            for exported_sym, exported_id in local_classes.get(
                                target_file, {}
                            ).items():
                                symbol_imports[pf.rel_posix][exported_sym] = (
                                    target_file,
                                    exported_sym,
                                )
                        continue

                    sub_mod = f"{base_mod}.{alias.name}"
                    sub_file = _module_file(sub_mod, pf.rel_posix)
                    if sub_file is None and sub_mod in ambiguous_modules:
                        continue  # never fall back to the package file for an unclear submodule
                    base_file = _module_file(base_mod, pf.rel_posix)
                    local_name = alias.asname or alias.name

                    if sub_file is not None:
                        if sub_file != pf.rel_posix:
                            depends_on_pairs.add((pf.rel_posix, sub_file))
                        module_aliases[pf.rel_posix][local_name] = sub_file
                    elif base_file is not None:
                        if base_file != pf.rel_posix:
                            depends_on_pairs.add((pf.rel_posix, base_file))
                        symbol_imports[pf.rel_posix][local_name] = (base_file, alias.name)

        for imp in type_checking_imports:
            base_mod = _resolve_relative_base(pf.package_name, imp.module, imp.level)
            base_file = _module_file(base_mod, pf.rel_posix) if base_mod else None
            if base_file is None:
                continue
            for alias in imp.names:
                local_name = alias.asname or alias.name
                if alias.name != "*" and local_name not in bound_names:
                    lazy_exports[pf.rel_posix][local_name] = (base_file, alias.name)

    def _resolve_class_symbol(
        file_path: str, sym_name: str, depth: int = 0, *, lazy: bool = True
    ) -> str | None:
        """Class that ``sym_name`` means in ``file_path``; ``lazy=False`` for the file's own code,
        where a TYPE_CHECKING name does not exist at run time."""
        if depth > 3:
            return None
        direct = local_classes.get(file_path, {}).get(sym_name)
        if direct is not None:
            return direct
        imported = symbol_imports.get(file_path, {}).get(sym_name)
        if imported is None and lazy:
            imported = lazy_exports.get(file_path, {}).get(sym_name)
        if imported is not None:
            target_file, orig_name = imported
            return _resolve_class_symbol(target_file, orig_name, depth + 1)
        return None

    def _resolve_base_expr(file_path: str, expr: ast.expr) -> str | None:
        parts = _flatten_attr_chain(expr)
        if not parts:
            return None
        if len(parts) == 1:
            return _resolve_class_symbol(file_path, parts[0], lazy=False)
        attr_name = parts[-1]
        mod_parts = parts[:-1]
        dotted_mod = ".".join(mod_parts)
        mod_file = _module_file(dotted_mod, file_path)
        if mod_file is not None:
            return _resolve_class_symbol(mod_file, attr_name)
        if len(mod_parts) == 1 and mod_parts[0] in module_aliases.get(file_path, {}):
            target_file = module_aliases[file_path][mod_parts[0]]
            return _resolve_class_symbol(target_file, attr_name)
        return None

    # Resolve internal class inheritance (inherits_from)
    inherits_pairs: set[tuple[str, str]] = set()
    for pf, cls_node in raw_class_defs:
        child_id = local_classes[pf.rel_posix][cls_node.name]
        try:
            cls_pairs: set[tuple[str, str]] = set()
            for base_expr in cls_node.bases:
                base_id = _resolve_base_expr(pf.rel_posix, base_expr)
                if base_id is not None and base_id != child_id:
                    cls_pairs.add((child_id, base_id))
        except RecursionError as exc:
            _fail(
                pf.rel_posix,
                {
                    "kind": "analysis_error",
                    "file": pf.rel_posix,
                    "message": (
                        f"Class base resolution failed for {cls_node.name} "
                        f"({type(exc).__name__}: {exc}); inheritance edges skipped."
                    ),
                },
            )
            continue
        inherits_pairs.update(cls_pairs)

    depends_on_edges = [
        {
            "source": src,
            "target": tgt,
            "relation": "depends_on",
            "metadata": dict(AST_METADATA),
        }
        for src, tgt in sorted(depends_on_pairs)
    ]
    inherits_edges = [
        {
            "source": src,
            "target": tgt,
            "relation": "inherits_from",
            "metadata": dict(AST_METADATA),
        }
        for src, tgt in sorted(inherits_pairs)
    ]

    all_nodes = [*module_nodes, *file_nodes, *class_nodes]
    all_edges = [
        *module_edges,
        *file_part_of_edges,
        *class_part_of_edges,
        *depends_on_edges,
        *inherits_edges,
    ]

    return ScanResult(
        files_scanned=len(discovered),
        nodes=all_nodes,
        edges=all_edges,
        warnings=warnings,
        failed_files=sorted(failed_files),
    )


def _tombstone_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    """Metadata of an AST-managed node that went missing on disk but keeps manual edges."""
    return {**metadata, STATUS_KEY: STATUS_MISSING_ON_DISK}


def _revive_metadata(existing: dict[str, Any], item_meta: dict[str, Any]) -> dict[str, Any]:
    """Metadata of a tombstone whose source reappeared: drop status, merge fresh AST keys."""
    return {k: v for k, v in existing.items() if k != STATUS_KEY} | item_meta


def _apply_nodes_in_place(
    staged: LayeredKnowledgeGraph,
    nodes: list[dict[str, Any]],
) -> tuple[int, int, int]:
    """Upsert nodes directly into an already-cloned staged graph without extra cloning.

    Returns ``(created, updated, revived)``. Items flagged ``_revive`` revive tombstones;
    items flagged ``_manual_fill`` only fill a blank description on a manual node (no
    AST metadata is merged into nodes AST sync does not own).
    """
    nodes_created = 0
    nodes_updated = 0
    nodes_revived = 0
    for item in nodes:
        raw_id = item.get("node_id", item.get("id"))
        raw_type = item.get("node_type", item.get("type"))
        resolved_type = staged._parse_node_type(raw_type)
        canonical_id = normalize_node_id(raw_id, resolved_type)
        meta = item.get("metadata")
        desc = item.get("description")
        if item.get("_manual_fill"):
            staged.update_node(canonical_id, description=desc)
            nodes_updated += 1
            continue
        if item.get("_revive"):
            existing = staged._nodes[canonical_id]
            staged.update_node(
                canonical_id,
                description=desc,
                metadata=_revive_metadata(existing.metadata, meta or {}),
                merge_metadata=False,
            )
            nodes_revived += 1
            continue
        if canonical_id in staged._nodes:
            staged.update_node(
                canonical_id,
                description=desc,
                metadata=meta,
                merge_metadata=True,
            )
            nodes_updated += 1
        else:
            staged.add_node(
                node_id=canonical_id,
                node_type=resolved_type,
                description="" if desc is None else desc,
                metadata=meta,
            )
            nodes_created += 1
    return nodes_created, nodes_updated, nodes_revived


def _upsert_edge_in_place(
    staged: LayeredKnowledgeGraph,
    src_id: str,
    tgt_id: str,
    rel: str,
    meta: dict[str, Any] | None,
) -> tuple[bool, bool]:
    key = (src_id, tgt_id, rel)
    existing = staged._edges.get(key)
    if existing is not None:
        if meta:
            merged_meta = {**existing.metadata, **meta}
            if merged_meta != existing.metadata:
                staged._edges[key] = Edge(
                    source=src_id,
                    target=tgt_id,
                    relation=rel,
                    metadata=merged_meta,
                )
                return False, True
        return False, False
    staged.add_edge(src_id, tgt_id, rel, metadata=meta)
    return True, False


def _apply_edges_with_cycle_resilience(
    staged: LayeredKnowledgeGraph,
    edges: list[dict[str, Any]],
    warnings: list[dict[str, Any]],
    record_cycle_fallbacks: bool = True,
) -> tuple[int, int, set[tuple[str, str, str]]]:
    edges_created = 0
    edges_updated = 0
    applied_keys: set[tuple[str, str, str]] = set()

    for item in edges:
        src = item["source"]
        tgt = item["target"]
        rel = item["relation"]
        meta = item.get("metadata")
        src_id = staged.get_node(src).id
        tgt_id = staged.get_node(tgt).id
        try:
            created, updated = _upsert_edge_in_place(staged, src_id, tgt_id, rel, meta)
            edges_created += int(created)
            edges_updated += int(updated)
            applied_keys.add((src_id, tgt_id, rel))
        except CycleDetectedError as exc:
            fallback_recorded = False
            if (
                record_cycle_fallbacks
                and rel == "depends_on"
                and staged.registry.is_relation_active("related_to")
            ):
                fb_meta = {
                    MANAGED_BY_KEY: MANAGED_BY_VALUE,
                    "reason": "cycle_fallback",
                    "original_relation": "depends_on",
                }
                fb_created, fb_updated = _upsert_edge_in_place(
                    staged, src_id, tgt_id, "related_to", fb_meta
                )
                edges_created += int(fb_created)
                edges_updated += int(fb_updated)
                applied_keys.add((src_id, tgt_id, "related_to"))
                fallback_recorded = True
            warnings.append(
                {
                    "kind": "cycle_skipped",
                    "source": src,
                    "target": tgt,
                    "relation": rel,
                    "cycle_path": exc.cycle_path,
                    "fallback_recorded": fallback_recorded,
                    "message": str(exc),
                }
            )
    return edges_created, edges_updated, applied_keys


def _find_legacy_class_migrations(
    graph: LayeredKnowledgeGraph,
    scan_nodes: list[dict[str, Any]],
) -> dict[str, str]:
    """Identify bare legacy CLASS nodes that map to canonical <file>:<ClassName> nodes."""
    scanned_by_file_and_name: dict[tuple[str, str], str] = {}
    for item in scan_nodes:
        if item["node_type"] != NodeType.CLASS.value:
            continue
        cid = item["node_id"]
        if ":" not in cid:
            continue
        file_part, cls_name = cid.rsplit(":", 1)
        scanned_by_file_and_name[(file_part, cls_name)] = cid

    part_of_out = graph._outgoing.get("part_of", {})
    migrations: dict[str, str] = {}
    for nid, node in graph._nodes.items():
        if node.type != NodeType.CLASS or ":" in nid:
            continue
        for target_file in sorted(part_of_out.get(nid, ())):
            canon = scanned_by_file_and_name.get((target_file, nid))
            if canon is not None:
                migrations[nid] = canon
                break
    return migrations


def _compute_sync_diff(
    graph: LayeredKnowledgeGraph,
    scan_nodes: list[dict[str, Any]],
    active_edges: list[dict[str, Any]],
    legacy_migrations: dict[str, str],
    prune: bool,
    record_cycle_fallbacks: bool = True,
    failed_files: list[str] | tuple[str, ...] = (),
) -> dict[str, Any]:
    """Compute minimal node/edge delta in memory prior to cloning the graph.

    Ownership rules:
    - AST sync never adopts or retypes a node it did not create. An existing node with a
      different type is an ID/type collision (skipped with a warning, never pruned); a
      same-type manual node only gets a blank description filled.
    - Files that failed to parse in this scan are protected: their nodes and existing AST
      edges are neither pruned nor tombstoned.
    - With ``prune=True``, a missing AST node that still has manual (semantic) edges is
      tombstoned instead of deleted; an existing tombstone is reported as still missing.
    """
    migrating_to_legacy = {canon: legacy for legacy, canon in legacy_migrations.items()}
    nodes_to_create: list[dict[str, Any]] = []
    nodes_to_update: list[dict[str, Any]] = []
    desired_node_ids: set[str] = set()
    collided_ids: set[str] = set()
    collision_warnings: list[dict[str, Any]] = []

    for item in scan_nodes:
        ntype = NodeType(item["node_type"])
        cid = normalize_node_id(item["node_id"], ntype)
        desired_node_ids.add(cid)
        item_meta = item.get("metadata") or {}
        existing = graph._nodes.get(cid)

        if existing is None:
            node_copy = dict(item)
            legacy_id = migrating_to_legacy.get(cid)
            if legacy_id is not None and legacy_id in graph._nodes:
                legacy_node = graph._nodes[legacy_id]
                if legacy_node.description.strip():
                    node_copy["description"] = legacy_node.description
                node_copy["metadata"] = {**legacy_node.metadata, **item_meta}
            nodes_to_create.append(node_copy)
            continue

        if existing.type != ntype:
            collided_ids.add(cid)
            managed_value = existing.metadata.get(MANAGED_BY_KEY)
            collision_warnings.append(
                {
                    "kind": "id_type_collision",
                    "node_id": cid,
                    "existing_type": existing.type.value,
                    "ast_type": ntype.value,
                    "managed_by": managed_value,
                    "message": (
                        "AST sync skipped this node and its AST edges. Rename the manual node, "
                        "or retype it with kg_upsert_batch(allow_type_change=True)."
                    ),
                }
            )
            continue

        if not is_ast_managed(existing.metadata):
            # Manual node of the same type: never adopt it; only fill a blank description.
            if not existing.description.strip():
                ast_desc = item.get("description", "")
                if ast_desc != existing.description:
                    nodes_to_update.append(
                        {
                            "node_id": cid,
                            "node_type": ntype.value,
                            "description": ast_desc,
                            "_manual_fill": True,
                        }
                    )
            continue

        if is_tombstone(existing):
            node_copy = dict(item)
            node_copy["_revive"] = True
            if existing.description.strip():
                node_copy.pop("description", None)
            nodes_to_update.append(node_copy)
            continue

        effective_desc = (
            existing.description
            if existing.description.strip()
            else item.get("description", "")
        )
        merged_meta = {**existing.metadata, **item_meta}
        if existing.description != effective_desc or existing.metadata != merged_meta:
            node_copy = dict(item)
            if existing.description.strip():
                node_copy.pop("description", None)
            nodes_to_update.append(node_copy)

    # Files that failed to parse keep their existing nodes and AST edges this round.
    protected_ids: set[str] = set()
    for file_id in failed_files:
        if file_id in graph._nodes:
            protected_ids.add(file_id)
        prefix = f"{file_id}:"
        protected_ids.update(nid for nid in graph._nodes if nid.startswith(prefix))

    known_ids = set(graph._nodes)
    for item in nodes_to_create:
        known_ids.add(normalize_node_id(item["node_id"], NodeType(item["node_type"])))

    edges_to_create: list[dict[str, Any]] = []
    edges_to_update: list[dict[str, Any]] = []
    desired_edge_keys: set[tuple[str, str, str]] = set()

    related_active = record_cycle_fallbacks and graph.registry.is_relation_active("related_to")
    for item in active_edges:
        key = (item["source"], item["target"], item["relation"])
        desired_edge_keys.add(key)
        if key[0] in collided_ids or key[1] in collided_ids:
            # Never attach AST edges to a node AST sync does not own under that type;
            # pre-existing ones stay (the key is desired, so it is not pruned).
            continue
        if key[0] not in known_ids or key[1] not in known_ids:
            # Endpoint was never synced (e.g. a file that failed to parse on first sync).
            continue
        item_meta = item.get("metadata") or {}
        existing_edge = graph._edges.get(key)

        if existing_edge is None:
            if related_active and item["relation"] == "depends_on":
                fb_key = (item["source"], item["target"], "related_to")
                fb_edge = graph._edges.get(fb_key)
                if (
                    fb_edge is not None
                    and fb_edge.metadata.get(MANAGED_BY_KEY) == MANAGED_BY_VALUE
                    and fb_edge.metadata.get("reason") == "cycle_fallback"
                    and fb_edge.metadata.get("original_relation") == "depends_on"
                    and (
                        item["source"] == item["target"]
                        or graph._find_directed_path(item["target"], item["source"], "depends_on")
                        is not None
                    )
                ):
                    desired_edge_keys.add(fb_key)
                    continue
            edges_to_create.append(dict(item))
        else:
            merged_meta = {**existing_edge.metadata, **item_meta}
            if existing_edge.metadata != merged_meta:
                edges_to_update.append(dict(item))

    if protected_ids:
        for key in graph._edges:
            if key[0] in protected_ids or key[1] in protected_ids:
                desired_edge_keys.add(key)

    edges_to_prune: list[tuple[str, str, str]] = []
    nodes_to_prune: list[str] = []
    nodes_to_tombstone: list[str] = []
    tombstones_still_missing: list[str] = []
    semantic_edges: dict[str, list[Edge]] = {}
    if prune:
        for key, edge in graph._edges.items():
            if (
                edge.metadata.get(MANAGED_BY_KEY) == MANAGED_BY_VALUE
                and key not in desired_edge_keys
                and key[0] not in legacy_migrations
                and key[1] not in legacy_migrations
            ):
                edges_to_prune.append(key)
        for nid, node in graph._nodes.items():
            if (
                not is_ast_managed(node.metadata)
                or nid in desired_node_ids
                or nid in legacy_migrations
                or nid in protected_ids
            ):
                continue
            manual_edges = graph._semantic_incident_edges(nid)
            if manual_edges:
                semantic_edges[nid] = manual_edges
                if is_tombstone(node):
                    tombstones_still_missing.append(nid)
                else:
                    nodes_to_tombstone.append(nid)
            else:
                nodes_to_prune.append(nid)

    return {
        "nodes_to_create": nodes_to_create,
        "nodes_to_update": nodes_to_update,
        "edges_to_create": edges_to_create,
        "edges_to_update": edges_to_update,
        "edges_to_prune": edges_to_prune,
        "nodes_to_prune": nodes_to_prune,
        "nodes_to_tombstone": sorted(nodes_to_tombstone),
        "tombstones_still_missing": sorted(tombstones_still_missing),
        "semantic_edges": semantic_edges,
        "collision_warnings": collision_warnings,
    }


def sync_python_project(
    graph: LayeredKnowledgeGraph,
    storage: GraphStorage | None,
    root_dir: str | Path,
    prune: bool = False,
    dry_run: bool = False,
    include_type_checking: bool = False,
    migrate_legacy_class_ids: bool = True,
    exclude_dirs: set[str] | None = None,
    record_cycle_fallbacks: bool = True,
) -> dict[str, Any]:
    """Synchronize Python AST code skeleton into graph, preserving semantic knowledge."""
    scan = scan_python_project(
        root_dir=root_dir,
        exclude_dirs=exclude_dirs,
        include_type_checking=include_type_checking,
    )
    return apply_sync_scan(
        graph,
        storage,
        scan,
        prune=prune,
        dry_run=dry_run,
        migrate_legacy_class_ids=migrate_legacy_class_ids,
        record_cycle_fallbacks=record_cycle_fallbacks,
    )


def apply_sync_scan(
    graph: LayeredKnowledgeGraph,
    storage: GraphStorage | None,
    scan: ScanResult,
    *,
    prune: bool,
    dry_run: bool,
    migrate_legacy_class_ids: bool = True,
    record_cycle_fallbacks: bool = True,
    commit: Callable[[LayeredKnowledgeGraph], None] | None = None,
) -> dict[str, Any]:
    """Apply a filesystem scan to graph under its lock: diff, stage, persist, then swap.

    The diff is computed from the live graph while holding ``graph.lock``, so edits made
    between the (lock-free) scan and this call are already included. When something
    changed, the staged graph is persisted first (via ``commit`` when given, else
    ``storage.save``) and only then swapped into ``graph``. A warm no-op performs zero
    ``graph.clone()`` and zero ``storage.save()`` calls.
    """
    with graph.lock:
        warnings = list(scan.warnings)

        active_edges: list[dict[str, Any]] = []
        skipped_inactive: set[str] = set()
        for edge in scan.edges:
            rel = edge["relation"]
            if graph.registry.is_relation_active(rel):
                active_edges.append(edge)
            else:
                skipped_inactive.add(rel)

        for rel in sorted(skipped_inactive):
            warnings.append(
                {
                    "kind": "inactive_relation_skipped",
                    "relation": rel,
                    "message": f"Relation '{rel}' is disabled in active LayerRegistry; edges skipped.",
                }
            )

        legacy_migrations = (
            _find_legacy_class_migrations(graph, scan.nodes)
            if migrate_legacy_class_ids
            else {}
        )
        diff = _compute_sync_diff(
            graph=graph,
            scan_nodes=scan.nodes,
            active_edges=active_edges,
            legacy_migrations=legacy_migrations,
            prune=prune,
            record_cycle_fallbacks=record_cycle_fallbacks,
            failed_files=scan.failed_files,
        )
        warnings.extend(diff["collision_warnings"])

        nodes_to_upsert = [*diff["nodes_to_create"], *diff["nodes_to_update"]]
        edges_to_upsert = [*diff["edges_to_create"], *diff["edges_to_update"]]
        edges_to_prune: list[tuple[str, str, str]] = diff["edges_to_prune"]
        nodes_to_prune: list[str] = diff["nodes_to_prune"]
        nodes_to_tombstone: list[str] = diff["nodes_to_tombstone"]
        at_risk = _semantic_edges_at_risk(graph, diff, dry_run=dry_run)

        # Zero-clone fast path when nothing needs to be created, updated, migrated, pruned,
        # or tombstoned (tombstones that are still missing are a no-op).
        if (
            not nodes_to_upsert
            and not edges_to_upsert
            and not legacy_migrations
            and not edges_to_prune
            and not nodes_to_prune
            and not nodes_to_tombstone
        ):
            if not dry_run:
                _save_initial_file(graph, storage)
            return {
                "ok": True,
                "dry_run": dry_run,
                "changed": False,
                "files_scanned": scan.files_scanned,
                "nodes_created": 0,
                "nodes_updated": 0,
                "edges_created": 0,
                "edges_updated": 0,
                "nodes_pruned": 0,
                "edges_pruned": 0,
                "nodes_tombstoned": 0,
                "nodes_revived": 0,
                "semantic_edges_at_risk": at_risk,
                "warnings": warnings,
            }

        staged = graph.clone()
        nodes_created, nodes_updated, nodes_revived = _apply_nodes_in_place(
            staged, nodes_to_upsert
        )
        edges_created, edges_updated, _applied = _apply_edges_with_cycle_resilience(
            staged,
            edges_to_upsert,
            warnings,
            record_cycle_fallbacks=record_cycle_fallbacks,
        )

        # Migrate semantic edges from legacy bare class nodes to canonical <file>:<ClassName> IDs
        if legacy_migrations:
            semantic_rewires: list[tuple[str, str, str, dict[str, Any]]] = []
            for edge in staged.list_edges():
                if edge.metadata.get(MANAGED_BY_KEY) == MANAGED_BY_VALUE:
                    continue
                if edge.source in legacy_migrations or edge.target in legacy_migrations:
                    new_src = legacy_migrations.get(edge.source, edge.source)
                    new_tgt = legacy_migrations.get(edge.target, edge.target)
                    semantic_rewires.append((new_src, new_tgt, edge.relation, dict(edge.metadata)))

            for legacy_id in sorted(legacy_migrations):
                if legacy_id in staged._nodes:
                    staged.remove_node(legacy_id)

            for new_src, new_tgt, rel, meta in semantic_rewires:
                if (new_src, new_tgt, rel) not in staged._edges:
                    staged.add_edge(new_src, new_tgt, rel, metadata=meta)

        nodes_pruned = 0
        edges_pruned = 0
        if prune:
            for src, tgt, rel in sorted(edges_to_prune):
                if (src, tgt, rel) in staged._edges:
                    staged.remove_edge(src, tgt, rel)
                    edges_pruned += 1

            for nid in sorted(nodes_to_prune):
                if nid in staged._nodes:
                    rem = staged.remove_node(nid)
                    nodes_pruned += 1
                    edges_pruned += rem["removed_edges_count"]

        nodes_tombstoned = 0
        for nid in sorted(nodes_to_tombstone):
            node = staged._nodes.get(nid)
            if node is None:
                continue
            staged.update_node(
                nid, metadata=_tombstone_metadata(node.metadata), merge_metadata=False
            )
            nodes_tombstoned += 1
            warnings.append(
                {
                    "kind": "tombstoned_missing_on_disk",
                    "node_id": nid,
                    "semantic_edge_count": len(diff["semantic_edges"][nid]),
                    "message": (
                        f"File/class is missing on disk but has "
                        f"{len(diff['semantic_edges'][nid])} manual edge(s); kept as tombstone. "
                        "Re-link with kg_relink_node or retire with kg_remove_node."
                    ),
                }
            )

        changed = (
            nodes_created > 0
            or nodes_updated > 0
            or edges_created > 0
            or edges_updated > 0
            or nodes_pruned > 0
            or edges_pruned > 0
            or nodes_tombstoned > 0
            or nodes_revived > 0
            or bool(legacy_migrations)
        )

        if not dry_run:
            if changed:
                if commit is not None:
                    commit(staged)
                elif storage is not None:
                    storage.save(staged)
                    graph.commit_staged(staged)
                else:
                    graph.commit_staged(staged)
            else:
                _save_initial_file(graph, storage)

        return {
            "ok": True,
            "dry_run": dry_run,
            "changed": changed,
            "files_scanned": scan.files_scanned,
            "nodes_created": nodes_created,
            "nodes_updated": nodes_updated,
            "edges_created": edges_created,
            "edges_updated": edges_updated,
            "nodes_pruned": nodes_pruned,
            "edges_pruned": edges_pruned,
            "nodes_tombstoned": nodes_tombstoned,
            "nodes_revived": nodes_revived,
            "semantic_edges_at_risk": at_risk,
            "warnings": warnings,
        }


def _semantic_edges_at_risk(
    graph: LayeredKnowledgeGraph, diff: dict[str, Any], *, dry_run: bool
) -> list[dict[str, Any]]:
    """Describe manual edges attached to AST nodes that are missing on disk."""
    entries: list[dict[str, Any]] = []
    new_action = "would_tombstone" if dry_run else "tombstoned"
    actions = [(nid, new_action) for nid in diff["nodes_to_tombstone"]]
    actions.extend((nid, "still_missing") for nid in diff["tombstones_still_missing"])
    for nid, action in actions:
        edges = sorted(diff["semantic_edges"][nid], key=lambda e: (e.relation, e.source, e.target))
        entries.append(
            {
                "node_id": nid,
                "node_type": graph._nodes[nid].type.value,
                "action": action,
                "edges": [
                    {"source": e.source, "relation": e.relation, "target": e.target}
                    for e in edges
                ],
            }
        )
    entries.sort(key=lambda entry: entry["node_id"])
    return entries


def _save_initial_file(graph: LayeredKnowledgeGraph, storage: GraphStorage | None) -> None:
    """Write the graph once when its storage file does not exist yet (first-run behaviour)."""
    if storage is None or storage.path.exists():
        return
    try:
        storage.save(graph)
    except Exception as exc:
        raise PersistenceError(str(storage.path), exc) from exc


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m kg_mcp.ast_sync",
        description="Sync Python AST structure into a kg-mcp JSON knowledge graph.",
    )
    parser.add_argument("--root", default=".", help="Repository root directory to scan.")
    parser.add_argument(
        "--db-path",
        default="./kg_state.json",
        help="Path to the JSON graph state file (default: ./kg_state.json).",
    )
    parser.add_argument(
        "--prune",
        action="store_true",
        help="Prune stale ast_sync-managed nodes/edges missing from disk.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Compute planned diff without mutating the graph or writing to disk.",
    )
    parser.add_argument(
        "--include-type-checking",
        action="store_true",
        help="Include imports guarded by if TYPE_CHECKING blocks.",
    )
    parser.add_argument(
        "--layers",
        default=None,
        help="Comma-separated layer packs to enable (default: all).",
    )
    parser.add_argument(
        "--strict-types",
        action="store_true",
        help="Enforce strict NodeType endpoint validation.",
    )
    parser.add_argument(
        "--exclude-dir",
        action="append",
        default=None,
        help="Directory name or glob pattern to exclude (repeatable).",
    )
    parser.add_argument(
        "--no-cycle-fallbacks",
        dest="record_cycle_fallbacks",
        action="store_false",
        default=True,
        help="Do not record related_to cycle_fallback edges when depends_on edges cycle.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for standalone or git-hook AST synchronization."""
    parser = _build_cli_parser()
    args = parser.parse_args(argv)

    registry = LayerRegistry(enabled_packs=parse_layers_spec(args.layers))
    graph = LayeredKnowledgeGraph(registry=registry, strict_types=args.strict_types)
    storage = GraphStorage(path=args.db_path)
    storage.load(graph)

    summary = sync_python_project(
        graph=graph,
        storage=storage,
        root_dir=args.root,
        prune=args.prune,
        dry_run=args.dry_run,
        include_type_checking=args.include_type_checking,
        exclude_dirs=set(args.exclude_dir) if args.exclude_dir else None,
        record_cycle_fallbacks=args.record_cycle_fallbacks,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
