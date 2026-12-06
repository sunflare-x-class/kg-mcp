"""Deterministic Python AST scanner and non-destructive hybrid graph syncer."""

from __future__ import annotations

import argparse
import ast
import fnmatch
import json
import os
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from kg_mcp.engine import LayeredKnowledgeGraph
from kg_mcp.models import (
    BatchValidationError,
    CycleDetectedError,
    GraphValidationError,
    NodeType,
    normalize_node_id,
)
from kg_mcp.registry import LayerRegistry, parse_layers_spec
from kg_mcp.storage import GraphStorage

MANAGED_BY_KEY = "managed_by"
MANAGED_BY_VALUE = "ast_sync"
AST_METADATA: dict[str, Any] = {MANAGED_BY_KEY: MANAGED_BY_VALUE}

DEFAULT_EXCLUDE_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "__pycache__",
        ".pytest_cache",
        "build",
        "dist",
        "*.egg-info",
        "node_modules",
    }
)


@dataclass
class ScanResult:
    """Read-only result of scanning a Python codebase via AST."""

    files_scanned: int
    nodes: list[dict[str, Any]] = field(default_factory=list)
    edges: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[dict[str, Any]] = field(default_factory=list)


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
    for dirpath, dirnames, filenames in os.walk(root_path):
        dirnames[:] = sorted(
            d for d in dirnames if not _is_excluded_dir(d, exclude_patterns)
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


def _build_package_hierarchy(
    discovered_files: list[tuple[Path, str]],
) -> tuple[
    dict[Path, str],
    dict[str, str | None],
    dict[str, str],
    dict[str, str | None],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    """Identify package/test modules, module->file map, and structural hierarchy edges."""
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
    module_nodes: list[dict[str, Any]] = []
    module_edges: list[dict[str, Any]] = []

    for pkg_dir in sorted(pkg_dirs, key=lambda p: (len(p.parts), p.as_posix())):
        parent_dir = pkg_dir.parent
        if parent_dir != Path(".") and parent_dir in dir_to_module:
            parent_mod = dir_to_module[parent_dir]
            mod_name = f"{parent_mod}.{pkg_dir.name}"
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
        module_nodes.append(
            {
                "node_id": mod_name,
                "node_type": NodeType.MODULE.value,
                "description": f"Python package/module {mod_name}",
                "metadata": dict(AST_METADATA),
            }
        )

    file_to_parent_module: dict[str, str | None] = {}
    module_to_file: dict[str, str] = {}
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
        pkg_mod = dir_to_module.get(parent)
        file_to_package[rel_posix] = pkg_mod or parent_mod

        if rel_path.name == "__init__.py" and pkg_mod is not None:
            module_to_file[pkg_mod] = rel_posix
        elif pkg_mod is not None:
            module_to_file[f"{pkg_mod}.{rel_path.stem}"] = rel_posix
        elif parent_mod is not None and rel_path.parts[0] == "tests":
            sub_parts = [*rel_path.relative_to("tests").parent.parts, rel_path.stem]
            module_to_file[f"{parent_mod}.{'.'.join(sub_parts)}"] = rel_posix
        else:
            module_to_file[rel_path.stem] = rel_posix

    return (
        dir_to_module,
        file_to_parent_module,
        module_to_file,
        file_to_package,
        module_nodes,
        module_edges,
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

    discovered = _discover_python_files(root_path, exclude_patterns)
    (
        _dir_to_module,
        file_to_parent_module,
        module_to_file,
        file_to_package,
        module_nodes,
        module_edges,
    ) = _build_package_hierarchy(discovered)

    warnings: list[dict[str, Any]] = []
    parsed_files: list[_ParsedFile] = []

    for abs_path, rel_posix in discovered:
        try:
            source_text = abs_path.read_text(encoding="utf-8")
            tree = ast.parse(source_text, filename=rel_posix)
        except SyntaxError as exc:
            warnings.append(
                {
                    "kind": "syntax_error",
                    "file": rel_posix,
                    "line": exc.lineno,
                    "message": str(exc),
                }
            )
            continue
        except (OSError, UnicodeDecodeError) as exc:
            warnings.append(
                {
                    "kind": "read_error",
                    "file": rel_posix,
                    "message": str(exc),
                }
            )
            continue

        desc = _first_docstring_line(tree, fallback=f"Python module {rel_posix}")
        parsed_files.append(
            _ParsedFile(
                rel_posix=rel_posix,
                parent_module=file_to_parent_module[rel_posix],
                package_name=file_to_package[rel_posix],
                tree=tree,
                file_description=desc,
            )
        )

    # First pass over parsed files: count top-level ClassDefs for collision-safe IDs
    raw_class_defs: list[tuple[_ParsedFile, ast.ClassDef]] = []
    class_name_counts: dict[str, int] = defaultdict(int)
    for pf in parsed_files:
        for stmt in pf.tree.body:
            if isinstance(stmt, ast.ClassDef):
                raw_class_defs.append((pf, stmt))
                class_name_counts[stmt.name] += 1

    # Assign unique class node IDs
    local_classes: dict[str, dict[str, str]] = defaultdict(dict)
    assigned_class_ids: set[str] = set()
    class_nodes: list[dict[str, Any]] = []
    class_part_of_edges: list[dict[str, Any]] = []

    for pf, cls_node in raw_class_defs:
        if class_name_counts[cls_node.name] > 1:
            stem = Path(pf.rel_posix).stem
            candidate = f"{stem}.{cls_node.name}"
            if candidate in assigned_class_ids:
                dotted = pf.rel_posix[:-3].replace("/", ".")
                candidate = f"{dotted}.{cls_node.name}"
            cls_id = candidate
            warnings.append(
                {
                    "kind": "class_name_collision",
                    "class_name": cls_node.name,
                    "qualified_id": cls_id,
                    "file": pf.rel_posix,
                    "message": (
                        f"Class '{cls_node.name}' appears in multiple files; "
                        f"qualified as '{cls_id}'."
                    ),
                }
            )
        else:
            cls_id = cls_node.name

        assigned_class_ids.add(cls_id)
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

        for imp in _collect_import_nodes(pf.tree.body, include_type_checking):
            if isinstance(imp, ast.Import):
                for alias in imp.names:
                    target_file = module_to_file.get(alias.name)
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
                        target_file = module_to_file.get(base_mod)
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
                    sub_file = module_to_file.get(sub_mod)
                    base_file = module_to_file.get(base_mod)
                    local_name = alias.asname or alias.name

                    if sub_file is not None:
                        if sub_file != pf.rel_posix:
                            depends_on_pairs.add((pf.rel_posix, sub_file))
                        module_aliases[pf.rel_posix][local_name] = sub_file
                    elif base_file is not None:
                        if base_file != pf.rel_posix:
                            depends_on_pairs.add((pf.rel_posix, base_file))
                        symbol_imports[pf.rel_posix][local_name] = (base_file, alias.name)

    def _resolve_class_symbol(
        file_path: str, sym_name: str, depth: int = 0
    ) -> str | None:
        if depth > 3:
            return None
        direct = local_classes.get(file_path, {}).get(sym_name)
        if direct is not None:
            return direct
        imported = symbol_imports.get(file_path, {}).get(sym_name)
        if imported is not None:
            target_file, orig_name = imported
            return _resolve_class_symbol(target_file, orig_name, depth + 1)
        return None

    def _resolve_base_expr(file_path: str, expr: ast.expr) -> str | None:
        parts = _flatten_attr_chain(expr)
        if not parts:
            return None
        if len(parts) == 1:
            return _resolve_class_symbol(file_path, parts[0])
        attr_name = parts[-1]
        mod_parts = parts[:-1]
        dotted_mod = ".".join(mod_parts)
        if dotted_mod in module_to_file:
            return _resolve_class_symbol(module_to_file[dotted_mod], attr_name)
        if len(mod_parts) == 1 and mod_parts[0] in module_aliases.get(file_path, {}):
            target_file = module_aliases[file_path][mod_parts[0]]
            return _resolve_class_symbol(target_file, attr_name)
        return None

    # Resolve internal class inheritance (inherits_from)
    inherits_pairs: set[tuple[str, str]] = set()
    for pf, cls_node in raw_class_defs:
        child_id = local_classes[pf.rel_posix][cls_node.name]
        for base_expr in cls_node.bases:
            base_id = _resolve_base_expr(pf.rel_posix, base_expr)
            if base_id is not None and base_id != child_id:
                inherits_pairs.add((child_id, base_id))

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
    )


def _apply_edges_with_cycle_resilience(
    staged: LayeredKnowledgeGraph,
    edges: list[dict[str, Any]],
    warnings: list[dict[str, Any]],
) -> tuple[int, int, set[tuple[str, str, str]]]:
    edges_created = 0
    edges_updated = 0
    applied_keys: set[tuple[str, str, str]] = set()

    for item in edges:
        src = item["source"]
        tgt = item["target"]
        rel = item["relation"]
        meta = item.get("metadata")
        try:
            counts = staged.upsert_batch(nodes=[], edges=[item])
            edges_created += counts["edges_created"]
            edges_updated += counts["edges_updated"]
            src_resolved = staged.get_node(src).id
            tgt_resolved = staged.get_node(tgt).id
            applied_keys.add((src_resolved, tgt_resolved, rel))
        except BatchValidationError as exc:
            if isinstance(exc.cause, CycleDetectedError):
                warnings.append(
                    {
                        "kind": "cycle_skipped",
                        "source": src,
                        "target": tgt,
                        "relation": rel,
                        "cycle_path": exc.cause.cycle_path,
                        "message": str(exc.cause),
                    }
                )
            else:
                raise
    return edges_created, edges_updated, applied_keys


def _graph_state_snapshot(
    graph: LayeredKnowledgeGraph,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return deterministic serialized nodes and edges for no-op diff detection."""
    return (
        [node.model_dump(mode="json") for node in graph.list_nodes()],
        [edge.model_dump(mode="json") for edge in graph.list_edges()],
    )


def sync_python_project(
    graph: LayeredKnowledgeGraph,
    storage: GraphStorage | None,
    root_dir: str | Path,
    prune: bool = False,
    dry_run: bool = False,
    include_type_checking: bool = False,
) -> dict[str, Any]:
    """Synchronize Python AST code skeleton into graph, preserving semantic knowledge."""
    scan = scan_python_project(
        root_dir=root_dir,
        include_type_checking=include_type_checking,
    )
    warnings = list(scan.warnings)

    before_snapshot = _graph_state_snapshot(graph)
    staged = graph.clone()
    prepared_nodes: list[dict[str, Any]] = []
    for item in scan.nodes:
        node_copy = dict(item)
        canonical_id = normalize_node_id(
            node_copy["node_id"], NodeType(node_copy["node_type"])
        )
        existing = staged._nodes.get(canonical_id)
        if existing is not None and existing.description.strip():
            node_copy.pop("description", None)
        prepared_nodes.append(node_copy)

    active_edges: list[dict[str, Any]] = []
    skipped_inactive: set[str] = set()
    for edge in scan.edges:
        rel = edge["relation"]
        if staged.registry.is_relation_active(rel):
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

    applied_edge_keys: set[tuple[str, str, str]] = set()
    try:
        batch_counts = staged.upsert_batch(nodes=prepared_nodes, edges=active_edges)
        nodes_created = batch_counts["nodes_created"]
        nodes_updated = batch_counts["nodes_updated"]
        edges_created = batch_counts["edges_created"]
        edges_updated = batch_counts["edges_updated"]
        for edge in active_edges:
            src_id = staged.get_node(edge["source"]).id
            tgt_id = staged.get_node(edge["target"]).id
            applied_edge_keys.add((src_id, tgt_id, edge["relation"]))
    except BatchValidationError as exc:
        if not isinstance(exc.cause, CycleDetectedError):
            raise
        node_counts = staged.upsert_batch(nodes=prepared_nodes, edges=[])
        nodes_created = node_counts["nodes_created"]
        nodes_updated = node_counts["nodes_updated"]
        edges_created, edges_updated, applied_edge_keys = _apply_edges_with_cycle_resilience(
            staged, active_edges, warnings
        )

    nodes_pruned = 0
    edges_pruned = 0
    if prune:
        scanned_node_ids = {
            normalize_node_id(item["node_id"], NodeType(item["node_type"]))
            for item in scan.nodes
        }
        stale_edges = [
            edge
            for edge in staged.list_edges()
            if edge.metadata.get(MANAGED_BY_KEY) == MANAGED_BY_VALUE
            and (edge.source, edge.target, edge.relation) not in applied_edge_keys
        ]
        for edge in stale_edges:
            staged.remove_edge(edge.source, edge.target, edge.relation)
            edges_pruned += 1

        stale_nodes = [
            node
            for node in staged.list_nodes()
            if node.metadata.get(MANAGED_BY_KEY) == MANAGED_BY_VALUE
            and node.id not in scanned_node_ids
        ]
        for node in stale_nodes:
            rem = staged.remove_node(node.id)
            nodes_pruned += 1
            edges_pruned += rem["removed_edges_count"]

    after_snapshot = _graph_state_snapshot(staged)
    changed = after_snapshot != before_snapshot

    if not dry_run:
        if changed:
            graph._nodes = staged._nodes
            graph._edges = staged._edges
            graph._outgoing = staged._outgoing
            graph._incoming = staged._incoming
        if storage is not None and (changed or not storage.path.exists()):
            storage.save(graph)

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
        "warnings": warnings,
    }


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
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
