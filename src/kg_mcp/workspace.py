"""Workspace confinement helpers shared by kg_sync_python_ast and kg_read_symbol."""

from __future__ import annotations

import os
import posixpath
import re
from collections.abc import Sequence
from pathlib import Path, PurePosixPath

from kg_mcp.limits import MAX_NODE_ID_CHARS, MAX_SOURCE_FILE_BYTES
from kg_mcp.models import SCOPE_PYTHON_ONLY, GraphValidationError, WorkspaceViolationError


def resolve_in_workspace(root_dir: str, workspace_root: Path) -> Path:
    """Resolve root_dir (relative to workspace_root) and reject anything outside it.

    ``resolve()`` follows symlinks and normalizes ``..``, so a symlinked directory pointing
    outside the workspace, or a traversal, is rejected.
    """
    p = Path(root_dir)
    candidate = p if p.is_absolute() else workspace_root / p
    resolved = candidate.resolve()
    if resolved != workspace_root and not resolved.is_relative_to(workspace_root):
        raise WorkspaceViolationError(
            f"root_dir '{root_dir}' resolves to '{resolved}', outside workspace root "
            f"'{workspace_root}'. Start the server with --workspace-root to allow it."
        )
    return resolved


def resolve_file_in_workspace(
    path: str,
    workspace_root: Path,
    *,
    suffixes: Sequence[str] = (".py",),
    max_bytes: int = MAX_SOURCE_FILE_BYTES,
) -> Path:
    """Resolve a workspace-relative file path to an existing, readable, bounded source file.

    Rejects absolute paths, traversal and symlink escapes (``WorkspaceViolationError``), and
    missing files, non-files, other suffixes and files larger than ``max_bytes``
    (``GraphValidationError``).
    """
    if not isinstance(path, str) or not path.strip():
        raise GraphValidationError("file_path must be a non-empty string.")
    raw = path.strip().replace("\\", "/")
    if PurePosixPath(raw).is_absolute() or Path(raw).is_absolute() or raw[1:3] == ":/":
        raise WorkspaceViolationError(
            f"file_path '{path}' must be relative to the workspace root (a graph file ID)."
        )
    resolved = (workspace_root / raw).resolve()
    if not resolved.is_relative_to(workspace_root) or resolved == workspace_root:
        raise WorkspaceViolationError(
            f"file_path '{path}' resolves to '{resolved}', outside workspace root "
            f"'{workspace_root}'."
        )
    if suffixes and resolved.suffix not in suffixes:
        error = GraphValidationError(f"file_path '{path}' is not a {'/'.join(suffixes)} file.")
        if tuple(suffixes) == (".py",):
            error.scope_boundary = SCOPE_PYTHON_ONLY
        raise error
    if not resolved.is_file():
        raise GraphValidationError(
            f"file_path '{path}' does not exist under the workspace root '{workspace_root}'."
        )
    size = resolved.stat().st_size
    if size > max_bytes:
        raise GraphValidationError(
            f"file_path '{path}' is {size} bytes; the limit is {max_bytes}."
        )
    return resolved


def normalize_scope_argument(value: str, workspace_root: Path) -> tuple[str | None, str | None]:
    """Make a raw ``within`` argument relative to the workspace; returns ``(scope, correction)``.

    An empty value, ``"."``, ``"./"``, ``"/"`` and the workspace root itself mean the whole project: the
    scope is ``None``. An absolute path inside the workspace becomes relative. Anything else,
    absolute paths outside the workspace included, is returned unchanged, so that a scope that
    matches nothing is still an error.
    """
    if len(value) > MAX_NODE_ID_CHARS:
        return value, None
    raw = re.sub(r"/+", "/", value.strip(" \t\r\n").replace("\\", "/"))
    if posixpath.normpath(raw or ".") == ".":
        return None, f"within {value!r} → no scope (whole project)"
    if not (raw.startswith("/") or Path(raw).is_absolute()):
        return value, None
    if posixpath.normpath(raw) == "/":
        return None, f"within {value!r} → no scope (whole project)"
    root = workspace_root.as_posix()
    paths = [posixpath.normpath(raw)]
    try:  # the same place reached through a symlink (the workspace root is stored resolved)
        paths.append(Path(os.path.realpath(raw)).as_posix())
    except (OSError, ValueError):
        pass
    for path in paths:
        if path == root:
            return None, f"within {value!r} → no scope (it is the workspace root: whole project)"
        if path.startswith(f"{root.rstrip('/')}/"):
            relative = path[len(root.rstrip("/")) + 1 :] + ("/" if raw.endswith("/") else "")
            return relative, f"within {value!r} → {relative!r} (relative to the workspace root)"
    return value, None


__all__ = ["normalize_scope_argument", "resolve_file_in_workspace", "resolve_in_workspace"]
