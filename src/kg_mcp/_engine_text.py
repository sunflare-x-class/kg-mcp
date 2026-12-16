"""Pure string and node helpers (Markdown escaping, prefix and package buckets) for the read-only algorithms."""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Any

from kg_mcp.models import CONTROL_CHAR_RE, GraphValidationError, Node, NodeType


#: Any whitespace other than a single inner space (what " ".join(text.split()) would change).
_NEEDS_FLATTEN_RE = re.compile(r"[^\S ]|  |^ | $")


def escape_controls(text: str) -> str:
    """Render control characters visibly (\\n, \\t, \\uXXXX) so they cannot break lines."""
    if CONTROL_CHAR_RE.search(text) is None:
        return text
    out = []
    for ch in text:
        if ch == "\n":
            out.append("\\n")
        elif ch == "\r":
            out.append("\\r")
        elif ch == "\t":
            out.append("\\t")
        elif CONTROL_CHAR_RE.match(ch):
            out.append(f"\\u{ord(ch):04x}")
        else:
            out.append(ch)
    return "".join(out)


def md_code_span(text: str) -> str:
    """Render text as a valid Markdown code span, whatever backticks it contains."""
    text = escape_controls(text)
    if "`" not in text:
        return f"`{text}`"
    longest = max((len(m) for m in re.findall(r"`+", text)), default=0)
    fence = "`" * (longest + 1)
    pad = " " if text.startswith("`") or text.endswith("`") else ""
    return f"{fence}{pad}{text}{pad}{fence}"


def md_single_line(text: str, limit: int) -> str:
    """Collapse text to one whitespace-normalized line of at most ``limit`` characters."""
    if (
        len(text) <= limit
        and _NEEDS_FLATTEN_RE.search(text) is None
        and CONTROL_CHAR_RE.search(text) is None
    ):
        return text  # already a single, normalized line
    flat = " ".join(CONTROL_CHAR_RE.sub(" ", text).split())
    return flat if len(flat) <= limit else flat[: limit - 3] + "..."


def validate_no_control_chars(value: str, field_name: str = "node_id") -> None:
    if CONTROL_CHAR_RE.search(value):
        raise GraphValidationError(
            f"{field_name} must not contain control characters (newline, tab, etc.)."
        )


def normalize_prefix(raw: str, field_name: str = "prefix") -> str:
    """Normalize a path/ID prefix while preserving an explicit trailing '/'."""
    if not isinstance(raw, str):
        raise GraphValidationError(f"{field_name} must be a non-empty string.")
    validate_no_control_chars(raw, field_name)
    norm = re.sub(r"/+", "/", raw.strip().replace("\\", "/"))
    while norm.startswith("./"):
        norm = norm[2:]
    if not norm:
        raise GraphValidationError(f"{field_name} must be a non-empty string.")
    return norm


def validate_offset(offset: int) -> None:
    if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
        raise GraphValidationError("offset must be an integer >= 0.")


def package_bucket(node_id: str, depth: int, base: str = "") -> str:
    """Directory bucket of a file/class ID: ``depth`` levels below ``base``.

    Without ``base``, one leading ``src/`` or ``lib/`` is skipped when counting levels but kept
    in the result, so a bucket is always a valid ``within`` prefix. Files directly in ``base``
    map to ``base``; repo-root files map to ``"."``. See ``_bucket_labels`` for display.
    """
    path = node_id.rsplit(":", 1)[0] if ":" in node_id else node_id
    directory = path[: path.rfind("/") + 1]
    root = base[: base.rfind("/") + 1]
    if root and directory.startswith(root):
        head, segments = root, directory[len(root):].split("/")[:-1]
    else:
        head, segments = "", directory.split("/")[:-1]
        if segments and segments[0] in ("src", "lib"):
            head, segments = f"{segments[0]}/", segments[1:]
    bucket = head + "".join(f"{segment}/" for segment in segments[:depth])
    return bucket or "."


def bucket_labels(buckets: Iterable[str]) -> dict[str, str]:
    """Display name per bucket, so that a name ending in ``/`` always covers its whole tree.

    A directory listed next to its own subdirectories holds only the files directly in it and
    is shown as ``dir/*``; ``within="dir/"`` would return more than that row counts.
    """
    names = set(buckets)
    parents = {
        name[: end + 1]
        for name in names
        for end in range(len(name) - 1)
        if name[end] == "/"
    }
    return {name: f"{name}*" if name in parents else name for name in names}


def flatten_metadata_values(value: Any) -> list[str]:
    if isinstance(value, dict):
        parts: list[str] = []
        for item in value.values():
            parts.extend(flatten_metadata_values(item))
        return parts
    if isinstance(value, (list, tuple, set)):
        parts = []
        for item in value:
            parts.extend(flatten_metadata_values(item))
        return parts
    if value is None:
        return []
    return [str(value)]


def local_name(node: Node) -> str:
    """The name a query_fields='name' search matches: file path, or the part after ':'."""
    if node.type == NodeType.FILE:
        return node.id
    return node.id.rsplit(":", 1)[-1]
