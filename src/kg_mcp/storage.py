"""Atomic JSON persistence and snapshotting for LayeredKnowledgeGraph."""

from __future__ import annotations

import json
import logging
import os
import stat
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from kg_mcp.engine import LayeredKnowledgeGraph, parse_ast_scan
from kg_mcp.models import GraphValidationError, InternalToolError

SCHEMA_VERSION = 1

logger = logging.getLogger("kg_mcp")

# Captured once, single-threaded, at import time (os.umask can only be read by setting it).
_UMASK = os.umask(0)
os.umask(_UMASK)


class GraphStorage:
    """Handles human-readable atomic JSON persistence and snapshots."""

    def __init__(self, path: str | Path = "./kg_state.json", *, read_only: bool = False) -> None:
        self.path = Path(path)
        self.read_only = read_only

    def _refuse_write(self, target: Path) -> None:
        if self.read_only:
            raise InternalToolError(
                f"Graph storage is read-only (--read-only); refusing to write '{target}'."
            )

    def _serialize_graph(self, graph: LayeredKnowledgeGraph) -> dict[str, Any]:
        with graph.lock:
            live_and_dormant = [*graph.list_edges(), *graph.list_dormant_edges()]
            live_and_dormant.sort(key=lambda e: (e.relation, e.source, e.target))
            payload: dict[str, Any] = {
                "schema_version": SCHEMA_VERSION,
                "saved_at": datetime.now(timezone.utc).isoformat(),
                "active_packs": graph.registry.active_pack_names(),
                "strict_types": graph.strict_types,
            }
            # Build settings of the AST layer: written only while the layer still equals that scan.
            ast_scan = graph.current_ast_scan()
            if ast_scan is not None:
                payload["ast_scan"] = ast_scan
            payload["nodes"] = [node.model_dump(mode="json") for node in graph.list_nodes()]
            payload["edges"] = [edge.model_dump(mode="json") for edge in live_and_dormant]
            return payload

    def _write_json_atomic(self, target_path: Path, payload: dict[str, Any]) -> Path:
        self._refuse_write(target_path)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        serialized = json.dumps(payload, indent=2, sort_keys=False) + "\n"
        tmp_path: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=target_path.parent,
                prefix=f".{target_path.name}.",
                suffix=".tmp",
                delete=False,
            ) as tmp_file:
                tmp_path = tmp_file.name
                tmp_file.write(serialized)
                tmp_file.flush()
                os.fsync(tmp_file.fileno())
            # NamedTemporaryFile creates 0600 files: keep the existing file's mode, or use the
            # regular umask-derived mode for a new file.
            if target_path.exists():
                os.chmod(tmp_path, stat.S_IMODE(target_path.stat().st_mode))
            else:
                os.chmod(tmp_path, 0o666 & ~_UMASK)
            os.replace(tmp_path, target_path)
            tmp_path = None
            if os.name == "posix":
                try:
                    dir_fd = os.open(target_path.parent, os.O_RDONLY)
                    try:
                        os.fsync(dir_fd)
                    finally:
                        os.close(dir_fd)
                except OSError:
                    pass
        finally:
            if tmp_path is not None and os.path.exists(tmp_path):
                os.unlink(tmp_path)
        return target_path

    def save(self, graph: LayeredKnowledgeGraph) -> Path:
        """Persist the full graph (live and dormant edges) atomically to self.path."""
        self._refuse_write(self.path)
        payload = self._serialize_graph(graph)
        return self._write_json_atomic(self.path, payload)

    def load(
        self,
        graph: LayeredKnowledgeGraph,
        skip_inactive_relations: bool = False,
    ) -> bool:
        """Load graph state from self.path into an empty graph, validating every entry.

        Edges whose relation is inactive (disabled pack) or unknown are preserved as dormant
        and written back on save, unless ``skip_inactive_relations=True`` (then they are
        dropped). Loading happens on a fresh staging graph that is swapped in only on
        success, so a failure leaves ``graph`` empty.
        """
        with graph.lock:
            if graph.list_nodes() or graph.list_edges() or graph.list_dormant_edges():
                raise GraphValidationError("GraphStorage.load() requires an empty graph")

            if not self.path.exists():
                return False

            try:
                raw_text = self.path.read_text(encoding="utf-8")
                payload = json.loads(raw_text)
            except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise GraphValidationError(
                    f"Failed to read graph JSON from '{self.path}': {exc}"
                ) from exc

            if not isinstance(payload, dict):
                raise GraphValidationError(
                    f"Invalid graph file '{self.path}': expected a JSON object."
                )

            version = payload.get("schema_version", 1)
            if isinstance(version, bool) or not isinstance(version, int) or version < 1:
                raise GraphValidationError(
                    f"Invalid graph file '{self.path}': schema_version must be an integer >= 1."
                )
            if version > SCHEMA_VERSION:
                raise GraphValidationError(
                    f"Graph file '{self.path}' has schema_version={version}, newer than "
                    f"supported {SCHEMA_VERSION}; upgrade kg-mcp."
                )

            nodes = payload.get("nodes", [])
            edges = payload.get("edges", [])
            if not isinstance(nodes, list) or not isinstance(edges, list):
                raise GraphValidationError(
                    f"Invalid graph file '{self.path}': 'nodes' and 'edges' must be lists."
                )

            staged = LayeredKnowledgeGraph(registry=graph.registry, strict_types=graph.strict_types)
            for index, entry in enumerate(nodes):
                staged._load_node(index, entry)

            unknown_counts: dict[str, int] = {}
            for index, entry in enumerate(edges):
                if (
                    skip_inactive_relations
                    and isinstance(entry, dict)
                    and isinstance(entry.get("relation"), str)
                    and not graph.registry.is_relation_active(entry["relation"].strip())
                ):
                    continue
                status = staged._load_edge(index, entry)
                if status == "unknown":
                    rel = entry["relation"].strip()
                    unknown_counts[rel] = unknown_counts.get(rel, 0) + 1

            for rel, count in sorted(unknown_counts.items()):
                logger.warning(
                    "Preserving %d edge(s) with unknown relation '%s' as dormant", count, rel
                )

            # Settings are trusted only in their exact shape; the layer is fingerprinted as loaded,
            # so a later manual change to an AST node or edge drops them on the next save.
            staged.seal_ast_scan(parse_ast_scan(payload.get("ast_scan")))
            graph.commit_staged(staged)
            return True

    def create_snapshot(
        self,
        graph: LayeredKnowledgeGraph,
        snapshot_dir: str | Path | None = None,
    ) -> Path:
        """Write an atomic, uniquely named timestamped snapshot of the current graph state."""
        self._refuse_write(self.path)
        directory = Path(snapshot_dir) if snapshot_dir is not None else self.path.parent
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        suffix = self.path.suffix or ".json"
        base_stem = f"{self.path.stem}_{stamp}"
        snapshot_path = directory / f"{base_stem}{suffix}"
        counter = 1
        while snapshot_path.exists():
            snapshot_path = directory / f"{base_stem}_{counter}{suffix}"
            counter += 1
        payload = self._serialize_graph(graph)
        return self._write_json_atomic(snapshot_path, payload)
