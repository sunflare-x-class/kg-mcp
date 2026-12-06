"""Atomic JSON persistence and snapshotting for LayeredKnowledgeGraph."""

from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from kg_mcp.engine import LayeredKnowledgeGraph
from kg_mcp.models import GraphValidationError

SCHEMA_VERSION = 1


class GraphStorage:
    """Handles human-readable atomic JSON persistence and snapshots."""

    def __init__(self, path: str | Path = "./kg_state.json") -> None:
        self.path = Path(path)

    def _serialize_graph(self, graph: LayeredKnowledgeGraph) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "saved_at": datetime.now(timezone.utc).isoformat(),
            "active_packs": graph.registry.active_pack_names(),
            "strict_types": graph.strict_types,
            "nodes": [node.model_dump(mode="json") for node in graph.list_nodes()],
            "edges": [edge.model_dump(mode="json") for edge in graph.list_edges()],
        }

    def _write_json_atomic(self, target_path: Path, payload: dict[str, Any]) -> Path:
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
            os.replace(tmp_path, target_path)
            tmp_path = None
        finally:
            if tmp_path is not None and os.path.exists(tmp_path):
                os.unlink(tmp_path)
        return target_path

    def save(self, graph: LayeredKnowledgeGraph) -> Path:
        """Persist the full graph atomically to self.path."""
        payload = self._serialize_graph(graph)
        return self._write_json_atomic(self.path, payload)

    def load(
        self,
        graph: LayeredKnowledgeGraph,
        skip_inactive_relations: bool = False,
    ) -> bool:
        """Load graph state from self.path if it exists, validating every node and edge."""
        if not self.path.exists():
            return False

        try:
            raw_text = self.path.read_text(encoding="utf-8")
            payload = json.loads(raw_text)
        except (OSError, json.JSONDecodeError) as exc:
            raise GraphValidationError(
                f"Failed to read graph JSON from '{self.path}': {exc}"
            ) from exc

        if not isinstance(payload, dict):
            raise GraphValidationError(
                f"Invalid graph file '{self.path}': expected a JSON object."
            )

        nodes = payload.get("nodes", [])
        edges = payload.get("edges", [])
        if not isinstance(nodes, list) or not isinstance(edges, list):
            raise GraphValidationError(
                f"Invalid graph file '{self.path}': 'nodes' and 'edges' must be lists."
            )

        for entry in nodes:
            if not isinstance(entry, dict):
                raise GraphValidationError("Invalid node entry in JSON: expected object.")
            graph.add_node(
                node_id=entry["id"],
                node_type=entry["type"],
                description=entry.get("description", ""),
                metadata=entry.get("metadata", {}),
            )

        for entry in edges:
            if not isinstance(entry, dict):
                raise GraphValidationError("Invalid edge entry in JSON: expected object.")
            relation = entry["relation"]
            if skip_inactive_relations and not graph.registry.is_relation_active(relation):
                continue
            graph.add_edge(
                source=entry["source"],
                target=entry["target"],
                relation=relation,
                metadata=entry.get("metadata", {}),
            )

        return True

    def create_snapshot(
        self,
        graph: LayeredKnowledgeGraph,
        snapshot_dir: str | Path | None = None,
    ) -> Path:
        """Write an atomic timestamped snapshot of the current graph state."""
        directory = Path(snapshot_dir) if snapshot_dir is not None else self.path.parent
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        snapshot_path = directory / f"{self.path.stem}_{stamp}{self.path.suffix or '.json'}"
        payload = self._serialize_graph(graph)
        return self._write_json_atomic(snapshot_path, payload)
