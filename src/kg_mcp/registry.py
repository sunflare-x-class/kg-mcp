"""Modular registry for enabling, disabling, and inspecting relationship layer packs."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from kg_mcp.layers import BUILTIN_PACKS
from kg_mcp.models import (
    GraphValidationError,
    LayerPack,
    NodeType,
    RelationNotFoundError,
    RelationSpec,
)


def parse_layers_spec(raw: str | None) -> list[str] | None:
    """Parse a comma-separated layer pack specification string.

    Returns ``None`` if ``raw`` is ``None`` or empty/whitespace-only, indicating
    that all built-in packs should be enabled by default.
    """
    if raw is None:
        return None
    parts = [part.strip() for part in raw.split(",") if part.strip()]
    return parts if parts else None


class LayerRegistry:
    """Registry managing pluggable relationship LayerPacks and active relations."""

    def __init__(self, enabled_packs: Iterable[str] | None = None) -> None:
        self._packs: dict[str, LayerPack] = {}
        self._enabled: set[str] = set()
        self._relation_to_pack: dict[str, str] = {}

        for pack in BUILTIN_PACKS.values():
            self.register_pack(pack, enable=False)

        if enabled_packs is None:
            for pack_name in self._packs:
                self._enabled.add(pack_name)
        else:
            requested = [name.strip() for name in enabled_packs if name.strip()]
            if not requested:
                raise GraphValidationError(
                    "At least one layer pack must be enabled when specifying enabled_packs."
                )
            for pack_name in requested:
                self.enable_pack(pack_name)

    def register_pack(self, pack: LayerPack, enable: bool = True) -> None:
        """Register a LayerPack and check for relation-name collisions."""
        if pack.name in self._packs:
            raise GraphValidationError(f"Layer pack '{pack.name}' is already registered.")

        for spec in pack.relations:
            existing_pack = self._relation_to_pack.get(spec.name)
            if existing_pack is not None:
                raise GraphValidationError(
                    f"Relation '{spec.name}' in pack '{pack.name}' collides with pack '{existing_pack}'."
                )

        self._packs[pack.name] = pack
        for spec in pack.relations:
            self._relation_to_pack[spec.name] = pack.name

        if enable:
            self._enabled.add(pack.name)

    def enable_pack(self, pack_name: str) -> None:
        """Enable a registered layer pack by name."""
        if pack_name not in self._packs:
            available = ", ".join(self._packs.keys())
            raise GraphValidationError(
                f"Unknown layer pack '{pack_name}'. Available packs: {available}."
            )
        self._enabled.add(pack_name)

    def disable_pack(self, pack_name: str) -> None:
        """Disable a registered layer pack by name."""
        if pack_name not in self._packs:
            available = ", ".join(self._packs.keys())
            raise GraphValidationError(
                f"Unknown layer pack '{pack_name}'. Available packs: {available}."
            )
        self._enabled.discard(pack_name)

    def is_pack_enabled(self, pack_name: str) -> bool:
        """Return whether the given pack is currently enabled."""
        return pack_name in self._enabled

    def is_relation_active(self, relation_name: str) -> bool:
        """Return whether the relation exists and its owning pack is enabled."""
        pack_name = self._relation_to_pack.get(relation_name)
        return pack_name is not None and pack_name in self._enabled

    def is_known_relation(self, relation_name: str) -> bool:
        """Return whether the relation is defined in any registered layer pack."""
        return relation_name in self._relation_to_pack

    def get_relation(self, relation_name: str) -> RelationSpec:
        """Return the active RelationSpec or raise RelationNotFoundError."""
        pack_name = self._relation_to_pack.get(relation_name)
        if pack_name is None:
            active = ", ".join(spec.name for spec in self.active_relations())
            raise RelationNotFoundError(
                f"Unknown relation '{relation_name}'. Active relations: [{active}]."
            )
        if pack_name not in self._enabled:
            active = ", ".join(spec.name for spec in self.active_relations())
            raise RelationNotFoundError(
                f"Relation '{relation_name}' belongs to disabled pack '{pack_name}'. "
                f"Active relations: [{active}]."
            )
        for spec in self._packs[pack_name].relations:
            if spec.name == relation_name:
                return spec
        raise RelationNotFoundError(f"Relation '{relation_name}' not found in pack '{pack_name}'.")

    def active_pack_names(self) -> list[str]:
        """Return enabled pack names in registration order."""
        return [name for name in self._packs if name in self._enabled]

    def available_pack_names(self) -> list[str]:
        """Return all registered pack names in registration order."""
        return list(self._packs.keys())

    def active_relations(self) -> list[RelationSpec]:
        """Return all RelationSpecs belonging to currently enabled packs."""
        specs: list[RelationSpec] = []
        for pack_name, pack in self._packs.items():
            if pack_name in self._enabled:
                specs.extend(pack.relations)
        return specs

    def describe_schema(self) -> dict[str, Any]:
        """Return a JSON-serializable summary of active packs, node types, and relations."""
        relations_info: dict[str, dict[str, Any]] = {}
        for spec in self.active_relations():
            relations_info[spec.name] = {
                "pack": spec.pack,
                "acyclic": spec.acyclic,
                "symmetric": spec.symmetric,
                "topological_direction": spec.topological_direction.value,
                "description": spec.description,
                "allowed_sources": (
                    sorted(nt.value for nt in spec.allowed_sources)
                    if spec.allowed_sources is not None
                    else None
                ),
                "allowed_targets": (
                    sorted(nt.value for nt in spec.allowed_targets)
                    if spec.allowed_targets is not None
                    else None
                ),
            }

        return {
            "node_types": [nt.value for nt in NodeType],
            "available_packs": self.available_pack_names(),
            "active_packs": self.active_pack_names(),
            "id_conventions": {
                "file": (
                    "Use canonical repo-root-relative POSIX paths (e.g., "
                    "'src/kg_mcp/engine.py', 'tests/test_engine.py'). File node IDs are "
                    "automatically normalized (backslashes to '/', leading './' stripped, "
                    "redundant slashes collapsed)."
                ),
                "class": (
                    "AST-synced classes use '<canonical_file_path>:<ClassName>' (e.g., "
                    "'src/kg_mcp/engine.py:LayeredKnowledgeGraph'). When ':' is present, "
                    "the left-hand file path is normalized automatically; bare class names "
                    "without ':' are preserved for manually authored nodes."
                ),
                "other": "Trimmed of leading and trailing whitespace only.",
            },
            "relations": relations_info,
        }
