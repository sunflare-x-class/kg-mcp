"""Tests for modular LayerPacks and LayerRegistry."""

from __future__ import annotations

import pytest

from kg_mcp.models import GraphValidationError, LayerPack, RelationNotFoundError, RelationSpec
from kg_mcp.registry import LayerRegistry, parse_layers_spec


def test_default_registry_enables_all_four_packs_and_twelve_relations() -> None:
    registry = LayerRegistry()
    assert registry.active_pack_names() == [
        "structural",
        "dependency",
        "reasoning",
        "associative",
    ]
    active_relations = {spec.name: spec for spec in registry.active_relations()}
    expected_acyclic = {
        "part_of": True,
        "inherits_from": True,
        "implements": True,
        "depends_on": True,
        "blocks": True,
        "calls": True,
        "notifies": False,
        "causes": True,
        "supports": True,
        "supersedes": True,
        "conflicts_with": False,
        "related_to": False,
    }
    assert set(active_relations.keys()) == set(expected_acyclic.keys())
    for rel_name, is_acyclic in expected_acyclic.items():
        assert active_relations[rel_name].acyclic is is_acyclic


def test_selective_pack_loading() -> None:
    registry = LayerRegistry(enabled_packs=["structural", "dependency"])
    assert registry.active_pack_names() == ["structural", "dependency"]
    assert registry.is_pack_enabled("structural") is True
    assert registry.is_pack_enabled("dependency") is True
    assert registry.is_pack_enabled("reasoning") is False
    assert registry.is_pack_enabled("associative") is False

    assert registry.is_relation_active("part_of") is True
    assert registry.is_relation_active("depends_on") is True
    assert registry.is_relation_active("causes") is False
    assert registry.is_relation_active("related_to") is False

    with pytest.raises(RelationNotFoundError, match="disabled pack 'reasoning'"):
        registry.get_relation("causes")


def test_enable_and_disable_pack_dynamically() -> None:
    registry = LayerRegistry(enabled_packs=["structural"])
    assert registry.is_relation_active("related_to") is False

    registry.enable_pack("associative")
    assert registry.is_relation_active("related_to") is True

    registry.disable_pack("associative")
    assert registry.is_relation_active("related_to") is False


def test_unknown_pack_raises_validation_error() -> None:
    with pytest.raises(GraphValidationError, match="Unknown layer pack"):
        LayerRegistry(enabled_packs=["structural", "nonexistent"])

    registry = LayerRegistry()
    with pytest.raises(GraphValidationError, match="Unknown layer pack"):
        registry.disable_pack("nonexistent")


def test_empty_enabled_packs_raises_validation_error() -> None:
    with pytest.raises(GraphValidationError, match="At least one layer pack"):
        LayerRegistry(enabled_packs=[])


def test_custom_pack_registration_and_collision_rejection() -> None:
    registry = LayerRegistry()
    custom_pack = LayerPack(
        name="custom",
        description="Custom testing pack",
        relations=(
            RelationSpec(
                name="verifies",
                pack="custom",
                acyclic=True,
                description="Test verifies component",
            ),
        ),
    )
    registry.register_pack(custom_pack, enable=True)
    assert registry.is_relation_active("verifies") is True

    colliding_pack = LayerPack(
        name="colliding",
        description="Collides on relation name",
        relations=(
            RelationSpec(
                name="part_of",
                pack="colliding",
                acyclic=True,
                description="Duplicate relation name",
            ),
        ),
    )
    with pytest.raises(GraphValidationError, match="collides"):
        registry.register_pack(colliding_pack)


def test_parse_layers_spec_and_describe_schema() -> None:
    assert parse_layers_spec(None) is None
    assert parse_layers_spec("") is None
    assert parse_layers_spec("   ") is None
    assert parse_layers_spec("structural, dependency ,reasoning") == [
        "structural",
        "dependency",
        "reasoning",
    ]

    registry = LayerRegistry(enabled_packs=["structural"])
    schema = registry.describe_schema()
    assert schema["active_packs"] == ["structural"]
    assert "structural" in schema["available_packs"]
    assert "part_of" in schema["relations"]
    assert schema["relations"]["part_of"]["acyclic"] is True
    assert "module" in schema["node_types"]
    assert "id_conventions" in schema
    assert "file" in schema["id_conventions"]
