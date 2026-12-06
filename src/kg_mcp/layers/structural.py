"""Pack 1: Structural hierarchy and realization relationships."""

from __future__ import annotations

from kg_mcp.models import LayerPack, NodeType, RelationSpec, TopologicalDirection

STRUCTURAL_PACK = LayerPack(
    name="structural",
    description="Containment, inheritance, and implementation relationships.",
    relations=(
        RelationSpec(
            name="part_of",
            pack="structural",
            acyclic=True,
            symmetric=False,
            description="Strict containment hierarchy (e.g., file -> component -> module, sub-requirement -> requirement).",
            topological_direction=TopologicalDirection.SOURCE_FIRST,
            allowed_sources=frozenset(
                {
                    NodeType.FILE,
                    NodeType.CLASS,
                    NodeType.COMPONENT,
                    NodeType.MODULE,
                    NodeType.REQUIREMENT,
                    NodeType.CONCEPT,
                    NodeType.ARTIFACT,
                }
            ),
            allowed_targets=frozenset(
                {
                    NodeType.MODULE,
                    NodeType.COMPONENT,
                    NodeType.FILE,
                    NodeType.REQUIREMENT,
                    NodeType.CONCEPT,
                    NodeType.ARTIFACT,
                }
            ),
        ),
        RelationSpec(
            name="inherits_from",
            pack="structural",
            acyclic=True,
            symmetric=False,
            description="Specialization or subclassing relationship that cannot loop back.",
            topological_direction=TopologicalDirection.TARGET_FIRST,
            allowed_sources=frozenset({NodeType.CLASS, NodeType.COMPONENT, NodeType.CONCEPT}),
            allowed_targets=frozenset({NodeType.CLASS, NodeType.COMPONENT, NodeType.CONCEPT}),
        ),
        RelationSpec(
            name="implements",
            pack="structural",
            acyclic=True,
            symmetric=False,
            description="Concrete artifacts fulfill requirements, concepts, or interfaces one-way.",
            topological_direction=TopologicalDirection.TARGET_FIRST,
            allowed_sources=frozenset(
                {
                    NodeType.FILE,
                    NodeType.CLASS,
                    NodeType.COMPONENT,
                    NodeType.MODULE,
                    NodeType.ARTIFACT,
                }
            ),
            allowed_targets=frozenset(
                {
                    NodeType.REQUIREMENT,
                    NodeType.CONCEPT,
                    NodeType.CLASS,
                    NodeType.COMPONENT,
                    NodeType.DECISION,
                }
            ),
        ),
    ),
)
