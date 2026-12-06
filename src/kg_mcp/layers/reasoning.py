"""Pack 3: Causal, evidential, evolutionary, and conflict reasoning relationships."""

from __future__ import annotations

from kg_mcp.models import LayerPack, NodeType, RelationSpec, TopologicalDirection

REASONING_PACK = LayerPack(
    name="reasoning",
    description="Causal chains, justification support, supersession, and conflict tracking.",
    relations=(
        RelationSpec(
            name="causes",
            pack="reasoning",
            acyclic=True,
            symmetric=False,
            description="Causal chains flow forward from mechanism to effect.",
            topological_direction=TopologicalDirection.SOURCE_FIRST,
            allowed_sources=frozenset(
                {
                    NodeType.ISSUE,
                    NodeType.DECISION,
                    NodeType.CONCEPT,
                    NodeType.COMPONENT,
                    NodeType.FILE,
                    NodeType.CLASS,
                    NodeType.MODULE,
                    NodeType.ARTIFACT,
                }
            ),
            allowed_targets=frozenset(
                {
                    NodeType.ISSUE,
                    NodeType.DECISION,
                    NodeType.CONCEPT,
                    NodeType.COMPONENT,
                    NodeType.FILE,
                    NodeType.CLASS,
                    NodeType.MODULE,
                    NodeType.ARTIFACT,
                }
            ),
        ),
        RelationSpec(
            name="supports",
            pack="reasoning",
            acyclic=True,
            symmetric=False,
            description="Prevents circular justification of claims, requirements, or decisions.",
            topological_direction=TopologicalDirection.SOURCE_FIRST,
            allowed_sources=frozenset(
                {
                    NodeType.ARTIFACT,
                    NodeType.FILE,
                    NodeType.CLASS,
                    NodeType.COMPONENT,
                    NodeType.MODULE,
                    NodeType.DECISION,
                    NodeType.CONCEPT,
                    NodeType.REQUIREMENT,
                }
            ),
            allowed_targets=frozenset(
                {
                    NodeType.REQUIREMENT,
                    NodeType.DECISION,
                    NodeType.CONCEPT,
                    NodeType.ISSUE,
                }
            ),
        ),
        RelationSpec(
            name="supersedes",
            pack="reasoning",
            acyclic=True,
            symmetric=False,
            description="Version or decision evolution moves strictly forward in time.",
            topological_direction=TopologicalDirection.TARGET_FIRST,
            allowed_sources=frozenset(
                {
                    NodeType.DECISION,
                    NodeType.REQUIREMENT,
                    NodeType.ARTIFACT,
                    NodeType.COMPONENT,
                    NodeType.MODULE,
                    NodeType.FILE,
                    NodeType.CLASS,
                    NodeType.CONCEPT,
                }
            ),
            allowed_targets=frozenset(
                {
                    NodeType.DECISION,
                    NodeType.REQUIREMENT,
                    NodeType.ARTIFACT,
                    NodeType.COMPONENT,
                    NodeType.MODULE,
                    NodeType.FILE,
                    NodeType.CLASS,
                    NodeType.CONCEPT,
                }
            ),
        ),
        RelationSpec(
            name="conflicts_with",
            pack="reasoning",
            acyclic=False,
            symmetric=True,
            description="Symmetric clash: if A conflicts with B, B conflicts with A.",
            allowed_sources=None,
            allowed_targets=None,
        ),
    ),
)
