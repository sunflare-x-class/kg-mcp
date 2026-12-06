"""Pack 2: Dependency, blocking, invocation, and event notification relationships."""

from __future__ import annotations

from kg_mcp.models import LayerPack, NodeType, RelationSpec, TopologicalDirection

DEPENDENCY_PACK = LayerPack(
    name="dependency",
    description="Execution, build, blocking, and event-notification relationships.",
    relations=(
        RelationSpec(
            name="depends_on",
            pack="dependency",
            acyclic=True,
            symmetric=False,
            description="Build/understanding prerequisite order; cycles indicate deadlocks.",
            topological_direction=TopologicalDirection.TARGET_FIRST,
            allowed_sources=frozenset(
                {
                    NodeType.MODULE,
                    NodeType.COMPONENT,
                    NodeType.FILE,
                    NodeType.CLASS,
                    NodeType.REQUIREMENT,
                    NodeType.ARTIFACT,
                    NodeType.DECISION,
                    NodeType.ISSUE,
                }
            ),
            allowed_targets=frozenset(
                {
                    NodeType.MODULE,
                    NodeType.COMPONENT,
                    NodeType.FILE,
                    NodeType.CLASS,
                    NodeType.REQUIREMENT,
                    NodeType.ARTIFACT,
                    NodeType.DECISION,
                    NodeType.ISSUE,
                    NodeType.CONCEPT,
                }
            ),
        ),
        RelationSpec(
            name="blocks",
            pack="dependency",
            acyclic=True,
            symmetric=False,
            description="Task/issue blocking chain; cycles represent unresolvable stalls.",
            topological_direction=TopologicalDirection.SOURCE_FIRST,
            allowed_sources=frozenset(
                {
                    NodeType.ISSUE,
                    NodeType.REQUIREMENT,
                    NodeType.DECISION,
                    NodeType.COMPONENT,
                    NodeType.MODULE,
                    NodeType.FILE,
                    NodeType.ARTIFACT,
                }
            ),
            allowed_targets=frozenset(
                {
                    NodeType.ISSUE,
                    NodeType.REQUIREMENT,
                    NodeType.DECISION,
                    NodeType.COMPONENT,
                    NodeType.MODULE,
                    NodeType.FILE,
                    NodeType.ARTIFACT,
                }
            ),
        ),
        RelationSpec(
            name="calls",
            pack="dependency",
            acyclic=True,
            symmetric=False,
            description="Flags circular invocation loops within the calls layer.",
            topological_direction=TopologicalDirection.TARGET_FIRST,
            allowed_sources=frozenset(
                {NodeType.MODULE, NodeType.COMPONENT, NodeType.FILE, NodeType.CLASS}
            ),
            allowed_targets=frozenset(
                {NodeType.MODULE, NodeType.COMPONENT, NodeType.FILE, NodeType.CLASS}
            ),
        ),
        RelationSpec(
            name="notifies",
            pack="dependency",
            acyclic=False,
            symmetric=False,
            description="Event/callback notification; feedback loops and cross-layer calls+notifies loops are valid.",
            allowed_sources=frozenset(
                {NodeType.MODULE, NodeType.COMPONENT, NodeType.FILE, NodeType.CLASS}
            ),
            allowed_targets=frozenset(
                {NodeType.MODULE, NodeType.COMPONENT, NodeType.FILE, NodeType.CLASS}
            ),
        ),
    ),
)
