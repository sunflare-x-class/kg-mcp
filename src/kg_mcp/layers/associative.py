"""Pack 4: Loose associative relationships."""

from __future__ import annotations

from kg_mcp.models import LayerPack, RelationSpec

ASSOCIATIVE_PACK = LayerPack(
    name="associative",
    description="Symmetric loose conceptual association relationships.",
    relations=(
        RelationSpec(
            name="related_to",
            pack="associative",
            acyclic=False,
            symmetric=True,
            description="Symmetric loose conceptual association.",
            allowed_sources=None,
            allowed_targets=None,
        ),
    ),
)
