"""Built-in relationship layer packs for kg-mcp."""

from __future__ import annotations

from kg_mcp.layers.associative import ASSOCIATIVE_PACK
from kg_mcp.layers.dependency import DEPENDENCY_PACK
from kg_mcp.layers.reasoning import REASONING_PACK
from kg_mcp.layers.structural import STRUCTURAL_PACK
from kg_mcp.models import LayerPack

BUILTIN_PACKS: dict[str, LayerPack] = {
    STRUCTURAL_PACK.name: STRUCTURAL_PACK,
    DEPENDENCY_PACK.name: DEPENDENCY_PACK,
    REASONING_PACK.name: REASONING_PACK,
    ASSOCIATIVE_PACK.name: ASSOCIATIVE_PACK,
}

__all__ = [
    "ASSOCIATIVE_PACK",
    "BUILTIN_PACKS",
    "DEPENDENCY_PACK",
    "REASONING_PACK",
    "STRUCTURAL_PACK",
]
