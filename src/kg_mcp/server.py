"""MCP server entry point (stdio transport) and configuration loader for kg-mcp."""

from __future__ import annotations

import argparse
import logging
import os
import sys
from collections.abc import Iterable
from pathlib import Path

from kg_mcp.engine import LayeredKnowledgeGraph
from kg_mcp.registry import LayerRegistry, parse_layers_spec
from kg_mcp.storage import GraphStorage
from kg_mcp.tools import MCPServer, ToolContext
from kg_mcp.tools.analysis_tools import register_analysis_tools
from kg_mcp.tools.context_tools import register_context_tools
from kg_mcp.tools.crud_tools import register_crud_tools
from kg_mcp.tools.sync_tools import register_sync_tools

logger = logging.getLogger("kg_mcp")

DEFAULT_DB_PATH = "./kg_state.json"


def _parse_bool_env(raw: str | None) -> bool:
    if raw is None:
        return False
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def create_server(
    db_path: str | Path | None = None,
    layers: Iterable[str] | None = None,
    strict_types: bool = False,
) -> tuple[MCPServer, ToolContext]:
    """Build and configure an MCPServer instance wired with LayeredKnowledgeGraph and storage."""
    resolved_db = Path(db_path) if db_path is not None else Path(DEFAULT_DB_PATH)
    registry = LayerRegistry(enabled_packs=layers)
    graph = LayeredKnowledgeGraph(registry=registry, strict_types=strict_types)
    storage = GraphStorage(path=resolved_db)

    if storage.load(graph):
        logger.info(
            "Loaded %d nodes and %d edges from %s",
            len(graph.list_nodes()),
            len(graph.list_edges()),
            resolved_db,
        )
    else:
        logger.info("Initialized empty knowledge graph (storage path: %s)", resolved_db)

    ctx = ToolContext(graph=graph, storage=storage)
    mcp = MCPServer("kg-mcp")

    register_crud_tools(mcp, ctx)
    register_analysis_tools(mcp, ctx)
    register_context_tools(mcp, ctx)
    register_sync_tools(mcp, ctx)

    return mcp, ctx


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kg-mcp",
        description="Modular Layered Knowledge Graph MCP server (stdio transport).",
    )
    parser.add_argument(
        "--layers",
        default=None,
        help=(
            "Comma-separated list of layer packs to enable "
            "(structural,dependency,reasoning,associative). Overrides KG_MCP_LAYERS."
        ),
    )
    parser.add_argument(
        "--db-path",
        default=None,
        help="Path to the JSON graph state file. Overrides KG_MCP_DB_PATH (default: ./kg_state.json).",
    )
    parser.add_argument(
        "--strict-types",
        action="store_true",
        default=None,
        help="Enforce allowed_sources and allowed_targets NodeTypes on edges. Overrides KG_MCP_STRICT_TYPES.",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    """CLI entry point starting the kg-mcp server over stdio transport."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        stream=sys.stderr,
    )

    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    raw_layers = args.layers if args.layers is not None else os.environ.get("KG_MCP_LAYERS")
    enabled_layers = parse_layers_spec(raw_layers)

    resolved_db_path = (
        args.db_path
        if args.db_path is not None
        else os.environ.get("KG_MCP_DB_PATH", DEFAULT_DB_PATH)
    )

    if args.strict_types is not None:
        strict_types = bool(args.strict_types)
    else:
        strict_types = _parse_bool_env(os.environ.get("KG_MCP_STRICT_TYPES"))

    mcp, _ctx = create_server(
        db_path=resolved_db_path,
        layers=enabled_layers,
        strict_types=strict_types,
    )
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
