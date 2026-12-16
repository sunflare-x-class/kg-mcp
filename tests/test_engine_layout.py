"""Structure rules of the engine split that behaviour tests cannot see."""
from __future__ import annotations

import ast
import inspect
from pathlib import Path

import pytest

import kg_mcp
from kg_mcp.engine import LayeredKnowledgeGraph

SRC = Path(kg_mcp.__file__).parent
HELPERS = sorted(SRC.glob("_engine_*.py"))
#: Public methods that never took the lock (before the split too). Do not add to this set.
UNLOCKED = {"get_node_details", "get_node_summary"}


def _runtime_imports(tree: ast.AST) -> set[str]:
    """Imported module names, function-level ones included, TYPE_CHECKING blocks excluded."""
    found: set[str] = set()
    stack: list[ast.AST] = [tree]
    while stack:
        node = stack.pop()
        if isinstance(node, ast.If) and "TYPE_CHECKING" in ast.unparse(node.test):
            stack.extend(node.orelse)
            continue
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            found.update({node.module or "", *(f"{node.module}.{a.name}" for a in node.names)})
        stack.extend(ast.iter_child_nodes(node))
    return found


def test_every_public_method_holds_the_lock() -> None:
    public = {n: f for n, f in vars(LayeredKnowledgeGraph).items() if inspect.isfunction(f) and n[0] != "_"}
    assert {name for name, f in public.items() if not hasattr(f, "__wrapped__")} == UNLOCKED


@pytest.mark.parametrize("path", HELPERS, ids=lambda p: p.name)
def test_helper_modules_stay_leaves(path: Path) -> None:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    internal = {name for name in _runtime_imports(tree) if name.startswith("kg_mcp.")}
    assert not any(name.startswith(("kg_mcp.engine", "kg_mcp.storage", "kg_mcp.tools")) for name in internal)
    siblings = {name for name in internal if name.startswith("kg_mcp._engine_")}
    assert siblings <= ({"kg_mcp._engine_text"} if path.name != "_engine_text.py" else set())


@pytest.mark.parametrize("path", HELPERS, ids=lambda p: p.name)
def test_helper_modules_never_write_graph_state(path: Path) -> None:
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        # _outgoing/_incoming are nested defaultdicts: reading them with [] inserts keys.
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Attribute):
            assert node.value.attr not in ("_outgoing", "_incoming"), f"{path.name}:{node.lineno} use .get()"
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "graph":
            assert isinstance(node.ctx, ast.Load), f"{path.name}:{node.lineno} writes graph.{node.attr}"
