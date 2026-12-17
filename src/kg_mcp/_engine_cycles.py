"""Which edges of an acyclic relation a from-scratch build keeps (read-only helper of the engine).

A build adds the edges of a relation one by one in scan order and refuses the first edge that
would close a cycle (``depends_on`` then falls back to ``related_to``). Doing that on a graph that
already holds edges gives a result that depends on its history. ``split_acyclic_edges`` returns
what the build would give, without re-adding everything: an edge between two different strongly
connected components of (fixed edges + scan edges) is never refused, whatever the order, so only
the edges inside a component need the sequential check.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from kg_mcp.models import MANAGED_BY_AST, MANAGED_BY_KEY

Pair = tuple[str, str]


def _components(adjacency: dict[str, list[str]]) -> dict[str, int]:
    """Strongly connected component number of every node (iterative Tarjan, sorted roots)."""
    index: dict[str, int] = {}
    low: dict[str, int] = {}
    comp: dict[str, int] = {}
    on_stack: set[str] = set()
    stack: list[str] = []
    counter = 0
    count = 0
    for root in sorted(adjacency):
        if root in index:
            continue
        index[root] = low[root] = counter
        counter += 1
        stack.append(root)
        on_stack.add(root)
        work = [(root, iter(adjacency.get(root, ())))]
        while work:
            node, successors = work[-1]
            descended = False
            for nxt in successors:
                if nxt not in index:
                    index[nxt] = low[nxt] = counter
                    counter += 1
                    stack.append(nxt)
                    on_stack.add(nxt)
                    work.append((nxt, iter(adjacency.get(nxt, ()))))
                    descended = True
                    break
                if nxt in on_stack:
                    low[node] = min(low[node], index[nxt])
            if descended:
                continue
            work.pop()
            if work:
                parent = work[-1][0]
                low[parent] = min(low[parent], low[node])
            if low[node] == index[node]:
                while True:
                    member = stack.pop()
                    on_stack.discard(member)
                    comp[member] = count
                    if member == node:
                        break
                count += 1
    return comp


def _is_forest(pairs: list[Pair]) -> bool:
    """Whether every node has at most one outgoing edge and following them never loops.

    Such edges (``part_of`` from a scan: class to file to module to package) cannot close a
    cycle, whatever the order. Costs one pass instead of a component search.
    """
    parent: dict[str, str] = {}
    for source, target in pairs:
        if source == target or parent.setdefault(source, target) != target:
            return False
    done: set[str] = set()
    for start in parent:
        path: set[str] = set()
        node: str | None = start
        while node is not None and node not in done:
            if node in path:
                return False
            path.add(node)
            node = parent.get(node)
        done |= path
    return True


def canonical_split(pairs: list[Pair], fixed: Iterable[Pair]) -> tuple[set[Pair], set[Pair]]:
    """``(accepted, rejected)`` of ``pairs``, added in the given order after the ``fixed`` edges.

    Exactly what adding them one at a time with a cycle check gives.
    """
    fixed = set(fixed)
    if not fixed and _is_forest(pairs):
        return set(pairs), set()
    adjacency: dict[str, list[str]] = {}
    for source, target in fixed:
        adjacency.setdefault(source, []).append(target)
    for source, target in pairs:
        adjacency.setdefault(source, []).append(target)
    comp = _components(adjacency)

    accepted: set[Pair] = set()
    rejected: set[Pair] = set()
    inside: list[Pair] = []
    for source, target in pairs:
        if source != target and comp.get(source) != comp.get(target):
            accepted.add((source, target))
        else:
            inside.append((source, target))
    if not inside:
        return accepted, rejected

    live: dict[str, set[str]] = {}
    for source, target in fixed:
        if comp.get(source) == comp.get(target):
            live.setdefault(source, set()).add(target)

    def reaches(start: str, goal: str) -> bool:
        seen = {start}
        todo = [start]
        while todo:
            node = todo.pop()
            if node == goal:
                return True
            for nxt in live.get(node, ()):
                if nxt not in seen:
                    seen.add(nxt)
                    todo.append(nxt)
        return False

    for source, target in inside:
        if source == target or reaches(target, source):
            rejected.add((source, target))
        else:
            live.setdefault(source, set()).add(target)
            accepted.add((source, target))
    return accepted, rejected


def split_acyclic_edges(
    graph: Any,
    edges: list[dict[str, Any]],
    fixed_keys: Iterable[tuple[str, str, str]] = (),
) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    """Split scan ``edges`` (active relations only) into the ones a build keeps and the refused.

    Returns ``(kept, refused)``: ``kept`` has every edge of a relation that may have cycles
    taken out when refused, in the original order; ``refused`` maps a relation to its refused
    edges. Edges of a relation that cannot cycle pass through. Fixed edges are every edge of the
    relation that sync does not own, plus ``fixed_keys`` (AST edges that stay as they are).
    """
    acyclic = {
        rel
        for rel in {e["relation"] for e in edges}
        if graph.registry.get_relation(rel).acyclic
    }
    fixed: dict[str, set[Pair]] = {rel: set() for rel in acyclic}
    for (source, target, rel), edge in graph._edges.items():
        if rel in fixed and edge.metadata.get(MANAGED_BY_KEY) != MANAGED_BY_AST:
            fixed[rel].add((source, target))
    for source, target, rel in fixed_keys:
        if rel in fixed:
            fixed[rel].add((source, target))

    refused_pairs: dict[str, set[Pair]] = {}
    for rel in acyclic:
        pairs = [(e["source"], e["target"]) for e in edges if e["relation"] == rel]
        _accepted, refused_pairs[rel] = canonical_split(pairs, fixed[rel])

    kept: list[dict[str, Any]] = []
    refused: dict[str, list[dict[str, Any]]] = {}
    for edge in edges:
        rel = edge["relation"]
        if rel in refused_pairs and (edge["source"], edge["target"]) in refused_pairs[rel]:
            refused.setdefault(rel, []).append(edge)
        else:
            kept.append(edge)
    return kept, refused
