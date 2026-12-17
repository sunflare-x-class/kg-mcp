"""v0.4.4-b: the cycle resolver gives what adding the edges one by one with a cycle check gives."""

from __future__ import annotations

import random

import pytest

from kg_mcp._engine_cycles import canonical_split, split_acyclic_edges
from kg_mcp.engine import LayeredKnowledgeGraph
from kg_mcp.models import CycleDetectedError, GraphValidationError


def _sequential(nodes: list[str], fixed: list[tuple[str, str]], pairs: list[tuple[str, str]]) -> tuple[set, set]:
    graph = LayeredKnowledgeGraph()
    for node in nodes:
        graph.add_node(node, "file", "")
    for source, target in fixed:
        graph.add_edge(source, target, "depends_on")
    accepted: set[tuple[str, str]] = set()
    rejected: set[tuple[str, str]] = set()
    for source, target in pairs:
        try:
            graph.add_edge(source, target, "depends_on")
            accepted.add((source, target))
        except CycleDetectedError:
            rejected.add((source, target))
    return accepted, rejected


@pytest.mark.parametrize("seed", range(40))
def test_split_equals_adding_edges_one_by_one(seed: int) -> None:
    rng = random.Random(seed)
    nodes = [f"n{i}" for i in range(rng.randint(2, 12))]
    fixed_graph = LayeredKnowledgeGraph()
    for node in nodes:
        fixed_graph.add_node(node, "file", "")
    fixed: list[tuple[str, str]] = []
    for _ in range(rng.randint(0, 8)):  # the fixed edges are acyclic
        a, b = rng.sample(nodes, 2)
        try:
            fixed_graph.add_edge(a, b, "depends_on")
            fixed.append((a, b))
        except (CycleDetectedError, GraphValidationError):  # a cycle, or the same edge twice
            pass
    pairs = sorted({(rng.choice(nodes), rng.choice(nodes)) for _ in range(rng.randint(1, 25))} - set(fixed))
    if rng.random() < 0.5:
        rng.shuffle(pairs)
    assert canonical_split(pairs, fixed) == _sequential(nodes, fixed, pairs)


def test_self_edges_are_refused_and_other_relations_pass_through() -> None:
    graph = LayeredKnowledgeGraph()
    for node in ("a", "b"):
        graph.add_node(node, "file", "")
    edges = [
        {"source": "a", "target": "a", "relation": "depends_on", "metadata": {}},
        {"source": "a", "target": "b", "relation": "depends_on", "metadata": {}},
        {"source": "b", "target": "a", "relation": "depends_on", "metadata": {}},
        {"source": "a", "target": "b", "relation": "related_to", "metadata": {}},
        {"source": "b", "target": "a", "relation": "related_to", "metadata": {}},
    ]
    kept, refused = split_acyclic_edges(graph, edges)
    assert refused == {"depends_on": [edges[0], edges[2]]}
    assert kept == [edges[1], edges[3], edges[4]]


def test_manual_edges_are_fixed_and_kept_ast_edges_are_not() -> None:
    graph = LayeredKnowledgeGraph()
    for node in ("a", "b", "c"):
        graph.add_node(node, "file", "")
    graph.add_edge("b", "c", "depends_on")  # manual
    graph.add_edge("c", "a", "depends_on", metadata={"managed_by": "ast_sync"})  # sync's: may be re-decided
    edges = [
        {"source": "a", "target": "b", "relation": "depends_on", "metadata": {}},
        {"source": "c", "target": "a", "relation": "depends_on", "metadata": {}},
    ]
    kept, refused = split_acyclic_edges(graph, edges)
    assert [e["source"] for e in kept] == ["a"] and [e["source"] for e in refused["depends_on"]] == ["c"]
    kept, refused = split_acyclic_edges(graph, edges, fixed_keys=[("c", "a", "depends_on")])
    assert [e["source"] for e in refused["depends_on"]] == ["a"]


@pytest.mark.parametrize("seed", range(20))
def test_chains_take_the_fast_path_and_loops_do_not(seed: int) -> None:
    rng = random.Random(seed)
    nodes = [f"n{i}" for i in range(rng.randint(3, 14))]
    pairs = [(n, rng.choice(nodes)) for n in nodes if rng.random() < 0.8]  # at most one edge out of a node
    rng.shuffle(pairs)
    assert canonical_split(pairs, []) == _sequential(nodes, [], pairs)
