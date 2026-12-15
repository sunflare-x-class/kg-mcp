"""v0.4.1-c: kg_rank inside a folder also shows the ranking that counts links from outside it."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from tests._v040_helpers import FB_META, add_files, call, follow, server

ANYWHERE = "counting_links_from_anywhere"


def _config_like(tmp_path: Path) -> tuple[Any, Any]:
    """pkg/config/: nothing inside imports __init__.py, but 8 files outside do."""
    mcp, ctx = server(tmp_path)
    add_files(
        ctx.graph,
        [
            ("pkg/config/findpaths.py", "pkg/config/exceptions.py"),
            ("pkg/config/argparsing.py", "pkg/config/exceptions.py"),
            ("pkg/config/findpaths.py", "pkg/config/compat.py"),
            ("pkg/m0.py", "pkg/config/argparsing.py"),
            *((f"pkg/m{i}.py", "pkg/config/__init__.py") for i in range(8)),
        ],
    )
    return mcp, ctx


def test_outside_links_give_a_different_first_place(tmp_path: Path) -> None:
    mcp, _ctx = _config_like(tmp_path)
    res = call(mcp, "kg_rank", {"by": "importers", "within": "pkg/config/", "top": 3})
    assert res["answer"] == "files by direct importers in pkg/config/ (both endpoints)"
    assert res["results"][0] == {"id": "pkg/config/exceptions.py", "n": 2}
    assert res["total_qualifying"] == 5 and res["complete"] is True
    assert res[ANYWHERE] == {
        "total_qualifying": 5,
        "results": [
            {"id": "pkg/config/__init__.py", "n": 8},
            {"id": "pkg/config/exceptions.py", "n": 2},
            {"id": "pkg/config/argparsing.py", "n": 1},
            {"id": "pkg/config/compat.py", "n": 1},
            {"id": "pkg/config/findpaths.py", "n": 0},
        ],
    }
    assert list(res)[-1] == ANYWHERE


def test_absent_without_within_and_when_nothing_differs(tmp_path: Path) -> None:
    mcp, ctx = _config_like(tmp_path)
    for args in ({}, {"at_least": 1}, {"within": "pkg/"}, {"within": "pkg/", "at_least": 1}):
        assert ANYWHERE not in call(mcp, "kg_rank", {"by": "importers", **args}), args
    # Links from outside raise n, but first place and the set stay the same.
    ctx.graph.add_node("tests/t.py", "file")
    ctx.graph.add_edge("tests/t.py", "pkg/config/__init__.py", "depends_on")
    res = call(mcp, "kg_rank", {"by": "importers", "within": "pkg/", "top": 1})
    assert res["results"] == [{"id": "pkg/config/__init__.py", "n": 8}]
    assert ANYWHERE not in res


def test_at_least_counts_the_other_set(tmp_path: Path) -> None:
    mcp, _ctx = _config_like(tmp_path)
    args = {"by": "importers", "within": "pkg/config/"}
    res = call(mcp, "kg_rank", {**args, "at_least": 3})
    assert res["total_qualifying"] == 0 and res["results"] == [] and res["complete"] is True
    assert res[ANYWHERE] == {
        "total_qualifying": 1, "results": [{"id": "pkg/config/__init__.py", "n": 8}],
    }
    # A cut list: the sets differ in size although the rows shown would not.
    res = call(mcp, "kg_rank", {**args, "at_least": 1, "top": 1})
    assert res["total_qualifying"] == 2 and res[ANYWHERE]["total_qualifying"] == 4


@pytest.mark.parametrize(
    ("by", "kind", "relation", "inward"),
    [
        ("importers", "file", "depends_on", True),
        ("imports", "file", "depends_on", False),
        ("subclasses", "class", "inherits_from", True),
        ("bases", "class", "inherits_from", False),
    ],
)
def test_all_directions(tmp_path: Path, by: str, kind: str, relation: str, inward: bool) -> None:
    """a has one link inside in/; b has two links across the border, one a cycle fallback."""
    mcp, ctx = server(tmp_path)
    suffix = ":C" if kind == "class" else ""
    a, b, c, x, y = (f"{p}{suffix}" for p in ("in/a.py", "in/b.py", "in/c.py", "o/x.py", "o/y.py"))
    for nid in (a, b, c, x, y):
        ctx.graph.add_node(nid, kind)

    def link(node: str, other: str, rel: str = relation, **kw: Any) -> None:
        ctx.graph.add_edge(*((other, node) if inward else (node, other)), rel, **kw)

    link(a, c)
    link(b, x)
    if kind == "file":
        link(b, y, "related_to", metadata=dict(FB_META))
    else:
        link(b, y)
    res = call(mcp, "kg_rank", {"by": by, "within": "in/", "top": 1})
    assert res["results"] == [{"id": a, "n": 1}]
    assert res[ANYWHERE]["results"] == [
        {"id": b, "n": 2}, {"id": a, "n": 1}, {"id": c, "n": 0},
    ]


def test_paging_keeps_the_second_ranking(tmp_path: Path) -> None:
    mcp, _ctx = _config_like(tmp_path)
    args = {"by": "importers", "within": "pkg/config/", "at_least": 0, "top": 2}
    first = call(mcp, "kg_rank", args)
    second = follow(mcp, first)
    third = follow(mcp, second)
    assert first["next_call"]["args"] == {**args, "offset": 2}
    assert first[ANYWHERE] == second[ANYWHERE] == third[ANYWHERE]
    assert "next_call" not in third
    ids = [row["id"] for page in (first, second, third) for row in page["results"]]
    assert len(ids) == len(set(ids)) == 5


def test_second_ranking_is_capped_and_fits_the_budget(tmp_path: Path) -> None:
    mcp, ctx = server(tmp_path, max_response_chars=4_000)
    folder = "in/" + "d" * 300
    add_files(
        ctx.graph,
        [(f"out/x{j}.py", f"{folder}/f{i:02}.py") for i in range(30) for j in range(i % 7)],
    )
    for i in range(30):
        if f"{folder}/f{i:02}.py" not in ctx.graph._nodes:
            ctx.graph.add_node(f"{folder}/f{i:02}.py", "file")
    res = call(mcp, "kg_rank", {"by": "importers", "within": "in/", "top": 20})
    assert res["ok"] is True and res["truncated"] is True and len(str(res)) < 4_300
    assert len(res[ANYWHERE]["results"]) == 5 and res["results"]
    assert res["truncation"]["omitted"] == {"results": 20 - len(res["results"])}
    follow(mcp, res)
