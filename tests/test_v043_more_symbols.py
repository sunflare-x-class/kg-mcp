"""v0.4.3-d: kg_search_nodes names symbols 6 to 20 and continues past 20 (synthetic names only)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from kg_mcp.symbol_reader import SymbolReader
from kg_mcp.telemetry import extract_tool_metrics
from kg_mcp.tools._budget import apply_response_budget
from tests._v040_helpers import call, server, write_tree

LONG_ARGS = ", ".join(f"argument_number_{i}: int = {i}" for i in range(30))


def build(tmp_path: Path, files: dict[str, str], **kwargs: Any) -> tuple[Any, Any]:
    write_tree(tmp_path, files)
    built, ctx = server(tmp_path, **kwargs)
    assert call(built, "kg_sync_python_ast", {"root_dir": "."})["ok"] is True
    return built, ctx


def many(count: int, name: str = "ITEM", folder: str = "pkg") -> dict[str, str]:
    return {f"{folder}/m{i:03d}.py": f"{name} = {i}\n" for i in range(count)}


def sum_rule(result: dict[str, Any]) -> None:
    shown = len(result.get("symbols", ()))
    named = len(result.get("more_symbols", ()))
    assert shown + named + result.get("symbols_omitted", 0) == result["symbols_total"]


def read_names(answer: dict[str, Any]) -> list[str]:
    """The ``file:qualified_name`` of every match a kg_read_symbol answer lists."""
    if "matches" in answer:
        return [f"{m['file']}:{m['qualified_name']}" for m in answer["matches"]]
    return [f"{answer['file']}:{answer['qualified_name']}"]


def named(result: dict[str, Any]) -> list[str]:
    return [f"{s['file']}:{s['name']}" for s in result["symbols"]] + result.get("more_symbols", [])


# -- the sizes: 5, 6, 20, 21, more than 50 ---------------------------------------------------


def test_five_symbols_have_neither_new_field(tmp_path: Path) -> None:
    built, _ = build(tmp_path, many(5))
    result = call(built, "kg_search_nodes", {"query": "ITEM"})
    assert list(result) == [
        "ok", "matches", "count", "total_matches", "complete", "has_more", "symbols_total", "symbols",
    ]
    assert result["symbols_total"] == 5 == len(result["symbols"])


@pytest.mark.parametrize("count", [6, 13, 20])
def test_six_to_twenty_are_all_named(tmp_path: Path, count: int) -> None:
    built, _ = build(tmp_path, many(count))
    result = call(built, "kg_search_nodes", {"query": "ITEM"})
    assert len(result["symbols"]) == 5
    assert result["more_symbols"] == [f"pkg/m{i:03d}.py:ITEM" for i in range(5, count)]
    assert not {"symbols_omitted", "symbols_by_package", "next_call", "symbols_next_call"} & set(result)
    sum_rule(result)
    assert (result["complete"], result["has_more"]) == (True, False)


@pytest.mark.parametrize("count", [21, 35, 50, 51, 70])
def test_past_twenty_the_rest_is_counted_and_continued(tmp_path: Path, count: int) -> None:
    built, _ = build(tmp_path, many(count))
    result = call(built, "kg_search_nodes", {"query": "ITEM"})
    assert len(result["symbols"]) == 5 and len(result["more_symbols"]) == 15
    assert result["symbols_omitted"] == count - 20
    assert result["symbols_by_package"] == {"pkg/": count}
    sum_rule(result)
    assert result["next_call"] == {
        "tool": "kg_read_symbol", "args": {"symbol": "ITEM", "max_matches": 50},
    }
    assert "symbols_next_call" not in result
    assert (result["complete"], result["has_more"]) == (True, False)  # about nodes only
    answer = call(built, "kg_read_symbol", result["next_call"]["args"])
    assert answer["ok"] is True and answer["total_matches"] == count
    fresh = set(read_names(answer)) - set(named(result))
    assert fresh, "the continuation named nothing new"
    assert len(read_names(answer)) == min(count, 50)
    # the first twenty names are the ones kg_read_symbol lists first, in the same order
    assert read_names(answer)[:20] == named(result)


def test_the_order_is_the_fixed_lookup_order(tmp_path: Path) -> None:
    files = many(8, folder="tests") | many(8, folder="pkg") | many(8, folder="docs_src")
    built, _ = build(tmp_path, files)
    result = call(built, "kg_search_nodes", {"query": "ITEM"})
    expected = (
        [f"pkg/m{i:03d}.py:ITEM" for i in range(8)]
        + [f"tests/m{i:03d}.py:ITEM" for i in range(8)]
        + [f"docs_src/m{i:03d}.py:ITEM" for i in range(8)]
    )
    assert named(result) == expected[:20]
    assert result["symbols_omitted"] == 4


# -- case, definitions inside functions, within -------------------------------------------------


def test_case_variants_get_the_call_of_the_spelling_that_names_the_omitted(tmp_path: Path) -> None:
    files = many(3, "item", "pkg") | many(18, "ITEM", "lib")
    built, _ = build(tmp_path, files)
    for query, other in (("item", "ITEM"), ("ITEM", "item")):
        result = call(built, "kg_search_nodes", {"query": query})
        assert result["symbols_total"] == 21 and result["symbols_omitted"] == 1
        sum_rule(result)
        # the typed spelling names nothing new; the other one holds the omitted symbol
        assert result["next_call"]["args"]["symbol"] == other
        answer = call(built, "kg_read_symbol", result["next_call"]["args"])
        assert set(read_names(answer)) - set(named(result))


def test_a_case_sensitive_call_that_does_name_more_is_offered(tmp_path: Path) -> None:
    files = many(2, "item", "pkg") | many(30, "ITEM", "lib")
    built, _ = build(tmp_path, files)
    result = call(built, "kg_search_nodes", {"query": "ITEM"})
    assert result["symbols_total"] == 32
    assert result["next_call"]["args"]["symbol"] == "ITEM"
    answer = call(built, "kg_read_symbol", result["next_call"]["args"])
    assert answer["total_matches"] == 30
    assert set(read_names(answer)) - set(named(result))


def test_definitions_inside_functions_are_counted_apart(tmp_path: Path) -> None:
    files = {f"pkg/m{i:03d}.py": "def make():\n    def ITEM():\n        pass\n" for i in range(25)}
    files["pkg/top.py"] = "ITEM = 0\n"
    built, _ = build(tmp_path, files)
    result = call(built, "kg_search_nodes", {"query": "ITEM"})
    # one module-level match; the 25 inside functions are only counted, as in kg_read_symbol
    assert result["symbols_total"] == 1 and result["also_inside_functions"] == 25
    assert "more_symbols" not in result and "next_call" not in result
    answer = call(built, "kg_read_symbol", {"symbol": "ITEM", "max_matches": 50})
    assert answer["total_matches"] == 1


def test_only_definitions_inside_functions_continue_like_kg_read_symbol(tmp_path: Path) -> None:
    files = {f"pkg/m{i:03d}.py": "def make():\n    class Tool:\n        pass\n" for i in range(24)}
    built, _ = build(tmp_path, files)
    result = call(built, "kg_search_nodes", {"query": "Tool"})
    assert result["symbols_total"] == 24 and result["symbols_omitted"] == 4
    sum_rule(result)
    answer = call(built, "kg_read_symbol", result["next_call"]["args"])
    assert answer["total_matches"] == 24
    assert set(read_names(answer)) - set(named(result))


def test_within_is_passed_on_and_limits_the_continuation(tmp_path: Path) -> None:
    built, _ = build(tmp_path, many(25, folder="pkg") | many(40, folder="other"))
    result = call(built, "kg_search_nodes", {"query": "ITEM", "within": "pkg/"})
    assert result["symbols_total"] == 25 and result["symbols_omitted"] == 5
    assert result["symbols_by_package"] == {"pkg/": 25}
    assert result["next_call"]["args"] == {"symbol": "ITEM", "within": "pkg/", "max_matches": 50}
    answer = call(built, "kg_read_symbol", result["next_call"]["args"])
    assert answer["total_matches"] == 25
    assert all(name.startswith("pkg/") for name in read_names(answer))
    assert set(read_names(answer)) - set(named(result))


def test_within_given_without_a_slash_is_the_corrected_one(tmp_path: Path) -> None:
    built, _ = build(tmp_path, many(25, folder="pkg"))
    result = call(built, "kg_search_nodes", {"query": "ITEM", "within": "pkg"})
    assert result["next_call"]["args"]["within"] == "pkg/"
    call(built, "kg_read_symbol", result["next_call"]["args"])


# -- other spellings of the query ------------------------------------------------------------------


def test_other_case_only_offers_the_spelling_that_occurs(tmp_path: Path) -> None:
    built, _ = build(tmp_path, many(30, "Thing"))
    result = call(built, "kg_search_nodes", {"query": "thing"})
    assert result["symbols_total"] == 30 and result["symbols_omitted"] == 10
    assert result["next_call"]["args"] == {"symbol": "Thing", "max_matches": 50}
    answer = call(built, "kg_read_symbol", result["next_call"]["args"])
    assert answer["total_matches"] == 30
    assert set(read_names(answer)) - set(named(result))


def test_the_typed_spelling_wins_while_it_adds_something(tmp_path: Path) -> None:
    files = many(2, "thing", "a") | many(25, "THING", "b") | many(40, "Thing", "c")
    built, _ = build(tmp_path, files)
    # 'thing' is typed but only 2 definitions: all named, so another spelling must be chosen
    result = call(built, "kg_search_nodes", {"query": "thing"})
    assert result["next_call"]["args"]["symbol"] == "Thing"  # 40 new names beat 25
    files = many(30, "thing", "a") | many(40, "Thing", "c")
    built2, _ = build(tmp_path / "second", files) if (tmp_path / "second").mkdir() is None else (None, None)
    typed = call(built2, "kg_search_nodes", {"query": "thing"})
    assert typed["next_call"]["args"]["symbol"] == "thing"  # the typed one adds names: kept
    assert set(read_names(call(built2, "kg_read_symbol", typed["next_call"]["args"]))) - set(named(typed))


def test_a_tie_between_spellings_follows_the_fixed_order(tmp_path: Path) -> None:
    files = many(20, "thing", "a") | many(25, "Thing", "b") | many(25, "THING", "c")
    built, _ = build(tmp_path, files)
    result = call(built, "kg_search_nodes", {"query": "thing"})
    assert result["next_call"]["args"]["symbol"] == "Thing"  # same-case first, then package order


def test_a_qualified_query_keeps_its_form(tmp_path: Path) -> None:
    files = {f"pkg/m{i:03d}.py": "class Box:\n    def Turn(self):\n        pass\n" for i in range(30)}
    built, _ = build(tmp_path, files)
    result = call(built, "kg_search_nodes", {"query": "box.turn"})
    assert result["symbols_omitted"] == 10
    assert result["next_call"]["args"]["symbol"] == "Box.Turn"
    answer = call(built, "kg_read_symbol", result["next_call"]["args"])
    assert answer["total_matches"] == 30 and set(read_names(answer)) - set(named(result))


def test_within_stays_with_another_spelling(tmp_path: Path) -> None:
    built, _ = build(tmp_path, many(30, "Thing", "pkg") | many(30, "Thing", "other"))
    result = call(built, "kg_search_nodes", {"query": "thing", "within": "pkg/"})
    assert result["next_call"]["args"] == {"symbol": "Thing", "within": "pkg/", "max_matches": 50}
    answer = call(built, "kg_read_symbol", result["next_call"]["args"])
    assert all(n.startswith("pkg/") for n in read_names(answer))


def test_case_sensitive_search_is_unchanged(tmp_path: Path) -> None:
    built, _ = build(tmp_path, many(30, "Thing"))
    result = call(built, "kg_search_nodes", {"query": "thing", "case_sensitive": True})
    assert "symbols_total" not in result or "next_call" not in result
    exact = call(built, "kg_search_nodes", {"query": "Thing", "case_sensitive": True})
    assert exact["next_call"]["args"]["symbol"] == "Thing"


def test_twenty_or_fewer_are_unchanged_by_spellings(tmp_path: Path) -> None:
    built, _ = build(tmp_path, many(20, "Thing"))
    result = call(built, "kg_search_nodes", {"query": "thing"})
    assert len(result["more_symbols"]) == 15
    assert not {"symbols_omitted", "next_call", "symbols_next_call"} & set(result)


# -- graph nodes and symbols keep their own continuation ---------------------------------------


def test_node_paging_keeps_next_call_and_the_symbols_use_symbols_next_call(tmp_path: Path) -> None:
    files = many(30, "Widget", "pkg")
    files["boxes.py"] = "class WidgetBox:\n    pass\n\n\nclass WidgetCrate:\n    pass\n\n\nclass WidgetBag:\n    pass\n"
    built, _ = build(tmp_path, files)
    result = call(built, "kg_search_nodes", {"query": "Widget", "limit": 1})
    assert result["has_more"] is True and result["complete"] is False
    assert result["next_call"]["tool"] == "kg_search_nodes"
    assert result["next_call"]["args"]["offset"] == 1
    assert result["symbols_next_call"] == {
        "tool": "kg_read_symbol", "args": {"symbol": "Widget", "max_matches": 50},
    }
    sum_rule(result)
    page = call(built, result["next_call"]["tool"], result["next_call"]["args"])
    assert page["ok"] is True and page["offset"] == 1
    answer = call(built, "kg_read_symbol", result["symbols_next_call"]["args"])
    assert set(read_names(answer)) - set(named(result))


def test_a_last_node_page_has_the_symbol_call_as_next_call(tmp_path: Path) -> None:
    files = many(30, "Widget", "pkg")
    files["boxes.py"] = "class WidgetBox:\n    pass\n"
    built, _ = build(tmp_path, files)
    result = call(built, "kg_search_nodes", {"query": "Widget", "limit": 5})
    assert result["has_more"] is False
    assert result["next_call"]["tool"] == "kg_read_symbol"
    assert "symbols_next_call" not in result


def test_classes_listed_as_nodes_count_as_named(tmp_path: Path) -> None:
    files = {f"pkg/m{i:03d}.py": "class Gear:\n    pass\n" for i in range(30)}
    built, _ = build(tmp_path, files)
    result = call(built, "kg_search_nodes", {"query": "Gear", "node_type": "class", "limit": 5})
    assert result["total_matches"] == 30 and result["count"] == 5
    assert result["symbols_total"] == 25  # the five listed nodes are not repeated
    assert result["symbols_omitted"] == 5
    sum_rule(result)
    answer = call(built, "kg_read_symbol", result["symbols_next_call"]["args"])
    assert answer["total_matches"] == 30
    assert set(read_names(answer)) - set(named(result)) - {m["id"] for m in result["matches"]}


# -- the size, the budget, the sum rule ---------------------------------------------------------


def test_the_symbol_fields_stay_within_4000_characters(tmp_path: Path) -> None:
    files = {f"pkg/deep/folder/m{i:03d}.py": f"def spin({LONG_ARGS}):\n    pass\n" for i in range(40)}
    built, _ = build(tmp_path, files)
    result = call(built, "kg_search_nodes", {"query": "spin"})
    extra = {
        k: v for k, v in result.items()
        if k.startswith("symbols") or k in ("more_symbols", "also_inside_functions", "next_call")
    }
    assert len(json.dumps(extra, separators=(",", ":"))) <= 4000
    assert len(result["symbols"]) == 5 and len(result["more_symbols"]) == 15
    sum_rule(result)


def _payload(matches: int, named_count: int, shown: int = 5, omitted: int = 4) -> dict[str, Any]:
    items = [{"id": f"f{i}.py", "type": "file", "total_degree": 0} for i in range(matches)]
    symbols = [
        {"name": "n", "kind": "constant", "file": f"p{i}.py", "line": 1, "source": "x" * 200}
        for i in range(shown)
    ]
    payload: dict[str, Any] = {
        "ok": True, "matches": items, "count": matches, "total_matches": matches,
        "complete": True, "has_more": False,
        "symbols_total": shown + named_count + omitted,
    }
    if omitted:
        payload["symbols_omitted"] = omitted
        payload["symbols_by_package"] = {"pkg/": shown + named_count + omitted}
    payload["symbols"] = symbols
    payload["more_symbols"] = [f"q{i}.py:n" for i in range(named_count)]
    payload["next_call"] = {"tool": "kg_read_symbol", "args": {"symbol": "n", "max_matches": 50}}
    return payload


@pytest.mark.parametrize("limit", [9000, 5000, 3000, 2200, 1800, 1500, 1200, 1000, 800])
def test_the_sum_rule_holds_after_budget_trimming(limit: int) -> None:
    payload = _payload(60, 15)
    total = payload["symbols_total"]
    cut = apply_response_budget("kg_search_nodes", payload, limit, {"query": "n"})
    assert cut.get("ok") is not False, cut
    assert len(json.dumps(cut, separators=(",", ":"))) <= limit
    sum_rule(cut)
    assert cut["symbols_total"] == total
    assert (cut["complete"], cut["has_more"]) in {(False, True), (True, False)}


def test_the_budget_trims_matches_then_more_symbols_then_symbols() -> None:
    seen = []
    for limit in range(9000, 600, -150):
        cut = apply_response_budget("kg_search_nodes", _payload(60, 15), limit, {"query": "n"})
        if cut.get("ok") is False:
            break
        seen.append((len(cut["matches"]), len(cut.get("more_symbols", ())), len(cut["symbols"])))
    for before, after in zip(seen, seen[1:]):
        assert after[0] <= before[0] and after[1] <= before[1] and after[2] <= before[2]
        if after[2] < before[2]:
            assert after[0] == after[1] == 0  # symbols go last
        if after[1] < before[1]:
            assert after[0] == 0  # more_symbols only once no match is left
    assert any(m == 0 and 0 < n < 15 for m, n, _s in seen)  # more_symbols were cut part-way
    assert any(s < 5 for _m, _n, s in seen)


def test_trimmed_symbols_keep_the_symbol_call_and_node_paging_apart() -> None:
    payload = _payload(60, 15)
    cut = apply_response_budget("kg_search_nodes", payload, 3000, {"query": "n"})
    assert cut["next_call"]["tool"] == "kg_search_nodes"  # the cut graph nodes
    assert cut["symbols_next_call"]["tool"] == "kg_read_symbol"
    plain = apply_response_budget("kg_search_nodes", _payload(0, 15), 9000, {"query": "n"})
    assert plain["next_call"]["tool"] == "kg_read_symbol" and "symbols_next_call" not in plain


def test_a_real_answer_trimmed_by_a_small_budget_still_adds_up(tmp_path: Path) -> None:
    files = {f"pkg/m{i:03d}.py": f"def spin({LONG_ARGS}):\n    pass\n" for i in range(30)}
    files |= {f"spin_files/spin_{i:03d}.py": "x = 1\n" for i in range(150)}
    built, _ = build(tmp_path, files, max_response_chars=4000)
    result = call(built, "kg_search_nodes", {"query": "spin", "limit": 150})
    assert result["ok"] is True and result["symbols_total"] == 30
    assert len(json.dumps(result, separators=(",", ":"))) <= 4000
    assert result["truncated"] is True and len(result["matches"]) < 150  # nodes cut first
    sum_rule(result)
    assert result["next_call"]["tool"] == "kg_search_nodes"
    assert result["symbols_next_call"]["tool"] == "kg_read_symbol"


# -- no source tools, telemetry ------------------------------------------------------------------


def test_no_source_tools_adds_nothing_and_reads_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    built, _ = build(tmp_path, many(30), source_tools=False)

    def boom(*_a: Any, **_k: Any) -> Any:
        raise AssertionError("source was read")

    monkeypatch.setattr(SymbolReader, "lookup", boom)
    monkeypatch.setattr(SymbolReader, "scan", boom)
    result = call(built, "kg_search_nodes", {"query": "ITEM"})
    assert result["ok"] is True
    assert not {"symbols", "more_symbols", "next_call", "symbols_next_call"} & set(result)


def test_telemetry_counts_the_named_symbols() -> None:
    answer = {
        "ok": True, "count": 0, "total_matches": 0, "symbols_total": 9,
        "symbols": [{}] * 5, "more_symbols": ["a:b"] * 4,
    }
    assert extract_tool_metrics(answer, ok=True, summary={})["items_returned"] == 9
