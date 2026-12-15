"""Tests for benchmarks/render_reports.py, entirely on fixtures under tmp_path."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from benchmarks import render_reports


def _k(recall: float, precision: float, hub: float, p95: float, tokens: float) -> dict[str, Any]:
    return {
        "recall_at_k": recall,
        "precision_at_k": precision,
        "hub_pollution_rate": hub,
        "p95_latency_ms": p95,
        "mean_tokens": tokens,
    }


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def _fixture(
    root: Path,
    *,
    blocks: list[dict[str, Any]],
    doc_body: str,
    telemetry_lines: list[str] | None = None,
    r15: float = 0.62,
) -> Path:
    _write_json(
        root / "res" / "t1.json",
        {
            "macro_average": {
                "no_part_of_k25": _k(0.76, 0.114, 0.05, 0.4, 1900.0),
                "no_part_of_k15": _k(r15, 0.148, 0.02, 0.3, 1000.0),
            }
        },
    )
    _write_json(
        root / "res" / "graded.json",
        {
            "tasks": [
                {
                    "task_id": "repo_T1",
                    "repo": "repo",
                    "archetype": "T1",
                    "archetype_name": "Blast Radius",
                    "exact_match": 1,
                    "total_calls": 2,
                    "total_response_tokens_char4": 300,
                    "per_tool": {
                        "kg_analyze_blast_radius": {"calls": 1},
                        "kg_get_node": {"calls": 1},
                    },
                    "non_kg_allowed_count": 0,
                    "hook_denied_count": 0,
                },
                {
                    "task_id": "repo_T6",
                    "repo": "repo",
                    "archetype": "T6",
                    "archetype_name": "Cross-Cutting Search",
                    "exact_match": 1,
                    "total_calls": 1,
                    "total_response_tokens_char4": 100,
                    "per_tool": {"kg_search_nodes": {"calls": 1}},
                },
            ]
        },
    )
    _write_json(
        root / "res" / "raw.json",
        {
            "results": [
                {"task_id": "repo_T1", "usage": {"total_tokens": 1234}, "duration_seconds": 1.5},
                {"task_id": "repo_T6", "usage": {"total_tokens": 766}, "duration_seconds": 2.0},
            ]
        },
    )
    tele = root / "tele"
    tele.mkdir(parents=True, exist_ok=True)
    lines = telemetry_lines if telemetry_lines is not None else [
        json.dumps({"tool": "kg_analyze_blast_radius", "args_preview": json.dumps({"node_id": "a.py"})}),
        json.dumps({"tool": "kg_get_node", "args_preview": json.dumps({"node_id": "a.py", "edge_limit": 500})}),
    ]
    (tele / "tier2_repo_repo_T1.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    manifest = {
        "tier1": [{"label": "fixture config", "file": "res/t1.json", "config_key": "no_part_of"}],
        "gates": {
            "hub_pollution_rate_k25": ["<=", 0.066],
            "recall_at_k25": [">=", 0.756],
            "precision_at_k25": [">=", 0.113],
            "recall_at_k15": [">", 0.616],
            "precision_at_k15": [">", 0.147],
            "mean_tokens_k15": ["<=", 1016],
        },
        "gate_fields": {
            "hub_pollution_rate_k25": {"k": "k25", "field": "hub_pollution_rate"},
            "recall_at_k25": {"k": "k25", "field": "recall_at_k"},
            "precision_at_k25": {"k": "k25", "field": "precision_at_k"},
            "recall_at_k15": {"k": "k15", "field": "recall_at_k"},
            "precision_at_k15": {"k": "k15", "field": "precision_at_k"},
            "mean_tokens_k15": {"k": "k15", "field": "mean_tokens"},
        },
        "tier2": [
            {"label": "vX", "graded": "res/graded.json", "raw": "res/raw.json", "telemetry_dir": "tele"},
            {"label": "vY", "graded": "res/graded.json", "raw": "res/raw.json", "telemetry_dir": "tele"},
        ],
        "sync": [],
        "targets": [{"doc": "DOC.md", "blocks": blocks}],
    }
    _write_json(root / "manifest.json", manifest)
    (root / "DOC.md").write_text(doc_body, encoding="utf-8")
    return root / "manifest.json"


def _markers(*ids: str) -> str:
    return "# Doc\n\n" + "\n\n".join(
        f"<!-- BEGIN GENERATED: {i} -->\n<!-- END GENERATED: {i} -->" for i in ids
    ) + "\n"


def _run(root: Path, manifest: Path, mode: str) -> int:
    return render_reports.main([f"--{mode}", "--root", str(root), "--manifest", str(manifest)])


def test_render_write_then_check_is_clean(tmp_path: Path) -> None:
    manifest = _fixture(
        tmp_path,
        blocks=[{"id": "tier1_table"}, {"id": "gates"}],
        doc_body=_markers("tier1_table", "gates"),
    )
    assert _run(tmp_path, manifest, "write") == 0
    assert _run(tmp_path, manifest, "check") == 0
    text = (tmp_path / "DOC.md").read_text(encoding="utf-8")
    assert "| fixture config |" in text
    assert "0.7600" in text


def test_check_detects_drift(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    manifest = _fixture(
        tmp_path,
        blocks=[{"id": "tier1_table"}, {"id": "gates"}],
        doc_body=_markers("tier1_table", "gates"),
    )
    assert _run(tmp_path, manifest, "write") == 0
    doc = tmp_path / "DOC.md"
    doc.write_text(doc.read_text(encoding="utf-8").replace("0.7600", "0.9999", 1), encoding="utf-8")
    capsys.readouterr()
    assert _run(tmp_path, manifest, "check") == 1
    captured = capsys.readouterr()
    assert "tier1_table" in captured.err
    assert "-| fixture config" in captured.out and "0.9999" in captured.out


def test_missing_marker_is_error(tmp_path: Path) -> None:
    manifest = _fixture(
        tmp_path,
        blocks=[{"id": "tier1_table"}, {"id": "gates"}],
        doc_body=_markers("tier1_table"),
    )
    assert _run(tmp_path, manifest, "check") == 2
    assert _run(tmp_path, manifest, "write") == 2


def test_optional_target_missing_is_skipped_but_required_is_error(tmp_path: Path) -> None:
    manifest = _fixture(tmp_path, blocks=[{"id": "tier1_table"}], doc_body=_markers("tier1_table"))
    (tmp_path / "DOC.md").unlink()
    data = json.loads(manifest.read_text(encoding="utf-8"))
    assert _run(tmp_path, manifest, "check") == 2  # required target missing
    data["targets"][0]["optional"] = True
    _write_json(manifest, data)
    assert _run(tmp_path, manifest, "check") == 0
    assert _run(tmp_path, manifest, "write") == 0
    assert not (tmp_path / "DOC.md").exists()  # skipping never creates the document


def test_archetype_names_come_from_json(tmp_path: Path) -> None:
    manifest = _fixture(
        tmp_path,
        blocks=[{"id": "tier2_by_archetype", "params": {"label": "vX"}}],
        doc_body=_markers("tier2_by_archetype"),
    )
    assert _run(tmp_path, manifest, "write") == 0
    rows = [
        line for line in (tmp_path / "DOC.md").read_text(encoding="utf-8").splitlines()
        if line.startswith("| `T1`")
    ]
    assert len(rows) == 1
    assert "Blast Radius" in rows[0]
    assert "`kg_analyze_blast_radius` ×1" in rows[0]


def test_gates_strict_and_joint(tmp_path: Path) -> None:
    manifest = _fixture(
        tmp_path,
        blocks=[{"id": "gates"}],
        doc_body=_markers("gates"),
        r15=0.616,
    )
    assert _run(tmp_path, manifest, "write") == 0
    text = (tmp_path / "DOC.md").read_text(encoding="utf-8")
    row = next(line for line in text.splitlines() if line.startswith("| fixture config"))
    header = next(line for line in text.splitlines() if line.startswith("| Configuration"))
    cells = [c.strip() for c in row.strip("|").split("|")]
    names = [c.strip() for c in header.strip("|").split("|")]
    assert cells[names.index("`recall_at_k15` > 0.616")] == "FAIL (0.6160)"
    assert cells[names.index("all_gates")] == "FAIL"
    assert "Configurations meeting all gates jointly: none." in text


def test_overrides_detected_against_live_defaults(tmp_path: Path) -> None:
    manifest = _fixture(
        tmp_path,
        blocks=[{"id": "tier2_tool_attribution", "params": {"label": "vX"}}],
        doc_body=_markers("tier2_tool_attribution"),
        telemetry_lines=[json.dumps({"tool": "kg_get_node", "args_preview": "{\"edge_limit\":500}"})],
    )
    assert _run(tmp_path, manifest, "write") == 0
    text = (tmp_path / "DOC.md").read_text(encoding="utf-8")
    assert "edge_limit=500 (default 20)" in text


def test_token_units_reports_model_tokens(tmp_path: Path) -> None:
    manifest = _fixture(
        tmp_path,
        blocks=[{"id": "token_units", "params": {"from": "vX", "to": "vY"}}],
        doc_body=_markers("token_units"),
    )
    assert _run(tmp_path, manifest, "write") == 0
    text = (tmp_path / "DOC.md").read_text(encoding="utf-8")
    row = next(line for line in text.splitlines() if line.startswith("| `model_total_tokens`"))
    assert row == "| `model_total_tokens` | 2,000 | 2,000 | +0.00% |"
    duration = next(line for line in text.splitlines() if line.startswith("| `agent_duration_s`"))
    assert "3.50" in duration


def test_truncated_args_preview_is_marked_not_fatal(tmp_path: Path) -> None:
    truncated = json.dumps({"node_id": "x" * 400})[:253] + "..."
    assert len(truncated) == 256
    manifest = _fixture(
        tmp_path,
        blocks=[{"id": "tier2_tool_attribution", "params": {"label": "vX"}}],
        doc_body=_markers("tier2_tool_attribution"),
        telemetry_lines=[
            json.dumps({"tool": "kg_get_node", "args_preview": json.dumps({"node_id": "a", "edge_limit": 500})}),
            json.dumps({"tool": "kg_get_node", "args_preview": truncated}),
            json.dumps({"tool": "kg_analyze_blast_radius"}),
        ],
    )
    assert _run(tmp_path, manifest, "write") == 0
    assert _run(tmp_path, manifest, "check") == 0
    text = (tmp_path / "DOC.md").read_text(encoding="utf-8")
    assert "edge_limit=500 (default 20)" in text
    assert "<unparsed_truncated_preview>` ×1" in text
    assert "<no_preview>` ×1" in text


def test_tool_defaults_treat_unpublished_defaults_as_null(tmp_path: Path) -> None:
    """Published schemas drop ``default: null``; reports must still see it as the default."""
    defaults = render_reports.Context({}, tmp_path).tool_defaults()
    node = defaults["kg_get_node"]
    assert node["edge_limit"] == 20 and node["relations"] is None
    assert "node_id" not in node and "node_ids" not in node  # the target is not an override
    assert "by" not in defaults["kg_rank"] and defaults["kg_rank"]["within"] is None
