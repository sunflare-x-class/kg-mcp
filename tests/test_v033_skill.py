"""v0.3.3-e: bundled SKILL.md, `kg-mcp skill` CLI, kg_mcp_guide MCP prompt, packaging."""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from kg_mcp import __version__, skill_cli
from kg_mcp.guidance import SERVER_INSTRUCTIONS
from kg_mcp.server import create_server, main as server_main
from tests._v033_drift import drift_problems, tool_params

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src"
BUNDLED = skill_cli.bundled_skill_bytes()


def _run(*argv: str) -> tuple[int, str]:
    out = io.StringIO()
    code = skill_cli.main(list(argv), out=out)
    return code, out.getvalue()


@pytest.fixture()
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("USERPROFILE", str(fake_home))
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.chdir(project)
    return fake_home


# ---------------------------------------------------------------------------
# Bundled content
# ---------------------------------------------------------------------------


def test_skill_frontmatter_sections_and_size() -> None:
    text = skill_cli.bundled_skill_text()
    lines = text.splitlines()
    assert lines[0] == "---" and lines[1] == "name: kg-mcp"
    assert lines[2].startswith("description: ")
    for trigger in ("dependency", "blast radius", "class hierarch", "hubs", "cycles",
                    "build or refactor order", "function"):
        assert trigger in lines[2], trigger
    body = lines[lines.index("---", 1) + 1:]
    assert len(body) <= 140
    headings = [line for line in body if line.startswith("## ")]
    assert len(headings) == 7
    for word in ("Routing", "Edge directions", "Scoping", "Counting", "kg_read_symbol",
                 "Multi-turn", "Hybrid maintenance"):
        assert any(word in h for h in headings), word
    for needle in ("within", "missing_on_disk", "kg_relink_node", "implements",
                   "requirement", "Sub inherits_from Base"):
        assert needle in text, needle
    assert re.search(r"<!-- kg-mcp-skill-version: \d+\.\d+\.\d+ -->\s*$", text)


def test_skill_and_instructions_have_no_drift(tmp_path: Path) -> None:
    mcp, _ctx = create_server(db_path=tmp_path / "g.json", workspace_root=tmp_path)
    params = tool_params(mcp)
    assert len(params) == 22
    assert drift_problems(skill_cli.bundled_skill_text(), params) == []
    assert drift_problems(SERVER_INSTRUCTIONS, params) == []


def test_no_benchmark_names_in_skill() -> None:
    lowered = skill_cli.bundled_skill_text().lower()
    for leaked in ("deepinfer", "inputmetadata", "_get_runtime_max_model_len"):
        assert leaked not in lowered


def test_version_bumped() -> None:
    assert __version__ == "0.3.5"
    assert f'version = "{__version__}"' in (REPO / "pyproject.toml").read_text(encoding="utf-8")
    assert f"<!-- kg-mcp-skill-version: {__version__} -->" in skill_cli.bundled_skill_text()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def test_print_writes_bundled_text() -> None:
    code, out = _run("print")
    assert code == 0 and out == skill_cli.bundled_skill_text()


@pytest.mark.parametrize("agent", sorted(skill_cli.AGENT_DIRS))
@pytest.mark.parametrize("scope", ["project", "user"])
def test_presets_install_status_uninstall(home: Path, agent: str, scope: str) -> None:
    root = home if scope == "user" else Path.cwd()
    target = root / skill_cli.AGENT_DIRS[agent] / "kg-mcp" / "SKILL.md"
    flags = ("--agent", agent, "--scope", scope)
    other = Path.cwd() if scope == "user" else home

    assert _run("status", *flags) == (0, f"missing: {target}\n")
    code, out = _run("install", *flags, "--dry-run")
    assert code == 0 and str(target) in out and "would write" in out
    assert not target.exists() and not target.parent.exists()

    code, out = _run("install", *flags)
    assert code == 0 and out.startswith("installed:")
    assert target.read_bytes() == BUNDLED
    assert not any(other.rglob("SKILL.md"))  # the other scope is untouched
    assert _run("install", *flags) == (0, f"up-to-date: {target}\n")
    assert _run("status", *flags) == (0, f"up-to-date: {target}\n")

    code, out = _run("uninstall", *flags)
    assert code == 0 and "removed" in out
    assert not target.exists() and not target.parent.exists()
    assert target.parent.parent.is_dir()  # only kg-mcp/ is removed


def test_project_dir_option(home: Path, tmp_path: Path) -> None:
    elsewhere = tmp_path / "elsewhere"
    code, out = _run("install", "--agent", "claude", "--project-dir", str(elsewhere))
    assert code == 0
    assert (elsewhere / ".claude/skills/kg-mcp/SKILL.md").read_bytes() == BUNDLED
    assert not (Path.cwd() / ".claude").exists()


def test_dest_install_conflict_force_and_guarded_uninstall(home: Path, tmp_path: Path) -> None:
    dest = tmp_path / "custom"
    target = dest / "kg-mcp" / "SKILL.md"
    assert _run("install", "--dest", str(dest))[0] == 0
    assert target.read_bytes() == BUNDLED

    modified = BUNDLED + b"\nlocal note\n"
    target.write_bytes(modified)
    assert _run("status", "--dest", str(dest)) == (0, f"modified: {target}\n")

    code, out = _run("install", "--dest", str(dest))
    assert code == 1
    assert hashlib.sha256(BUNDLED).hexdigest() in out
    assert hashlib.sha256(modified).hexdigest() in out and "--force" in out
    assert target.read_bytes() == modified

    code, out = _run("install", "--dest", str(dest), "--force", "--dry-run")
    assert code == 0 and "would overwrite" in out and target.read_bytes() == modified

    target.write_bytes(modified)
    code, out = _run("uninstall", "--dest", str(dest))
    assert code == 1 and target.read_bytes() == modified  # hash-guarded
    assert _run("uninstall", "--dest", str(dest), "--dry-run", "--force")[0] == 0
    assert target.exists()

    (target.parent / "notes.txt").write_text("keep me", encoding="utf-8")
    code, out = _run("uninstall", "--dest", str(dest), "--force")
    assert code == 0 and not target.exists()
    assert (target.parent / "notes.txt").exists()  # non-empty dir kept

    code, out = _run("install", "--dest", str(dest), "--force")
    assert code == 0 and target.read_bytes() == BUNDLED
    assert not [p for p in target.parent.iterdir() if p.name.endswith(".tmp")]


def test_uninstall_missing_and_usage_errors(home: Path, tmp_path: Path) -> None:
    assert _run("uninstall", "--dest", str(tmp_path / "none"))[0] == 0
    with pytest.raises(SystemExit) as exc:
        skill_cli.main(["install"], out=io.StringIO())  # needs --agent or --dest
    assert exc.value.code == 2
    with pytest.raises(SystemExit):
        skill_cli.main(["install", "--agent", "all"], out=io.StringIO())  # no auto/all preset
    with pytest.raises(SystemExit):
        skill_cli.main(["install", "--agent", "claude", "--dest", "x"], out=io.StringIO())


def test_server_main_dispatches_skill(home: Path, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        server_main(["skill", "print"])
    assert exc.value.code == 0
    assert capsys.readouterr().out == skill_cli.bundled_skill_text()


def test_help_epilog_mentions_skill() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "kg_mcp.server", "--help"],
        capture_output=True, text=True, env={**os.environ, "PYTHONPATH": str(SRC)}, timeout=60,
    )
    assert proc.returncode == 0 and "kg-mcp skill" in proc.stdout
    assert "--read-only" in proc.stdout and "--no-source-tools" in proc.stdout


# ---------------------------------------------------------------------------
# MCP prompt, stdio cleanliness, packaging
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("read_only", [False, True])
def test_guide_prompt_returns_bundled_text(tmp_path: Path, read_only: bool) -> None:
    mcp, _ctx = create_server(
        db_path=tmp_path / "g.json", workspace_root=tmp_path, read_only=read_only
    )

    async def _run_prompt() -> tuple[list[str], str]:
        names = [p.name for p in await mcp.list_prompts()]
        result = await mcp.get_prompt("kg_mcp_guide")
        return names, result.messages[0].content.text

    names, text = asyncio.run(_run_prompt())
    assert names == ["kg_mcp_guide"]
    assert text == skill_cli.bundled_skill_text()
    assert len(asyncio.run(mcp.list_tools())) == (14 if read_only else 22)  # no tool added


def test_zero_stdout_bytes_before_first_jsonrpc_frame(tmp_path: Path) -> None:
    request = {
        "jsonrpc": "2.0", "id": 1, "method": "initialize",
        "params": {"protocolVersion": "2025-06-18", "capabilities": {},
                   "clientInfo": {"name": "test", "version": "0"}},
    }
    proc = subprocess.Popen(
        [sys.executable, "-m", "kg_mcp.server", "--db-path", str(tmp_path / "g.json"),
         "--workspace-root", str(tmp_path)],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        cwd=tmp_path, env={**os.environ, "PYTHONPATH": str(SRC)},
    )
    try:
        assert proc.stdin is not None and proc.stdout is not None
        proc.stdin.write((json.dumps(request) + "\n").encode())
        proc.stdin.flush()
        first = proc.stdout.readline()
    finally:
        proc.kill()
        proc.communicate(timeout=30)
    assert first.startswith(b"{"), first[:80]
    frame = json.loads(first)
    assert frame["jsonrpc"] == "2.0" and frame["id"] == 1 and "result" in frame
    assert frame["result"]["capabilities"].get("prompts") is not None


def test_built_wheel_contains_skill(tmp_path: Path) -> None:
    pytest.importorskip("build")
    proc = subprocess.run(
        [sys.executable, "-m", "build", "--wheel", "--outdir", str(tmp_path / "dist"), str(REPO)],
        capture_output=True, text=True, timeout=600,
    )
    if proc.returncode != 0:
        pytest.skip(f"wheel build unavailable offline: {proc.stderr[-300:]}")
    wheel = next((tmp_path / "dist").glob(f"kg_mcp-{__version__}-*.whl"))
    with zipfile.ZipFile(wheel) as archive:
        assert archive.read("kg_mcp/skills/kg-mcp/SKILL.md") == BUNDLED
