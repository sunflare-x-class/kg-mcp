"""``kg-mcp skill``: print, install, check and remove the bundled agent skill (SKILL.md).

Dispatched from ``kg_mcp.server.main`` only when ``argv[0] == "skill"``; it never starts the
MCP server, so writing to stdout here is safe.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import tempfile
from importlib import resources
from pathlib import Path
from typing import TextIO

SKILL_NAME = "kg-mcp"
SKILL_FILE = "SKILL.md"

#: --agent preset -> skills directory relative to the project dir (scope project) or HOME (user).
AGENT_DIRS: dict[str, str] = {
    "claude": ".claude/skills",
    "agents": ".agents/skills",
    "cursor": ".cursor/skills",
}

EXIT_OK = 0
EXIT_CONFLICT = 1
EXIT_USAGE = 2


def bundled_skill_text() -> str:
    """The SKILL.md shipped inside the package."""
    ref = resources.files("kg_mcp") / "skills" / SKILL_NAME / SKILL_FILE
    return ref.read_text(encoding="utf-8")


def bundled_skill_bytes() -> bytes:
    return bundled_skill_text().encode("utf-8")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def resolve_target(
    *, agent: str | None, dest: str | None, scope: str, project_dir: str | None
) -> Path:
    """Absolute path of the installed SKILL.md for an --agent preset or --dest."""
    if dest is not None:
        base = Path(dest).expanduser()
    else:
        assert agent is not None
        root = Path.home() if scope == "user" else Path(project_dir or os.getcwd())
        base = root.expanduser() / AGENT_DIRS[agent]
    return (base / SKILL_NAME / SKILL_FILE).absolute()


def _status_of(target: Path, bundled: bytes) -> tuple[str, str | None]:
    if not target.is_file():
        return "missing", None
    installed = _sha256(target.read_bytes())
    return ("up-to-date" if installed == _sha256(bundled) else "modified"), installed


def _atomic_write(target: Path, data: bytes) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{SKILL_FILE}.", suffix=".tmp", dir=target.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, target)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _conflict(out: TextIO, target: Path, bundled: bytes, installed: str | None, verb: str) -> int:
    print(f"modified: {target}", file=out)
    print(f"  bundled   sha256 {_sha256(bundled)}", file=out)
    print(f"  installed sha256 {installed}", file=out)
    print(f"  Refusing to {verb} a file that differs from the bundled skill; "
          "re-run with --force to proceed.", file=out)
    return EXIT_CONFLICT


def cmd_install(target: Path, *, force: bool, dry_run: bool, out: TextIO) -> int:
    bundled = bundled_skill_bytes()
    status, installed = _status_of(target, bundled)
    if status == "up-to-date":
        print(f"up-to-date: {target}", file=out)
        return EXIT_OK
    if status == "modified" and not force:
        return _conflict(out, target, bundled, installed, "overwrite")
    action = "overwrite" if status == "modified" else "write"
    if dry_run:
        print(f"[dry-run] would {action}: {target}", file=out)
        return EXIT_OK
    _atomic_write(target, bundled)
    print(f"installed: {target}" + (" (overwrote modified file)" if status == "modified" else ""),
          file=out)
    return EXIT_OK


def cmd_status(target: Path, *, out: TextIO) -> int:
    status, _installed = _status_of(target, bundled_skill_bytes())
    print(f"{status}: {target}", file=out)
    return EXIT_OK


def cmd_uninstall(target: Path, *, force: bool, dry_run: bool, out: TextIO) -> int:
    bundled = bundled_skill_bytes()
    status, installed = _status_of(target, bundled)
    if status == "missing":
        print(f"missing: {target}", file=out)
        return EXIT_OK
    if status == "modified" and not force:
        return _conflict(out, target, bundled, installed, "remove")
    skill_dir = target.parent
    if dry_run:
        print(f"[dry-run] would remove: {target}", file=out)
        print(f"[dry-run] would remove {skill_dir} if it is then empty", file=out)
        return EXIT_OK
    target.unlink()
    print(f"removed: {target}", file=out)
    try:
        skill_dir.rmdir()  # only succeeds when empty
        print(f"removed empty directory: {skill_dir}", file=out)
    except OSError:
        pass
    return EXIT_OK


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kg-mcp skill",
        description="Manage the bundled kg-mcp agent skill (SKILL.md).",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("print", help="Write the bundled SKILL.md to stdout.")

    def _targeted(name: str, help_text: str, *, writes: bool) -> None:
        p = sub.add_parser(name, help=help_text)
        target = p.add_mutually_exclusive_group(required=True)
        target.add_argument("--agent", choices=sorted(AGENT_DIRS),
                            help="Agent preset: claude, agents or cursor.")
        target.add_argument("--dest", metavar="DIR",
                            help="Custom skills directory; the file goes to DIR/kg-mcp/SKILL.md.")
        p.add_argument("--scope", choices=("project", "user"), default="project",
                       help="project (default: CWD or --project-dir) or user (HOME).")
        p.add_argument("--project-dir", metavar="DIR",
                       help="Project root for --scope project (default: CWD).")
        if writes:
            p.add_argument("--dry-run", action="store_true",
                           help="Print the resolved paths and actions; write nothing.")
            p.add_argument("--force", action="store_true",
                           help="Proceed even if the installed file differs from the bundled one.")

    _targeted("install", "Install SKILL.md for an agent preset or --dest.", writes=True)
    _targeted("status", "Report up-to-date | modified | missing (by SHA-256).", writes=False)
    _targeted("uninstall", "Remove SKILL.md if it matches the bundled file (or --force).",
              writes=True)
    return parser


def main(argv: list[str] | None = None, *, out: TextIO | None = None) -> int:
    """Entry point for ``kg-mcp skill ...``; ``argv`` excludes the leading ``skill``."""
    stream = out if out is not None else sys.stdout
    args = build_parser().parse_args(argv)
    if args.command == "print":
        stream.write(bundled_skill_text())
        stream.flush()
        return EXIT_OK
    if args.dest is not None and args.scope == "user":
        print("--scope applies to --agent presets only; --dest is used as given.",
              file=sys.stderr)
    target = resolve_target(
        agent=args.agent, dest=args.dest, scope=args.scope, project_dir=args.project_dir
    )
    if args.command == "install":
        return cmd_install(target, force=args.force, dry_run=args.dry_run, out=stream)
    if args.command == "status":
        return cmd_status(target, out=stream)
    return cmd_uninstall(target, force=args.force, dry_run=args.dry_run, out=stream)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
