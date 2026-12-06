"""Phase 1: Clone target repositories, pin SHAs, and freeze v0.2.3 AST-synced graphs."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from kg_mcp.ast_sync import sync_python_project
from kg_mcp.engine import LayeredKnowledgeGraph
from kg_mcp.registry import LayerRegistry
from kg_mcp.storage import GraphStorage

BENCHMARKS_DIR = Path(__file__).resolve().parent
REPOS_DIR = BENCHMARKS_DIR / "repos"
SCOPED_DIR = REPOS_DIR / ".scoped"
GRAPHS_DIR = BENCHMARKS_DIR / "graphs"
MANIFEST_PATH = BENCHMARKS_DIR / "manifest.json"

TARGET_REPOS: dict[str, dict[str, str]] = {
    "fastapi": {
        "url": "https://github.com/fastapi/fastapi.git",
        "source_scope": "fastapi/",
    },
    "rich": {
        "url": "https://github.com/Textualize/rich.git",
        "source_scope": "rich/",
    },
    "pytest": {
        "url": "https://github.com/pytest-dev/pytest.git",
        "source_scope": "src/_pytest/",
    },
}


def _run_git(args: list[str], cwd: Path | None = None) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=str(cwd) if cwd else None,
        check=True,
        capture_output=True,
        text=True,
    )
    return proc.stdout.strip()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _stage_scoped_tree(repo_dir: Path, scoped_root: Path, source_scope: str) -> None:
    if scoped_root.exists():
        shutil.rmtree(scoped_root)
    rel_scope = source_scope.rstrip("/")
    src_dir = repo_dir / rel_scope
    dst_dir = scoped_root / rel_scope
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Expected source scope directory missing: {src_dir}")
    dst_dir.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(
        src_dir,
        dst_dir,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Clone and AST-sync benchmark repositories.")
    parser.add_argument(
        "--use-manifest",
        action="store_true",
        help="Check out pinned commit SHAs from existing benchmarks/manifest.json.",
    )
    args = parser.parse_args(argv)

    REPOS_DIR.mkdir(parents=True, exist_ok=True)
    SCOPED_DIR.mkdir(parents=True, exist_ok=True)
    GRAPHS_DIR.mkdir(parents=True, exist_ok=True)

    pinned_shas: dict[str, str] = {}
    if args.use_manifest:
        if not MANIFEST_PATH.exists():
            print(f"Error: --use-manifest requested but {MANIFEST_PATH} not found.", file=sys.stderr)
            return 1
        existing_manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        for rname, rinfo in existing_manifest.get("repos", {}).items():
            pinned_shas[rname] = rinfo["commit_sha"]

    repos_manifest: dict[str, Any] = {}

    for name, cfg in TARGET_REPOS.items():
        url = cfg["url"]
        source_scope = cfg["source_scope"]
        repo_dir = REPOS_DIR / name

        if not (repo_dir / ".git").exists():
            print(f"[{name}] Cloning {url} (blobless history)...")
            _run_git(["clone", "--filter=blob:none", "--no-tags", url, str(repo_dir)])
        else:
            print(f"[{name}] Repository already cloned at {repo_dir}")

        if name in pinned_shas:
            target_sha = pinned_shas[name]
            print(f"[{name}] Checking out pinned SHA {target_sha}...")
            _run_git(["checkout", "--quiet", target_sha], cwd=repo_dir)

        commit_sha = _run_git(["rev-parse", "HEAD"], cwd=repo_dir)
        commit_meta = _run_git(["log", "-1", "--format=%aI%x09%s", commit_sha], cwd=repo_dir)
        commit_date, _, commit_subject = commit_meta.partition("\t")

        scoped_root = SCOPED_DIR / name
        _stage_scoped_tree(repo_dir, scoped_root, source_scope)

        graph_path = GRAPHS_DIR / f"{name}.json"
        if graph_path.exists():
            graph_path.unlink()

        graph = LayeredKnowledgeGraph(registry=LayerRegistry(), strict_types=True)
        storage = GraphStorage(path=graph_path)

        t0 = time.perf_counter()
        cold_res = sync_python_project(
            graph=graph,
            storage=storage,
            root_dir=scoped_root,
            prune=True,
            dry_run=False,
        )
        cold_sync_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        t1 = time.perf_counter()
        warm_res = sync_python_project(
            graph=graph,
            storage=storage,
            root_dir=scoped_root,
            prune=True,
            dry_run=False,
        )
        warm_noop_ms = round((time.perf_counter() - t1) * 1000.0, 2)

        assert warm_res["changed"] is False, (
            f"[{name}] Warm no-op sync unexpectedly reported changed=True!"
        )

        stats = graph.graph_stats()
        nodes_by_type = stats["nodes_by_type"]
        edges_by_relation = stats["edges_by_relation"]

        # Integrity gates
        assert nodes_by_type.get("file", 0) > 20, f"[{name}] Too few file nodes: {nodes_by_type}"
        assert edges_by_relation.get("depends_on", 0) > 20, (
            f"[{name}] Too few depends_on edges: {edges_by_relation}"
        )
        assert edges_by_relation.get("inherits_from", 0) > 5, (
            f"[{name}] Too few inherits_from edges: {edges_by_relation}"
        )

        warnings = cold_res.get("warnings", [])
        warnings_by_kind = dict(Counter(w.get("kind", "unknown") for w in warnings))
        graph_sha256 = _sha256_file(graph_path)

        repos_manifest[name] = {
            "url": url,
            "commit_sha": commit_sha,
            "commit_date": commit_date,
            "commit_subject": commit_subject,
            "source_scope": source_scope,
            "graph_path": str(graph_path.relative_to(BENCHMARKS_DIR.parent)),
            "graph_sha256": graph_sha256,
            "files_scanned": cold_res["files_scanned"],
            "total_nodes": stats["total_nodes"],
            "total_edges": stats["total_edges"],
            "nodes_by_type": nodes_by_type,
            "edges_by_relation": edges_by_relation,
            "cold_sync_ms": cold_sync_ms,
            "warm_noop_ms": warm_noop_ms,
            "warm_noop_changed": warm_res["changed"],
            "warnings_count": len(warnings),
            "warnings_by_kind": warnings_by_kind,
            "warnings": warnings,
        }
        print(
            f"[{name}] SHA={commit_sha[:10]} files={cold_res['files_scanned']} "
            f"nodes={stats['total_nodes']} edges={stats['total_edges']} "
            f"cold={cold_sync_ms}ms warm={warm_noop_ms}ms warnings={len(warnings)} ({warnings_by_kind})"
        )

    manifest = {
        "kg_mcp_version": "0.2.3",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "repos": repos_manifest,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved manifest to {MANIFEST_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
