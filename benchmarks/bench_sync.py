"""Measure cold and warm (no-op) AST sync on the scoped benchmark repositories.

Uses only APIs that exist in both v0.3.0 and v0.3.1, so the same script measures either source
tree (select it with PYTHONPATH). The imported ``kg_mcp.__version__`` must match ``--label``.

    PYTHONPATH=/path/to/v0.3.0/src python -m benchmarks.bench_sync --label v0.3.0 --output a.json
    python -m benchmarks.bench_sync --label v0.3.1 --output b.json
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

import kg_mcp
from kg_mcp.ast_sync import sync_python_project
from kg_mcp.engine import LayeredKnowledgeGraph
from kg_mcp.registry import LayerRegistry
from kg_mcp.storage import GraphStorage

from benchmarks.setup_repos import SCOPED_DIR

DEFAULT_REPOS = ("fastapi", "rich", "pytest")


def _stats(samples: list[float]) -> dict[str, Any]:
    return {
        "median": round(statistics.median(samples), 2),
        "min": round(min(samples), 2),
        "max": round(max(samples), 2),
        "samples": [round(s, 2) for s in samples],
    }


def _git_commit(kg_mcp_file: str) -> str | None:
    repo_dir = Path(kg_mcp_file).resolve().parent.parent.parent
    try:
        out = subprocess.run(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout.strip() or None


def _measure_repo(root: Path, repeats: int) -> dict[str, Any]:
    cold: list[float] = []
    warm: list[float] = []
    warm_changed = False
    warm_clones = 0
    warm_saves = 0
    nodes = edges = 0
    warnings_by_kind: dict[str, int] = {}

    for _ in range(repeats):
        with tempfile.TemporaryDirectory() as tmp:
            storage = GraphStorage(Path(tmp) / "graph.json")
            graph = LayeredKnowledgeGraph(registry=LayerRegistry(), strict_types=True)

            t0 = time.perf_counter()
            cold_result = sync_python_project(graph, storage, root, prune=True, dry_run=False)
            cold.append((time.perf_counter() - t0) * 1000.0)

            counts = {"clone": 0, "save": 0}
            original_clone = LayeredKnowledgeGraph.clone
            original_save = GraphStorage.save

            def counting_clone(self: LayeredKnowledgeGraph) -> LayeredKnowledgeGraph:
                counts["clone"] += 1
                return original_clone(self)

            def counting_save(self: GraphStorage, g: LayeredKnowledgeGraph) -> Any:
                counts["save"] += 1
                return original_save(self, g)

            LayeredKnowledgeGraph.clone = counting_clone  # type: ignore[method-assign]
            GraphStorage.save = counting_save  # type: ignore[method-assign]
            try:
                t0 = time.perf_counter()
                warm_result = sync_python_project(graph, storage, root, prune=True, dry_run=False)
                warm.append((time.perf_counter() - t0) * 1000.0)
            finally:
                LayeredKnowledgeGraph.clone = original_clone  # type: ignore[method-assign]
                GraphStorage.save = original_save  # type: ignore[method-assign]

            warm_changed = warm_changed or bool(warm_result.get("changed"))
            warm_clones = max(warm_clones, counts["clone"])
            warm_saves = max(warm_saves, counts["save"])
            nodes = len(graph.list_nodes())
            edges = len(graph.list_edges())
            warnings_by_kind = dict(
                sorted(Counter(str(w.get("kind")) for w in cold_result.get("warnings", [])).items())
            )

    return {
        "cold_ms": _stats(cold),
        "warm_ms": _stats(warm),
        "warm_changed": warm_changed,
        "warm_clone_calls": warm_clones,
        "warm_save_calls": warm_saves,
        "nodes": nodes,
        "edges": edges,
        "warnings_by_kind": warnings_by_kind,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", required=True)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output", required=True)
    parser.add_argument("--repos", default=",".join(DEFAULT_REPOS))
    args = parser.parse_args(argv)

    expected_version = args.label[1:] if args.label.startswith("v") else args.label
    if kg_mcp.__version__ != expected_version:
        print(
            f"bench_sync: imported kg_mcp {kg_mcp.__version__} from {kg_mcp.__file__}, "
            f"but --label is {args.label}",
            file=sys.stderr,
        )
        return 1

    names = [name.strip() for name in args.repos.split(",") if name.strip()]
    roots = {name: SCOPED_DIR / name for name in names}
    missing = [name for name, root in roots.items() if not root.is_dir()]
    if missing:
        print(
            f"bench_sync: missing scoped repos {missing}; run `python -m benchmarks.setup_repos` first",
            file=sys.stderr,
        )
        return 1

    output: dict[str, Any] = {
        "label": args.label,
        "kg_mcp_version": kg_mcp.__version__,
        "kg_mcp_file": kg_mcp.__file__,
        "kg_mcp_git_commit": _git_commit(kg_mcp.__file__),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "repeats": args.repeats,
        "repos": {},
    }
    for name in names:
        output["repos"][name] = _measure_repo(roots[name], args.repeats)
        repo = output["repos"][name]
        print(
            f"{name:<8} cold median {repo['cold_ms']['median']:>9.2f} ms  "
            f"warm median {repo['warm_ms']['median']:>8.2f} ms  "
            f"warm clones={repo['warm_clone_calls']} saves={repo['warm_save_calls']}",
            file=sys.stderr,
        )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Saved {out_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
