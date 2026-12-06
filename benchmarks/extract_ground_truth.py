"""Extract Tier 1 git co-change dataset and Tier 2 deterministic navigation tasks."""

from __future__ import annotations

import json
import subprocess
from collections import deque
from pathlib import Path
from typing import Any

from kg_mcp.engine import LayeredKnowledgeGraph
from kg_mcp.models import NodeType
from kg_mcp.registry import LayerRegistry
from kg_mcp.storage import GraphStorage

BENCHMARKS_DIR = Path(__file__).resolve().parent
ROOT_DIR = BENCHMARKS_DIR.parent
REPOS_DIR = BENCHMARKS_DIR / "repos"
MANIFEST_PATH = BENCHMARKS_DIR / "manifest.json"
TIER1_DATASET_PATH = BENCHMARKS_DIR / "tier1_dataset.json"
TIER2_TASKS_PATH = BENCHMARKS_DIR / "tier2_tasks.json"

TARGET_COMMITS_PER_REPO = 30


def _load_frozen_graph(graph_rel_path: str) -> LayeredKnowledgeGraph:
    graph = LayeredKnowledgeGraph(registry=LayerRegistry(), strict_types=True)
    storage = GraphStorage(path=ROOT_DIR / graph_rel_path)
    if not storage.load(graph):
        raise FileNotFoundError(f"Frozen graph not found: {ROOT_DIR / graph_rel_path}")
    return graph


def _mine_cochange_commits(
    repo_dir: Path,
    commit_sha: str,
    source_scope: str,
    graph_files: set[str],
    limit_commits: int = TARGET_COMMITS_PER_REPO,
) -> list[dict[str, Any]]:
    def _scan_git(max_count: int | None) -> list[dict[str, Any]]:
        cmd = [
            "git",
            "log",
            "--no-merges",
            "--name-only",
            "--pretty=format:__COMMIT__%H%x09%aI%x09%s",
        ]
        if max_count is not None:
            cmd.extend(["-n", str(max_count)])
        cmd.append(commit_sha)

        proc = subprocess.run(cmd, cwd=str(repo_dir), check=True, capture_output=True, text=True)
        qualifying: list[dict[str, Any]] = []
        current_sha = ""
        current_date = ""
        current_subj = ""
        current_files: list[str] = []

        def _flush() -> None:
            if not current_sha:
                return
            scoped_py = sorted(
                {p for p in current_files if p.startswith(source_scope) and p.endswith(".py")}
            )
            if 3 <= len(scoped_py) <= 8:
                present = [p for p in scoped_py if p in graph_files]
                if len(present) >= 3:
                    qualifying.append(
                        {
                            "commit_sha": current_sha,
                            "commit_date": current_date,
                            "commit_subject": current_subj,
                            "files": present,
                        }
                    )

        for line in proc.stdout.splitlines():
            if line.startswith("__COMMIT__"):
                _flush()
                if len(qualifying) >= limit_commits:
                    return qualifying
                parts = line[len("__COMMIT__") :].split("\t", 2)
                current_sha = parts[0]
                current_date = parts[1] if len(parts) > 1 else ""
                current_subj = parts[2] if len(parts) > 2 else ""
                current_files = []
            else:
                stripped = line.strip()
                if stripped:
                    current_files.append(stripped)

        _flush()
        return qualifying[:limit_commits]

    res = _scan_git(3000)
    if len(res) < limit_commits:
        res = _scan_git(None)
    return res


def _bfs_shortest_paths(
    adj: dict[str, set[str]], start: str
) -> dict[str, list[str]]:
    paths: dict[str, list[str]] = {start: [start]}
    q: deque[str] = deque([start])
    while q:
        cur = q.popleft()
        for nxt in sorted(adj.get(cur, ())):
            if nxt not in paths:
                paths[nxt] = [*paths[cur], nxt]
                q.append(nxt)
    return paths


def _select_tier2_tasks_for_repo(
    repo: str, graph: LayeredKnowledgeGraph
) -> list[dict[str, Any]]:
    file_nodes = sorted(n.id for n in graph.list_nodes() if n.type == NodeType.FILE)
    class_nodes = sorted(n.id for n in graph.list_nodes() if n.type == NodeType.CLASS)

    dep_out: dict[str, set[str]] = {
        fid: {n for n in graph._outgoing.get("depends_on", {}).get(fid, ()) if n in file_nodes}
        for fid in file_nodes
    }
    dep_in: dict[str, set[str]] = {
        fid: {n for n in graph._incoming.get("depends_on", {}).get(fid, ()) if n in file_nodes}
        for fid in file_nodes
    }

    # --- T1: Blast Radius ---
    t1_candidates: list[tuple[int, int, str, list[str]]] = []
    for fid in file_nodes:
        report = graph.analyze_blast_radius(fid)
        affected_files = sorted(
            n["id"] for n in report["affected_nodes"] if n["type"] == "file"
        )
        hop1_files = [n["id"] for n in report["affected_nodes"] if n["type"] == "file" and n["hop"] == 1]
        hop2plus_files = [n["id"] for n in report["affected_nodes"] if n["type"] == "file" and n["hop"] >= 2]
        if 8 <= len(affected_files) <= 40 and hop1_files and hop2plus_files:
            t1_candidates.append((abs(len(affected_files) - 18), -len(hop2plus_files), fid, affected_files))
    assert t1_candidates, f"[{repo}] No T1 blast radius candidate found"
    t1_candidates.sort()
    _, _, t1_seed, t1_affected = t1_candidates[0]

    # --- T2: Inheritance Tree ---
    inh_in = graph._incoming.get("inherits_from", {})
    t2_candidates: list[tuple[int, int, str, list[str]]] = []
    for cid in class_nodes:
        subclasses = sorted(graph.get_ancestors(cid, "inherits_from"))
        if not (4 <= len(subclasses) <= 30):
            continue
        direct = set(inh_in.get(cid, ()))
        has_grandchild = any(sc not in direct for sc in subclasses)
        # Double-check every subclass has a directed inherits_from path to cid
        for sc in subclasses:
            assert cid in graph.get_descendants(sc, "inherits_from")
        t2_candidates.append((0 if has_grandchild else 1, abs(len(subclasses) - 10), cid, subclasses))
    assert t2_candidates, f"[{repo}] No T2 inheritance candidate found"
    t2_candidates.sort()
    _, _, t2_base, t2_subclasses = t2_candidates[0]

    # --- T3: Dependency Chain ---
    all_paths = {fid: _bfs_shortest_paths(dep_out, fid) for fid in file_nodes}
    if repo in ("fastapi", "rich"):
        t3_candidates: list[tuple[int, str, str, list[str]]] = []
        for src in file_nodes:
            for tgt, path in all_paths[src].items():
                edges_len = len(path) - 1
                if 3 <= edges_len <= 5:
                    t3_candidates.append((abs(edges_len - 3), src, tgt, path))
        assert t3_candidates, f"[{repo}] No T3 reachable 3-5 hop chain found"
        t3_candidates.sort()
        _, t3_src, t3_tgt, t3_path = t3_candidates[0]
        t3_reachable = True
    else:
        # pytest: unreachable pair of well-connected files, ideally where tgt transitively depends_on src
        t3_unreach: list[tuple[int, int, str, str]] = []
        deg = {fid: len(dep_out[fid]) + len(dep_in[fid]) for fid in file_nodes}
        for src in file_nodes:
            if deg[src] < 3:
                continue
            for tgt in file_nodes:
                if src == tgt or deg[tgt] < 3:
                    continue
                if tgt not in all_paths[src]:
                    rev_reach = 0 if src in all_paths[tgt] else 1
                    t3_unreach.append((rev_reach, -(deg[src] + deg[tgt]), src, tgt))
        assert t3_unreach, f"[{repo}] No T3 unreachable pair found"
        t3_unreach.sort()
        _, _, t3_src, t3_tgt = t3_unreach[0]
        t3_path = None
        t3_reachable = False

    # --- T4: Hub Identification ---
    t4_candidates: list[tuple[int, str, list[str], list[str]]] = []
    for fid in file_nodes:
        prereqs = sorted(dep_out[fid])
        deps = sorted(dep_in[fid])
        if len(prereqs) >= 3 and len(deps) >= 3:
            t4_candidates.append((-(len(prereqs) + len(deps)), fid, prereqs, deps))
    assert t4_candidates, f"[{repo}] No T4 hub candidate found"
    t4_candidates.sort()
    _, t4_hub, t4_prereqs, t4_deps = t4_candidates[0]

    # --- T5: Topological Order ---
    # Find f3 ->* f2 ->* f1 (so prerequisite order is [f1, f2, f3]), preferring non-adjacent hops
    t5_candidates: list[tuple[int, str, str, str]] = []
    for f3 in file_nodes:
        for f2, p32 in all_paths[f3].items():
            if f2 == f3:
                continue
            for f1, p21 in all_paths[f2].items():
                if f1 == f2 or f1 == f3:
                    continue
                non_adj = (1 if len(p32) >= 3 else 0) + (1 if len(p21) >= 3 else 0)
                t5_candidates.append((-non_adj, f1, f2, f3))
    assert t5_candidates, f"[{repo}] No T5 topological chain found"
    t5_candidates.sort()
    _, t5_f1, t5_f2, t5_f3 = t5_candidates[0]
    t5_presented = [t5_f2, t5_f3, t5_f1]

    # --- T6: Cross-Cutting Search ---
    keyword_candidates = {
        "fastapi": ["Response", "Param", "Exception", "Route", "Security", "Middleware"],
        "rich": ["Style", "Segment", "Render", "Box", "Color", "Table", "Tree"],
        "pytest": ["Fixture", "Hook", "Warning", "Marker", "Option", "Terminal", "Session"],
    }[repo]
    t6_selected: tuple[str, list[dict[str, str]]] | None = None
    part_of_out = graph._outgoing.get("part_of", {})
    for kw in keyword_candidates:
        if kw.lower() in "ast_sync":
            continue
        res = graph.search_nodes(query=kw, node_type="class", limit=1000)
        matched = res["matches"]
        if 5 <= len(matched) <= 15:
            # Verify every match is strictly in id or description (not hidden metadata)
            kw_low = kw.lower()
            if all(kw_low in m["id"].lower() or kw_low in m["description"].lower() for m in matched):
                pairs = []
                for m in sorted(matched, key=lambda x: x["id"]):
                    files = sorted(
                        t for t in part_of_out.get(m["id"], ()) if graph.get_node(t).type == NodeType.FILE
                    )
                    assert len(files) == 1, f"Expected 1 file for {m['id']}, got {files}"
                    pairs.append({"class_id": m["id"], "file_id": files[0]})
                t6_selected = (kw, pairs)
                break
    assert t6_selected is not None, f"[{repo}] No T6 keyword matched 5..15 classes"
    t6_kw, t6_matches = t6_selected

    tasks = [
        {
            "task_id": f"{repo}_T1",
            "repo": repo,
            "archetype": "T1",
            "archetype_name": "Blast Radius",
            "prompt": (
                f"Using ONLY the `kg-mcp` tools on the loaded `{repo}` knowledge graph, "
                f"list all `file` nodes directly or transitively impacted if `{t1_seed}` changes "
                f"(via `depends_on`, `calls`, `inherits_from`). Do not include `{t1_seed}` itself. "
                f'Return ONLY valid JSON matching `{{"affected_files": ["..."]}}`.'
            ),
            "ground_truth": {"seed": t1_seed, "affected_files": t1_affected},
            "schema": {
                "type": "object",
                "properties": {
                    "affected_files": {"type": "array", "items": {"type": "string"}}
                },
                "required": ["affected_files"],
                "additionalProperties": False,
            },
        },
        {
            "task_id": f"{repo}_T2",
            "repo": repo,
            "archetype": "T2",
            "archetype_name": "Inheritance Tree",
            "prompt": (
                f"Using ONLY the `kg-mcp` tools on the loaded `{repo}` knowledge graph, "
                f"list all `class` node IDs that inherit (directly or transitively) from `{t2_base}` "
                f"via `inherits_from` edges (note: in this graph edges point `subclass --[inherits_from]--> base_class`). "
                f"Do not include `{t2_base}` itself. "
                f'Return ONLY valid JSON matching `{{"subclasses": ["..."]}}`.'
            ),
            "ground_truth": {"base_class": t2_base, "subclasses": t2_subclasses},
            "schema": {
                "type": "object",
                "properties": {
                    "subclasses": {"type": "array", "items": {"type": "string"}}
                },
                "required": ["subclasses"],
                "additionalProperties": False,
            },
        },
        {
            "task_id": f"{repo}_T3",
            "repo": repo,
            "archetype": "T3",
            "archetype_name": "Dependency Chain",
            "prompt": (
                f"Using ONLY the `kg-mcp` tools on the loaded `{repo}` knowledge graph, "
                f"find a valid directed `depends_on` path from `{t3_src}` to `{t3_tgt}` "
                f"(where each consecutive step `u -> v` is a directed `u --[depends_on]--> v` edge), "
                f"or return `null` if `{t3_tgt}` is unreachable from `{t3_src}` via directed `depends_on` edges. "
                f'Return ONLY valid JSON matching `{{"path": ["{t3_src}", "...", "{t3_tgt}"]}}` or `{{"path": null}}`.'
            ),
            "ground_truth": {
                "source": t3_src,
                "target": t3_tgt,
                "reachable": t3_reachable,
                "shortest_path": t3_path,
            },
            "schema": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": ["array", "null"],
                        "items": {"type": "string"},
                    }
                },
                "required": ["path"],
                "additionalProperties": False,
            },
        },
        {
            "task_id": f"{repo}_T4",
            "repo": repo,
            "archetype": "T4",
            "archetype_name": "Hub Identification",
            "prompt": (
                f"Using ONLY the `kg-mcp` tools on the loaded `{repo}` knowledge graph, "
                f"for `{t4_hub}`, list all its direct `depends_on` prerequisites "
                f"(nodes `p` where `{t4_hub} --[depends_on]--> p`) and all its direct `depends_on` dependents "
                f"(nodes `d` where `d --[depends_on]--> {t4_hub}`). "
                f'Return ONLY valid JSON matching `{{"prerequisites": ["..."], "dependents": ["..."]}}`.'
            ),
            "ground_truth": {
                "target": t4_hub,
                "prerequisites": t4_prereqs,
                "dependents": t4_deps,
            },
            "schema": {
                "type": "object",
                "properties": {
                    "prerequisites": {"type": "array", "items": {"type": "string"}},
                    "dependents": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["prerequisites", "dependents"],
                "additionalProperties": False,
            },
        },
        {
            "task_id": f"{repo}_T5",
            "repo": repo,
            "archetype": "T5",
            "archetype_name": "Topological Order",
            "prompt": (
                f"Using ONLY the `kg-mcp` tools on the loaded `{repo}` knowledge graph, "
                f"given these three `file` nodes: `{t5_presented[0]}`, `{t5_presented[1]}`, and `{t5_presented[2]}`, "
                f"determine a valid bottom-up dependency order (prerequisites before dependents, i.e., if `A` directly or transitively "
                f"`depends_on` `B`, then `B` must appear before `A` in the list). "
                f'Return ONLY valid JSON matching `{{"order": ["...", "...", "..."]}}` containing exactly those 3 file IDs.'
            ),
            "ground_truth": {
                "nodes": t5_presented,
                "valid_order": [t5_f1, t5_f2, t5_f3],
                "constraints": [[t5_f1, t5_f2], [t5_f2, t5_f3], [t5_f1, t5_f3]],
            },
            "schema": {
                "type": "object",
                "properties": {
                    "order": {"type": "array", "items": {"type": "string"}}
                },
                "required": ["order"],
                "additionalProperties": False,
            },
        },
        {
            "task_id": f"{repo}_T6",
            "repo": repo,
            "archetype": "T6",
            "archetype_name": "Cross-Cutting Search",
            "prompt": (
                f"Using ONLY the `kg-mcp` tools on the loaded `{repo}` knowledge graph, "
                f"find ALL `class` nodes whose ID or description matches the case-insensitive substring `{t6_kw}`, "
                f"and report which `file` node each matched class belongs to (via its outgoing `part_of` edge). "
                f'Return ONLY valid JSON matching `{{"matches": [{{"class_id": "...", "file_id": "..."}}]}}`.'
            ),
            "ground_truth": {
                "keyword": t6_kw,
                "matches": t6_matches,
            },
            "schema": {
                "type": "object",
                "properties": {
                    "matches": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "class_id": {"type": "string"},
                                "file_id": {"type": "string"},
                            },
                            "required": ["class_id", "file_id"],
                            "additionalProperties": False,
                        },
                    }
                },
                "required": ["matches"],
                "additionalProperties": False,
            },
        },
    ]
    return tasks


def main() -> int:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    tier1_queries: list[dict[str, Any]] = []
    tier1_summary: dict[str, Any] = {}
    tier2_tasks: list[dict[str, Any]] = []

    for repo, info in manifest["repos"].items():
        graph = _load_frozen_graph(info["graph_path"])
        graph_files = {n.id for n in graph.list_nodes() if n.type == NodeType.FILE}
        repo_dir = REPOS_DIR / repo

        commits = _mine_cochange_commits(
            repo_dir=repo_dir,
            commit_sha=info["commit_sha"],
            source_scope=info["source_scope"],
            graph_files=graph_files,
        )
        repo_query_count = 0
        for c in commits:
            fset = c["files"]
            for seed in fset:
                tier1_queries.append(
                    {
                        "repo": repo,
                        "commit_sha": c["commit_sha"],
                        "commit_subject": c["commit_subject"],
                        "seed": seed,
                        "targets": sorted(f for f in fset if f != seed),
                    }
                )
                repo_query_count += 1

        tier1_summary[repo] = {
            "qualifying_commits": len(commits),
            "queries": repo_query_count,
        }
        print(f"[Tier 1] {repo}: {len(commits)} commits -> {repo_query_count} queries")

        repo_t2 = _select_tier2_tasks_for_repo(repo, graph)
        tier2_tasks.extend(repo_t2)
        for t in repo_t2:
            gt = t["ground_truth"]
            if t["archetype"] == "T1":
                detail = f"seed={gt['seed']} affected={len(gt['affected_files'])}"
            elif t["archetype"] == "T2":
                detail = f"base={gt['base_class']} subclasses={len(gt['subclasses'])}"
            elif t["archetype"] == "T3":
                detail = f"{gt['source']} -> {gt['target']} reachable={gt['reachable']} len={len(gt['shortest_path']) if gt['shortest_path'] else 0}"
            elif t["archetype"] == "T4":
                detail = f"hub={gt['target']} prereqs={len(gt['prerequisites'])} deps={len(gt['dependents'])}"
            elif t["archetype"] == "T5":
                detail = f"order={gt['valid_order']}"
            else:
                detail = f"kw={gt['keyword']} matches={len(gt['matches'])}"
            print(f"[Tier 2] {t['task_id']} ({t['archetype_name']}): {detail}")

    TIER1_DATASET_PATH.write_text(
        json.dumps(
            {
                "kg_mcp_version": "0.2.3",
                "summary": tier1_summary,
                "total_queries": len(tier1_queries),
                "queries": tier1_queries,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    TIER2_TASKS_PATH.write_text(
        json.dumps(
            {
                "kg_mcp_version": "0.2.3",
                "total_tasks": len(tier2_tasks),
                "tasks": tier2_tasks,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"\nSaved {TIER1_DATASET_PATH} and {TIER2_TASKS_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
