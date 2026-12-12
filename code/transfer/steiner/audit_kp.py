"""Validate the downloaded K/P PCST node/link benchmark files (no solver run)."""
import json
from pathlib import Path


def audit(path):
    section = None
    nodes, edges = {}, []
    for lineno, line in enumerate(path.read_text().splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line in {"node", "link", "ring"}:
            section = line
            continue
        values = line.split()
        if section == "node":
            node, x, y, prize = map(int, values)
            assert node not in nodes, (path, lineno, "duplicate vertex")
            assert prize >= 0
            nodes[node] = (x, y, prize)
        elif section == "link":
            edge_id, u, v, cost = map(int, values[:4])
            assert u != v and cost > 0
            edges.append((u, v, cost))
        else:
            raise ValueError((path, lineno, "unexpected data", line))
    assert nodes and edges
    assert all(u in nodes and v in nodes for u, v, _ in edges)
    assert len({tuple(sorted((u, v))) for u, v, _ in edges}) == len(edges)
    adjacency = {v: [] for v in nodes}
    for u, v, _ in edges:
        adjacency[u].append(v)
        adjacency[v].append(u)
    reached, queue = {next(iter(nodes))}, [next(iter(nodes))]
    for u in queue:
        for v in adjacency[u]:
            if v not in reached:
                reached.add(v)
                queue.append(v)
    return {"instance": path.name, "vertices": len(nodes), "edges": len(edges),
            "positive_prizes": sum(p > 0 for _, _, p in nodes.values()),
            "isolated_vertices": sum(not a for a in adjacency.values()),
            "connected": len(reached) == len(nodes)}


def main():
    root = Path(__file__).resolve().parent
    records = [audit(p) for p in sorted((root / "benchmarks" / "KP").iterdir()) if p.is_file()]
    print(json.dumps({"instances_validated": len(records),
                      "vertices_min": min(r["vertices"] for r in records),
                      "vertices_max": max(r["vertices"] for r in records),
                      "all_connected": all(r["connected"] for r in records)}, indent=2))
    for record in records:
        print(json.dumps(record))


if __name__ == "__main__":
    main()
