"""Offline re-analysis of the PCST full-suite trees (no solver runs).

For every instance/seed record and every saved solver call we take the RAW
msgsteiner tree and score it under three completions:
  raw    : as returned
  dan    : the completion step (induced MST + optimal subtree pruning, <=5 passes)
  strong : dan, then expand-and-prune local search (add neighbour vertices,
           re-MST, optimal prune; accept only improvements; repeat)
Arms: native_fast (1 call), native_slow (1 call), ours (best of 4 calls).
Every final tree is independently re-verified with the tree verifier.
Usage: python3 steiner_offline.py STEINER_DIR CLUSTER_RESULTS BUNDLE_INSTANCES OUT.jsonl [workers]
"""
import gzip
import json
import multiprocessing as mp
import os
import sys
import time

STEINER, RESULTS, INST, OUT = sys.argv[1:5]
WORKERS = int(sys.argv[5]) if len(sys.argv) > 5 else 12
sys.path.insert(0, STEINER)
import hard_benchmarks as hard  # noqa: E402  (the completion step)
import local_pilot as pilot  # noqa: E402  (the tree verifier)


class Graph:
    def __init__(self, g):
        self.g = g
        self.n = len(g['prizes'])
        self.prize = g['prizes']
        self.sorted_edges = sorted(g['edges'], key=lambda e: e[2])
        self.adj = [[] for _ in range(self.n)]
        for u, v, c in g['edges']:
            self.adj[u].append((v, c))
            self.adj[v].append((u, c))
        self.total_prize = sum(self.prize)

    def best_subtree(self, S):
        """MST forest of G[S], then the optimal connected subtree of that forest."""
        parent = {v: v for v in S}

        def find(v):
            while v != parent[v]:
                parent[v] = parent[parent[v]]
                v = parent[v]
            return v
        adj = {v: [] for v in S}
        for u, v, c in self.sorted_edges:
            if u in parent and v in parent:
                ru, rv = find(u), find(v)
                if ru != rv:
                    parent[ru] = rv
                    adj[u].append((v, c))
                    adj[v].append((u, c))
        seen, best = set(), None
        for s in S:
            if s in seen:
                continue
            order, par = [s], {s: None}
            seen.add(s)
            for u in order:
                for v, c in adj[u]:
                    if v not in par:
                        par[v] = u
                        seen.add(v)
                        order.append(v)
            gain = {}
            for u in reversed(order):
                gain[u] = self.prize[u] + sum(max(0.0, gain[v] - c) for v, c in adj[u] if par.get(v) == u)
            r = max(order, key=lambda v: gain[v])
            if best is None or gain[r] > best[0]:
                best = (gain[r], r, adj, par, gain)
        value, r, adj, par, gain = best
        keep, edges, queue = {r}, [], [r]
        for u in queue:
            for v, c in adj[u]:
                if par.get(v) == u and gain[v] > c:
                    keep.add(v)
                    edges.append((u, v))
                    queue.append(v)
        # the subtree hanging below r is optimal only for subtrees rooted at r;
        # take the parent direction too by re-rooting: gain[r] is max over all tops.
        return self.total_prize - value, r, keep, edges

    def strong(self, S, passes=20):
        obj, r, S, edges = self.best_subtree(S)
        for _ in range(passes):
            improved = False
            nbr1 = {v for u in S for v, _ in self.adj[u] if v not in S}
            cnt = {}
            for u in S:
                for v, _ in self.adj[u]:
                    if v not in S:
                        cnt[v] = cnt.get(v, 0) + 1
            nbr2 = {v for v, k in cnt.items() if k >= 2}
            for cand in (nbr2, nbr1):
                if not cand:
                    continue
                o2, r2, S2, e2 = self.best_subtree(S | cand)
                if o2 < obj - 1e-9:
                    obj, r, S, edges, improved = o2, r2, S2, e2, True
                    break
            if not improved:
                break
        return obj, r, edges


def tree_text(edges):
    return '\n'.join(f'{u} {v} 0 0' for u, v in edges)


def score_call(G, call):
    """Return raw/dan/strong objectives for one saved call (None if failed)."""
    if not call or call.get('status') != 'ok' or call.get('tree') is None:
        return None
    root, raw_tree = call['root'], call['tree']
    raw = pilot.verify(G.g, root, raw_tree, G.n)['objective']
    dan, droot, dtree = hard.cleanup(G.g, root, raw_tree, passes=5)
    sel = {droot} | {int(x) for line in dtree.splitlines() for x in line.split()[:2]}
    sobj, sroot, sedges = G.strong(sel)
    chk = pilot.verify(G.g, sroot, tree_text(sedges), G.n)
    assert chk['valid'] and abs(chk['objective'] - sobj) < 1e-6 * max(1, abs(sobj)), (chk, sobj)
    assert sobj <= dan + 1e-6 and dan <= raw + 1e-6
    saved = call.get('objective')
    return {'raw': raw, 'dan': dan, 'strong': sobj, 'saved_objective': saved,
            'seconds': call.get('seconds'), 'repair_seconds': call.get('repair_seconds')}


def work(path):
    rec = json.load(open(path))
    with gzip.open(os.path.join(INST, rec['id'] + '.json.gz'), 'rt') as f:
        g = json.load(f)
    G = Graph(g)
    t0 = time.perf_counter()
    out = {'id': rec['id'], 'family': rec['family'], 'seed': rec['seed'], 'n': rec['n'], 'arms': {}}
    for arm, a in rec['arms'].items():
        calls = [score_call(G, c) for c in a['calls']]
        out['arms'][arm] = {'dan_reported': a['objective'], 'calls': calls,
                            'seconds': a['seconds'], 'status': a['status']}
    out['analysis_seconds'] = time.perf_counter() - t0
    return out


def main():
    files = sorted(os.path.join(RESULTS, f) for f in os.listdir(RESULTS) if f.endswith('.json'))
    done = set()
    if os.path.exists(OUT):
        done = {(r['id'], r['seed']) for r in map(json.loads, open(OUT))}
    todo = [f for f in files if tuple(os.path.basename(f)[:-5].rsplit('__', 1)) not in
            {(i, str(s)) for i, s in done}]
    print('records', len(files), 'todo', len(todo), flush=True)
    with mp.Pool(WORKERS) as pool, open(OUT, 'a') as stream:
        for k, r in enumerate(pool.imap_unordered(work, todo, chunksize=1)):
            stream.write(json.dumps(r) + '\n')
            stream.flush()
            if k % 25 == 0:
                print(k, r['id'], r['seed'], round(r['analysis_seconds'], 1), flush=True)
    print('DONE', flush=True)


if __name__ == '__main__':
    main()
