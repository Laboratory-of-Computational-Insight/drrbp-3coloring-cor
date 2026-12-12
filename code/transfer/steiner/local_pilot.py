"""Small native MSGSTEINER CPU pilot: exact tiny checks and equal-update portfolios.

Original C++ sources are unchanged. Comparisons are conditional on a shared,
native-selected root and a shared depth cap; no claim of unrooted optimality.
"""
import argparse
import concurrent.futures
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import random
import re
import statistics
import subprocess
import time

ROOT = Path(__file__).resolve().parent
EXE = ROOT / 'build/msgsteiner-native'
OUT = ROOT / 'results'
RATES = [1e-4, 3e-4, 1e-3, 3e-3]
TOTAL_UPDATES = 1000
DEPTH = 30


def payload(graph, root=None):
    records = [f'W {v} {p:.12g}' for v, p in enumerate(graph['prizes'])]
    records += [f'E {u} {v} {c:.12g}' for u, v, c in graph['edges']]
    if root is not None:
        records.append(f'R {root}')
    return '\n'.join(records) + '\n'


def verify(graph, root, output, depth):
    n = len(graph['prizes'])
    selected, edges = {root}, []
    lookup = {(min(u, v), max(u, v)): c for u, v, c in graph['edges']}
    for line in output.splitlines():
        fields = line.split()
        if not fields:
            continue
        assert len(fields) == 4, line
        u, v = map(int, fields[:2])
        key = (min(u, v), max(u, v))
        assert key in lookup and 0 <= u < n and 0 <= v < n
        edges.append(key)
        selected.update((u, v))
    assert len(set(edges)) == len(edges), 'duplicate/cyclic two-way edge'
    adjacency = {v: [] for v in selected}
    for u, v in edges:
        adjacency[u].append(v)
        adjacency[v].append(u)
    distance, queue = {root: 0}, [root]
    for u in queue:
        for v in adjacency[u]:
            if v not in distance:
                distance[v] = distance[u] + 1
                queue.append(v)
    assert set(distance) == selected, 'disconnected decode'
    assert len(edges) == len(selected) - 1, 'non-tree decode'
    objective = sum(lookup[e] for e in edges)
    objective += sum(p for v, p in enumerate(graph['prizes']) if v not in selected)
    return {'objective': objective if max(distance.values()) <= depth else None,
            'structural_pcst_objective': objective,
            'valid': max(distance.values()) <= depth,
            'reason': None if max(distance.values()) <= depth else 'depth violation',
            'selected_vertices': len(selected), 'selected_edges': len(edges),
            'max_depth': max(distance.values())}


def run(graph, root, rate, cap, seed, depth=DEPTH, force_cap=True):
    command = [str(EXE), '-j', '1', '-s', '123', '-z', str(seed), '-d', str(depth),
               '-t', str(cap), '-g', str(rate), '-r', '0', '-o']
    if force_cap:
        command += ['-y', str(cap + 1), '-e', '-1']
    started = time.perf_counter()
    result = subprocess.run(command, input=payload(graph, root), capture_output=True,
                            text=True, timeout=45,
                            env={**os.environ, 'OMP_NUM_THREADS': '1'})
    seconds = time.perf_counter() - started
    if result.returncode:
        raise RuntimeError(result.stderr[-2000:])
    if root is None:
        match = re.search(r'\.\.\. done\. root: (\d+)', result.stderr)
        assert match, result.stderr[-2000:]
        root = int(match[1])
    try:
        checked = verify(graph, root, result.stdout, depth)
    except AssertionError as error:
        checked = {'objective': None, 'valid': False, 'reason': str(error)}
    return {**checked, 'root': root, 'rate': rate, 'cap': cap, 'seed': seed,
            'seconds': seconds, 'stdout': result.stdout, 'stderr': result.stderr}


def exact_rooted(graph, root):
    """Exhaustive vertex subsets + MST, sufficient when depth >= n-1."""
    n = len(graph['prizes'])
    best = math.inf
    others = [v for v in range(n) if v != root]
    for mask in range(1 << len(others)):
        selected = {root} | {v for j, v in enumerate(others) if mask & (1 << j)}
        parent = {v: v for v in selected}
        def find(v):
            while parent[v] != v:
                parent[v] = parent[parent[v]]
                v = parent[v]
            return v
        cost, count = 0, 0
        for u, v, c in sorted(graph['edges'], key=lambda e: e[2]):
            if u in selected and v in selected and find(u) != find(v):
                parent[find(u)] = find(v)
                cost += c
                count += 1
        if count == len(selected) - 1:
            best = min(best, cost + sum(p for v, p in enumerate(graph['prizes']) if v not in selected))
    return best


def synthetic(index, split, tiny=False):
    seed = (800000 if split == 'development' else 900000) + index
    rng = random.Random(seed)
    n = (5 + index % 4) if tiny else (100, 400, 1000)[index % 3]
    if tiny:
        edges = [(v, v + 1, rng.randint(1, 8)) for v in range(n - 1)]
        if index >= 8:
            edges += [(u, v, rng.randint(1, 8)) for u, v in itertools.combinations(range(n), 2)
                      if v != u + 1 and rng.random() < 0.35]
        prizes = [rng.randint(0, 12) for _ in range(n)]
    else:
        lam = (1.2, 2.0, 3.0)[(index // 3) % 3]
        edges = [(u, v, rng.choice((1, 2, 4))) for u, v in itertools.combinations(range(n), 2)
                 if rng.random() < 8 / (n - 1)]
        prizes = [lam * rng.random() for _ in range(n)]
    return {'id': f'{split}-{index}', 'split': split, 'family': 'synthetic',
            'seed': seed, 'prizes': prizes, 'edges': edges}


def public_graph(path, split):
    state, prizes, edges = None, {}, []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        if line in ('node', 'link', 'ring'):
            state = line
            continue
        fields = line.split()
        if state == 'node':
            prizes[int(fields[0]) - 1] = float(fields[3])
        elif state == 'link':
            edges.append((int(fields[1]) - 1, int(fields[2]) - 1, float(fields[3])))
        else:
            raise ValueError(line)
    return {'id': path.name, 'split': split, 'family': 'KP',
            'prizes': [prizes[v] for v in range(len(prizes))], 'edges': edges}


def instance_seed(graph):
    return int(hashlib.sha256(graph['id'].encode()).hexdigest()[:7], 16)


def smoke():
    records = []
    for i in range(16):
        graph = synthetic(i, 'development', tiny=True)
        optimum = exact_rooted(graph, 0)
        result = run(graph, 0, 1e-3, 500, i + 1, depth=len(graph['prizes']))
        assert result['valid'] and result['objective'] >= optimum - 1e-7
        record = {'id': graph['id'], 'kind': 'tree' if i < 8 else 'loopy',
                  'optimum': optimum, 'objective': result['objective'],
                  'optimal': abs(result['objective'] - optimum) < 1e-7}
        records.append(record)
        print(json.dumps(record), flush=True)
    assert all(r['optimal'] for r in records if r['kind'] == 'tree')
    (OUT / 'smoke.json').write_text(json.dumps(records, indent=2))


def load_graphs(split):
    count = 20 if split == 'development' else 40
    graphs = [synthetic(i, split) for i in range(count)]
    files = sorted((ROOT / 'benchmarks/KP').iterdir(),
                   key=lambda p: hashlib.sha256(('split1:' + p.name).encode()).hexdigest())
    chosen = files[:8] if split == 'development' else files[8:]
    graphs += [public_graph(p, split) for p in chosen]
    return graphs


def prepare(graph):
    path = OUT / 'instances' / (graph['id'] + '.json')
    if path.exists():
        return json.loads(path.read_text())
    root_trial = run(graph, None, 1e-3, 250, instance_seed(graph), force_cap=False)
    graph['root'] = root_trial['root']
    graph['root_setup_seconds'] = root_trial['seconds']
    path.write_text(json.dumps(graph))
    return graph


def evaluate_graph(graph, arms):
    graph = prepare(graph)
    result = {'id': graph['id'], 'split': graph['split'], 'family': graph['family'],
              'n': len(graph['prizes']), 'm': len(graph['edges']), 'root': graph['root'],
              'depth': DEPTH, 'root_setup_seconds': graph['root_setup_seconds'], 'arms': {}}
    for name, rates in arms.items():
        runs = [run(graph, graph['root'], rate, TOTAL_UPDATES // len(rates),
                    instance_seed(graph) + j, force_cap=name != 'native_early_stop')
                for j, rate in enumerate(rates)]
        valid = [r for r in runs if r['valid']]
        result['arms'][name] = {'objective': min((r['objective'] for r in valid), default=None),
                               'valid': bool(valid), 'valid_attempts': len(valid),
                               'seconds': sum(r['seconds'] for r in runs),
                               'updates': sum(r['cap'] for r in runs), 'runs': runs}
        result['arms'][name]['budget_is_cap_only'] = name == 'native_early_stop'
    return result


def campaign(split, workers):
    filename = OUT / (split + '.jsonl')
    done = set()
    if filename.exists():
        done = {json.loads(line)['id'] for line in filename.read_text().splitlines() if line.strip()}
    if split == 'development':
        arms = {f'rate-{rate}': [rate] for rate in RATES}
    else:
        choice = json.loads((OUT / 'selected-rate.json').read_text())['rate']
        arms = {'native_early_stop': [choice], 'one_long': [choice], 'four_same_rate': [choice] * 4,
                'four_rate_portfolio': RATES}
    graphs = [g for g in load_graphs(split) if g['id'] not in done]
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor, filename.open('a') as stream:
        futures = {executor.submit(evaluate_graph, g, arms): g for g in graphs}
        for future in concurrent.futures.as_completed(futures):
            record = future.result()
            stream.write(json.dumps(record) + '\n')
            stream.flush()
            print(split, record['id'], 'complete', flush=True)
    if split == 'development':
        records = [json.loads(line) for line in filename.read_text().splitlines() if line.strip()]
        # Mean relative excess above the best DEVELOPMENT arm on each instance.
        scores, failures = {}, {}
        for rate in RATES:
            differences = []
            failures[rate] = 0
            for r in records:
                objective = r['arms'][f'rate-{rate}']['objective']
                if objective is None:
                    failures[rate] += 1
                    continue
                best_cost = min(a['objective'] for a in r['arms'].values() if a['objective'] is not None)
                differences.append((objective - best_cost) / max(1e-9, best_cost))
            scores[rate] = statistics.mean(differences) if differences else 1e9
        best = min(RATES, key=lambda rate: (failures[rate], scores[rate], rate))
        (OUT / 'selected-rate.json').write_text(json.dumps({'rate': best, 'scores': scores,
                                                           'failures': failures,
                                                           'development_instances': len(records)}, indent=2))
        print('selected', best, scores, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=['smoke', 'development', 'heldout'])
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    (OUT / 'instances').mkdir(exist_ok=True)
    if args.phase == 'smoke':
        smoke()
    else:
        campaign(args.phase, args.workers)


if __name__ == '__main__':
    main()
