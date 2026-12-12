"""Shared-root short damped portfolio vs time-matched native restarts (msgsteiner, PCST full suite).

Per (instance, seed), all on one machine, every call cleaned (the completion step, <=5 passes) and verified:
  NF        native rho=1e-3, unrooted: the same call as the full suite's native_fast; it pays the only root selection
  D4 D3 D33 damping 0.5, rooted at NF's root, rho 1e-4, 1e-3, 3e-3, message seeds seed+1..seed+3
  N1 N2 ..  native rho=1e-3 (damping 0), rooted at NF's root, message seeds seed+1, seed+2, ...,
            until their summed time reaches the D4+D3+D33 time (the last run may overshoot; recorded)
Native slow (rho=1e-5) is not rerun: it is taken from the full-suite cluster records, with time scaled by the
NF cluster/local ratio. NF objectives are compared with the full suite's as a cross-machine determinism check.

Usage (from anywhere): python3 shared_root.py STEINER_DIR OUT_DIR [--workers 12] [--seeds 101 202]
"""
import argparse
import concurrent.futures
import gzip
import json
import os
import re
import sys
import time
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument('steiner')
p.add_argument('out')
p.add_argument('--workers', type=int, default=12)
p.add_argument('--seeds', type=int, nargs='+', default=[101, 202])
p.add_argument('--only', nargs='*', default=None, help='instance ids (smoke test)')
p.add_argument('--max-native', type=int, default=64)
args = p.parse_args()

STEINER = Path(args.steiner).resolve()
sys.path.insert(0, str(STEINER))
import full_convergence as fc  # noqa: E402  (the full-suite invoke: same command line, verification, parsing)
import hard_benchmarks as hard  # noqa: E402  (the completion step)

OUT = Path(args.out).resolve()
CALLS = OUT / 'calls'
RECORDS = OUT / 'instances'
LOGS = STEINER / 'logs' / 'shared_root'
for d in (CALLS, RECORDS, LOGS):
    d.mkdir(parents=True, exist_ok=True)
DAMPED = [(1e-4, 1), (1e-3, 2), (3e-3, 3)]


def save(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value))
    tmp.replace(path)


def call(g, rate, damping, seed, root, name):
    path = CALLS / f"{g['id']}__{name}.json"
    if path.exists():
        return json.loads(path.read_text())
    r = fc.invoke(g, rate, damping, seed, LOGS, f"{g['id']}__{name}", root=root)
    chosen = None
    if root is None:
        m = re.search(r'\.\.\. done\. root: (\d+)', (STEINER / r['stderr']).read_text())
        chosen = int(m[1]) if m else None
    ok = r['returncode'] == 0 and r['verification'] is not None
    out = {k: r[k] for k in ('rate', 'damping', 'seed', 'seconds', 'returncode', 'stopping', 'raw_objective', 'root')}
    out.update(name=name, given_root=root, chosen_root=chosen, status='ok' if ok else 'failed',
               objective=None, repair_seconds=0.0, tree=None)
    if ok:
        t0 = time.perf_counter()
        value, rr, tree = hard.cleanup(g, r['root'], r['tree'], passes=5)
        out.update(objective=value, repaired_root=rr, tree=tree, repair_seconds=time.perf_counter() - t0)
    out['total_seconds'] = out['seconds'] + out['repair_seconds']
    save(path, out)
    return out


def light(c):
    return {k: v for k, v in c.items() if k != 'tree'}


def evaluate(task):
    item, seed = task
    rec_path = RECORDS / f"{item['id']}__{seed}.json"
    if rec_path.exists():
        return json.loads(rec_path.read_text())
    with gzip.open(STEINER / 'full_suite' / item['path'], 'rt') as f:
        g = json.load(f)
    t0 = time.perf_counter()
    nf = call(g, 1e-3, 0, seed, None, f'seed{seed}__NF')
    rec = {'id': g['id'], 'family': g['family'], 'n': len(g['prizes']), 'm': len(g['edges']), 'seed': seed,
           'NF': light(nf), 'damped': [], 'native': []}
    root = nf['chosen_root'] if nf['chosen_root'] is not None else nf['root']
    if nf['status'] == 'ok' and root is not None:
        rec['shared_root'] = root
        for rate, j in DAMPED:
            rec['damped'].append(light(call(g, rate, .5, seed + j, root, f'seed{seed}__D{rate:g}')))
        budget = sum(c['total_seconds'] for c in rec['damped'])
        spent, j = 0.0, 1
        while spent < budget and j <= args.max_native:
            c = call(g, 1e-3, 0, seed + j, root, f'seed{seed}__N{j}')
            rec['native'].append(light(c))
            spent += c['total_seconds']
            j += 1
    rec['wall_seconds'] = time.perf_counter() - t0
    save(rec_path, rec)
    print(json.dumps({'id': g['id'], 'seed': seed, 'nf': nf['objective'],
                      'damped': min((c['objective'] for c in rec['damped'] if c['objective'] is not None), default=None),
                      'native': min((c['objective'] for c in rec['native'] if c['objective'] is not None), default=None),
                      'n_native': len(rec['native']), 'wall': round(rec['wall_seconds'], 1)}), flush=True)
    return rec


def main():
    m = json.loads((STEINER / 'full_suite/manifest.json').read_text())
    items = [r for r in m['instances'] if args.only is None or r['id'] in args.only]
    tasks = sorted(((r, s) for r in items for s in args.seeds), key=lambda t: (t[1], t[0]['m'], t[0]['id']))
    tasks = [t for t in tasks if not (RECORDS / f"{t[0]['id']}__{t[1]}.json").exists()]
    print('START tasks', len(tasks), 'workers', args.workers, flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        for fut in concurrent.futures.as_completed([pool.submit(evaluate, t) for t in tasks]):
            fut.result()
    print('DONE', flush=True)


if __name__ == '__main__':
    main()
