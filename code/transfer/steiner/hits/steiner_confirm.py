"""Fresh-seed / held-out confirmation of the Steiner hit-the-target result (see STEINER_CONFIRM_PROTOCOL.md).

Per (instance, seed s), on one machine, every call completed with the completion step (<=5 passes) and verified:
  NS            native rho=1e-5, unrooted, seed s                       (published, own settings)
  U1e-05..U0.003 damping 0.5, unrooted, rho 1e-5/1e-4/1e-3/3e-3, seeds s..s+3   (full portfolio)
  NF, N1, N2 .. native rho=1e-3: NF unrooted seed s, then N_j rooted at NF's root, seeds s+j,
                while NS time + their time < portfolio time            (equal-time native control)
NS and the portfolio run in a seeded random order. Tasks run longest-expected first.

Usage: python3 steiner_confirm.py STEINER_DIR OUT_DIR --suite DIR:FAM[,FAM] [--suite ...] --seeds 303 404
       [--workers 14] [--hist DAN_INSTANCES_DIR] [--only ID ...]
"""
import argparse
import concurrent.futures
import gzip
import json
import os
import random
import re
import sys
import time
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument('steiner')
p.add_argument('out')
p.add_argument('--suite', action='append', required=True, help='SUITE_DIR:FAMILY[,FAMILY]')
p.add_argument('--seeds', type=int, nargs='+', required=True)
p.add_argument('--workers', type=int, default=14)
p.add_argument('--hist', help="the full-suite cluster instance records, for longest-first ordering")
p.add_argument('--only', nargs='*', default=None)
p.add_argument('--max-native', type=int, default=64)
args = p.parse_args()

STEINER = Path(args.steiner).resolve()
sys.path.insert(0, str(STEINER))
import full_convergence as fc  # noqa: E402  (the full-suite invoke: command line, verification, parsing)
import hard_benchmarks as hard  # noqa: E402  (the completion step)

OUT = Path(args.out).resolve()
CALLS, RECORDS = OUT / 'calls', OUT / 'instances'
LOGS = STEINER / 'logs' / ('confirm_' + OUT.name)   # invoke() reports log paths relative to STEINER
for d in (CALLS, RECORDS, LOGS):
    d.mkdir(parents=True, exist_ok=True)
RATES = [1e-5, 1e-4, 1e-3, 3e-3]


def save(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value))
    tmp.replace(path)


def call(g, rate, damping, seed, root, name):
    path = CALLS / f"{g['id']}__{name}.json"
    if path.exists():
        return json.loads(path.read_text())
    label = f"{g['id']}__{name}"
    r = fc.invoke(g, rate, damping, seed, LOGS, label, root=root)
    chosen = None
    if root is None:
        m = re.search(r'\.\.\. done\. root: (\d+)', (STEINER / r['stderr']).read_text())
        chosen = int(m[1]) if m else None
    for k in ('stdout', 'stderr'):
        (STEINER / r[k]).unlink(missing_ok=True)   # raw solver output is large; the record keeps what is scored
    ok = r['returncode'] == 0 and r['verification'] is not None
    out = {k: r[k] for k in ('rate', 'damping', 'seed', 'seconds', 'returncode', 'stopping', 'trace', 'raw_objective', 'root')}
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
    return {k: v for k, v in c.items() if k not in ('tree', 'trace')}


def evaluate(task):
    item, seed = task
    rec_path = RECORDS / f"{item['id']}__{seed}.json"
    if rec_path.exists():
        return
    with gzip.open(item['suite'] / item['path'], 'rt') as f:
        g = json.load(f)
    t0 = time.perf_counter()
    rec = {'id': g['id'], 'family': item['family'], 'n': len(g['prizes']), 'm': len(g['edges']), 'seed': seed}
    order = ['NS', 'OURS']
    random.Random(seed + sum(map(ord, g['id']))).shuffle(order)
    for arm in order:
        if arm == 'NS':
            rec['NS'] = light(call(g, 1e-5, 0, seed, None, f'seed{seed}__NS'))
        else:
            rec['ours'] = [light(call(g, r, .5, seed + j, None, f'seed{seed}__U{r:g}')) for j, r in enumerate(RATES)]
    rec['order'] = order
    B = rec['NS']['total_seconds']
    T = sum(c['total_seconds'] for c in rec['ours'])
    nf = call(g, 1e-3, 0, seed, None, f'seed{seed}__NF')
    rec['NF'], rec['native'] = light(nf), []
    root = nf['chosen_root'] if nf['chosen_root'] is not None else nf['root']
    spent, j = B + nf['total_seconds'], 1
    while spent < T and root is not None and j <= args.max_native:
        c = call(g, 1e-3, 0, seed + j, root, f'seed{seed}__N{j}')
        rec['native'].append(light(c))
        spent += c['total_seconds']
        j += 1
    rec['wall_seconds'] = time.perf_counter() - t0
    save(rec_path, rec)
    best = lambda cs: min((c['objective'] for c in cs if c['objective'] is not None), default=None)  # noqa: E731
    print(json.dumps({'id': g['id'], 'seed': seed, 'NS': rec['NS']['objective'], 'ours': best(rec['ours']),
                      'native': best([rec['NF']] + rec['native']), 'B': round(B, 1), 'T': round(T, 1),
                      'n_native': len(rec['native']), 'wall': round(rec['wall_seconds'], 1)}), flush=True)


def expected_seconds(hist):
    """Mean local NS + portfolio time per instance id from the full-suite records (cluster time / 2.11)."""
    est = {}
    if not hist:
        return est
    for f in Path(hist).glob('*.json'):
        r = json.loads(f.read_text())
        t = (r['arms']['native_slow']['seconds'] + r['arms']['ours']['seconds']) / 2.11
        est.setdefault(r['id'], []).append(t)
    return {k: sum(v) / len(v) for k, v in est.items()}


def main():
    items = []
    for spec in args.suite:
        d, fams = spec.rsplit(':', 1)
        m = json.loads((Path(d) / 'manifest.json').read_text())
        items += [dict(r, suite=Path(d).resolve()) for r in m['instances'] if r['family'] in fams.split(',')]
    if args.only is not None:
        items = [r for r in items if r['id'] in args.only]
    est = expected_seconds(args.hist)
    # H2 members have no history; use their H namesake (hc12u2.stp -> hc12u.stp)
    guess = lambda r: est.get(r['id'], est.get(re.sub(r'^H2__(.*)2\.stp$', r'H__\1.stp', r['id']), r['m'] / 10))  # noqa: E731
    tasks = sorted(((r, s) for r in items for s in args.seeds), key=lambda t: -guess(t[0]))
    tasks = [t for t in tasks if not (RECORDS / f"{t[0]['id']}__{t[1]}.json").exists()]
    print('START tasks', len(tasks), 'workers', args.workers, 'expected cpu-hours',
          round(sum(guess(r) * 1.5 for r, _ in tasks) / 3600, 1), flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        for fut in concurrent.futures.as_completed([pool.submit(evaluate, t) for t in tasks]):
            fut.result()
    print('DONE', flush=True)


if __name__ == '__main__':
    main()
