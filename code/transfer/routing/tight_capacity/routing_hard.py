"""Tight-capacity routing on certified-feasible instances: BP arm x decoding x repair (x polish).

Instances: routing_certify.py output with exact == 'feasible' (selected by --tau, --kinds).
BP arms (--arms NAME:K; attempt a uses numpy seed 100000 + 100 seed + a in every arm, as in the routing protocol):
  native100  authors' AMP-R as published: 100 BP steps, buffered messages (untouched code path)
  native25   the same with 25 steps
  damp25     exponential damping instead of the buffer, no reinforcement, 25 steps
  reinf25    unary reinforcement (rate cycles --rates), buffered messages, 25 steps
  ours25     first transfer: reinforcement + exponential damping, 25 steps
  published  native100 BP decoded only by AMP-R's own refinement: the authors' method exactly
(The first hard run used the names native = native100 and ours = ours25.)
Every BP run is decoded, from the same final messages, by each of --decodings (published: amp only):
  amp      AMP-R's own refinement (as published, including its LKH re-routing; 50-75 s per attempt at n=80)
  guided   BP-guided decoding: each customer claimed by several depots stays at the depot whose message
           prefers it most; unplaced customers are inserted most-confident-first at the cheapest feasible
           position of the depot BP prefers, then its next choice.  Customers with no room stay unplaced.
           No LKH re-routing.
  mc       the framework's decoding + repair: every customer goes to its most likely depot (argmax of the
           messages, smallest index on ties), on the vehicle BP routed it on there, else on that depot's
           vehicle with the most room, at the cheapest position; then the bounded min-conflicts repair of
           routing_common.min_conflicts (at most --sweeps sweeps, the routing instance of the coloring Repair).
Without 'amp' the run stops right after BP (the refinement is never entered).
Every decoded plan is verified raw, then after repair (amp, guided: the eject/reinsert repair of
routing_common.repair; mc: min-conflicts).
The cheapest repaired plan per (arm, decoding) gets the cost cleanup; with --polish it also gets the
guarded per-depot LKH re-routing of routing_common.polish followed by the same cleanup.

Run from the routing directory:
  python routing_hard.py INSTANCES.jsonl OUT.jsonl --tau 0.97 --arms native100:3 ours25:6 [--decodings guided]
"""
import argparse
import concurrent.futures
import copy
import json
import os
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

ARMS = {'published': (100, False, False), 'native100': (100, False, False), 'native25': (25, False, False),
        'damp25': (25, False, True), 'reinf25': (25, True, False),
        'ours25': (25, True, True)}                                  # name: (steps, reinforcement, damping)
FIXED_DECODING = {'published': ['amp']}

ap = argparse.ArgumentParser()
ap.add_argument('instances')
ap.add_argument('out')
ap.add_argument('--tau', type=float, nargs='+', required=True)
ap.add_argument('--kinds', type=int, nargs='+', default=[4, 5])
ap.add_argument('--arms', nargs='+', default=['native100:3', 'ours25:6'])
ap.add_argument('--decodings', nargs='+', choices=['amp', 'guided', 'mc'], default=['amp', 'guided'])
ap.add_argument('--rates', type=float, nargs='+', default=[0.03, 0.1, 0.3])
ap.add_argument('--sweeps', type=int, default=5)
ap.add_argument('--polish', action='store_true')
ap.add_argument('--workers', type=int, default=8)
ap.add_argument('--child', nargs=4, type=float, help=argparse.SUPPRESS)
args = ap.parse_args()
PLAN = [(name, int(k)) for name, k in (a.split(':') for a in args.arms)]
assert all(name in ARMS for name, _ in PLAN), f'arms must be in {list(ARMS)}'


class StopAfterBP(Exception):
    pass


def child(kind, n, seed, tau):
    sys.path.insert(0, os.getcwd())
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import numpy as np
    from transfer import instance, run, verify, fingerprint
    import functions.BP_util as bpu
    from Params import Results
    from route_cleanup import cleanup
    from routing_common import tighten, vehicles, route_cost, build, routes_of, repair, polish, min_conflicts

    p = instance(kind, n, seed)
    tighten(p, tau)
    dem = lambda c: p.q[p.depot_n + c]  # noqa: E731
    template = Results({}, {}, np.zeros(p.depot_n), {}, 'guided')

    # Capture every depot and, at the first refinement call, the final BP state (routes + messages).
    snap = {'depots': [], 'pre': None, 'ref_s': 0., 'decs': args.decodings}
    orig_init, orig_ref = bpu.BP_depot.__init__, bpu.BP_depot.refinement

    def init_hook(self, *a, **k):
        orig_init(self, *a, **k)
        snap['depots'].append(self)

    def ref_hook(self, boards):
        if snap['pre'] is None:
            snap['pre'] = {'routes': [copy.deepcopy(d.route_S) for d in snap['depots']],
                           'm0': np.array([[boards[j].msg[0, i] for j in range(len(boards))]
                                           for i in range(len(snap['depots']))])}
        if 'amp' not in snap['decs']:
            raise StopAfterBP
        t0 = time.perf_counter()
        orig_ref(self, boards)
        snap['ref_s'] += time.perf_counter() - t0

    bpu.BP_depot.__init__, bpu.BP_depot.refinement = init_hook, ref_hook

    def load(r):
        return sum(dem(c) for c in r)

    def decode_guided():
        pre = snap['pre']
        m0 = np.clip(pre['m0'], 1e-14, 1 - 1e-14)
        score = np.log1p(-m0) - np.log(m0)              # log-odds that depot d serves customer c
        claims = defaultdict(list)
        for d, rs in enumerate(pre['routes']):
            for r in rs:
                for c in r:
                    claims[c].append(d)
        routes, placed = {k: [] for k in vehicles(p)}, set()
        for d, rs in enumerate(pre['routes']):          # BP's own routes are capacity-feasible
            for v, r in enumerate(rs[:p.vehicle_n[d]]):
                for c in r:
                    if c not in placed and d == max(claims[c], key=lambda e: (score[e, c], -e)):
                        routes[d, v].append(c)
                        placed.add(c)
        left = []
        for c in sorted((c for c in range(p.customer_n) if c not in placed), key=lambda c: -score[:, c].max()):
            for d in map(int, np.argsort(-score[:, c], kind='stable')):
                best = None
                for v in range(p.vehicle_n[d]):
                    r = routes[d, v]
                    if load(r) + dem(c) > p.Q[d, v]:
                        continue
                    base = route_cost(p, (d, v), r)
                    for pos in range(len(r) + 1):
                        delta = route_cost(p, (d, v), r[:pos] + [c] + r[pos:]) - base
                        if best is None or delta < best[0]:
                            best = (delta, v, pos)
                if best:
                    routes[d, best[1]].insert(best[2], c)
                    break
            else:
                left.append(c)
        return build(p, routes, template), len(left)

    def decode_mc():
        """Most likely depot per customer; capacity is ignored here and left to the repair."""
        pre = snap['pre']
        m0 = np.clip(pre['m0'], 1e-14, 1 - 1e-14)
        home = np.argmax(np.log1p(-m0) - np.log(m0), axis=0)   # first maximum = smallest depot index
        routes, placed = {k: [] for k in vehicles(p)}, set()
        for d, rs in enumerate(pre['routes']):
            for v, r in enumerate(rs[:p.vehicle_n[d]]):
                for c in r:
                    if home[c] == d and c not in placed:
                        routes[d, v].append(c)
                        placed.add(c)
        for c in range(p.customer_n):
            if c in placed:
                continue
            d = int(home[c])
            v = max(range(p.vehicle_n[d]), key=lambda v: (p.Q[d, v] - load(routes[d, v]), -v))
            r = routes[d, v]
            base = route_cost(p, (d, v), r)
            pos = min(range(len(r) + 1), key=lambda i: route_cost(p, (d, v), r[:i] + [c] + r[i:]) - base)
            r.insert(pos, c)
        return routes

    def diagnose(res):
        if res is None:
            return {'missing': p.customer_n, 'overloaded': 0}
        rs = routes_of(p, res)
        return {'missing': p.customer_n - sum(map(len, rs.values())),
                'overloaded': sum(load(r) > p.Q[k] for k, r in rs.items())}

    def check(res):
        try:
            return verify(p, res) if res is not None else None
        except AssertionError:
            return None

    rec = {'kind': kind, 'n': n, 'seed': seed, 'tau': tau, 'sha': fingerprint(p), 'arms': {}}
    best = {}
    for arm, K in PLAN:
        steps, reinforce, damp = ARMS[arm]
        rows = []
        decs = FIXED_DECODING.get(arm, args.decodings)
        for a in range(K):
            snap.update(depots=[], pre=None, ref_s=0., decs=decs)
            rate = args.rates[a % len(args.rates)] if reinforce else 0.
            np.random.seed(100000 + 100 * seed + a)
            t0 = time.perf_counter()
            res, err = None, None
            try:
                res = run(p, steps, rate, damp)
            except StopAfterBP:
                pass
            except Exception as e:  # noqa: BLE001  (a crash is a failed attempt)
                err = repr(e)[:200]
            total = time.perf_counter() - t0
            row = {'attempt': a, 'rate': rate, 'bp_s': total - snap['ref_s'], 'error': err}
            plans = {}
            if 'amp' in decs:
                plans['amp'] = (res, snap['ref_s'], None, None)
            if 'guided' in decs and snap['pre'] is not None:
                t1 = time.perf_counter()
                g, left = decode_guided()
                plans['guided'] = (g, time.perf_counter() - t1, left, None)
            if 'mc' in decs and snap['pre'] is not None:
                t1 = time.perf_counter()
                routes0 = decode_mc()
                plans['mc'] = (build(p, routes0, template), time.perf_counter() - t1, None, routes0)
            for dec, (plan, dec_s, left, routes0) in plans.items():
                t2 = time.perf_counter()
                if dec == 'mc':
                    r2, V = min_conflicts(p, routes0, args.sweeps)
                    fixed = build(p, r2, template) if V == 0 else None
                else:
                    fixed = repair(p, plan) if plan is not None else None
                rep_s = time.perf_counter() - t2
                cost = check(fixed)
                row[dec] = {'raw': check(plan), 'decode_s': dec_s, 'repaired': cost, 'repair_s': rep_s,
                            'unplaced_by_decoder': left, **diagnose(plan)}
                if cost is not None and cost < best.get((arm, dec), (float('inf'),))[0]:
                    best[arm, dec] = (cost, fixed)
            rows.append(row)
        rec['arms'][arm] = rows
    rec['cleaned'] = {}
    for (arm, dec), (_, plan) in best.items():
        t0 = time.perf_counter()
        out = {'cost': check(cleanup(p, plan, 5)[0]), 'seconds': time.perf_counter() - t0}
        if args.polish:
            t0 = time.perf_counter()
            polished = build(p, polish(p, routes_of(p, plan)), template)
            out['polished_cost'] = check(cleanup(p, polished, 5)[0])
            out['polish_s'] = time.perf_counter() - t0
        rec['cleaned'][f'{arm}/{dec}'] = out
    return rec


def run_child(task):
    env = {**os.environ, 'MPLBACKEND': 'Agg', 'MPLCONFIGDIR': '/tmp/amp-r-mpl', 'OMP_NUM_THREADS': '1',
           'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'}
    cmd = [sys.executable, str(Path(__file__).resolve()), args.instances, args.out, '--tau', '0',
           '--arms', *args.arms, '--decodings', *args.decodings, '--rates', *map(str, args.rates),
           '--sweeps', str(args.sweeps),
           *(['--polish'] if args.polish else []), '--child', *map(str, task)]
    out = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=os.getcwd())
    line = [x for x in out.stdout.splitlines() if x.startswith('{')]
    if not line:
        return {'task': task, 'crash': out.stderr[-2000:]}
    return json.loads(line[-1])


def main():
    if args.child:
        kind, n, seed, tau = args.child
        print(json.dumps(child(int(kind), int(n), int(seed), tau)), flush=True)
        return
    done = set()
    if os.path.exists(args.out):
        done = {(r['kind'], r['n'], r['seed'], r['tau']) for r in map(json.loads, open(args.out)) if 'arms' in r}
    tasks = [(r['kind'], r['n'], r['seed'], r['tau']) for r in map(json.loads, open(args.instances))
             if r['exact'] == 'feasible' and r['tau'] in args.tau and r['kind'] in args.kinds]
    tasks = [t for t in tasks if t not in done]
    print('tasks', len(tasks), flush=True)
    with concurrent.futures.ThreadPoolExecutor(args.workers) as pool, open(args.out, 'a') as f:
        for rec in pool.map(run_child, tasks):
            f.write(json.dumps(rec) + '\n')
            f.flush()
            if 'arms' not in rec:
                print('CRASH', rec['task'], rec['crash'][-300:], flush=True)
                continue
            s = {f'{a}/{d}': (sum(r[d]['raw'] is not None for r in rs if d in r),
                              sum(r[d]['repaired'] is not None for r in rs if d in r))
                 for a, rs in rec['arms'].items() for d in ('amp', 'guided', 'mc') if any(d in r for r in rs)}
            print(rec['kind'], rec['n'], rec['seed'], rec['tau'], 'feasible raw/repaired', s, flush=True)
    print('DONE', flush=True)


if __name__ == '__main__':
    main()
