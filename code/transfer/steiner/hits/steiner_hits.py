"""PCST as an all-or-nothing task: does a strategy reach the target value, and within what time?

Target per instance = best objective ever seen for it (any run, any method, both seeds, after cleanup),
unless --targets gives a JSON {instance id: value} (for example proven optima).
Hit = objective <= target + 1e-7 |target|.

Run types (one solver call each, all cleaned with the completion step):
  NF   native rho=1e-3 unrooted (local rerun)          N    native rho=1e-3 rooted at the shared root
  D4 D3 D33  damped 0.5 rooted, rho 1e-4, 1e-3, 3e-3   NS   native rho=1e-5 unrooted (Dan, cluster)
  D5   damped 0.5 rho=1e-5 unrooted (Dan, cluster)
Cluster seconds are converted to local seconds by the median NF time ratio (instances with NF >= 2 s).

Strategies per instance-seed, success = some call hits the target:
  native_slow     NS alone (its own time = the budget B)
  dan_ours        DRR-BP's 4-run portfolio (D5 + damped 1e-4, 1e-3, 3e-3 unrooted)
  short_damped    NF + D4 + D3 + D33 (shared root)
  native_restart  NF + N1 + N2 + ... until the same time as short_damped
  at budget B:    the restart strategies continued up to B are estimated from per-call hit rates
Usage: python3 steiner_hits.py SHARED_ROOT_DIR DAN_INSTANCES DAN_OFFLINE_JSONL [--targets T.json]
"""
import argparse
import json
import math
import os
import statistics as st
from collections import defaultdict

ap = argparse.ArgumentParser()
ap.add_argument('shared')
ap.add_argument('dan')
ap.add_argument('offline')
ap.add_argument('--targets')
ap.add_argument('--dump-targets', help='write the targets used to this JSON file')
a = ap.parse_args()

ours = {}
for f in os.listdir(os.path.join(a.shared, 'instances')):
    r = json.load(open(os.path.join(a.shared, 'instances', f)))
    ours[(r['id'], r['seed'])] = r
dan = {}
for f in os.listdir(a.dan):
    r = json.load(open(os.path.join(a.dan, f)))
    dan[(r['id'], r['seed'])] = r
off = {(r['id'], r['seed']): r for r in map(json.loads, open(a.offline))}

ratios = [dan[k]['arms']['native_fast']['calls'][0]['seconds'] / r['NF']['seconds']
          for k, r in ours.items() if k in dan and not dan[k].get('filled') and r['NF']['seconds'] >= 2]
SPEED = st.median(ratios) if ratios else 1.0
print(f'cluster/local time ratio (median over {len(ratios)} NF calls >= 2 s): {SPEED:.2f}')


def calls_of(key):
    """List of (type, cleaned objective, local seconds) for every call of this instance-seed."""
    r, d, o = ours.get(key), dan.get(key), off.get(key)
    out = []
    if r:
        out.append(('NF', r['NF']['objective'], r['NF']['total_seconds']))
        for c, t in zip(r['damped'], ('D4', 'D3', 'D33')):
            out.append((t, c['objective'], c['total_seconds']))
        out += [('N', c['objective'], c['total_seconds']) for c in r['native']]
    if d and o:
        ns, od = o['arms']['native_slow']['calls'][0], o['arms']['ours']['calls']
        if ns:
            out.append(('NS', ns['dan'], ns['seconds'] / SPEED))
            out.append(('NSraw', ns['raw'], ns['seconds'] / SPEED))
        for j, t in enumerate(('D5', 'uD4', 'uD3', 'uD33')):
            if od[j]:
                out.append((t, od[j]['dan'], (od[j]['seconds'] + (od[j]['repair_seconds'] or 0)) / SPEED))
    return out


ids = sorted({k[0] for k in ours} & {k[0] for k in dan})
fam = {k[0]: r['family'] for k, r in ours.items()}
target = json.load(open(a.targets)) if a.targets else {}
for i in ids:
    if i not in target:
        vals = [v for s in (101, 202) for _, v, _ in calls_of((i, s)) if v is not None]
        target[i] = min(vals)
if a.dump_targets:
    json.dump({i: target[i] for i in ids}, open(a.dump_targets, 'w'), indent=0, sort_keys=True)


def hit(v, i):
    return v is not None and v <= target[i] + 1e-7 * abs(target[i])


def groups(i):
    """Families an instance is aggregated into: ALL, its own family, and the pooled hit-or-miss pair."""
    return ('ALL', fam[i]) + (('H+i640',) if fam[i] in ('H', 'i640') else ())


def gap(v, i):
    """Relative excess cost over the target, in percent."""
    return 100 * (v - target[i]) / abs(target[i]) if target[i] else 0.0


TYPES = ['NF', 'N', 'D4', 'D3', 'D33', 'NS', 'NSraw', 'D5']
miss_gap = defaultdict(lambda: defaultdict(list))  # fam -> arm -> excess cost (%) of runs that missed
time_ratio = defaultdict(list)  # fam -> portfolio time / native slow time, per instance-seed
per_type = defaultdict(lambda: defaultdict(lambda: [0, 0, []]))  # fam -> type -> [hits, calls, secs]
strat = defaultdict(lambda: defaultdict(list))  # fam -> strategy -> [success bools]
for i in ids:
    for s in (101, 202):
        key = (i, s)
        if key not in ours or key not in off:
            continue
        cs = calls_of(key)
        for F in groups(i):
            for t, v, sec in cs:
                if t in TYPES:
                    x = per_type[F][t]
                    x[0] += hit(v, i)
                    x[1] += 1
                    x[2].append(sec)
        by = defaultdict(list)
        for t, v, sec in cs:
            by[t].append((v, sec))
        if not by['NS']:
            continue
        B = by['NS'][0][1]
        res = {
            'native_slow (+cleanup)': hit(by['NS'][0][0], i),
            'native_slow raw': hit(by['NSraw'][0][0], i),
            'dan_ours (4 unrooted)': any(hit(v, i) for t in ('D5', 'uD4', 'uD3', 'uD33') for v, _ in by[t]),
            'D5 alone (damped, rho 1e-5)': any(hit(v, i) for v, _ in by['D5']),
            'short_damped (NF+D4+D3+D33)': any(hit(v, i) for t in ('NF', 'D4', 'D3', 'D33') for v, _ in by[t]),
            'native_restart (NF+N.., same time)': any(hit(v, i) for t in ('NF', 'N') for v, _ in by[t]),
        }
        # Native slow topped up with native short calls (NF, then N.. in order) until it has used the time
        # of DRR-BP's 4-run portfolio on this instance-seed: is the portfolio's edge only its extra time?
        T_ours = sum(sec for t in ('D5', 'uD4', 'uD3', 'uD33') for _, sec in by[t])
        spent, top = B, hit(by['NS'][0][0], i)
        for v, sec in by['NF'] + by['N']:
            if spent + sec > T_ours:
                break
            spent += sec
            top = top or hit(v, i)
        res['native_slow + short natives, = ours time'] = top
        # Continue each restart strategy up to budget B, using its observed per-call hit rate on this
        # instance-seed (independent restarts): P(hit) = 1 - (1-p)^(B / mean call time).
        for name, types in (('short_damped @ B (est.)', ('D4', 'D3', 'D33')), ('native_restart @ B (est.)', ('N',))):
            runs = [x for t in types for x in by[t]]
            if not runs:
                continue
            nf_v, nf_s = by['NF'][0]
            pr = sum(hit(v, i) for v, _ in runs) / len(runs)
            k = max(0.0, (B - nf_s) / st.mean(sec for _, sec in runs))
            res[name] = 1.0 if hit(nf_v, i) else 1 - (1 - pr) ** k
        ns_v = by['NS'][0][0]
        ours_v = min((v for t in ('D5', 'uD4', 'uD3', 'uD33') for v, _ in by[t] if v is not None), default=None)
        for F in groups(i):
            for name, v in res.items():
                strat[F][name].append(float(v))
            for arm, v in (('native_slow (+cleanup)', ns_v), ('dan_ours (4 unrooted)', ours_v)):
                if v is not None and not hit(v, i):
                    miss_gap[F][arm].append(gap(v, i))
            time_ratio[F].append(T_ours / B if B > 0 else float('nan'))

print('\nPer-call hit probability (fraction of calls reaching the target) and median call seconds (local)')
print('family  ' + ''.join(f'{t:>14s}' for t in TYPES))
for F in ['ALL'] + sorted(f for f in per_type if f != 'ALL'):
    row = per_type[F]
    print(f'{F:7s} ' + ''.join(
        f'{row[t][0] / row[t][1]:6.2f} {st.median(row[t][2]):6.1f}s' if row[t][1] else f'{"-":>14s}' for t in TYPES))

print('\nSuccess = reached the target (fraction of instance-seeds); B = native slow time on that instance')
fams = ['ALL'] + sorted(f for f in strat if f != 'ALL')
print(f'{"strategy":38s}' + ''.join(f'{F:>8s}' for F in fams))
print(f'{"(instance-seeds)":38s}' + ''.join(f'{len(strat[F]["native_slow (+cleanup)"]):8d}' for F in fams))
for nm in strat['ALL']:
    print(f'{nm:38s}' + ''.join(f'{st.mean(strat[F][nm]):8.2f}' if strat[F][nm] else f'{"-":>8s}' for F in fams))


def sign_test(w, l):
    """Exact two-sided binomial sign test on the discordant pairs."""
    n = w + l
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(w, l) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


print('\nPaired vs native_slow (+cleanup), same instance-seeds: only A hits / only native slow hits (sign test p)')
base = 'native_slow (+cleanup)'
for nm in ('D5 alone (damped, rho 1e-5)', 'dan_ours (4 unrooted)', 'native_slow + short natives, = ours time'):
    print(f'{nm:38s}' + ''.join(
        f'{"":2s}{w:3d}/{l:<3d}p={sign_test(w, l):.3f}' for F in fams
        for w, l in [(sum(x > y for x, y in zip(strat[F][nm], strat[F][base])),
                      sum(x < y for x, y in zip(strat[F][nm], strat[F][base])))]))
print(f'{"(columns)":38s}' + ''.join(f'{F:>18s}' for F in fams))
base = 'native_slow + short natives, = ours time'
w_l = [(sum(x > y for x, y in zip(strat[F]['dan_ours (4 unrooted)'], strat[F][base])),
        sum(x < y for x, y in zip(strat[F]['dan_ours (4 unrooted)'], strat[F][base]))) for F in fams]
print('\nPaired at EQUAL TIME, both cleaned: only dan_ours hits / only native slow + short natives hits')
print(f'{"dan_ours vs native, = time":38s}' + ''.join(f'{"":2s}{w:3d}/{l:<3d}p={sign_test(w, l):.3f}' for w, l in w_l))

print('\nRuns that MISS the target: how far off? median / 90th percentile excess cost (%), count of misses')
for nm in ('native_slow (+cleanup)', 'dan_ours (4 unrooted)'):
    cells = []
    for F in fams:
        g = sorted(miss_gap[F][nm])
        cells.append(f'{g[len(g) // 2]:.3f}/{g[int(.9 * (len(g) - 1))]:.3f} n={len(g)}' if g else '-')
    print(f'{nm:38s}' + ''.join(f'{c:>22s}' for c in cells))
print(f'{"(columns)":38s}' + ''.join(f'{F:>22s}' for F in fams))
print('\nPortfolio time / native slow time per instance-seed: median (quartiles)')
for F in fams:
    r = sorted(time_ratio[F])
    print(f'{F:8s} {r[len(r) // 2]:.2f} ({r[len(r) // 4]:.2f}-{r[3 * len(r) // 4]:.2f})')
