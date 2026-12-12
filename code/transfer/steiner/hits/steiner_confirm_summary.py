"""Summary of the Steiner hit-the-target confirmation run (protocol: STEINER_CONFIRM_PROTOCOL.md).

Target per instance = best objective of any call on it in any of our runs: the exploratory targets
(steiner_hits.py --dump-targets), every call of the fresh run (its instance records), and every call in the full-suite cluster records.
Hit = objective <= target + 1e-7 |target|.
Arms per fresh instance-seed (all on one machine):
  NS raw, NS   published native rho=1e-5, unrooted, before / after completion
  DRR-BP       some one of the four damped unrooted runs (rho 1e-5, 1e-4, 1e-3, 3e-3) hits
  equal time   NS, then NF, N1, N2, .. added in order while the running total stays <= the DRR-BP time
Usage: python3 steiner_confirm_summary.py FRESH_DIR OFFLINE_JSONL DAN_INSTANCES EXPLORE_TARGETS
       [--write-targets OUT.json]
"""
import argparse
import json
import math
import statistics as st
from collections import defaultdict
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument('fresh')
ap.add_argument('offline')
ap.add_argument('dan')
ap.add_argument('explore_targets')
ap.add_argument('--write-targets')
a = ap.parse_args()

FRESH = Path(a.fresh)
recs = [json.loads(f.read_text()) for f in sorted((FRESH / 'instances').glob('*.json'))]
fam = {r['id']: r['family'] for r in recs}

explore = json.load(open(a.explore_targets))
target, source = dict(explore), {i: 'exploratory' for i in explore}


def lower(i, v, src):
    if v is not None and (i not in target or v < target[i]):
        target[i], source[i] = v, src


for f in Path(a.dan).glob('*.json'):
    r = json.loads(f.read_text())
    for arm in r['arms'].values():
        for c in arm.get('calls') or []:
            if c:
                lower(r['id'], c.get('objective'), 'full-suite record')
for r in recs:  # every fresh call is in its instance record
    for c in [r['NS'], r['NF']] + r['ours'] + r['native']:
        lower(r['id'], c['objective'], 'fresh ' + c['name'].split('__')[1])

explore_ns = defaultdict(dict)  # id -> exploratory seed -> NS objective after completion
for line in open(a.offline):
    o = json.loads(line)
    ns = o['arms']['native_slow']['calls'][0] if o['arms']['native_slow']['calls'] else None
    if ns and ns.get('dan') is not None:
        explore_ns[o['id']][o['seed']] = ns['dan']


def hit(v, i):
    return v is not None and v <= target[i] + 1e-7 * abs(target[i])


def gap(v, i):
    """Relative excess cost over the target, in percent."""
    return 100 * (v - target[i]) / abs(target[i]) if target[i] else 0.0


def sign_test(w, l):
    """Exact two-sided binomial sign test on the discordant pairs."""
    n = w + l
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(min(w, l) + 1)) / 2 ** n)


def best(cs):
    return min((c['objective'] for c in cs if c['objective'] is not None), default=None)


ARMS = ['NS raw', 'NS', 'DRR-BP', 'equal time']
rows = []
for r in recs:
    i = r['id']
    T = sum(c['total_seconds'] for c in r['ours'])
    B = r['NS']['total_seconds']
    spent, ctl, used = B, hit(r['NS']['objective'], i), 0
    for c in [r['NF']] + r['native']:
        if spent + c['total_seconds'] > T:
            break
        spent += c['total_seconds']
        ctl = ctl or hit(c['objective'], i)
        used += 1
    rows.append(dict(id=i, fam=r['family'], seed=r['seed'], B=B, T=T, used=used,
                     failed=sum(c['status'] != 'ok' for c in [r['NS'], r['NF']] + r['ours'] + r['native']),
                     ns_v=r['NS']['objective'], ours_v=best(r['ours']),
                     **{'NS raw': hit(r['NS']['raw_objective'], i), 'NS': hit(r['NS']['objective'], i),
                        'DRR-BP': any(hit(c['objective'], i) for c in r['ours']), 'equal time': ctl}))

GROUPS = {'H': ('H',), 'H2': ('H2',), 'H+H2': ('H', 'H2'), 'i640': ('i640',), 'All three': ('H', 'H2', 'i640')}
sel = {g: [x for x in rows if x['fam'] in fs] for g, fs in GROUPS.items()}

print(f'fresh instance-seeds: {len(rows)}; calls with status != ok: {sum(x["failed"] for x in rows)}')
moved = sorted(i for i in explore if target[i] < explore[i] - 1e-7 * abs(explore[i]))
print(f'exploratory targets lowered by more than the hit tolerance: {len(moved)}')
for i in moved:
    print(f'  {i:45s} {explore[i]:>12g} -> {target[i]:<12g} ({source[i]})')

print('\nReached the target (% of instance-seeds)')
print(f'{"group":10s}{"pairs":>6s}' + ''.join(f'{x:>12s}' for x in ARMS))
for g, xs in sel.items():
    print(f'{g:10s}{len(xs):6d}' + ''.join(f'{100 * st.mean(x[k] for x in xs):12.1f}' for k in ARMS))


def paired(xs, A, Bm):
    w = sum(x[A] and not x[Bm] for x in xs)
    l = sum(x[Bm] and not x[A] for x in xs)
    return f'{w:3d}/{l:<3d} p={sign_test(w, l):.4f}'


print('\nPaired, only DRR-BP hits / only the other arm hits (exact two-sided sign test)')
print(f'{"group":10s}' + ''.join(f'{"vs " + k:>22s}' for k in ('equal time', 'NS', 'NS raw')))
for g, xs in sel.items():
    print(f'{g:10s}' + ''.join(f'{paired(xs, "DRR-BP", k):>22s}' for k in ('equal time', 'NS', 'NS raw')))

print('\nTest 4 (descriptive): H and i640, split by whether NS (+completion) missed the target in an '
      'exploratory seed (101/202)')
split = defaultdict(list)
for x in rows:
    if x['fam'] in ('H', 'i640'):
        ex = explore_ns.get(x['id'], {})
        if len(ex) < 2:
            split['NS in <2 expl. seeds'].append(x)
        else:
            split['NS missed once+' if any(not hit(v, x['id']) for v in ex.values()) else 'NS hit both'].append(x)
for g, xs in split.items():
    ns, ours, ctl = (100 * st.mean(x[k] for x in xs) for k in ('NS', 'DRR-BP', 'equal time'))
    print(f'  {g:20s} pairs {len(xs):3d}  NS {ns:5.1f}  DRR-BP {ours:5.1f}  (diff {ours - ns:+5.1f})  '
          f'equal time {ctl:5.1f}  DRR-BP vs NS {paired(xs, "DRR-BP", "NS")}  '
          f'vs equal time {paired(xs, "DRR-BP", "equal time")}')

print('\nPost hoc (not in the protocol): All three, split by whether the DRR-BP time T is below the NS time B '
      '(then the control is NS alone)')
for g, xs in (('T < B', [x for x in sel['All three'] if x['T'] < x['B']]),
              ('T >= B', [x for x in sel['All three'] if x['T'] >= x['B']])):
    print(f'  {g:7s} pairs {len(xs):3d}  ' + '  '.join(f'{k} {100 * st.mean(x[k] for x in xs):5.1f}' for k in ARMS)
          + f'  DRR-BP vs equal time {paired(xs, "DRR-BP", "equal time")}')

print('\nMisses: median / 90th percentile excess cost over the target (%), count')
for g, xs in sel.items():
    cells = []
    for k, v in (('NS', 'ns_v'), ('DRR-BP', 'ours_v')):
        gs = sorted(gap(x[v], x['id']) for x in xs if x[v] is not None and not x[k])
        cells.append(f'{k} {gs[len(gs) // 2]:.3f}/{gs[int(.9 * (len(gs) - 1))]:.3f} n={len(gs)}' if gs else f'{k} -')
    print(f'{g:10s}  ' + '   '.join(cells))

print('\nTime per instance-seed (seconds): median NS time B, DRR-BP time T, T/B (quartiles), '
      'native calls in the control')
for g, xs in sel.items():
    rat = sorted(x['T'] / x['B'] for x in xs)
    print(f'{g:10s} B {st.median(x["B"] for x in xs):7.1f}  T {st.median(x["T"] for x in xs):7.1f}  '
          f'T/B {rat[len(rat) // 2]:.2f} ({rat[len(rat) // 4]:.2f}-{rat[3 * len(rat) // 4]:.2f})  '
          f'calls {st.median(x["used"] for x in xs):.0f}')

if a.write_targets:
    json.dump(target, open(a.write_targets, 'w'), indent=0, sort_keys=True)
