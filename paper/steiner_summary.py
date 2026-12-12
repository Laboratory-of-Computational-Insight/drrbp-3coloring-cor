"""Reproduce the manuscript's Steiner objective and damping tables.

Usage: python3 steiner_summary.py
Reads the records of the exploratory run (seeds 101, 202) from
../code/transfer/steiner/hits/results/explore_offline_filled.jsonl.gz, the output of
fill_missing.py (all 672 input-seed records; 15 completed from the run operator's report),
prints the LaTeX data rows and checks them against the saved table sources.
The records contain our measurements, not third-party solver source or data.
"""
from collections import defaultdict
import gzip
import json
from pathlib import Path
import statistics as st

ROOT = Path(__file__).resolve().parent
RECORDS = ROOT.parent/'code'/'transfer'/'steiner'/'hits'/'results'/'explore_offline_filled.jsonl.gz'
EXPECTED = {'K': 23, 'P': 11, 'C': 40, 'D': 40, 'E': 40, 'H': 14, 'i640': 100, 'RANDOM': 68}

by_id = defaultdict(list)
with gzip.open(RECORDS, 'rt') as f:
    for line in f:
        row = json.loads(line)
        by_id[row['id']].append(row)
pairs = list(by_id.values())
assert len(pairs) == sum(EXPECTED.values()) and all(len(p) == 2 for p in pairs)


def comparison(rs, baseline, raw=False):
    wins = ties = losses = 0
    changes, speeds = [], []
    for pair in rs:
        if raw:  # first damped run, before tree completion
            a = st.mean(r['arms']['ours']['calls'][0]['raw'] for r in pair)
            at = st.mean(r['arms']['ours']['calls'][0]['seconds'] for r in pair)
        else:
            a = st.mean(r['arms']['ours']['dan_reported'] for r in pair)
            at = st.mean(r['arms']['ours']['seconds'] for r in pair)
        b = st.mean(r['arms'][baseline]['dan_reported'] for r in pair)
        bt = st.mean(r['arms'][baseline]['seconds'] for r in pair)
        if abs(a - b) <= 1e-7*max(1, abs(b)):
            ties += 1
        elif a < b:
            wins += 1
        else:
            losses += 1
        changes.append(100*(b - a)/max(abs(b), 1e-9))
        speeds.append(bt/at)
    return (wins, ties, losses), st.mean(changes), st.median(speeds)


quality = []
for family in [*EXPECTED, 'All']:
    rs = [p for p in pairs if family == 'All' or p[0]['family'] == family]
    fast, df, _ = comparison(rs, 'native_fast')
    slow, ds, _ = comparison(rs, 'native_slow')
    quality.append(f"{family} & {len(rs)} & {'/'.join(map(str, fast))} & {df:+.3f} "
                   f"& {'/'.join(map(str, slow))} & {ds:+.3f} \\\\")
# Damping table: timing comparison, so only input-seeds measured on the cluster.
measured = [p for p in pairs if not any(r.get('filled') for r in p)]
speed = []
for parameter in ('1.2', '1.5', '2', '3', '2,3'):
    values = parameter.split(',')
    rs = [p for p in measured if p[0]['family'] == 'RANDOM'
          and any(p[0]['id'].endswith('Graph.' + v + '.stp') for v in values)]
    wtl, _, raw_speed = comparison(rs, 'native_slow', raw=True)
    _, _, full_speed = comparison(rs, 'native_slow')
    if parameter == '2,3':
        assert len(rs) == 34
        assert all(r['arms']['ours']['calls'][0]['raw'] == r['arms']['native_slow']['calls'][0]['raw']
                   for pair in rs for r in pair)
    label = r'$\{2,3\}$' if parameter == '2,3' else '$' + parameter + '$'
    speed.append(f"{label} & {len(rs)} & {'/'.join(map(str, wtl))} & {raw_speed:.2f} & {full_speed:.2f} \\\\")
for name, rows in [('tab_steiner_quality.tex', quality), ('tab_steiner_speed.tex', speed)]:
    print('\n' + name)
    source = (ROOT/name).read_text()
    for line in rows:
        print(line)
        assert line in source, 'Saved table differs: ' + line
print('Both saved tables match the records.')
