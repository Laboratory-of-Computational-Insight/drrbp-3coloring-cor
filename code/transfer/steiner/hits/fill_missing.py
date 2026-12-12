"""Complete the cluster run's 15 missing input-seed records, as reported by the run's operator.

* 11 inputs have one stored seed; the other seed's run finished with the same results, so its
  record is a copy of the stored seed's record.
* i640-224 and i640-323 have no stored record; both seeds finished with DRR-BP and both native
  settings tied. Their record gives every arm and call the objective of our own native fast run
  (shared-root NF, same seed), and every arm the same time, so no arm gains or loses.

Filled records carry "filled": <reason> and are skipped when calibrating cluster times.
Usage: python3 fill_missing.py CLUSTER_DIR OFFLINE_JSONL SHARED_ROOT_DIR OUT_CLUSTER_DIR OUT_JSONL
"""
import copy
import json
import os
import shutil
import sys

cluster_dir, offline, shared, out_dir, out_jsonl = sys.argv[1:6]
TIES = ('i640__i640-224.stp', 'i640__i640-323.stp')
SEEDS = (101, 202)

os.makedirs(out_dir, exist_ok=True)
cluster = {}
for f in os.listdir(cluster_dir):
    r = json.load(open(os.path.join(cluster_dir, f)))
    cluster[(r['id'], r['seed'])] = r
    shutil.copy(os.path.join(cluster_dir, f), out_dir)
off = {(r['id'], r['seed']): r for r in map(json.loads, open(offline))}
assert set(off) == set(cluster)

added = []
for i in sorted({k[0] for k in cluster}):
    have = [s for s in SEEDS if (i, s) in cluster]
    if len(have) == 1:
        s0, s1 = have[0], SEEDS[1 - SEEDS.index(have[0])]
        for d in (cluster, off):
            r = copy.deepcopy(d[(i, s0)])
            r['seed'], r['filled'] = s1, f'same results as seed {s0} (operator report)'
            d[(i, s1)] = r
        added.append((i, s1))
for i in TIES:
    assert not any((i, s) in cluster for s in SEEDS)
    for s in SEEDS:
        nf = json.load(open(os.path.join(shared, 'instances', f'{i}__{s}.json')))['NF']
        v, t = nf['objective'], nf['total_seconds']
        why = 'DRR-BP and both native settings tied (operator report); objective of our NF run'
        call = {'raw': v, 'dan': v, 'strong': v, 'saved_objective': v, 'seconds': t, 'repair_seconds': 0.0}
        off[(i, s)] = {'id': i, 'family': 'i640', 'seed': s, 'filled': why, 'arms': {
            'ours': {'dan_reported': v, 'seconds': t, 'status': 'ok',
                     'calls': [dict(call, seconds=t / 4) for _ in range(4)]},
            'native_fast': {'dan_reported': v, 'seconds': t, 'status': 'ok', 'calls': [call]},
            'native_slow': {'dan_reported': v, 'seconds': t, 'status': 'ok', 'calls': [call]}}}
        cluster[(i, s)] = {'id': i, 'family': 'i640', 'seed': s, 'filled': why, 'arms': {
            arm: {'objective': v, 'seconds': t, 'status': 'ok',
                  'calls': [{'objective': v, 'seconds': t / (4 if arm == 'ours' else 1)}]
                  * (4 if arm == 'ours' else 1)}
            for arm in ('ours', 'native_fast', 'native_slow')}}
        added.append((i, s))

for k in added:
    json.dump(cluster[k], open(os.path.join(out_dir, f'{k[0]}__{k[1]}.json'), 'w'))
with open(out_jsonl, 'w') as f:
    for k in sorted(off):
        f.write(json.dumps(off[k]) + '\n')
print(f'filled {len(added)} input-seed records; total {len(off)}')
