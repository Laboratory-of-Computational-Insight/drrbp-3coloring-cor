"""Export tightened AMP-R instances (demands, vehicle capacities, FFD result) for exact certification.

Run from the routing directory (AMP-R venv):
  python routing_hard_instances.py OUT.jsonl --kinds 4 5 --n 80 --seeds 60 80 --tau 0.95 0.97 0.99
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from transfer import instance, fingerprint  # noqa: E402
from routing_common import tighten, ffd, demands, vehicles  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('out')
ap.add_argument('--kinds', type=int, nargs='+', default=[4, 5])
ap.add_argument('--n', type=int, nargs='+', default=[80])
ap.add_argument('--seeds', type=int, nargs=2, default=[60, 80], help='range [a, b)')
ap.add_argument('--tau', type=float, nargs='+', required=True)
a = ap.parse_args()

with open(a.out, 'w') as f:
    for n in a.n:
        for kind in a.kinds:
            for seed in range(*a.seeds):
                for tau in a.tau:
                    p = instance(kind, n, seed)
                    tighten(p, tau)
                    rec = {'kind': kind, 'n': n, 'seed': seed, 'tau': tau, 'sha': fingerprint(p),
                           'demands': demands(p), 'caps': [int(p.Q[k]) for k in vehicles(p)], 'ffd': ffd(p)}
                    f.write(json.dumps(rec) + '\n')
print('done')
