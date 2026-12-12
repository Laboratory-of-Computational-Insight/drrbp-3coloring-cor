"""Exact capacity feasibility (multiple knapsack: every customer on one vehicle, loads within capacity)
with OR-Tools CP-SAT.  Any depot may serve any customer, so this decides whether a feasible plan exists.

Run in the CP-SAT venv:  python routing_certify.py IN.jsonl OUT.jsonl [--limit 60]
Adds 'exact': 'feasible' | 'infeasible' | 'unknown' (time limit) to every record.
"""
import argparse
import json

from ortools.sat.python import cp_model

ap = argparse.ArgumentParser()
ap.add_argument('inp')
ap.add_argument('out')
ap.add_argument('--limit', type=float, default=60.)
a = ap.parse_args()

STATUS = {cp_model.OPTIMAL: 'feasible', cp_model.FEASIBLE: 'feasible', cp_model.INFEASIBLE: 'infeasible'}
with open(a.out, 'w') as f:
    for rec in map(json.loads, open(a.inp)):
        q, cap = rec['demands'], rec['caps']
        m = cp_model.CpModel()
        x = [[m.NewBoolVar('') for _ in cap] for _ in q]
        for i in range(len(q)):
            m.AddExactlyOne(x[i])
        for j, c in enumerate(cap):
            m.Add(sum(q[i] * x[i][j] for i in range(len(q))) <= c)
        s = cp_model.CpSolver()
        s.parameters.max_time_in_seconds = a.limit
        s.parameters.num_workers = 1
        rec['exact'] = STATUS.get(s.Solve(m), 'unknown')
        rec['exact_seconds'] = s.WallTime()
        f.write(json.dumps(rec) + '\n')
        f.flush()
print('done')
