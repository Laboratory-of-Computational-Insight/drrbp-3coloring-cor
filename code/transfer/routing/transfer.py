"""Experimental AMP-R extensions; authors' checkout is never modified."""
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import warnings

ROOT = Path(__file__).resolve().parent
os.environ.setdefault('MPLBACKEND', 'Agg')
os.environ.setdefault('MPLCONFIGDIR', '/tmp/amp-r-mpl')
sys.path.insert(0, str(ROOT/'vendor/AMP-R'))
warnings.filterwarnings('ignore', category=DeprecationWarning)
import numpy as np
from Problem import Prob
import functions.AMP_R_Greedy as native
from functions.BP_util import BP_depot


def instance(kind, n, seed):
    p = Prob(kind, 4, n, 2, seed)
    p.solver_path = str(ROOT/'build/LKH')
    return p


def fingerprint(p):
    content = {'positions': {str(k): list(map(float,v)) for k,v in p.positions.items()},
               'demands': {str(k): int(v) for k,v in p.q.items()},
               'capacities': {str(k): int(v) for k,v in p.Q.items()},
               'speeds': {str(k): float(v) for k,v in p.Vel.items()}}
    return hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()


def verify(p, result):
    """Recompute unperturbed travel time, coverage, capacities and vehicles."""
    seen = []
    cost = 0.0
    for d in range(p.depot_n):
        routes, vehs = result.routes[d], result.vehs[d]
        assert len(routes) == len(vehs)
        used = []
        for route, (v, _) in zip(routes, vehs):
            assert 0 <= v < p.vehicle_n[d]
            used.append(v)
            assert all(isinstance(c, (int, np.integer)) and 0 <= c < p.customer_n for c in route)
            assert sum(p.q[p.depot_n+c] for c in route) <= p.Q[d,v]
            seen.extend(map(int, route))
            if route:
                path = [d]+[p.depot_n+int(c) for c in route]+[d]
                cost += sum(p.d[a,b]/p.Vel[d,v] for a,b in zip(path, path[1:]))
        assert len(used) == len(set(used))
    assert sorted(seen) == list(range(p.customer_n)), 'Missing or duplicate customer'
    assert abs(cost-float(sum(result.route_len))) < 1e-7*max(1,abs(cost))
    return cost


def run(p, iterations=100, rho=0., exponential=False):
    """Unary reinforcement on the exactly-one-depot customer variable.

    Board odds o[d,c]=(1-m0[d,c])/m0[d,c] define normalized customer
    preferences b[d,c]. Unary weight u[d,c]=b[d,c]**(rho*t).
    The customer-to-depot inclusion odds become
       u[d,c] / max(e!=d) (u[e,c]*o[e,c]).
    This replaces the native unweighted max in the same buffer slot.
    rho=0 with native buffering calls the untouched native class exactly.
    """
    p = copy.deepcopy(p)
    p.N_iter = iterations
    if exponential:
        p.buff_size = 1
    original = native.BP_depot

    class Extended(BP_depot):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.transfer_t = 0

        def msg_cal(self, boards, *args, **kwargs):
            old_a, old_t = self.msg.a2t.copy(), self.msg.t2a.copy()
            slot = self.buff.id
            self.transfer_t += 1
            super().msg_cal(boards, *args, **kwargs)
            if rho:
                m0 = np.clip(np.stack([b.msg[0,:] for b in boards], axis=1), 1e-14, 1-1e-14)
                logodds = np.log1p(-m0)-np.log(m0)
                shifted = logodds-np.max(logodds, axis=0)
                logbelief = shifted-np.log(np.exp(shifted).sum(axis=0))
                logu = rho*self.transfer_t*logbelief
                others = [d for d in range(self.num_depot) if d != self.id]
                logratio = logu[self.id]-np.max((logu+logodds)[others], axis=0)
                prob1 = 1/(1+np.exp(-np.clip(logratio,-60,60)))
                self.buff.t2a[:,:,slot] = np.stack([1-prob1,prob1])
                self.msg.t2a = self.buff.t2a.mean(axis=2)
            if exponential:
                self.msg.a2t = .5*old_a+.5*self.msg.a2t
                self.msg.t2a = .5*old_t+.5*self.msg.t2a

    native.BP_depot = Extended if (rho or exponential) else BP_depot
    try:
        return native.function_AMP_R_greedy(p)
    finally:
        native.BP_depot = original


def exact_uncap(p):
    """Tiny-instance exact optimum using depot-specific Held-Karp subset tours."""
    n = p.customer_n
    assert n <= 8 and all(p.Q[d,0] >= sum(p.q.values()) for d in range(p.depot_n))
    full = (1 << n)-1
    tours = []
    for d in range(p.depot_n):
        dp = {}
        cost = [0.]*(1 << n)
        for mask in range(1,1 << n):
            for last in range(n):
                if not mask & (1 << last): continue
                prev = mask ^ (1 << last)
                if not prev: dp[mask,last] = p.d[d,p.depot_n+last]/p.Vel[d,0]
                else: dp[mask,last] = min(dp[prev,k]+p.d[p.depot_n+k,p.depot_n+last]/p.Vel[d,0]
                                          for k in range(n) if prev & (1 << k))
            cost[mask] = min(dp[mask,k]+p.d[p.depot_n+k,d]/p.Vel[d,0]
                             for k in range(n) if mask & (1 << k))
        tours.append(cost)
    best = {0:0.}
    for cost in tours:
        nxt = {}
        for mask in range(1 << n):
            sub = mask
            while True:
                if (mask ^ sub) in best:
                    value = best[mask ^ sub]+cost[sub]
                    nxt[mask] = min(nxt.get(mask,float('inf')),value)
                if not sub: break
                sub = (sub-1) & mask
        best = nxt
    return best[full]
