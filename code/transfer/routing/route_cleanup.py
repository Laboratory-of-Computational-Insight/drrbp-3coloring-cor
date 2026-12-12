"""Bounded feasible routing cleanup: relocate, cross-route swap and 2-opt.

These are established local-search moves, not new operators. All costs are
unperturbed travel times, including depot return and vehicle speed.
"""
import copy
from transfer import native, verify


def cleanup(p, result, sweeps=5):
    original = verify(p,result)
    keys = [(d,v) for d in range(p.depot_n) for v in range(p.vehicle_n[d])]
    routes = {k:[] for k in keys}
    for d in range(p.depot_n):
        for route,(v,_) in zip(result.routes[d],result.vehs[d]):
            routes[d,v] = list(map(int,route))

    def cost(key,route):
        if not route: return 0.
        d,v = key
        path = [d]+[p.depot_n+c for c in route]+[d]
        return sum(p.d[a,b] for a,b in zip(path,path[1:]))/p.Vel[d,v]

    costs = {k:cost(k,r) for k,r in routes.items()}
    loads = {k:sum(p.q[p.depot_n+c] for c in r) for k,r in routes.items()}
    moves = dict(relocate=0,swap=0,two_opt=0,sweeps=0)

    def accept(key,route):
        routes[key] = route
        costs[key] = cost(key,route)
        loads[key] = sum(p.q[p.depot_n+c] for c in route)

    for sweep in range(sweeps):
        changed = False
        # One sequential sweep over customers, using the current routes.
        for c in range(p.customer_n):
            a = next(k for k in keys if c in routes[k])
            removed = routes[a].copy();removed.remove(c)
            demand = p.q[p.depot_n+c]
            ca = cost(a,removed)
            best = None
            best_delta = -1e-9
            for b in keys:
                target = removed if b == a else routes[b]
                if b != a and loads[b]+demand > p.Q[b]: continue
                for pos in range(len(target)+1):
                    trial = target[:pos]+[c]+target[pos:]
                    delta = cost(b,trial)-costs[a] if b == a else ca+cost(b,trial)-costs[a]-costs[b]
                    if delta < best_delta:
                        best_delta = delta;best = (b,trial)
            if best:
                b,trial = best
                if b != a: accept(a,removed)
                accept(b,trial)
                moves['relocate'] += 1;changed = True
        # One best inter-route swap per sweep.
        best = None;best_delta = -1e-9
        nonempty = [k for k in keys if routes[k]]
        for ai,a in enumerate(nonempty):
            for b in nonempty[ai+1:]:
                for i,c in enumerate(routes[a]):
                    for j,e in enumerate(routes[b]):
                        qc,qe = p.q[p.depot_n+c],p.q[p.depot_n+e]
                        if loads[a]-qc+qe > p.Q[a] or loads[b]-qe+qc > p.Q[b]:continue
                        ra,rb = routes[a].copy(),routes[b].copy()
                        ra[i],rb[j] = e,c
                        delta = cost(a,ra)+cost(b,rb)-costs[a]-costs[b]
                        if delta < best_delta:
                            best_delta = delta;best = (a,b,ra,rb)
        if best:
            a,b,ra,rb = best;accept(a,ra);accept(b,rb)
            moves['swap'] += 1;changed = True
        # One best 2-opt reversal on each route per sweep.
        for k in keys:
            route = routes[k]
            best = None;best_cost = costs[k]-1e-9
            for i in range(len(route)-1):
                for j in range(i+1,len(route)):
                    trial = route[:i]+list(reversed(route[i:j+1]))+route[j+1:]
                    value = cost(k,trial)
                    if value < best_cost:best_cost=value;best=trial
            if best is not None:
                accept(k,best);moves['two_opt'] += 1;changed = True
        moves['sweeps'] = sweep+1
        if not changed:break

    out = copy.deepcopy(result)
    out.routes = {};out.vehs = {};out.caps = {};out.route_len[:] = 0
    for d in range(p.depot_n):
        used = [(v,routes[d,v]) for v in range(p.vehicle_n[d]) if routes[d,v]]
        out.routes[d] = [r for v,r in used]
        out.vehs[d] = [(v,p.Depots[d].Vehicles[v].type_) for v,r in used]
        out.caps[d] = [[p.q[p.depot_n+c] for c in r] for v,r in used]
        out.route_len[d] = sum(costs[d,v] for v,r in used)
    final = verify(p,out)
    assert final <= original+1e-7*max(1,abs(original))
    return out,moves
