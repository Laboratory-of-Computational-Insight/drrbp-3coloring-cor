"""Shared pieces for the tight-capacity routing experiments (AMP-R venv).

tighten   scale all vehicle capacities by one factor so that total demand / total capacity = tau
ffd       first-fit-decreasing packing of the demands into the vehicles (a greedy feasibility check)
repair    bounded greedy capacity repair of a plan (same as routing_tight.py)
build     turn {(depot, vehicle): [customers]} into an AMP-R Results object
polish    guarded LKH re-routing of each depot of a feasible plan (AMP-R's own solver, fixed vehicle count)
"""
import copy
import itertools

import numpy as np


def demands(p):
    return [int(p.q[p.depot_n + c]) for c in range(p.customer_n)]


def vehicles(p):
    return [(d, v) for d in range(p.depot_n) for v in range(p.vehicle_n[d])]


def tighten(p, tau):
    total, need = sum(p.Q.values()), sum(demands(p))
    for k in p.Q:
        p.Q[k] = int(np.floor(p.Q[k] * need / (tau * total)))


def ffd(p):
    caps = sorted((p.Q[k] for k in vehicles(p)), reverse=True)
    load = [0] * len(caps)
    for q in sorted(demands(p), reverse=True):
        j = next((j for j in range(len(caps)) if load[j] + q <= caps[j]), None)
        if j is None:
            return False
        load[j] += q
    return True


def route_cost(p, k, r):
    if not r:
        return 0.
    path = [k[0]] + [p.depot_n + c for c in r] + [k[0]]
    return sum(p.d[a, b] for a, b in zip(path, path[1:])) / p.Vel[k]


def build(p, routes, template):
    """Results object holding exactly `routes` ({(d, v): [customers]}); template supplies the class."""
    out = copy.deepcopy(template)
    out.routes, out.vehs, out.caps = {}, {}, {}
    out.route_len = np.zeros(p.depot_n)
    for d in range(p.depot_n):
        used = [(v, routes[d, v]) for v in range(p.vehicle_n[d]) if routes.get((d, v))]
        out.routes[d] = [list(r) for _, r in used]
        out.vehs[d] = [(v, p.Depots[d].Vehicles[v].type_) for v, _ in used]
        out.caps[d] = [[int(p.q[p.depot_n + c]) for c in r] for _, r in used]
        out.route_len[d] = sum(route_cost(p, (d, v), r) for v, r in used)
    return out


def routes_of(p, result):
    """{(d, v): [customers]} from a Results object; duplicates and unknown vehicles are dropped."""
    routes, seen = {k: [] for k in vehicles(p)}, set()
    for d in range(p.depot_n):
        for route, (v, _) in zip(result.routes[d], result.vehs[d]):
            for c in map(int, route):
                if 0 <= c < p.customer_n and c not in seen and (d, v) in routes:
                    routes[d, v].append(c)
                    seen.add(c)
    return routes


def repair(p, result, passes=5):
    """Bounded greedy capacity repair; returns a feasible Results object or None."""
    keys = vehicles(p)
    routes = routes_of(p, result)
    seen = {c for r in routes.values() for c in r}
    free = [c for c in range(p.customer_n) if c not in seen]
    dem = lambda c: p.q[p.depot_n + c]  # noqa: E731

    def load(k):
        return sum(dem(c) for c in routes[k])

    placed_last = {}
    for _ in range(passes):
        for k in keys:                              # eject until every vehicle is within capacity
            while load(k) > p.Q[k]:
                over = load(k) - p.Q[k]
                cand = [c for c in routes[k] if c != placed_last.get(k)] or routes[k]
                fit = [c for c in cand if dem(c) >= over]
                c = min(fit, key=dem) if fit else max(cand, key=dem)
                routes[k].remove(c)
                free.append(c)
        if not free:
            break
        placed_last = {}
        for c in sorted(free, key=dem, reverse=True):  # cheapest feasible insertion, largest demand first
            best = None
            for k in keys:
                if load(k) + dem(c) > p.Q[k]:
                    continue
                base = route_cost(p, k, routes[k])
                for pos in range(len(routes[k]) + 1):
                    delta = route_cost(p, k, routes[k][:pos] + [c] + routes[k][pos:]) - base
                    if best is None or delta < best[0]:
                        best = (delta, k, pos)
            if best:
                routes[best[1]].insert(best[2], c)
            else:                                    # no room anywhere: overload the emptiest vehicle
                k = max(keys, key=lambda k: p.Q[k] - load(k))
                routes[k].append(c)
                placed_last[k] = c
        free = []
    if free or any(load(k) > p.Q[k] for k in keys):
        return None
    return build(p, routes, result)


def polish(p, routes, max_trials=1000, runs=3, time_limit=5):
    """Re-route each depot's customers with LKH-3 as a CVRP with the depot's own vehicle count.

    AMP-R's re-routing uses the smallest capacity and no vehicle limit, which loses routes at tight capacity.
    Here LKH gets VEHICLES = the depot's vehicles and CAPACITY = its largest one; its routes are then
    assigned to vehicles (all orders tried: speeds differ in heterogeneous fleets) and kept only if every
    route fits its vehicle, every customer is kept, and the depot gets cheaper.  Returns new routes.
    """
    import lkh
    routes = {k: list(r) for k, r in routes.items()}
    dem = lambda c: int(p.q[p.depot_n + c])  # noqa: E731
    for d in range(p.depot_n):
        keys = [(d, v) for v in range(p.vehicle_n[d])]
        custs = [c for k in keys for c in routes[k]]
        if len(custs) < 3:
            continue
        nodes = [d] + [p.depot_n + c for c in custs]
        w = [[0 if a == b else int(1000 * p.d[a, b]) for b in nodes] for a in nodes]
        lines = ['NAME : polish', 'TYPE : CVRP', f'DIMENSION : {len(nodes)}', f'VEHICLES : {len(keys)}',
                 f'CAPACITY : {max(p.Q[k] for k in keys)}', 'EDGE_WEIGHT_TYPE : EXPLICIT',
                 'EDGE_WEIGHT_FORMAT : FULL_MATRIX', 'EDGE_WEIGHT_SECTION']
        lines += [' '.join(map(str, row)) for row in w]
        lines += ['DEMAND_SECTION'] + [f'{i + 1} {0 if i == 0 else dem(custs[i - 1])}' for i in range(len(nodes))]
        lines += ['DEPOT_SECTION', '1', '-1', 'EOF']
        text = '\n'.join(lines) + '\n'
        try:
            out = lkh.solve(p.solver_path, problem=lkh.LKHProblem.parse(text), max_trials=max_trials,
                            runs=runs, time_limit=time_limit)
        except Exception:  # noqa: BLE001  (no tour: keep the depot as it is)
            continue
        new = [[custs[i - 2] for i in path if i > 1] for path in out]
        new = [r for r in new if r]
        if len(new) > len(keys) or sorted(c for r in new for c in r) != sorted(custs):
            continue
        new += [[]] * (len(keys) - len(new))
        old = sum(route_cost(p, k, routes[k]) for k in keys)
        best = None
        for perm in itertools.permutations(range(len(keys))):
            if any(sum(map(dem, new[i])) > p.Q[keys[j]] for j, i in enumerate(perm)):
                continue
            cost = sum(route_cost(p, keys[j], new[i]) for j, i in enumerate(perm))
            if best is None or cost < best[0]:
                best = (cost, perm)
        if best and best[0] < old - 1e-9:
            for j, i in enumerate(best[1]):
                routes[keys[j]] = new[i]
    return routes


def overload(p, routes):
    """Total capacity violation V = sum over vehicles of max(0, load - capacity)."""
    return sum(max(0, sum(int(p.q[p.depot_n + c]) for c in r) - p.Q[k]) for k, r in routes.items())


def min_conflicts(p, routes, sweeps=5):
    """Bounded min-conflicts repair, the routing instance of the coloring Repair (Algorithm 3).

    Variable = a customer's vehicle; violation V = total overload.  Each sweep visits the customers in index
    order and moves a customer to the vehicle that gives the smallest V, if that is strictly smaller than the
    current V; ties are broken by the change in travel cost (routing has a cost; coloring breaks ties by label).
    The customer is inserted at its cheapest position.  At most `sweeps` sweeps; stops early when nothing moves.
    Returns (routes, V).
    """
    routes = {k: list(r) for k, r in routes.items()}
    keys = list(routes)
    dem = {c: int(p.q[p.depot_n + c]) for r in routes.values() for c in r}
    load = {k: sum(dem[c] for c in routes[k]) for k in keys}
    where = {c: k for k, r in routes.items() for c in r}
    over = lambda k, l: max(0, l - p.Q[k])  # noqa: E731
    for _ in range(sweeps):
        changed = False
        for c in sorted(where):
            a = where[c]
            if over(a, load[a]) == 0:                  # leaving a vehicle within capacity cannot lower V
                continue
            q = dem[c]
            removed = [x for x in routes[a] if x != c]
            gain_a = over(a, load[a]) - over(a, load[a] - q)
            base_a = route_cost(p, a, routes[a]) - route_cost(p, a, removed)
            best = None
            for b in keys:
                if b == a:
                    continue
                dv = over(b, load[b] + q) - over(b, load[b]) - gain_a
                if dv >= 0:
                    continue
                r = routes[b]
                cb = route_cost(p, b, r)
                pos, ins = min(((i, route_cost(p, b, r[:i] + [c] + r[i:]) - cb) for i in range(len(r) + 1)),
                               key=lambda t: t[1])
                cand = (dv, ins - base_a, b, pos)
                if best is None or cand[:2] < best[:2]:
                    best = cand
            if best:
                _, _, b, pos = best
                routes[a] = removed
                routes[b].insert(pos, c)
                load[a] -= q
                load[b] += q
                where[c] = b
                changed = True
        if not changed:
            break
    return routes, overload(p, routes)
