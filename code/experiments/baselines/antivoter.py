"""
Petford--Welsh randomised 3-colouring algorithm (Discrete Mathematics 74 (1989)
253-261), implemented as a classical baseline.

Antivoter dynamics with the transition function they single out:
  * start from a uniformly random 3-colouring;
  * a vertex is *bad* if some neighbour has its colour;
  * at each step pick a bad vertex uniformly at random and give it colour j with
    probability proportional to 4**(-s_j), where s_j is the number of its
    neighbours currently coloured j (the same colour may be redrawn);
  * stop as soon as no bad vertex is left (a proper colouring), or after
    `max_steps` steps.

Pure python/numpy, no torch, so pool workers stay light.
"""
import random


def antivoter_color(indptr, indices, max_steps, seed):
    """Returns (success, steps).  indptr/indices: CSR neighbour lists."""
    n = len(indptr) - 1
    rng = random.Random(seed)
    nbrs = [indices[indptr[v]:indptr[v + 1]].tolist() for v in range(n)]
    color = [rng.randrange(3) for _ in range(n)]
    cnt = [[0, 0, 0] for _ in range(n)]
    for v in range(n):
        for u in nbrs[v]:
            cnt[v][color[u]] += 1

    max_deg = max((len(x) for x in nbrs), default=0)
    pw = [4.0 ** (-k) for k in range(max_deg + 1)]
    bad, pos = [], [-1] * n

    def set_bad(u, is_bad):
        if is_bad and pos[u] < 0:
            pos[u] = len(bad)
            bad.append(u)
        elif not is_bad and pos[u] >= 0:
            last = bad.pop()
            if last != u:
                bad[pos[u]] = last
                pos[last] = pos[u]
            pos[u] = -1

    for v in range(n):
        set_bad(v, cnt[v][color[v]] > 0)

    for step in range(max_steps):
        if not bad:
            return True, step
        v = bad[rng.randrange(len(bad))]
        s = cnt[v]
        w0, w1, w2 = pw[s[0]], pw[s[1]], pw[s[2]]
        r = rng.random() * (w0 + w1 + w2)
        b = 0 if r < w0 else (1 if r < w0 + w1 else 2)
        a = color[v]
        if b == a:
            continue
        color[v] = b
        for u in nbrs[v]:
            cu = cnt[u]
            cu[a] -= 1
            cu[b] += 1
            set_bad(u, cu[color[u]] > 0)
        set_bad(v, cnt[v][b] > 0)
    return not bad, max_steps


def work(args):
    indptr, indices, max_steps, seed = args
    return antivoter_color(indptr, indices, max_steps, seed)
