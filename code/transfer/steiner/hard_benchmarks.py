"""Exploratory K/H screen: original instances, timed full pipelines, ablations."""
import argparse
import concurrent.futures
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import subprocess
import time
import local_pilot as pilot

ROOT = Path(__file__).resolve().parent
EXE = ROOT/'build/msgsteiner-transfer'
RATES = (1e-5, 1e-4, 1e-3, 3e-3)
ARMS = ('native_single', 'native_restarts', 'native_slow_restarts',
        'mixed', 'damped_mixed', 'native_repair', 'mixed_repair', 'full')

def stp(path):
    edges, prizes, n = [], {}, None
    for line in path.read_text().splitlines():
        f = line.split()
        if not f:
            continue
        if f[0] == 'Nodes': n = int(f[1])
        elif f[0] == 'E' and len(f) == 4:
            edges.append((int(f[1])-1, int(f[2])-1, float(f[3])))
        elif f[0] == 'TP': prizes[int(f[1])-1] = float(f[2])
    assert n and edges and prizes, path
    assert len({(min(u,v),max(u,v)) for u,v,c in edges}) == len(edges)
    assert all(0 <= u < n and 0 <= v < n and c >= 0 for u,v,c in edges)
    return {'id':path.stem, 'family':'H', 'prizes':[prizes.get(v,0) for v in range(n)],
            'edges':edges, 'source_sha256':hashlib.sha256(path.read_bytes()).hexdigest()}

def graphs():
    items = []
    for p in sorted((ROOT/'benchmarks/KP').glob('K*')):
        g = pilot.public_graph(p, 'exploratory')
        g['family'] = 'K'
        g['source_sha256'] = hashlib.sha256(p.read_bytes()).hexdigest()
        items.append(g)
    items += [stp(p) for p in sorted((ROOT/'benchmarks/DIMACS-H/H').glob('*.stp'))]
    return items

def tree_output(edges):
    return '\n'.join(f'{u} {v} 0 0' for u,v in edges)

def objective(g, selected, edges):
    costs = {(min(u,v),max(u,v)):c for u,v,c in g['edges']}
    return sum(costs[min(u,v),max(u,v)] for u,v in edges) + sum(
        p for v,p in enumerate(g['prizes']) if v not in selected)

def cleanup(g, root, raw, passes=5):
    """Established induced-MST + optimal subtree pruning; unrooted PCST."""
    edges = [(int(f[0]),int(f[1])) for line in raw.splitlines() if (f:=line.split())]
    selected = {root} | {v for edge in edges for v in edge}
    best = objective(g, selected, edges)
    for _ in range(passes):
        parent = {v:v for v in selected}
        def find(v):
            while v != parent[v]:
                parent[v] = parent[parent[v]]
                v = parent[v]
            return v
        mst = []
        for u,v,c in sorted(g['edges'], key=lambda e:e[2]):
            if u in selected and v in selected and find(u) != find(v):
                parent[find(u)] = find(v)
                mst.append((u,v,c))
        assert len(mst) == len(selected)-1
        adj = {v:[] for v in selected}
        for u,v,c in mst:
            adj[u].append((v,c)); adj[v].append((u,c))
        start = min(selected)
        order, par = [start], {start:None}
        for u in order:
            for v,c in adj[u]:
                if v not in par: par[v] = u; order.append(v)
        # Best connected subtree of a weighted tree, with root free to move.
        gain = {}
        for u in reversed(order):
            gain[u] = g['prizes'][u] + sum(max(0,gain[v]-c)
                for v,c in adj[u] if par.get(v) == u)
        newroot = max(order, key=lambda v:gain[v])
        keep, newedges, queue = {newroot}, [], [newroot]
        for u in queue:
            for v,c in adj[u]:
                if par.get(v) == u and gain[v] > c:
                    keep.add(v); newedges.append((u,v)); queue.append(v)
        value = objective(g, keep, newedges)
        assert value <= best + 1e-7
        root, edges, selected = newroot, newedges, keep
        if abs(value-best) < 1e-8: break
        best = value
    checked = pilot.verify(g, root, tree_output(edges), len(g['prizes']))
    assert checked['valid'] and abs(checked['objective']-best) < 1e-6
    return best, root, tree_output(edges)

def attempt(g, rate, damping, seed, seconds, exe=EXE, root=None):
    depth = 30
    command = [str(exe), '-j','1','-s','123','-z',str(seed),'-d',str(depth),
               '-t','100000','-g',str(rate),'-r','0','-o']
    env = {**os.environ, 'OMP_NUM_THREADS':'1', 'AK_ANYTIME':'1', 'AK_DAMPING':str(damping)}
    started = time.perf_counter()
    timedout = False
    try:
        p = subprocess.run(command, input=pilot.payload(g,root), text=True,
                           capture_output=True, timeout=max(.001,seconds), env=env)
        stdout, stderr, code = p.stdout, p.stderr, p.returncode
    except subprocess.TimeoutExpired as e:
        timedout = True
        stdout, stderr, code = e.stdout or b'', e.stderr or b'', None
        if isinstance(stdout,bytes): stdout=stdout.decode(errors='replace')
        if isinstance(stderr,bytes): stderr=stderr.decode(errors='replace')
    frames = [(int(r),body) for r,body in re.findall(r'AK_BEGIN (\d+)\n(.*?)AK_END',stdout,re.S)]
    # Final native output has no frame; streaming frames retain each incumbent.
    if not frames and root is not None and code == 0:
        frames = [(root,stdout)]
    candidates, invalid = [], []
    for r,body in frames:
        try:
            check = pilot.verify(g,r,body,len(g['prizes']))
            candidates.append((check['objective'],r,body,check['max_depth']))
        except AssertionError as e: invalid.append(str(e))
    return {'rate':rate,'damping':damping,'seed':seed,'returncode':code,
            'timedout':timedout,'seconds':time.perf_counter()-started,
            'best':min(candidates,key=lambda x:x[0]) if candidates else None,
            'invalid_frames':invalid,'stdout':stdout,'stderr':stderr}

def evaluate(g,seed,budget):
    order=list(ARMS); random.Random(seed).shuffle(order)
    result={'id':g['id'],'family':g['family'],'n':len(g['prizes']),
            'seed':seed,'budget_seconds':budget,'source_sha256':g['source_sha256'],
            'arm_order':order,'arms':{}}
    for arm in order:
        started=time.perf_counter(); deadline=started+budget
        # Explicit universal feasible incumbent, not a hidden solver success.
        root=max(range(len(g['prizes'])),key=lambda v:g['prizes'][v])
        best=objective(g,{root},[]); best_raw=best; best_tree=''; calls=[]
        j=0
        while time.perf_counter() < deadline-.02:
            remaining=deadline-time.perf_counter()
            mixed=arm in ('mixed','damped_mixed','mixed_repair','full')
            rate=RATES[j%len(RATES)] if mixed else (1e-5 if arm=='native_slow_restarts' else 1e-3)
            damping=.5 if arm in ('damped_mixed','full') else 0
            # Give portfolio trajectories a quarter-budget; repeated native
            # runs may consume the entire remaining budget, with any-time output.
            limit=min(remaining,budget/4) if mixed else remaining
            a=attempt(g,rate,damping,seed+j,limit)
            candidate=a.pop('best')
            if candidate:
                value,r,body,dmax=candidate
                best_raw=min(best_raw,value)
                if value < best: best,root,best_tree=value,r,body
                a['raw_objective']=value; a['decoded_depth']=dmax
                if arm in ('native_repair','mixed_repair','full') and time.perf_counter() < deadline:
                    value,r,body=cleanup(g,r,body)
                    a['repaired_objective']=value
                    # Completed repairs count only when inside the arm deadline.
                    if time.perf_counter() <= deadline and value < best:
                        best,root,best_tree=value,r,body
            calls.append(a); j+=1
            if arm=='native_single': break
        check=pilot.verify(g,root,best_tree,len(g['prizes']))
        assert abs(check['objective']-best) < 1e-6
        result['arms'][arm]={'objective':best,'raw_best':best_raw,
            'seconds':time.perf_counter()-started,'attempts':calls,
            'root':root,'tree':best_tree,'verified':check,
            'fallback_only':not any('raw_objective' in a for a in calls)}
    return result

def checks():
    # Neutral instrumentation must reproduce the untouched native code.
    for i in range(8):
        g=pilot.synthetic(i,'development',tiny=True)
        baseline=pilot.run(g,0,1e-3,500,700+i,depth=30,force_cap=False)
        test=attempt(g,1e-3,0,700+i,5,root=0)
        assert test['best'] and abs(test['best'][0]-baseline['objective']) < 1e-7
        for damp in (0,.5):
            a=attempt(g,1e-3,damp,700+i,5,root=0)
            assert a['best']
            val,r,body,_=a['best']
            repaired,repaired_root,_=cleanup(g,r,body)
            assert repaired <= val+1e-7
            assert repaired >= pilot.exact_rooted(g,repaired_root)-1e-7
    print('8 native-equivalence checks and 16 damping/cleanup exact checks passed',flush=True)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--k-budget',type=float,default=2)
    parser.add_argument('--h-budget',type=float,default=5)
    parser.add_argument('--tag',default='hard-benchmarks')
    args=parser.parse_args()
    if args.check: checks(); return
    assert args.k_budget > 0 and args.h_budget > 0
    assert re.fullmatch(r'[A-Za-z0-9_-]+',args.tag)
    items=graphs()
    out=ROOT/'results'/f'{args.tag}.jsonl'
    done={(r['id'],r['seed']) for line in out.read_text().splitlines()
          if (r:=json.loads(line))} if out.exists() else set()
    manifest={'instances':[{k:g[k] for k in ('id','family','source_sha256')} for g in items],
        'arms':ARMS,'rates':RATES,'damping':.5,'repair_passes':5,'seeds':[101,202],
        'budgets':{'K':args.k_budget,'H':args.h_budget},'scope':'unrooted PCST; D=30 search parameter; original instances; exploratory',
        'H_archive_sha256':hashlib.sha256((ROOT/'sources/PCSPG-H.zip').read_bytes()).hexdigest()}
    manifest_path=ROOT/'results'/f'{args.tag}-manifest.json'
    if manifest_path.exists():
        assert json.loads(manifest_path.read_text()) == json.loads(json.dumps(manifest)), 'Resume configuration differs'
    manifest_path.write_text(json.dumps(manifest,indent=2))
    tasks=[(g,s) for g in items for s in (101,202) if (g['id'],s) not in done]
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool, out.open('a') as stream:
        futures={pool.submit(evaluate,g,s,args.k_budget if g['family']=='K' else args.h_budget):(g['id'],s) for g,s in tasks}
        for f in concurrent.futures.as_completed(futures):
            record=f.result(); stream.write(json.dumps(record)+'\n'); stream.flush()
            print(record['id'],record['seed'],'complete',flush=True)

if __name__=='__main__': main()
