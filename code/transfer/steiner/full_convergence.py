"""Approved full-suite comparison; persist each solver call and verified tree."""
import argparse
import concurrent.futures
import gzip
import hashlib
import json
import os
from pathlib import Path
import random
import re
import socket
import subprocess
import time
import local_pilot as pilot
import hard_benchmarks as hard

ROOT=Path(__file__).resolve().parent
RATES=[1e-5,1e-4,1e-3,3e-3]
SEEDS=[101,202]
DEPTH=30

def save(path,value):
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(value,indent=2));temp.replace(path)

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def invoke(g,rate,damping,seed,directory,label,root=None,original=False,cap=100000):
    exe=ROOT/'build'/('msgsteiner-native' if original else 'msgsteiner-transfer')
    command=[str(exe),'-j','1','-s','123','-z',str(seed),'-d',str(DEPTH),
        '-t',str(cap),'-g',str(rate),'-r','0.000001','-o']
    # Native defaults: tolerance 1e-5, 10 stable costs (100 for root stage).
    env={**os.environ,'OMP_NUM_THREADS':'1','AK_DAMPING':str(damping),'AK_ANYTIME':'1'}
    outpath=directory/(label+'.out');errpath=directory/(label+'.err')
    started=time.perf_counter()
    with outpath.open('w') as stdout,errpath.open('w') as stderr:
        p=subprocess.run(command,input=pilot.payload(g,root),text=True,stdout=stdout,stderr=stderr,env=env)
    elapsed=time.perf_counter()-started
    text=outpath.read_text();errors=errpath.read_text()
    stops=[]
    for phase,it,reason,residual,stable,seconds in re.findall(
        r'AK_STOP phase=(\w+) iterations=(\d+) reason=(\w+) residual=(\S+) stable=(\d+) seconds=(\S+)',errors):
        stops.append(dict(phase=phase,iterations=int(it),reason=reason,residual=float(residual),
                          stable=int(stable),seconds=float(seconds)))
    final=re.search(r'AK_FINAL (\d+)\n(.*)\Z',text,re.S)
    invalid=[];candidates=[];trace=[]
    for r,seconds,it,body in re.findall(r'AK_BEGIN (\d+) elapsed=(\S+) iteration=(\d+)\n(.*?)AK_END',text,re.S):
        try:
            check=pilot.verify(g,int(r),body,len(g['prizes']))
            candidates.append((check['objective'],int(r),body,check))
            trace.append({'solve_seconds':float(seconds),'iteration':int(it),'objective':check['objective']})
        except (AssertionError,ValueError) as e:invalid.append(str(e))
    if final:
        r,body=int(final[1]),final[2]
    elif original:
        r=root
        if r is None:
            match=re.search(r'\.\.\. done\. root: (\d+)',errors)
            if match:r=int(match[1])
        body=text
    else:r,body=None,None
    if r is not None:
        try:
            check=pilot.verify(g,r,body,len(g['prizes']))
            candidates.append((check['objective'],r,body,check))
        except (AssertionError,ValueError) as e:invalid.append(str(e))
    best=min(candidates,key=lambda x:x[0]) if candidates else None
    return {'rate':rate,'damping':damping,'seed':seed,'seconds':elapsed,'returncode':p.returncode,
        'command':command,'stopping':stops,'trace':trace,'invalid_decodes':invalid,
        'raw_objective':best[0] if best else None,'root':best[1] if best else None,
        'tree':best[2] if best else None,'verification':best[3] if best else None,
        'stdout':str(outpath.relative_to(ROOT)),'stderr':str(errpath.relative_to(ROOT))}

def cached(g,rate,damping,seed,repair):
    key=g['id']+'__seed'+str(seed)+'__rho'+str(rate)+'__damp'+str(damping)+'__repair'+str(int(repair))
    path=ROOT/'results/calls'/(key+'.json')
    if path.exists():return json.loads(path.read_text())
    label=key+'__job'+os.environ.get('SLURM_JOB_ID','local')
    result=invoke(g,rate,damping,seed,ROOT/'logs/calls',label)
    result.update(instance=g['id'],source_sha256=g['source_sha256'],host=socket.gethostname(),
                  job_id=os.environ.get('SLURM_JOB_ID'),repair_seconds=0.0,
                  objective=result['raw_objective'],status='ok' if result['returncode']==0 and result['verification'] else 'failed')
    if repair and result['verification']:
        started=time.perf_counter()
        value,r,tree=hard.cleanup(g,result['root'],result['tree'],passes=5)
        result.update(objective=value,repaired_root=r,repaired_tree=tree,
                      repair_seconds=time.perf_counter()-started)
    result['total_seconds']=result['seconds']+result['repair_seconds']
    save(path,result)
    return result

def evaluate(task):
    item,seed=task
    result_path=ROOT/'results/instances'/(item['id']+'__'+str(seed)+'.json')
    if result_path.exists():return json.loads(result_path.read_text())
    with gzip.open(ROOT/'full_suite'/item['path'],'rt') as f:g=json.load(f)
    arms={};order=['native_fast','native_slow','ours']
    random.Random(seed+sum(map(ord,g['id']))).shuffle(order)
    for arm in order:
        specs=[(1e-3,0,seed,False)] if arm=='native_fast' else (
            [(1e-5,0,seed,False)] if arm=='native_slow' else [(r,.5,seed+j,True) for j,r in enumerate(RATES)])
        calls=[cached(g,*spec) for spec in specs]
        good=[c for c in calls if c['status']=='ok']
        best=min(good,key=lambda c:c['objective']) if good else None
        arms[arm]={'objective':best['objective'] if best else None,
            'seconds':sum(c['total_seconds'] for c in calls),'calls':calls,
            'best_rate':best['rate'] if best else None,'successful_calls':len(good),
            'expected_calls':len(calls),'status':'ok' if len(good)==len(calls) else 'incomplete_or_failed'}
    result={'id':g['id'],'family':g['family'],'n':len(g['prizes']),'m':len(g['edges']),
        'seed':seed,'source_sha256':g['source_sha256'],'reference':item['reference'],
        'host':socket.gethostname(),'job_id':os.environ.get('SLURM_JOB_ID'),'arms':arms,'arm_order':order}
    save(result_path,result)
    print(json.dumps({'id':g['id'],'seed':seed,'completed':True,
        'objectives':{a:v['objective'] for a,v in arms.items()},
        'seconds':{a:round(v['seconds'],3) for a,v in arms.items()}}),flush=True)
    return result

def preflight():
    directory=ROOT/'logs/preflight';directory.mkdir(exist_ok=True)
    for i in range(8):
        g=pilot.synthetic(i,'development',tiny=True)
        a=invoke(g,1e-3,0,700+i,directory,'native-'+socket.gethostname()+'-'+str(i),root=0,original=True,cap=500)
        b=invoke(g,1e-3,0,700+i,directory,'transfer-'+socket.gethostname()+'-'+str(i),root=0,cap=500)
        assert a['returncode']==b['returncode']==0
        assert a['raw_objective'] is not None and abs(a['raw_objective']-b['raw_objective'])<1e-6
        assert len(b['stopping'])==1 and b['stopping'][0]['reason'] in ('stable_objective','message_residual','iteration_cap')
        c=invoke(g,1e-3,.5,700+i,directory,'damped-'+socket.gethostname()+'-'+str(i),root=0,cap=500)
        assert c['returncode']==0 and c['raw_objective'] is not None
        value,r,tree=hard.cleanup(g,c['root'],c['tree'])
        assert value<=c['raw_objective']+1e-6
        assert value>=pilot.exact_rooted(g,r)-1e-6
    # Actual benchmark, unrooted: ensure root-stage output is excluded.
    manifest=json.loads((ROOT/'full_suite/manifest.json').read_text())
    item=next(r for r in manifest['instances'] if r['family']=='H' and 'hc6p' in r['id'])
    with gzip.open(ROOT/'full_suite'/item['path'],'rt') as f:g=json.load(f)
    a=invoke(g,1e-3,0,101,directory,'unrooted-native-'+socket.gethostname(),original=True)
    b=invoke(g,1e-3,0,101,directory,'unrooted-transfer-'+socket.gethostname())
    assert a['returncode']==b['returncode']==0
    assert a['raw_objective'] is not None and abs(a['raw_objective']-b['raw_objective'])<1e-6
    assert [s['phase'] for s in b['stopping']]==['root','solve']
    save(ROOT/'results'/('preflight-'+socket.gethostname()+'.json'),{
        'status':'passed','host':socket.gethostname(),'job_id':os.environ.get('SLURM_JOB_ID'),
        'affinity_cpus':len(os.sched_getaffinity(0)),'native_parity_checks':9,
        'damping_cleanup_checks':8,'binary_sha256':sha(ROOT/'build/msgsteiner-transfer')})
    print('PREFLIGHT PASSED',socket.gethostname(),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--preflight',action='store_true')
    p.add_argument('--shard',type=int,default=0);p.add_argument('--shards',type=int,default=2)
    p.add_argument('--workers',type=int,default=40);args=p.parse_args()
    for name in ('results/calls','results/instances','logs/calls','logs/preflight'):(ROOT/name).mkdir(parents=True,exist_ok=True)
    if args.preflight:preflight();return
    for host in ('hpc-apps1','hpc-apps2'):
        assert json.loads((ROOT/'results'/('preflight-'+host+'.json')).read_text())['status']=='passed'
    m=json.loads((ROOT/'full_suite/manifest.json').read_text())
    # Stable load spreading; no selection by observed algorithm performance.
    tasks=[(r,s) for r in m['instances'] for s in SEEDS]
    random.Random(8123).shuffle(tasks)
    tasks=[t for j,t in enumerate(tasks) if j%args.shards==args.shard]
    tasks=[t for t in tasks if not (ROOT/'results/instances'/(t[0]['id']+'__'+str(t[1])+'.json')).exists()]
    print('START',socket.gethostname(),'shard',args.shard,'remaining',len(tasks),flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        for result in pool.map(evaluate,tasks):pass
    save(ROOT/'results'/('shard-'+str(args.shard)+'-complete.json'),
        {'status':'complete','host':socket.gethostname(),'job_id':os.environ.get('SLURM_JOB_ID')})
    print('SHARD COMPLETE',args.shard,flush=True)

if __name__=='__main__':main()
