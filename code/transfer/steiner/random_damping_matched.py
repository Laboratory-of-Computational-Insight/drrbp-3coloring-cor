"""Fresh paired RANDOM fast-reinforcement damping test, without repair."""
import argparse
import concurrent.futures
import gzip
import hashlib
import json
import os
from pathlib import Path
import random
import socket
import sys

ROOT = Path(__file__).resolve().parent
BASE = Path('/truenas/home/vilenchi/pcst-full-convergence-20261128')
sys.path.insert(0, str(BASE))
import full_convergence as fc
fc.ROOT = ROOT
SEEDS = [101, 202]
ARMS = {'fast_plain': (1e-3, 0), 'fast_damped': (1e-3, .5)}
EXPECTED_BINARY = 'eb5640667c32655ac8590facddce81832f8bd3a04b2c94ffb240bb4e7f106507'

def smoke():
    assert fc.sha(ROOT/'build/msgsteiner-transfer') == EXPECTED_BINARY
    for host in ['hpc-apps1', 'hpc-apps2']:
        prior = json.loads((BASE/'results'/('preflight-'+host+'.json')).read_text())
        assert prior['status'] == 'passed' and prior['binary_sha256'] == EXPECTED_BINARY
    g = fc.pilot.synthetic(0, 'development', tiny=True)
    for arm, (rate, damping) in ARMS.items():
        r = fc.invoke(g, rate, damping, 101, ROOT/'logs/calls',
                      'smoke-'+socket.gethostname()+'-'+arm, root=0, cap=500)
        assert r['returncode'] == 0 and r['verification'] and r['raw_objective'] is not None
    print('SMOKE PASSED', socket.gethostname(), flush=True)

def evaluate(task):
    item, seed = task
    path = ROOT/'results/instances'/(item['id']+'__'+str(seed)+'.json')
    if path.exists():
        old = json.loads(path.read_text())
        assert old['status'] == 'ok'
        return old
    with gzip.open(ROOT/'full_suite'/item['path'], 'rt') as f:
        g = json.load(f)
    order = list(ARMS)
    random.Random(seed+sum(map(ord, item['id']))).shuffle(order)
    arms = {}
    for arm in order:
        rate, damping = ARMS[arm]
        call = fc.cached(g, rate, damping, seed, False)
        assert call['status'] == 'ok', (item['id'], seed, arm, call['status'])
        arms[arm] = call
    result = dict(id=item['id'], family='RANDOM', seed=seed, n=len(g['prizes']),
                  m=len(g['edges']), source_sha256=g['source_sha256'], arms=arms,
                  arm_order=order, host=socket.gethostname(),
                  job_id=os.environ.get('SLURM_JOB_ID'), status='ok')
    fc.save(path, result)
    print(json.dumps(dict(id=item['id'], seed=seed, status='ok',
                         objectives={a:c['raw_objective'] for a,c in arms.items()},
                         seconds={a:round(c['seconds'],3) for a,c in arms.items()})), flush=True)
    return result

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--shard', type=int, required=True)
    parser.add_argument('--workers', type=int, default=40)
    args = parser.parse_args()
    for name in ['results/calls','results/instances','logs/calls']:
        (ROOT/name).mkdir(parents=True, exist_ok=True)
    smoke()
    manifest = json.loads((ROOT/'full_suite/manifest.json').read_text())
    items = [r for r in manifest['instances'] if r['family'] == 'RANDOM']
    assert len(items) == 68
    tasks = [(r,s) for r in items for s in SEEDS]
    random.Random(8123).shuffle(tasks)
    tasks = tasks[args.shard::2]
    print('START', socket.gethostname(), 'shard', args.shard,
          'pairs', len(tasks), 'calls', len(ARMS)*len(tasks), flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(evaluate, tasks))
    fc.save(ROOT/'results'/('shard-'+str(args.shard)+'-complete.json'),
            dict(status='complete', pairs=len(tasks), calls=len(ARMS)*len(tasks),
                 job_id=os.environ.get('SLURM_JOB_ID'), host=socket.gethostname()))
    print('SHARD COMPLETE', args.shard, flush=True)

if __name__ == '__main__':
    main()
