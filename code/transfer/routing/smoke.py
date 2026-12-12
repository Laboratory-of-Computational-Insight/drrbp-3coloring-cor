import json
import time
from pathlib import Path
import numpy as np
from transfer import instance, run, verify, exact_uncap, native, fingerprint

rows = []
for kind in range(6):
    p = instance(kind, 10, 0)
    p.N_iter = 20
    state = np.random.get_state()
    a = native.function_AMP_R_greedy(p)
    ca = verify(p,a)
    np.random.set_state(state)
    b = run(p,20)
    cb = verify(p,b)
    assert ca == cb and a.routes == b.routes, 'Native parity failure'
    for rho,exp in [(0.,True),(.003,False),(.003,True)]:
        np.random.set_state(state)
        c = run(p,20,rho,exp)
        value = verify(p,c)
        rows.append(dict(kind=kind,rho=rho,exponential=exp,cost=value,native_cost=ca,
                         instance_sha256=fingerprint(p)))
for kind in [0,1]:
    p = instance(kind,6,0)
    opt = exact_uncap(p)
    for rho,exp in [(0.,False),(.003,False),(.003,True)]:
        value = verify(p,run(p,20,rho,exp))
        assert value >= opt-1e-7
        rows.append(dict(kind=kind,n=6,rho=rho,exponential=exp,cost=value,optimum=opt))
Path('results/smoke.json').write_text(json.dumps(dict(status='passed',rows=rows),indent=2))
print('SMOKE PASSED: six native parity cases, 18 transfer checks, six exact-bound checks.')
