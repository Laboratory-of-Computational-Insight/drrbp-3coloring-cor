"""Read-only exhaustive threshold screen of completed full-suite comparisons."""
from collections import defaultdict
from datetime import datetime,timezone
import json
from pathlib import Path
import statistics

ROOT=Path(__file__).resolve().parent
rows=[];grouped=defaultdict(list)
for p in (ROOT/'results/instances').glob('*.json'):
    r=json.loads(p.read_text())
    if all(a['status']=='ok' and a['objective'] is not None for a in r['arms'].values()):
        small={'id':r['id'],'family':r['family'],'seed':r['seed'],
               'objectives':{a:v['objective'] for a,v in r['arms'].items()}}
        rows.append(small);grouped[r['id']].append(small)

def effects(rs):
    ours=statistics.mean(r['objectives']['ours'] for r in rs)
    result=[]
    for baseline in ('native_fast','native_slow','best_native'):
        b=statistics.mean(min(r['objectives'][a] for a in ('native_fast','native_slow'))
            if baseline=='best_native' else r['objectives'][baseline] for r in rs)
        if b<=0:continue
        change=100*(b-ours)/b
        result.append({'id':rs[0]['id'],'family':rs[0]['family'],
            'seeds':sorted(r['seed'] for r in rs),'baseline':baseline,
            'ours_objective':ours,'baseline_objective':b,'improvement_percent':change})
    return result

matched=[rs for rs in grouped.values() if len(rs)==2 and {r['seed'] for r in rs}=={101,202}]
instance_effects=[e for rs in matched for e in effects(rs)]
seed_effects=[e for r in rows for e in effects([r])]
out={'utc':datetime.now(timezone.utc).isoformat(),'threshold_percent':10,
    'complete_instance_seed_records':len(rows),'matched_two_seed_instances':len(matched),
    'instance_improvements_at_least_10_percent':sorted([e for e in instance_effects if e['improvement_percent']>=10-1e-9],key=lambda e:-e['improvement_percent']),
    'instance_losses_at_least_10_percent':sorted([e for e in instance_effects if e['improvement_percent']<=-10+1e-9],key=lambda e:e['improvement_percent']),
    'single_seed_improvements_at_least_10_percent':sorted([e for e in seed_effects if e['improvement_percent']>=10-1e-9],key=lambda e:-e['improvement_percent']),
    'single_seed_losses_at_least_10_percent':sorted([e for e in seed_effects if e['improvement_percent']<=-10+1e-9],key=lambda e:e['improvement_percent']),
    'largest_instance_improvements_by_baseline':{b:sorted([e for e in instance_effects if e['baseline']==b],key=lambda e:-e['improvement_percent'])[:10] for b in ('native_fast','native_slow','best_native')}}
print(json.dumps(out,indent=2))
