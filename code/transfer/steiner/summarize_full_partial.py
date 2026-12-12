"""Read-only matched analysis; require both replicate seeds per instance."""
from collections import defaultdict,Counter
from datetime import datetime,timezone
import json
from pathlib import Path
import statistics

ROOT=Path(__file__).resolve().parent
manifest=json.loads((ROOT/'full_suite/manifest.json').read_text())
expected=manifest['family_counts']
items=defaultdict(list);excluded=[]
for path in (ROOT/'results/instances').glob('*.json'):
    r=json.loads(path.read_text())
    if all(a['status']=='ok' and a['objective'] is not None for a in r['arms'].values()):
        # Keep small fields only; never retain duplicate raw trees/traces.
        items[r['id']].append({'id':r['id'],'family':r['family'],'seed':r['seed'],
            'arms':{k:{'objective':v['objective'],'seconds':v['seconds'],
                       'raw_best':min(c['raw_objective'] for c in v['calls'])}
                    for k,v in r['arms'].items()}})
    else:excluded.append(r['id']+':'+str(r['seed']))
matched=[rs for rs in items.values() if {r['seed'] for r in rs}=={101,202} and len(rs)==2]
def compare(group,baseline):
    ds=[];ratios=[];times_a=[];times_b=[];wins=ties=losses=0;detail=[]
    for rs in group:
        ours=statistics.mean(r['arms']['ours']['objective'] for r in rs)
        if baseline=='best_native':
            base=statistics.mean(min(r['arms'][b]['objective'] for b in ('native_fast','native_slow')) for r in rs)
            bt=statistics.mean(sum(r['arms'][b]['seconds'] for b in ('native_fast','native_slow')) for r in rs)
        else:
            base=statistics.mean(r['arms'][baseline]['objective'] for r in rs)
            bt=statistics.mean(r['arms'][baseline]['seconds'] for r in rs)
        ot=statistics.mean(r['arms']['ours']['seconds'] for r in rs)
        delta=(ours-base)/max(abs(base),1e-9)*100
        if abs(ours-base)<=1e-7*max(1,abs(base)):ties+=1
        elif ours<base:wins+=1
        else:losses+=1
        ds.append(delta);ratios.append(ot/bt);times_a.append(ot);times_b.append(bt)
        detail.append({'id':rs[0]['id'],'ours':ours,'baseline':base,'improvement_percent':-delta,
                       'ours_seconds':ot,'baseline_seconds':bt})
    return {'instances':len(group),'wins_ties_losses':[wins,ties,losses],
        'mean_improvement_percent':-statistics.mean(ds) if ds else None,
        'median_improvement_percent':-statistics.median(ds) if ds else None,
        'median_time_ratio_ours_over_baseline':statistics.median(ratios) if ratios else None,
        'median_ours_seconds':statistics.median(times_a) if ds else None,
        'median_baseline_seconds':statistics.median(times_b) if ds else None,
        'largest_improvements':sorted(detail,key=lambda d:-d['improvement_percent'])[:5],
        'largest_losses':sorted(detail,key=lambda d:d['improvement_percent'])[:5]}
result={'utc':datetime.now(timezone.utc).isoformat(),'scope':'Only instances with both seeds and all three arms completed successfully; unfinished cases excluded, creating completion-time selection bias.',
        'expected_instances':sum(expected.values()),'matched_instances':len(matched),
        'completed_good_instance_seed_records':sum(len(rs) for rs in items.values()),
        'failed_instance_seed_records':excluded,'groups':{}}
for family in ['ALL',*expected]:
    rs=[r for r in matched if family=='ALL' or r[0]['family']==family]
    result['groups'][family]={'expected_instances':sum(expected.values()) if family=='ALL' else expected[family],
        'comparisons':{b:compare(rs,b) for b in ('native_fast','native_slow','best_native')}}
    if rs:
        improvements=[statistics.mean(r['arms']['ours']['raw_best']-r['arms']['ours']['objective'] for r in pair) for pair in rs]
        result['groups'][family]['cleanup_improved_instances']=sum(d>1e-7 for d in improvements)
print(json.dumps(result,indent=2))
