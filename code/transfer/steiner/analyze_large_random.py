"""Fixed large-graph screen plus transparent input-parameter/prefix breakdowns."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import statistics as st

ROOT=Path(__file__).resolve().parent
path=ROOT/'results/tradeoffs-largegraph-20261129.json'
data=json.loads(path.read_text())
manifest=json.loads((ROOT/'full_suite/manifest.json').read_text())
items=[r for r in manifest['instances'] if r['family']=='RANDOM']
grouped=defaultdict(list)
for r in data['rows']:
    if r['family']=='RANDOM':grouped[r['id']].append(r)
matched={k:rs for k,rs in grouped.items() if len(rs)==2 and {r['seed'] for r in rs}=={101,202}}

def parameter(r):
    return next(p for p in ('1.2','1.5','2','3') if r['id'].endswith('Graph.'+p+'.stp'))

def output(r,stage):
    cs=r['arms']['ours']['calls']
    if stage=='damping_only':return cs[0]['raw_objective'],cs[0]['seconds']
    k={'first_cleaned':1,'first_two':2,'first_three':3,'full':4}[stage]
    return min(c['objective'] for c in cs[:k]),sum(c['total_seconds'] for c in cs[:k])

def compare(ids,stage,baseline):
    details=[];counts=[0,0,0];faster=half=half_both=equal_each=0
    for identity in ids:
        rs=sorted(matched[identity],key=lambda r:r['seed'])
        aa=[output(r,stage) for r in rs]
        bb=[(r['arms'][baseline]['objective'],r['arms'][baseline]['seconds']) for r in rs]
        a=st.mean(x[0] for x in aa);b=st.mean(x[0] for x in bb)
        at=st.mean(x[1] for x in aa);bt=st.mean(x[1] for x in bb)
        tolerance=1e-7*max(1,abs(b))
        counts[1 if abs(a-b)<=tolerance else 0 if a<b else 2]+=1
        faster+=bt>at
        half+=a<=b+tolerance and at<=.5*bt
        half_both+=all(x[0]<=y[0]+1e-7*max(1,abs(y[0])) and x[1]<=.5*y[1] for x,y in zip(aa,bb))
        equal_each+=all(x[0]==y[0] for x,y in zip(aa,bb))
        details.append({'id':identity,'n':rs[0]['n'],'parameter':parameter(rs[0]),
            'ours_objective':a,'baseline_objective':b,'ours_seconds':at,
            'baseline_seconds':bt,'speedup':bt/at,'improvement_percent':100*(b-a)/b,
            'seed_results':[{'seed':r['seed'],'ours_objective':x[0],'baseline_objective':y[0],
                             'ours_seconds':x[1],'baseline_seconds':y[1]} for r,x,y in zip(rs,aa,bb)]})
    return {'instances':len(details),'wins_ties_losses':counts,
        'median_paired_speedup':st.median(d['speedup'] for d in details) if details else None,
        'mean_objective_improvement_percent':st.mean(d['improvement_percent'] for d in details) if details else None,
        'faster_instances':faster,'same_or_better_at_half_time':half,
        'same_or_better_at_half_time_each_seed':half_both,'exact_equal_objective_each_seed':equal_each,
        'details':details}

definitions={'all_random':lambda r:True,'large_n_ge_8000':lambda r:r['n']>=8000,
             'smaller_n_lt_8000':lambda r:r['n']<8000,
             'higher_prize_lambda_2_or_3':lambda r:parameter(r) in ('2','3')}
for p in ('1.2','1.5','2','3'):
    definitions['lambda_'+p]=lambda r,p=p:parameter(r)==p
for n in (8000,10000,12000,14000):
    definitions['n_'+str(n)]=lambda r,n=n:r['n']==n
result={'snapshot_utc':data['utc'],'input_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
    'exploratory':True,'notes':[
        'Large-size group was fixed before retrieving full measurements; other parameter strata and fixed prefixes are exploratory.',
        'Use only both-seed complete cases; missing membership is explicit. Time includes all runs/root selection and cleanup for each fixed prefix.',
        'Baseline native_slow uses rho=1e-5; native_fast uses rho=1e-3. Damping-only first run shares rho/seed with native_slow.',
        'Effect-size evidence on fixed benchmarks is not a new statistically confirmed out-of-sample claim.',
        'Report all parameter strata and the fast baseline to avoid claiming overall dominance from a weak configuration.'
    ],'groups':{}}
for label,predicate in definitions.items():
    expected=[r for r in items if predicate(r)]
    ids=sorted(r['id'] for r in expected if r['id'] in matched)
    result['groups'][label]={'expected_instances':len(expected),'matched_instances':len(ids),
        'missing_instances':[r['id'] for r in expected if r['id'] not in matched],
        'native_selected_fraction_median':st.median(st.mean(r['arms']['native_slow']['selected_fraction'] for r in matched[i]) for i in ids) if ids else None,
        'comparisons':{base:{stage:compare(ids,stage,base) for stage in ('damping_only','first_cleaned','first_two','first_three','full')}
                       for base in ('native_slow','native_fast')}}
out=ROOT/'results/large-random-analysis-20261129.json'
out.write_text(json.dumps(result,indent=2))
for label,g in result['groups'].items():
    print(label, str(g['matched_instances'])+'/'+str(g['expected_instances']))
    for stage in ('full','damping_only'):
        c=g['comparisons']['native_slow'][stage]
        print(stage,'median speedup',c['median_paired_speedup'],'WTL',c['wins_ties_losses'],
              'half-time matches',c['same_or_better_at_half_time'])
print('Saved',out)
