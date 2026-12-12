"""Exploratory fixed-family, fixed-prefix and quality/time screens; no tuning."""
from collections import defaultdict
import json
from pathlib import Path
import statistics
import argparse

ROOT=Path(__file__).resolve().parent
parser=argparse.ArgumentParser()
parser.add_argument('--input',default='results/tradeoffs-20261129.json')
parser.add_argument('--output',default='results/tradeoff-analysis-20261129.json')
args=parser.parse_args()
data=json.loads((ROOT/args.input).read_text())
by_id=defaultdict(list)
for r in data['rows']:by_id[r['id']].append(r)
matched=[rs for rs in by_id.values() if len(rs)==2 and {r['seed'] for r in rs}=={101,202}]

def stage(r,name):
    cs=r['arms']['ours']['calls']
    if name=='damping_only':return cs[0]['raw_objective'],cs[0]['seconds']
    k={'first_cleaned':1,'first_two':2,'first_three':3,'full':4}[name]
    return min(c['objective'] for c in cs[:k]),sum(c['total_seconds'] for c in cs[:k])

def summarize(group,name,baseline='native_slow'):
    deltas=[];ratios=[];half=[];strict_half=[];dominates=[];wins=ties=losses=0;details=[]
    for rs in group:
        aa=[stage(r,name) for r in rs]
        bb=[(r['arms'][baseline]['objective'],r['arms'][baseline]['seconds']) for r in rs]
        a=statistics.mean(v[0] for v in aa);b=statistics.mean(v[0] for v in bb)
        at=statistics.mean(v[1] for v in aa);bt=statistics.mean(v[1] for v in bb)
        delta=100*(b-a)/max(abs(b),1e-9);ratio=at/bt
        equal=abs(a-b)<=1e-7*max(1,abs(b))
        if equal:ties+=1
        elif a<b:wins+=1
        else:losses+=1
        good=a<=b+1e-7*max(1,abs(b))
        if good and ratio<=1:dominates.append(rs[0]['id'])
        if good and ratio<=.5:half.append(rs[0]['id'])
        if all(x[0]<=y[0]+1e-7*max(1,abs(y[0])) and x[1]<=.5*y[1] for x,y in zip(aa,bb)):
            strict_half.append(rs[0]['id'])
        deltas.append(delta);ratios.append(ratio)
        details.append({'id':rs[0]['id'],'family':rs[0]['family'],'ours':a,'baseline':b,
            'ours_seconds':at,'baseline_seconds':bt,'time_ratio':ratio,'improvement_percent':delta})
    return {'instances':len(group),'wins_ties_losses':[wins,ties,losses],
        'mean_improvement_percent':statistics.mean(deltas) if deltas else None,
        'median_improvement_percent':statistics.median(deltas) if deltas else None,
        'median_time_ratio':statistics.median(ratios) if ratios else None,
        'same_or_better_and_faster':len(dominates),
        'same_or_better_at_half_time':len(half),
        'same_or_better_at_half_time_in_each_seed':len(strict_half),
        'half_time_ids':half,'strict_half_time_ids':strict_half,
        'half_time_details':sorted([d for d in details if d['id'] in half],key=lambda d:d['time_ratio'])}

groups={'ALL':matched}
for f in ('K','P','C','D','E','H','i640','RANDOM'):
    groups[f]=[rs for rs in matched if rs[0]['family']==f]
groups['sparse_CDE_degree_le_4']=[rs for rs in matched if rs[0]['family'] in ('C','D','E') and 2*rs[0]['m']/rs[0]['n']<=4]
groups['dense_CDE_degree_ge_10']=[rs for rs in matched if rs[0]['family'] in ('C','D','E') and 2*rs[0]['m']/rs[0]['n']>=10]
for label,low,high in [('small_native_tree',0,.1),('medium_native_tree',.1,.5),('large_native_tree',.5,1.01)]:
    groups[label]=[rs for rs in matched if low<=statistics.mean(r['arms']['native_slow']['selected_fraction'] for r in rs)<high]
result={'snapshot_utc':data['utc'],'matched_instances':len(matched),'exploratory':True,
    'note':'Quality/time conditions use per-instance means of two seeds; a separate stricter count requires the condition in each seed. Families and fixed prefixes are all reported, not selected by outcome. Numerical quality tolerance 1e-7 relative. Incomplete instances remain excluded.',
    'groups':{g:{s:summarize(rs,s) for s in ('damping_only','first_cleaned','first_two','first_three','full')} for g,rs in groups.items()},
    'versus_fast':{s:summarize(matched,s,'native_fast') for s in ('damping_only','first_cleaned','full')}}
result['portfolio_vs_first_cleaned']={}
for family in ('K','P','C','D','E','H','i640','RANDOM'):
    changes=[];ratios=[];details=[]
    for rs in groups[family]:
        first=[stage(r,'first_cleaned') for r in rs];full=[stage(r,'full') for r in rs]
        a=statistics.mean(v[0] for v in full);b=statistics.mean(v[0] for v in first)
        gain=100*(b-a)/b
        ratio=statistics.mean(v[1] for v in full)/statistics.mean(v[1] for v in first)
        changes.append(gain);ratios.append(ratio)
        details.append({'id':rs[0]['id'],'improvement_percent':gain,'runtime_ratio':ratio})
    result['portfolio_vs_first_cleaned'][family]={'instances':len(changes),
        'improved_instances':sum(g>1e-5 for g in changes),
        'improved_at_least_2_percent':sum(g>=2 for g in changes),
        'mean_improvement_percent':statistics.mean(changes) if changes else None,
        'median_runtime_ratio':statistics.median(ratios) if ratios else None,
        'note':'Extra runs change both reinforcement rate and initialization. Retaining the best makes quality non-regression automatic; no isolated restart-only attribution.',
        'details':details}
(ROOT/args.output).write_text(json.dumps(result,indent=2))
for g,stages in result['groups'].items():
    print('\n'+g)
    for s in ('damping_only','first_cleaned','full'):
        x=stages[s]
        print(s,'n',x['instances'],'WTL',x['wins_ties_losses'],'mean gain',x['mean_improvement_percent'],
            'median time',x['median_time_ratio'],'half',x['same_or_better_at_half_time'],
            'strict half',x['same_or_better_at_half_time_in_each_seed'])
