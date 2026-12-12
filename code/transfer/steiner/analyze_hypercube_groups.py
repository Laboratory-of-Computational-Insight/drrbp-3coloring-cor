"""Exploratory graph-anchored subgroups, all original H graphs and all budgets."""
import gzip
import json
from pathlib import Path
import statistics

ROOT=Path(__file__).resolve().parent
manifest=json.loads((ROOT/'full_suite/manifest.json').read_text())
features={}
for item in manifest['instances']:
    if item['family']!='H':continue
    with gzip.open(ROOT/'full_suite'/item['path'],'rt') as f:g=json.load(f)
    costs={c for u,v,c in g['edges']}
    features[Path(item['original_name']).stem]={'n':item['n'],
        'unit_cost':costs=={1.0},'edge_cost_values':sorted(costs)}
groups={
    'all_unit_cost':[k for k,v in features.items() if v['unit_cost']],
    'unit_cost_n_ge_512':[k for k,v in features.items() if v['unit_cost'] and v['n']>=512],
    'unit_cost_n_lt_512':[k for k,v in features.items() if v['unit_cost'] and v['n']<512],
    'all_perturbed':[k for k,v in features.items() if not v['unit_cost']],
    'perturbed_n_ge_512':[k for k,v in features.items() if not v['unit_cost'] and v['n']>=512],
}
out={'exploratory':True,'features':features,'group_members':groups,'budgets':{}}
for tag,budget in [('hard-benchmarks',5),('budget-medium',20),('budget-large',60)]:
    records=[json.loads(s) for s in (ROOT/'results'/(tag+'.jsonl')).read_text().splitlines()]
    records=[r for r in records if r['family']=='H']
    out['budgets'][str(budget)]={}
    for label,ids in groups.items():
        assert len([r for r in records if r['id'] in ids])==2*len(ids)
        analyses={}
        for arm in ('native_single','native_repair','mixed','damped_mixed','mixed_repair','full'):
            comparisons={}
            for baseline in ('native_restarts','native_slow_restarts'):
                effects=[];details=[];wins=ties=losses=0
                for id in ids:
                    rs=[r for r in records if r['id']==id]
                    a=statistics.mean(r['arms'][arm]['objective'] for r in rs)
                    b=statistics.mean(r['arms'][baseline]['objective'] for r in rs)
                    delta=100*(b-a)/b
                    if abs(delta)<1e-7:ties+=1
                    elif delta>0:wins+=1
                    else:losses+=1
                    effects.append(delta)
                    details.append({'id':id,'n':features[id]['n'],'ours_objective':a,
                        'baseline_objective':b,'improvement_percent':delta,
                        'ours_fallback_runs':sum(r['arms'][arm]['fallback_only'] for r in rs),
                        'baseline_fallback_runs':sum(r['arms'][baseline]['fallback_only'] for r in rs),
                        'seed_improvement_percent':[100*(r['arms'][baseline]['objective']-r['arms'][arm]['objective'])/r['arms'][baseline]['objective'] for r in rs]})
                comparisons[baseline]={'instances':len(ids),'wins_ties_losses':[wins,ties,losses],
                    'mean_improvement_percent':statistics.mean(effects),
                    'median_improvement_percent':statistics.median(effects),'details':details}
            analyses[arm]=comparisons
        out['budgets'][str(budget)][label]=analyses
(ROOT/'results/hypercube-group-analysis-20261129.json').write_text(json.dumps(out,indent=2))
for budget,gs in out['budgets'].items():
    print('\nBudget',budget)
    for g,arms in gs.items():
        x=arms['full']['native_restarts']
        print(g,'n',x['instances'],'WTL',x['wins_ties_losses'],'gain',round(x['mean_improvement_percent'],3))
    for a in gs['unit_cost_n_ge_512']:
        x=gs['unit_cost_n_ge_512'][a]['native_restarts']
        print(' LARGE UNIT',a,x['wins_ties_losses'],round(x['mean_improvement_percent'],3))
print('\nLarge unit 60sec details',out['budgets']['60']['unit_cost_n_ge_512']['full']['native_restarts']['details'])
