"""Paired summaries; instances (not replicate runs) are the reporting unit."""
import json
from pathlib import Path
import statistics
import argparse

ROOT=Path(__file__).resolve().parent
parser=argparse.ArgumentParser()
parser.add_argument('--tag',default='hard-benchmarks')
args=parser.parse_args()
records=[json.loads(s) for s in (ROOT/'results'/f'{args.tag}.jsonl').read_text().splitlines()]
groups={}
for family in ('K','H'):
    subset=[r for r in records if r['family']==family]
    groups[family]={'completed_instance_seed_pairs':len(subset),'comparisons':{}}
    if not subset: continue
    arms=list(subset[0]['arms'])
    for baseline in ('native_single','native_restarts','native_slow_restarts'):
        for arm in arms:
            if baseline==arm: continue
            values={}
            for r in subset:
                values.setdefault(r['id'],[]).append((
                    r['arms'][baseline]['objective'],r['arms'][arm]['objective']))
            deltas=[]; wins=ties=losses=0
            for pairs in values.values():
                b=statistics.mean(p[0] for p in pairs)
                a=statistics.mean(p[1] for p in pairs)
                d=100*(a-b)/max(abs(b),1e-9); deltas.append(d)
                if abs(d)<1e-7: ties+=1
                elif d<0: wins+=1
                else: losses+=1
            groups[family]['comparisons'][arm+' vs '+baseline]={
                'instances':len(values),'wins_ties_losses':[wins,ties,losses],
                'mean_objective_change_percent':statistics.mean(deltas),
                'median_objective_change_percent':statistics.median(deltas)}
    groups[family]['fallback_only']={a:sum(r['arms'][a]['fallback_only'] for r in subset) for a in arms}
    groups[family]['nonzero_exits']={a:sum(c['returncode'] not in (None,0)
        for r in subset for c in r['arms'][a]['attempts']) for a in arms}
    groups[family]['median_seconds']={a:statistics.median(r['arms'][a]['seconds'] for r in subset) for a in arms}
out=ROOT/'results'/('hard-summary.json' if args.tag=='hard-benchmarks' else f'{args.tag}-summary.json')
out.write_text(json.dumps(groups,indent=2))
print(json.dumps(groups,indent=2))
