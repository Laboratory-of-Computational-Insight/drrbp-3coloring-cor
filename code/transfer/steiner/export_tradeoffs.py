"""Compact read-only export for quality/time and fixed-prefix analysis."""
from datetime import datetime,timezone
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
rows=[]
for p in (ROOT/'results/instances').glob('*.json'):
    r=json.loads(p.read_text())
    if not all(a['status']=='ok' for a in r['arms'].values()):continue
    arms={}
    for name,a in r['arms'].items():
        arms[name]={'objective':a['objective'],'seconds':a['seconds'],
          'calls':[{k:c.get(k) for k in ('rate','seed','raw_objective','objective','seconds','total_seconds','repair_seconds')}
                   for c in a['calls']]}
        if name!='ours':
            arms[name]['selected_fraction']=a['calls'][0]['verification']['selected_vertices']/r['n']
    rows.append({k:r[k] for k in ('id','family','seed','n','m')}|{'arms':arms})
print(json.dumps({'utc':datetime.now(timezone.utc).isoformat(),'rows':rows}))
