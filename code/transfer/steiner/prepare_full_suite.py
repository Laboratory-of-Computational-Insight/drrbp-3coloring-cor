"""Validate and normalize every original archive member; no generated graphs."""
from collections import Counter
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import re
import tarfile
import zipfile

ROOT=Path(__file__).resolve().parent
ARCHIVES=[('KP.zip','KP'),('SteinCD.tgz','CD'),('E.tgz','E'),
          ('PCSPG-H.zip','H'),('PCSPG-i640.zip','i640'),('PCSPG-RANDOM.zip','RANDOM')]

def parse(text):
    lines=text.splitlines()
    native=any(s.strip()=='node' for s in lines)
    prizes={}; edges=[]; n=None; declared_edges=None; state=None
    for line in lines:
        f=line.split()
        if not f or f[0].startswith('#'): continue
        if native:
            if f[0] in ('node','link','ring'): state=f[0];continue
            if state=='node': prizes[int(f[0])-1]=float(f[3])
            elif state=='link':edges.append((int(f[1])-1,int(f[2])-1,float(f[3])))
            else:raise ValueError(line)
        else:
            if f[0]=='Nodes':n=int(f[1])
            elif f[0]=='Edges':declared_edges=int(f[1])
            elif f[0]=='E' and len(f)==4:edges.append((int(f[1])-1,int(f[2])-1,float(f[3])))
            elif f[0]=='TP':prizes[int(f[1])-1]=float(f[2])
    n=n or len(prizes)
    assert n and edges
    assert all(0<=v<n and math.isfinite(p) and p>=0 for v,p in prizes.items())
    assert all(0<=u<n and 0<=v<n and u!=v and math.isfinite(c) and c>=0 for u,v,c in edges)
    assert len({(min(u,v),max(u,v)) for u,v,c in edges})==len(edges)
    if declared_edges is not None:assert len(edges)==declared_edges
    if native:assert set(prizes)==set(range(n))
    return {'prizes':[prizes.get(v,0) for v in range(n)],'edges':edges}

def main():
    target=ROOT/'full_suite'; (target/'instances').mkdir(parents=True,exist_ok=True)
    manifest=[]; provenance=[]
    for name,group in ARCHIVES:
        archive=ROOT/'sources'/name
        provenance.append({'archive':name,'sha256':hashlib.sha256(archive.read_bytes()).hexdigest()})
        if name.endswith('.zip'):
            with zipfile.ZipFile(archive) as z:
                members=[(p.filename,z.read(p)) for p in z.infolist() if not p.is_dir()]
        else:
            with tarfile.open(archive) as t:
                members=[(p.name,t.extractfile(p).read()) for p in t.getmembers() if p.isfile()]
        for member,raw in sorted(members):
            filename=Path(member).name
            if filename.startswith('.'):continue
            g=parse(raw.decode('utf-8',errors='replace'))
            if group=='KP':family=filename[0]
            elif group=='CD':family=re.search(r'stein([cd])',filename).group(1).upper()
            else:family=group
            identity=family+'__'+re.sub(r'[^A-Za-z0-9_.-]','_',filename)
            g.update(id=identity,family=family,original_name=member,
                     source_sha256=hashlib.sha256(raw).hexdigest())
            dest=target/'instances'/(identity+'.json.gz')
            with gzip.open(dest,'wt') as out:json.dump(g,out,separators=(',',':'))
            manifest.append({'id':identity,'family':family,'original_name':member,
                'source_archive':name,'source_sha256':g['source_sha256'],
                'n':len(g['prizes']),'m':len(g['edges']),
                'path':'instances/'+dest.name,
                'reference':{'value':None,'status':'not_yet_verified','source':None}})
    assert len({r['id'] for r in manifest})==len(manifest)
    result={'instances':manifest,'archives':provenance,'family_counts':dict(Counter(r['family'] for r in manifest))}
    (target/'manifest.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({'total':len(manifest),'families':result['family_counts'],
        'largest_n':max(r['n'] for r in manifest),'largest_m':max(r['m'] for r in manifest)},indent=2))

if __name__=='__main__':main()
