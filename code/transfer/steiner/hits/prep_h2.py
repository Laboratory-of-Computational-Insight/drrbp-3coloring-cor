"""Normalize the DIMACS-11 PCSPG-H2 archive into the suite format (manifest.json + instances/*.json.gz).

Usage: python3 -I prep_h2.py STEINER_DIR H2_ZIP OUT_DIR
"""
import gzip
import hashlib
import json
import re
import sys
import zipfile
from pathlib import Path

steiner, archive, out = (Path(a).resolve() for a in sys.argv[1:4])
sys.path.insert(0, str(steiner))
import prepare_full_suite as prep  # noqa: E402  (the suite's validating parser)

(out / 'instances').mkdir(parents=True, exist_ok=True)
manifest = []
with zipfile.ZipFile(archive) as z:
    for info in sorted(z.infolist(), key=lambda i: i.filename):
        if info.is_dir() or Path(info.filename).name.startswith('.'):
            continue
        raw = z.read(info)
        g = prep.parse(raw.decode('utf-8', errors='replace'))
        ident = 'H2__' + re.sub(r'[^A-Za-z0-9_.-]', '_', Path(info.filename).name)
        g.update(id=ident, family='H2', original_name=info.filename, source_sha256=hashlib.sha256(raw).hexdigest())
        dest = out / 'instances' / (ident + '.json.gz')
        with gzip.open(dest, 'wt') as f:
            json.dump(g, f, separators=(',', ':'))
        manifest.append({'id': ident, 'family': 'H2', 'original_name': info.filename, 'source_archive': archive.name,
                         'source_sha256': g['source_sha256'], 'n': len(g['prizes']), 'm': len(g['edges']),
                         'path': 'instances/' + dest.name})
(out / 'manifest.json').write_text(json.dumps({
    'instances': manifest,
    'archives': [{'archive': archive.name, 'sha256': hashlib.sha256(archive.read_bytes()).hexdigest()}]}, indent=2))
print(len(manifest), 'instances;', ', '.join(f"{r['id']} n={r['n']} m={r['m']}" for r in manifest))
