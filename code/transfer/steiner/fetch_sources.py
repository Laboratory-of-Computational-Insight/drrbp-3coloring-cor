"""Fetch original third-party dependencies/data with recorded SHA-256 checks."""
import argparse
import hashlib
import json
from pathlib import Path
import tarfile
import urllib.request

ROOT=Path(__file__).resolve().parent
p=argparse.ArgumentParser()
p.add_argument('--accept-msgsteiner-terms',action='store_true',
               help='Confirm you reviewed the MSGSTEINER institution/noncommercial conditions')
args=p.parse_args()
if not args.accept_msgsteiner_terms:
    p.error('Review https://staff.polito.it/alfredo.braunstein/code/2010/08/19/msgsteiner.html and its archive LICENSE first.')
m=json.loads((ROOT/'full_suite/manifest.json').read_text())
expected={a['archive']:a['sha256'] for a in m['archives']}
urls={n:'https://ivanaljubic.github.io/docs/pcstp/instances/'+n for n in ['KP.zip','SteinCD.tgz','E.tgz']}
urls.update({n:'https://dimacs11.zib.de/instances/'+n for n in ['PCSPG-H.zip','PCSPG-i640.zip','PCSPG-RANDOM.zip']})
urls['msgsteiner-1.3.tgz']='https://staff.polito.it/alfredo.braunstein/code/msgsteiner-1.3.tgz'
urls['boost_1_85_0.tar.bz2']='https://archives.boost.io/release/1.85.0/source/boost_1_85_0.tar.bz2'
expected.update({'msgsteiner-1.3.tgz':'e39164290f639e7096540b2293396f2e8d549b6b1ada48ae94398ded84fde48e',
                 'boost_1_85_0.tar.bz2':'7009fe1faa1697476bdc7027703a2badb84e849b7b0baad5086b087b971f8617'})
(ROOT/'sources').mkdir(exist_ok=True)
(ROOT/'vendor').mkdir(exist_ok=True)
(ROOT/'logs').mkdir(exist_ok=True)
(ROOT/'build').mkdir(exist_ok=True)
for name,url in urls.items():
    target=ROOT/'sources'/name
    if not target.exists():
        print('Downloading',url,flush=True)
        urllib.request.urlretrieve(url,target)
    assert hashlib.sha256(target.read_bytes()).hexdigest()==expected[name],name+' checksum mismatch'
    print('Verified',name)
for name,directory in [('msgsteiner-1.3.tgz','msgsteiner-1.3'),('boost_1_85_0.tar.bz2','boost_1_85_0')]:
    if not (ROOT/'vendor'/directory).exists():
        with tarfile.open(ROOT/'sources'/name) as tar:
            tar.extractall(ROOT/'vendor',filter='data')
print('Sources prepared. Benchmark normalization: python3 prepare_full_suite.py')
