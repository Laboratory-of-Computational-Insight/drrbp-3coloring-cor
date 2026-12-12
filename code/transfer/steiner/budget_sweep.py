"""Run two predeclared larger-budget tiers without overwriting the pilot."""
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parent
TIERS=[('budget-medium',5,20),('budget-large',20,60)]
for tag,k,h in TIERS:
    print(time.strftime('%Y-%m-%d %H:%M:%S'), 'starting',tag,'K',k,'H',h,flush=True)
    subprocess.run([sys.executable,'-u','hard_benchmarks.py','--workers','2',
                    '--k-budget',str(k),'--h-budget',str(h),'--tag',tag],cwd=ROOT,check=True)
    with (ROOT/'logs'/f'{tag}-summary.log').open('w') as log:
        subprocess.run([sys.executable,'summarize_hard.py','--tag',tag],cwd=ROOT,
                        stdout=log,stderr=subprocess.STDOUT,check=True)
    print(time.strftime('%Y-%m-%d %H:%M:%S'),'finished',tag,flush=True)
print('All larger-budget tiers completed',flush=True)
