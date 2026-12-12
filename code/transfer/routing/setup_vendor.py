"""Fetch pinned authors' repositories; no third-party source is redistributed."""
from pathlib import Path
import shutil
import subprocess

ROOT=Path(__file__).resolve().parent
repos={'AMP-R':('https://github.com/bmjeong/AMP-R.git','1a23931733e1956642b2063a61ef328b1790288f'),
       'TAS_AMP':('https://github.com/bmjeong/TAS_AMP.git','af1a57ec83d3b8b348676df1ad41197a8b77bab7')}
for name,(url,commit) in repos.items():
    dest=ROOT/'vendor'/name
    if not dest.exists():
        subprocess.run(['git','clone',url,str(dest)],check=True)
        subprocess.run(['git','-C',str(dest),'checkout','--detach',commit],check=True)
    actual=subprocess.check_output(['git','-C',str(dest),'rev-parse','HEAD'],text=True).strip()
    assert actual==commit,f'{name}: expected {commit}, got {actual}; existing checkout preserved'
build=ROOT/'build';build.mkdir(exist_ok=True)
binary=build/'LKH'
if not binary.exists():
    shutil.copy2(ROOT/'vendor/AMP-R/functions/LKH-3.0.6/LKH',binary)
    binary.chmod(binary.stat().st_mode | 0o100)
print('Pinned sources ready. Included LKH binary is macOS ARM64; compile LKH separately for Linux.')
