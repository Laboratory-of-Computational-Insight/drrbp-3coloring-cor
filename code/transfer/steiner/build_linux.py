"""Private Linux build: untouched native executable + separate experimental one."""
import concurrent.futures
import difflib
import hashlib
import json
import os
from pathlib import Path
import subprocess
import shutil
import tarfile
import build_transfer

ROOT=Path(__file__).resolve().parent

def main():
    (ROOT/'vendor').mkdir(exist_ok=True);(ROOT/'build').mkdir(exist_ok=True)
    boost_archive=ROOT/'sources/boost_1_85_0.tar.bz2'
    with boost_archive.open('rb') as f:
        digest=hashlib.sha256()
        for block in iter(lambda:f.read(1024*1024),b''):digest.update(block)
    assert digest.hexdigest()=='7009fe1faa1697476bdc7027703a2badb84e849b7b0baad5086b087b971f8617'
    if not (ROOT/'vendor/boost_1_85_0/boost/config.hpp').exists():
        subprocess.run(['tar','-xjf',str(boost_archive),'-C',str(ROOT/'vendor'),
            'boost_1_85_0/boost','boost_1_85_0/libs/program_options/src','boost_1_85_0/LICENSE_1_0.txt'],check=True)
    archive=ROOT/'sources/msgsteiner-1.3.tgz'
    assert hashlib.sha256(archive.read_bytes()).hexdigest()=='e39164290f639e7096540b2293396f2e8d549b6b1ada48ae94398ded84fde48e'
    if not (ROOT/'vendor/msgsteiner-1.3/ms.cpp').exists():
        subprocess.run(['tar','-xzf',str(archive),'-C',str(ROOT/'vendor')],check=True)
    native,out=build_transfer.generate()
    ms=(out/'ms.cpp').read_text().replace('#include <cstdlib>','#include <cstdlib>\n#include <chrono>')
    ms=ms.replace('int it = 0;','int it = 0;\n\tauto ak_start = std::chrono::steady_clock::now();')
    ms=ms.replace('<< rootid << std::endl;',
        '<< rootid << " elapsed=" << std::chrono::duration<double>(std::chrono::steady_clock::now()-ak_start).count() << " iteration=" << it << std::endl;')
    needle='\treturn cbest;'
    assert ms.count(needle)==1
    ms=ms.replace(needle,'''    std::cerr << "AK_STOP phase=" << (std::getenv("AK_CHOOSING_ROOT") ? "root" : "solve")
        << " iterations=" << std::min(it+1,maxit)
        << " reason=" << (coincide >= decision ? "stable_objective" : (err <= tolerance ? "message_residual" : "iteration_cap"))
        << " residual=" << err << " stable=" << coincide
        << " seconds=" << std::chrono::duration<double>(std::chrono::steady_clock::now()-ak_start).count() << std::endl;
'''+needle)
    driver=(out/'msgsteiner.cpp').read_text()
    driver=driver.replace('M.output_tree(c);','{ std::cout << "AK_FINAL " << M.rootid << std::endl; M.output_tree(c); }')
    (out/'ms.cpp').write_text(ms);(out/'msgsteiner.cpp').write_text(driver)
    patch=''
    for name,new in [('ms.cpp',ms),('msgsteiner.cpp',driver)]:
        patch+=''.join(difflib.unified_diff((native/name).read_text().splitlines(True),new.splitlines(True),
            fromfile='native/'+name,tofile='transfer/'+name))
    (out/'changes.patch').write_text(patch)
    flags=['g++','-O2','-std=c++14','-fopenmp','-Wno-deprecated-declarations',
           '-I'+str(native),'-I'+str(ROOT/'vendor/boost_1_85_0')]
    sources=sorted((ROOT/'vendor/boost_1_85_0/libs/program_options/src').glob('*.cpp'))
    jobs=[(p,ROOT/'build'/('boost_'+p.stem+'.o')) for p in sources]
    jobs += [(native/'mes.cpp',ROOT/'build/mes.o'),(native/'ms.cpp',ROOT/'build/native-ms.o'),
             (native/'msgsteiner.cpp',ROOT/'build/native-main.o'),
             (out/'ms.cpp',ROOT/'build/transfer-ms.o'),(out/'msgsteiner.cpp',ROOT/'build/transfer-main.o')]
    def compile_one(pair):
        source,obj=pair
        if not obj.exists() or obj.stat().st_mtime < source.stat().st_mtime:
            p=subprocess.run(flags+['-c',str(source),'-o',str(obj)],capture_output=True,text=True)
            (ROOT/'logs'/('build-'+obj.stem+'.log')).write_text(p.stdout+p.stderr)
            if p.returncode:raise RuntimeError(p.stderr[-4000:])
        print('built',obj.name,flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(compile_one,jobs))
    common=[str(ROOT/'build'/('boost_'+p.stem+'.o')) for p in sources]+[str(ROOT/'build/mes.o')]
    (ROOT/'build/lib').mkdir(exist_ok=True)
    for library in ('libgomp.so.1','libstdc++.so.6','libgcc_s.so.1'):
        path=subprocess.check_output(['g++','-print-file-name='+library],text=True).strip()
        if not Path(path).is_file():path='/usr/lib64/'+library
        shutil.copyfile(path,ROOT/'build/lib'/library)
    for label in ('native','transfer'):
        cmd=['g++','-fopenmp',*common,
            str(ROOT/'build'/(label+'-ms.o')),str(ROOT/'build'/(label+'-main.o')),
            '-Wl,-rpath,$ORIGIN/lib','-o',str(ROOT/'build'/('msgsteiner-'+label))]
        subprocess.run(cmd,check=True)
    (ROOT/'build/linux-manifest.json').write_text(json.dumps({'flags':flags,
        'patch_sha256':hashlib.sha256(patch.encode()).hexdigest(),
        'compiler':subprocess.check_output(['g++','--version'],text=True).splitlines()[0]},indent=2))
    print('Linux build complete',flush=True)

if __name__=='__main__':main()
