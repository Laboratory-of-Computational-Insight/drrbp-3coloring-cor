"""Build a separate instrumented variant; downloaded/native sources stay intact."""
import difflib
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parent

def generate():
    native = ROOT / 'vendor/msgsteiner-1.3'
    out = ROOT / 'build/transfer'
    out.mkdir(parents=True, exist_ok=True)
    text = (native / 'ms.cpp').read_text()
    changed = text.replace('#include "ms.hpp"', '#include "ms.hpp"\n#include <cstdlib>')
    needle = '\t\tout.reduce();\n'
    assert changed.count(needle) == 1
    changed = changed.replace(needle, needle + '''
        // Experimental damping of normalized cavity states. Reinforcement
        // fields F and G retain their native updates (not cavity marginals).
        static const double alpha = std::getenv("AK_DAMPING") ?
            std::atof(std::getenv("AK_DAMPING")) : 0.0;
        if (alpha > 0) {
            old.reduce();
            auto blend = [](double fresh, double previous) {
                return fresh < -inf/2 ? fresh :
                    (previous < -inf/2 ? fresh : (1-alpha)*fresh + alpha*previous);
            };
            out.B = blend(out.B, old.B);
            out.D = blend(out.D, old.D);
            for (int d = 0; d < depth; ++d) {
                out.A[d] = blend(out.A[d], old.A[d]);
                out.E[d] = blend(out.E[d], old.E[d]);
            }
            out.reduce();
        }
''')
    needle = '\t\t\t\tmincost = cost;'
    assert changed.count(needle) == 1
    changed = changed.replace(needle, needle + '''
                if (std::getenv("AK_ANYTIME") && rootid < num_vertices(g)-1) {
                    std::cout << "AK_BEGIN " << rootid << std::endl;
                    output_tree(cbest);
                    std::cout << "AK_END" << std::endl;
                }
''')
    # The artificial root is last, but a legitimate chosen root can also be
    # last in rooted tests: root-stage flag is the precise discriminator.
    changed = changed.replace('rootid < num_vertices(g)-1', '!std::getenv("AK_CHOOSING_ROOT")')
    changed = changed.replace('cerr << "Choosing root..." << endl;',
        'setenv("AK_CHOOSING_ROOT", "1", 1);\n\tcerr << "Choosing root..." << endl;')
    # Clear flag immediately after the root choice returns, in the driver.
    driver = (native / 'msgsteiner.cpp').read_text()
    driver_new = driver.replace('#include "ms.hpp"', '#include "ms.hpp"\n#include <cstdlib>')
    driver_new = driver_new.replace('MsgSteinerGraph::TreeChecker c = M.converge',
        'unsetenv("AK_CHOOSING_ROOT");\n\tMsgSteinerGraph::TreeChecker c = M.converge')
    (out / 'ms.cpp').write_text(changed)
    (out / 'msgsteiner.cpp').write_text(driver_new)
    patch = ''.join(difflib.unified_diff(text.splitlines(True), changed.splitlines(True),
        fromfile='native/ms.cpp', tofile='transfer/ms.cpp'))
    patch += ''.join(difflib.unified_diff(driver.splitlines(True), driver_new.splitlines(True),
        fromfile='native/msgsteiner.cpp', tofile='transfer/msgsteiner.cpp'))
    (out / 'changes.patch').write_text(patch)
    return native,out

def main():
    native,out=generate()
    flags = ['clang++', '-O2', '-std=c++14', '-Wno-deprecated-declarations',
        '-I'+str(native), '-I'+str(ROOT/'vendor/boost_1_85_0'),
        '-I/opt/homebrew/opt/libomp/include', '-Xpreprocessor', '-fopenmp']
    for name in ('ms', 'msgsteiner'):
        subprocess.run(flags + ['-c', str(out/(name+'.cpp')), '-o', str(out/(name+'.o'))], check=True)
    objects = sorted((ROOT/'vendor/boost_1_85_0/libs/program_options/src').glob('*.cpp'))
    link = ['clang++', *[str(ROOT/'build'/(p.stem+'.o')) for p in objects],
        str(ROOT/'build/mes.o'), str(out/'ms.o'), str(out/'msgsteiner.o'),
        '-L/opt/homebrew/opt/libomp/lib', '-lomp', '-Wl,-rpath,/opt/homebrew/opt/libomp/lib',
        '-o', str(ROOT/'build/msgsteiner-transfer')]
    subprocess.run(link, check=True)
    (out/'manifest.json').write_text(json.dumps({'flags':flags, 'link':link,
        'patch_sha256':hashlib.sha256(patch.encode()).hexdigest()}, indent=2))

if __name__ == '__main__':
    main()
