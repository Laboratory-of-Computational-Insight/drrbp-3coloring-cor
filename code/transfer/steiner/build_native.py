"""Isolated native build; never modifies the downloaded authors' sources."""
import concurrent.futures
import hashlib
import json
import pathlib
import subprocess

ROOT = pathlib.Path(__file__).resolve().parent
BOOST = ROOT / 'vendor' / 'boost_1_85_0'
NATIVE = ROOT / 'vendor' / 'msgsteiner-1.3'
BUILD = ROOT / 'build'
LOGS = ROOT / 'logs'


def main():
    expected = json.loads((ROOT / 'sources/boost_1_85_0.tar.bz2.json').read_text())['sha256']
    digest = hashlib.file_digest((ROOT / 'sources/boost_1_85_0.tar.bz2').open('rb'), 'sha256').hexdigest()
    assert digest == expected
    BUILD.mkdir(exist_ok=True)
    LOGS.mkdir(exist_ok=True)
    common = ['clang++', '-O2', '-std=c++14', '-Wno-deprecated-declarations',
              '-I' + str(BOOST), '-I/opt/homebrew/opt/libomp/include',
              '-Xpreprocessor', '-fopenmp']
    sources = sorted((BOOST / 'libs/program_options/src').glob('*.cpp'))
    sources += [NATIVE / n for n in ('ms.cpp', 'mes.cpp', 'msgsteiner.cpp')]

    def compile_one(source):
        output = BUILD / (source.stem + '.o')
        command = common + ['-c', str(source), '-o', str(output)]
        if not output.exists() or output.stat().st_mtime < source.stat().st_mtime:
            result = subprocess.run(command, capture_output=True, text=True)
            (LOGS / (source.stem + '-build.log')).write_text(result.stdout + result.stderr)
            if result.returncode:
                raise RuntimeError(f'{source.name}: {result.stderr[-5000:]}')
        print('built', source.name, flush=True)
        return str(output)

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
        objects = list(executor.map(compile_one, sources))
    output = BUILD / 'msgsteiner-native'
    command = ['clang++', *objects, '-L/opt/homebrew/opt/libomp/lib', '-lomp',
               '-Wl,-rpath,/opt/homebrew/opt/libomp/lib', '-o', str(output)]
    subprocess.run(command, check=True)
    (BUILD / 'build-manifest.json').write_text(json.dumps({
        'boost_sha256': digest, 'flags': common, 'link_command': command,
        'sources': [str(p.relative_to(ROOT)) for p in sources],
    }, indent=2))
    print('executable:', output, flush=True)


if __name__ == '__main__':
    main()
