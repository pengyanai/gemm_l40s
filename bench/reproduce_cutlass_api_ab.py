import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def main():
    root = Path(__file__).resolve().parents[1]
    records = root / 'bench/data/cutlass_api_ab'
    manifest = json.loads((records / 'manifest.json').read_text())
    destination = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else root / 'build/cutlass_api_ab'
    destination.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, GEMM_ARCH='8.9')
    with tempfile.TemporaryDirectory(prefix='gemm_cutlass_ab_') as temporary:
        work = Path(temporary) / 'source'
        shutil.copytree(root, work, ignore=shutil.ignore_patterns('.git', 'build', 'build_tests', 'build_fp8_tests', '__pycache__', '.pytest_cache'))
        for path, item in manifest['common'].items():
            if 'patch' in item:
                subprocess.run(['patch', '-p1', '-i', str(records / item['patch'])], cwd=work, check=True)
            assert hashlib.sha256((work / path).read_bytes()).hexdigest() == item['sha256'], path
        header = work / 'gemm_l40s/csrc/gemm_fp8_tn.cuh'
        final = header.read_bytes()
        assert hashlib.sha256(final).hexdigest() == manifest['source_sha256'], 'stage patch base changed'
        paths = []
        for stage, item in manifest['stages'].items():
            header.write_bytes(final)
            if 'patch' in item:
                subprocess.run(['patch', '-p1', '-i', str(records / item['patch'])], cwd=work, check=True)
            header.touch()
            assert hashlib.sha256(header.read_bytes()).hexdigest() == item['sha256'], stage
            subprocess.run([sys.executable, '-c', 'import gemm_l40s.ops'], cwd=work, env=env, check=True)
            binary = destination / (stage + '.so')
            shutil.copy2(work / 'build/gemm_l40s.so', binary)
            paths.append(str(binary))
        subprocess.run([sys.executable, str(root / 'bench/cutlass_api_ab.py'), *paths], cwd=destination, env=env, check=True)


if __name__ == '__main__':
    main()
