#!/usr/bin/env python3
"""Offline reproduction from archived model outputs, scores and aggregate records."""
import argparse
import filecmp
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
ENV = {k:v for k,v in os.environ.items() if not k.startswith('IDIOLECTS_') and k != 'PYTHONPATH'}
ENV.update(PYTHONDONTWRITEBYTECODE='1', PYTHONUTF8='1', PYTHON=sys.executable,
           OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
           NUMEXPR_NUM_THREADS='1', PYTHONNOUSERSITE='1')


def run(root, cmd, *args):
    print('Running', cmd, flush=True)
    prefix = ['bash'] if cmd.endswith('.sh') else [sys.executable, '-B']
    subprocess.run([*prefix, root/cmd, *args], cwd=root, env=ENV, check=True)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def workbook(original, rebuilt):
    import openpyxl
    a, b = [openpyxl.load_workbook(x, read_only=True, data_only=False)
            for x in (original, rebuilt)]
    try:
        require(a.sheetnames == b.sheetnames, 'Workbook sheets differ')
        for sheet in a.sheetnames:
            x, y = a[sheet], b[sheet]
            require((x.max_row,x.max_column)==(y.max_row,y.max_column), sheet)
            for i,(left,right) in enumerate(zip(x.values,y.values),1):
                for j,(u,v) in enumerate(zip(left,right),1):
                    if isinstance(u,(float,int)) and isinstance(v,(float,int)):
                        if math.isclose(u,v,abs_tol=1e-9,rel_tol=0):
                            continue
                    require(u==v, f'Workbook mismatch in {sheet}, row {i}, column {j}')
        print('Matched values and formulas on',len(a.sheetnames),'workbook sheets.',flush=True)
    finally:
        a.close()
        b.close()


def rebuild(copy):
    # Exclude derived outputs so a missing production step cannot pass by reading a shipped result.
    orig = ROOT/'code/analysis'
    created = sorted(p for p in orig.iterdir() if p.suffix in {'.csv','.json','.npz','.xlsx'})
    inputs = [line.split('  ',1)[1] for line in (ROOT/'MANIFEST.sha256').read_text().splitlines()]
    for name in inputs:
        if ROOT/name in created:
            continue
        target = copy/name
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(ROOT/name,target)
    run(copy,'code/analysis/reproduce.sh')
    for path in created:
        actual = copy/path.relative_to(ROOT)
        if path.suffix == '.xlsx':
            workbook(path,actual)
        else:
            require(filecmp.cmp(path,actual,shallow=False), 'A1–A3 byte mismatch in '+path.name)
    print('Rebuilt and matched',len(created)-1,'A1–A3 CSV, JSON and NPZ files byte for byte.',flush=True)


def verify(source, out):
    run(source,'replication/human.py')
    run(source,'replication/check_index.py')
    run(source,'replication/check_records.py')
    run(source,'replication/check_context.py')
    generated = out/'generated'
    run(source,'replication/build_assets.py','--release',source,'--output',generated)
    reference = source/'results/generated'
    files = sorted(p.name for p in reference.iterdir())
    require(len(files)==88 and files==sorted(p.name for p in generated.iterdir()), 'Asset file list differs')
    for name in files:
        require(filecmp.cmp(reference/name,generated/name,shallow=False), 'Asset mismatch in '+name)
    print('Matched all 88 generated files byte for byte.',flush=True)
    extra = out/'replication'
    run(source,'replication/additional.py',source,extra)
    run(source,'replication/cluster_tost.py',source,extra/'cluster_tost.csv')
    for name in ['additional.json','intervals.json','cluster_tost.csv']:
        require(filecmp.cmp(source/'results/replication'/name,extra/name,shallow=False),
                'Supplementary result mismatch in '+name)
    print('Matched additional statistics, original intervals and cluster TOST.',flush=True)
    run(source,'replication/check_prose.py',source,extra)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,help='Keep regenerated assets and diagnostics in a new directory outside the release')
    parser.add_argument('--full',action='store_true',help='Also refit classifiers and mixed models, rebuild A1–A3 from scores')
    args = parser.parse_args()
    if not __debug__ or ENV.get('PYTHONOPTIMIZE'):
        parser.error('Run with Python assertions enabled.')
    if args.output:
        dest = args.output.resolve()
        if dest.exists() or dest.is_relative_to(ROOT):
            parser.error('Choose a new output directory outside the release.')
    run(ROOT,'verify_manifest.py')
    if args.full:
        r = shutil.which(os.environ.get('IDIOLECTS_RSCRIPT','Rscript'))
        if not r or not shutil.which('bash'):
            parser.error('Full mode requires Bash and Rscript with lme4. See README.md.')
        ENV['IDIOLECTS_RSCRIPT'] = str(Path(r).absolute())
    for stored, copy in [('analysis','expected'),('mixed','mixed')]:
        require((ROOT/f'data/results/paper/{stored}.json').read_bytes() ==
                (ROOT/f'replication/core/{copy}.json').read_bytes(), stored+' archived copies differ')
    run(ROOT,'replication/core/check.py',*(['--mixed'] if args.full else []))
    with tempfile.TemporaryDirectory(prefix='replication-') as temp:
        tmp = Path(temp)
        if args.full:
            run(ROOT,'replication/core/classify.py','--check')
            source = tmp/'source'
            rebuild(source)
        else:
            source = ROOT
            run(source,'code/analysis/verify.py')
        verify(source,tmp/'output')
        if args.output:
            shutil.copytree(tmp/'output',dest)
            print('Saved generated assets and diagnostics to',dest)
    print('PASS', 'full' if args.full else 'quick',flush=True)


if __name__ == '__main__':
    main()
