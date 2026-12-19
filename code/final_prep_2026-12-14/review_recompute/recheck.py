"""从原件向下重算并与本次留档比较。只在review_recompute目录下新建临时目录，结束后清理。"""
from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib, json, os, subprocess, sys, time
ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parents[1]
def check_docs():
    lines=(ROOT/'原件.sha256').read_text().splitlines()
    for line in lines:
        expected,file=line.split('  ',1)
        if hashlib.sha256((WORKSPACE/file).read_bytes()).hexdigest()!=expected:
            raise RuntimeError('原件已变化 '+file)
    print(f'核验原件 {len(lines)} 份',flush=True)
def compare(original, replay):
    if original.read_bytes()==replay.read_bytes():
        return '逐字节一致'
    if original.suffix=='.json' and json.loads(original.read_bytes())==json.loads(replay.read_bytes()):
        return 'JSON 值一致'
    if original.suffix=='.npz':
        import numpy as np
        with np.load(original,allow_pickle=False) as x,np.load(replay,allow_pickle=False) as y:
            if set(x.files)==set(y.files) and all(x[n].dtype==y[n].dtype and np.array_equal(x[n],y[n]) for n in x.files):
                return '各数组一致'
    return '不一致'
def main():
    check_docs()
    with TemporaryDirectory(dir=ROOT,prefix='check_') as td:
        tmp=Path(td)
        env=dict(os.environ,REVIEW_SUBDIR=td,LC_ALL='C.UTF-8',PYTHONDONTWRITEBYTECODE='1',
                 PYTHONHASHSEED='0',GIT_OPTIONAL_LOCKS='0',CUDA_VISIBLE_DEVICES='',TOKENIZERS_PARALLELISM='false',
                 TRANSFORMERS_OFFLINE='1',HF_HUB_OFFLINE='1',OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',
                 MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',TMPDIR=td,XDG_CACHE_HOME=td,MPLCONFIGDIR=td,JOBLIB_TEMP_FOLDER=td)
        # 前八步完成独立抽签与核数。最后两步才参考已有归档索引和recompute_output。
        steps='sample lengths history graph_text graph_build graph_stats extra ledger targeted chronology robust controls direct_check sources v1check integrity'.split()
        for name in steps:
            start=time.monotonic()
            result=subprocess.run([sys.executable,'-B',str(ROOT/(name+'.py'))],env=env,cwd=WORKSPACE,
                                  stdout=subprocess.PIPE,stderr=subprocess.PIPE)
            if result.returncode:
                print(result.stdout.decode('utf8','replace')[-1500:])
                print(result.stderr.decode('utf8','replace')[-2000:],file=sys.stderr)
                raise RuntimeError(name)
            if result.stderr:
                print(result.stderr.decode('utf8','replace').strip()[-1200:],flush=True)
            if name=='sample':(tmp/'随机样本.tsv').write_bytes(result.stdout)
            print(name,round(time.monotonic()-start,2),'秒',flush=True)
        expect={p.name for p in ROOT.iterdir() if p.is_file() and (p.suffix in {'.npy','.npz','.json','.tsv'} or p.name=='明细.md')}
        problems=[];counts={}
        for file in sorted(expect):
            status=compare(ROOT/file,tmp/file) if (tmp/file).is_file() else '缺输出'
            counts[status]=counts.get(status,0)+1
            if status in ('不一致','缺输出'):problems.append(file)
        print(f'复算 {len(expect)} 份',counts,'差异',problems,flush=True)
        if problems:raise RuntimeError('复算不一致')
        report=(ROOT.parent/'审查报告.md').read_text()
        if '<a id="numbers"></a>' in report:
            if (tmp/'明细.md').read_text().strip() not in report:
                raise RuntimeError('报告内逐数明细与复算值不同')
            print('报告内逐数表与复算一致',flush=True)
    check_docs()
if __name__=='__main__':main()
