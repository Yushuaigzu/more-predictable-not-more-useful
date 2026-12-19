"""重建history_matrices、图及受控稿，复验独立审查统计。旧文档签名和现稿签名分别核对。"""
from pathlib import Path
import json, os, subprocess, sys, time
from guard import runpath
from catalog import FROZEN,OLD,AUDIT,CODE,ts,put,sha256,registry
ROOT=FROZEN.parent/'review_recompute'
WORKSPACE=FROZEN.parent.parent
def check_docs():
    old={line.split('  ',1)[1]:line[:64] for line in (ROOT/'原件.sha256').read_text().splitlines()}
    lines=ts(AUDIT/'核查/审查原件核对.tsv')
    assert len(lines)==len(old)==13
    diffs=[]
    for r in lines:
        path=r['路径']
        assert r['审查登记SHA256']==old[path]
        assert sha256(WORKSPACE/path)==r['现SHA256']==registry().record('project/'+path)['SHA-256']
        if old[path]!=r['现SHA256']:
            assert r['状态']=='已增修'
            diffs.append(Path(path).name)
        else:assert r['状态']=='一致'
    assert set(diffs)=={'协调者裁定_2026-12-14.md','实验结果记录.md','数字对账表.md','方法记录.md'}
    print('原件逐版核验 13 份，其中 4 份现稿增修',flush=True)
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
    root=runpath(os.environ['RELEASE_NAME'])
    tmp=root/'审查'
    tmp.mkdir()
    env=dict(os.environ,REVIEW_SUBDIR=str(tmp),LC_ALL='C.UTF-8',PYTHONDONTWRITEBYTECODE='1',
             PYTHONHASHSEED='0',GIT_OPTIONAL_LOCKS='0',CUDA_VISIBLE_DEVICES='',TOKENIZERS_PARALLELISM='false',
             TRANSFORMERS_OFFLINE='1',HF_HUB_OFFLINE='1',OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',
             MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',TMPDIR=str(tmp),XDG_CACHE_HOME=str(tmp),MPLCONFIGDIR=str(tmp),JOBLIB_TEMP_FOLDER=str(tmp))
    steps='sample lengths history graph_text graph_build graph_stats extra ledger targeted chronology robust controls direct_check sources v1check integrity'.split()
    for name in steps:
        start=time.monotonic()
        result=subprocess.run([sys.executable,'-I','-B','-u',str(CODE/'worker.py'),'review_one',name],env=env,cwd=WORKSPACE,
                              stdout=subprocess.PIPE,stderr=subprocess.PIPE)
        if result.returncode:
            print(result.stdout.decode('utf8','replace')[-2000:])
            print(result.stderr.decode('utf8','replace')[-2200:],file=sys.stderr)
            raise RuntimeError(name)
        if result.stderr:print(result.stderr.decode('utf8','replace').strip()[-1200:],flush=True)
        if name=='sample':
            with (tmp/'随机样本.tsv').open('xb') as out:out.write(result.stdout)
        if name in ('direct_check','sources'):print(result.stdout.decode('utf8','replace')[-1500:])
        print(name,round(time.monotonic()-start,2),'秒',flush=True)
    prefix='project/'+ROOT.relative_to(WORKSPACE).as_posix()+'/'
    expect={Path(k).name for k in registry().files if k.startswith(prefix) and
            (k.endswith(('.npy','.npz','.json','.tsv')) or k.endswith('/明细.md'))}
    changed={'出处寻址.json','引用与算术筛查.json','CSV列定位.tsv','首轮归档与同名材料.json','文件复核.json'}
    assert changed<=expect
    status={}
    for file in sorted(expect):
        a,b=ROOT/file,tmp/file
        assert b.is_file(),file
        label=compare(a,b)
        if file not in changed:
            assert label!='不一致',file
        elif file=='首轮归档与同名材料.json':
            report=json.loads(b.read_bytes())
            assert (report.pop('workspace_files'),report.pop('history_only'))==(460,58)
            assert report==json.loads(a.read_bytes())
            label='原 518 对中 460 对实物、58 对仅留历史指纹'
        elif file=='文件复核.json':
            r=json.loads(b.read_bytes())
            assert r['total']==3450 and not r['errors'] and r['types']=={'已实校':3378,'仅历史登记':71,'旧稿缺版':1}
            label='按包内证据状态分列'
        elif file=='出处寻址.json':
            r=json.loads(b.read_bytes())
            assert not r['errors'] and r['实验结果记录']['n']>5781
            label='现稿全部来源逐项寻址'
        elif file=='引用与算术筛查.json':
            r=json.loads(b.read_bytes())
            assert not r['unmatched'],r['unmatched'][:8]
            label='按现稿的键、口径及位置复查'
        elif file=='CSV列定位.tsv':
            r=ts(b)
            assert len(r)==json.loads((tmp/'引用与算术筛查.json').read_bytes())['实验结果记录']['count']['CSV 按列']
            label='按现稿复核旧值引用与列位'
        status[file]=label
    snap=json.loads((tmp/'快照历史指纹对照.json').read_bytes())
    assert len(snap)==2 and all(v['status']=='仅历史登记' for v in snap.values())
    report=(ROOT.parent/'审查报告.md').read_text()
    assert '<a id="numbers"></a>' in report and (tmp/'明细.md').read_text().strip() in report
    check_docs()
    print('复核完毕',len(expect),status,flush=True)
    put(tmp/'逐件核查.json',dict(sources=13,changed=4,steps=len(steps),files=status,history_snapshots=snap))
if __name__=='__main__':main()
