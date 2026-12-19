"""从 code/ 启动。all、report 均在新批次计算、回读并导出两套口径。"""
import argparse, concurrent.futures, datetime, os, subprocess, sys, time
from pathlib import Path
if not __debug__:
    raise RuntimeError('禁止 -O 或 PYTHONOPTIMIZE')
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parent))
from catalog import CODE, REPO, MANIFEST, RUNS, registry, sha256, put, regular, dump_table
from guard import runpath, configure, restrict, observe, summarize, DEFAULT_R

groups=['parse','scope','power','mixed','environment','graphs','history','legacy_order','boundaries',
        'authors','sample','diags','lengths','interventions','cells_local','repeat','paper','extras',
        'calibration','cross','extra_data','more_history','more_graphs','integrity',
        'nine','caches','review_run','bindings']
needs={'authors':['boundaries','legacy_order'],'repeat':['authors'],'paper':['mixed'],'extras':['graphs','parse'],
       'cross':['history','paper','graphs'],'calibration':['power'],'more_graphs':['mixed','authors','graphs','extras','caches','nine'],
       'nine':['extra_data'],'review_run':['boundaries'],'bindings':['review_run','scope','parse','history','graphs','paper','lengths',
         'authors','interventions','extras','boundaries','sample','cross','diags']}

def closure(selected):
    todo=set(groups) if set(selected)&{'all','report'} else set(selected)
    while True:
        prev=todo.copy()
        for k in prev:
            todo.update(needs.get(k,[]))
        if prev==todo:
            return [k for k in groups if k in todo]

def run():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('which',nargs='+',choices=groups+['all','report','verify'])
    ap.add_argument('--name',help='03 数据根的acceptance/ 下尚不存在的单个目录名。默认按运行时间生成。')
    ap.add_argument('--jobs',type=int,choices=[1,2,3],default=3,help='最多并行分组数。')
    ap.add_argument('--rscript',default=DEFAULT_R,help='锁定环境的 Rscript 绝对路径。')
    opts=ap.parse_args()
    if Path.cwd().resolve()!=REPO:
        ap.error('请先进入 code 根目录')
    name=opts.name or '复跑_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    try:
        batch=runpath(name)
        batch.mkdir(exist_ok=False)
    except (ValueError,OSError,AssertionError):
        ap.error('批次名越界或已存在，只允许新建目录')
    for folder in ('日志','访问','home'):
        (batch/folder).mkdir()
    renv,venv=configure(batch,opts.rscript)
    restrict(batch,renv,venv)
    os.environ['OFFLINE_GUARDED']='1'
    observe(batch,'主入口')
    print('本轮输出',batch,flush=True)
    logs=batch/'日志'
    import threading
    output_lock=threading.Lock()
    def progress(*values):
        with output_lock:print(*values,flush=True)
    def one(k):
        progress('开始',k)
        pos=name+'/混合' if k=='mixed' else name
        sc=CODE/(k+'.py')
        wf=logs/(k+'.txt')
        start=time.monotonic()
        env={**os.environ,'RECONCILE_RUN':pos}
        with wf.open('x',encoding='utf8') as lg:
            rr=subprocess.run([sys.executable,'-I','-B','-u',str(CODE/'worker.py'),k],
                              env=env,cwd=batch,stdin=subprocess.DEVNULL,stdout=lg,stderr=subprocess.STDOUT)
        if rr.returncode:
            print(k,'中断',wf.read_text(errors='replace')[-2400:],flush=True)
            rr.check_returncode()
        if k=='mixed':
            import shutil
            with (batch/'混合/mixed.json').open('rb') as f,(batch/'mixed.json').open('xb') as g:
                shutil.copyfileobj(f,g)
        el=round(time.monotonic()-start,2)
        progress('完成',k,el,'秒')
        return dict(seconds=el,script=sha256(sc),log=sha256(wf))
    done={}
    complete=bool(set(opts.which)&{'all','report'})
    pending=closure(opts.which)
    try:
        if complete or 'verify' in opts.which or 'review_run' in pending:
            registry().verify(batch)
        else:
            # 定向分组也逐件检查入口代码。冻结文件的读取仍受同一份内核白名单约束。
            for k in registry().files:
                if k.startswith('recompute/') or k in registry().adapted:
                    registry().physical(k)
        current={}
        with concurrent.futures.ThreadPoolExecutor(max_workers=opts.jobs) as pool:
            while current or pending:
                for k in list(pending):
                    if len(current)>=opts.jobs:break
                    if not set(needs.get(k,[]))<=done.keys():continue
                    current[pool.submit(one,k)]=k
                    pending.remove(k)
                assert current
                ready,_=concurrent.futures.wait(current,return_when=concurrent.futures.FIRST_COMPLETED)
                for f in ready:
                    k=current.pop(f)
                    done[k]=f.result()
        if complete:
            assert set(done)==set(groups)
            done['report']=one('report')
            produced=[]
            for p in sorted(batch.rglob('*')):
                assert not p.is_symlink()
                if p.is_dir() or p.is_relative_to(batch/'访问'):continue
                produced.append([p.relative_to(batch).as_posix(),regular(p),sha256(p)])
            dump_table(batch/'批次文件.tsv',['批内路径','字节数','SHA-256'],produced)
    finally:
        evidence=summarize(batch)
    assert not evidence['exclusions'] and '主入口' in evidence['observers']
    assert set(done)<=set(evidence['observers'])
    if complete:
        assert evidence['distinct_frozen_inputs']==len(registry().registered)
        assert {'review_one-recheck','review_one-direct_check','review_one-integrity','review_one-history'}<=set(evidence['observers'])
        assert {'environment-ALF','supplement-check','supplement-classify','supplement-replay'}<=set(evidence['observers'])
    registry().controls()
    assert registry().digest==sha256(MANIFEST)
    put(batch/'批次.json',dict(python=sys.version,command=opts.which,manifest=registry().digest,layout=registry().layout,
         entry=sha256(__file__),common=sha256(CODE/'auditlib.py'),stages=done,name=name,
         outputs=sha256(batch/'批次文件.tsv') if complete else None,jobs=opts.jobs,
         audit=sha256(batch/'访问结论.json'),complete=complete))
    print(name,'完成，分组',len(done),'访问观察进程',len(evidence['observers']),'越界',len(evidence['exclusions']),flush=True)
if __name__=='__main__':run()
