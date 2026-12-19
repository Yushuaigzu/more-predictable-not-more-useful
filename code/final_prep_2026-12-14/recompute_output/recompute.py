"""本地统计复跑入口。-B 禁用 pyc。每次生成互相隔离的新目录，拒绝覆盖。"""
import argparse, os, sys, subprocess, datetime, shutil, concurrent.futures, time
from pathlib import Path
OUT=Path(__file__).resolve().parent
groups=['parse','power','mixed','environment','graphs','authors','history','sample','diags','lengths',
        'interventions','cells_local','repeat','paper','extras','calibration','cross','extra_data','more_history','more_graphs','scope','boundaries','integrity','legacy_order']
needs={'authors':['boundaries','legacy_order'],'repeat':['authors'],'paper':['mixed'],'extras':['graphs','parse'],
       'cross':['history','paper','graphs'],'calibration':['power'],'more_graphs':['mixed','authors','graphs','extras']}
def run():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('which',nargs='+',choices=groups+['all','report'])
    ap.add_argument('--name',help='recompute_output下尚不存在的子目录名。默认按运行时间生成。')
    ap.add_argument('--jobs',type=int,choices=[1,2,3],default=2,help='并行分组数。内存有限可用 1。')
    opts=ap.parse_args()
    name=opts.name or '复跑_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    if not name or Path(name).name!=name or name in ['..','.'] or (OUT/name).exists():
        ap.error('只允许在recompute_output中新建独立目录')
    os.environ.update(RECONCILE_RUN=name,PYTHONDONTWRITEBYTECODE='1')
    from auditlib import CALC,sha,save,LIB
    print('本轮输出',CALC,flush=True)
    def closure(selected):
        todo=set(groups) if set(selected)&{'all','report'} else set(selected)
        while True:
            prev=todo.copy()
            for k in prev:todo.update(needs.get(k,[]))
            if prev==todo:return [k for k in groups if k in todo]
    logs=CALC/'日志'
    logs.mkdir()
    def one(k):
        print('开始',k,flush=True)
        pos=name+'/混合' if k=='mixed' else name
        sc=OUT/(k+'.py')
        wf=logs/(k+'.txt')
        start=time.monotonic()
        env={**os.environ,'RECONCILE_RUN':pos,'PYTHONPATH':os.pathsep.join([str(OUT),str(LIB)])}
        with wf.open('x',encoding='utf8') as lg:
            rr=subprocess.run([sys.executable,'-B','-u',str(sc)],env=env,cwd=OUT,stdout=lg,stderr=subprocess.STDOUT)
        if rr.returncode:
            print(k,'中断',wf.read_text(errors='replace')[-1800:],flush=True)
            rr.check_returncode()
        if k=='mixed':
            with (CALC/'混合/mixed.json').open('rb') as f,(CALC/'mixed.json').open('xb') as g:shutil.copyfileobj(f,g)
        el=round(time.monotonic()-start,2)
        print('完成',k,el,'秒',flush=True)
        return dict(seconds=el,script=sha(sc),log=sha(wf))
    pending=closure(opts.which)
    done={};current={}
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
    if 'report' in opts.which:done['report']=one('report')
    save('批次.json',dict(python=sys.version,entry=sha(__file__),common=sha(OUT/'auditlib.py'),stages=done))
if __name__=='__main__':run()
