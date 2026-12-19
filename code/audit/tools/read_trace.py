"""在本阶段内核验复算各阶段依赖。原脚本及判断不变，输出重定向到单独的受限批次。"""
from pathlib import Path
import sys,os,types,runpy,ast,json,time,zipfile,hashlib,subprocess,concurrent.futures,shutil
from boundaries import confine
SELF=Path(__file__).resolve()
WORK=SELF.parents[1]
ROOT=WORK.parent
OUT=ROOT/'final_prep_2026-12-14/recompute_output'
LIB=ROOT/'idiolects'
JOB=WORK/'核查/读取追踪'
LOG=JOB/'日志'
TRACE=JOB/'读取'
RES=JOB/'计算'
def stage(k,args):
    target=RES/'混合' if k=='mixed' else RES
    code=OUT/(k+'.py')
    assert code.parent==OUT
    os.chdir(OUT)
    sys.path[:0]=[str(OUT),str(LIB)]
    os.environ.update(PYTHONPATH=os.pathsep.join([str(OUT),str(LIB)]),PYTHONDONTWRITEBYTECODE='1',GIT_OPTIONAL_LOCKS='0')
    confine(JOB)
    log=(TRACE/(k+('_子进程' if args else '')+'.tsv')).open('x',encoding='utf8')
    logged=set()
    def record(mode,path):
        if not isinstance(path,(str,os.PathLike,bytes)):return
        p=os.path.abspath(os.fsdecode(path))
        if p.startswith(str(WORK)+'/'):return
        if p.startswith(str(ROOT)+'/'):
            p=p[len(str(ROOT))+1:]
            if p.startswith('.git/'):return
        elif not p.startswith('/home/user/.local/share/machine-idiolects/alfworld/'):return
        if (mode,p) in logged:return
        logged.add((mode,p));log.write(mode+'\t'+p+'\n')
        if len(logged)%40==0:log.flush()
    def check(ev,a):
        if ev=='open' and not (a[2]&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC)):record('open',a[0])
        if ev=='sqlite3.connect' and str(a[0]).startswith('file:'):record('sqlite',a[0][5:].split('?')[0])
        if ev=='subprocess.Popen':
            for v in a[1]:
                if isinstance(v,str) and v.endswith('.R'):record('R',v)
    sys.addaudithook(check)
    zo=zipfile.ZipFile.open
    def capture(self,name,*a,**kw):
        if self.filename:
            record('member',str(self.filename)+'!'+(name.filename if isinstance(name,zipfile.ZipInfo) else str(name)))
        return zo(self,name,*a,**kw)
    zipfile.ZipFile.open=capture
    oldrun=subprocess.run
    def redirect(cmd,*a,**kwargs):
        if isinstance(cmd,list) and 'worker' in cmd and str(code) in cmd and k=='environment':
            cmd=cmd[:cmd.index(str(code))]+[str(SELF),'step',k]+cmd[cmd.index(str(code))+1:]
        return oldrun(cmd,*a,**kwargs)
    subprocess.run=redirect
    q=OUT/'auditlib.py'
    src=q.read_text()
    a='CALC=(OUT/os.environ.get("RECONCILE_RUN","计算")).resolve()\nassert CALC!=OUT and CALC.is_relative_to(OUT)'
    assert a in src
    src=src.replace(a,'CALC=Path('+repr(str(target))+')')
    src=src.replace('.is_relative_to(OUT)','.is_relative_to(CALC)').replace('f.relative_to(OUT)','f.relative_to(CALC)')
    mod=types.ModuleType('auditlib');mod.__file__=str(q)
    sys.modules['auditlib']=mod
    exec(compile(src,str(q),'exec'),mod.__dict__)
    sys.argv=[str(code),*args]
    try:runpy.run_path(str(code),run_name='__main__')
    finally:log.flush();log.close()
def drive():
    source=runpy.run_path(str(OUT/'recompute.py'))
    groups=source['groups']
    needs=source['needs']
    JOB.mkdir(exist_ok=True)
    for d in [LOG,TRACE,RES]:d.mkdir(exist_ok=True)
    status=JOB/'阶段.json'
    result=json.loads(status.read_text()) if status.exists() else {}
    def one(k):
        ts=time.monotonic()
        print('开始',k,flush=True)
        with (LOG/(k+'.txt')).open('x') as f:
            p=subprocess.run([sys.executable,'-B','-u',str(SELF),'step',k],stdout=f,stderr=subprocess.STDOUT)
        if k=='mixed' and p.returncode==0:shutil.copyfile(RES/'混合/mixed.json',RES/'mixed.json')
        print('完成',k,p.returncode,round(time.monotonic()-ts,1),flush=True)
        return dict(code=p.returncode,seconds=round(time.monotonic()-ts,2),sha256=hashlib.sha256((OUT/(k+'.py')).read_bytes()).hexdigest())
    jobs={}
    order=['parse','scope','power','mixed','environment','graphs','history','legacy_order','boundaries']+[k for k in groups if k not in ['parse','scope','power','mixed','environment','graphs','history','legacy_order','boundaries']]
    assert set(order)==set(groups)
    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        while True:
            for k in order:
                if len(jobs)>=3:break
                if k not in result and k not in jobs.values() and all(result.get(x,{}).get('code')==0 for x in needs.get(k,[])):jobs[pool.submit(one,k)]=k
            if not jobs:break
            done,_=concurrent.futures.wait(jobs,return_when=concurrent.futures.FIRST_COMPLETED)
            for f in done:result[jobs.pop(f)]=f.result()
            status.write_text(json.dumps(result,indent=1))
    print('未通过或未执行',[(k,result.get(k,{}).get('code')) for k in groups if result.get(k,{}).get('code')!=0])
if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='step':stage(sys.argv[2],sys.argv[3:])
    else:drive()
