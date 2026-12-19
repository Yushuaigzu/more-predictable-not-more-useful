"""R03：跑各版 power.R 诊断，严格隔离所有临时文件。"""
from auditlib import *
import subprocess, shutil
R=str(RSCRIPT)
def powers():
    src=RES/'E2'
    cal=src/'calibration'
    pre=registry().read_bytes(POWER)
    now=(LIB/'analysis/power.R').read_bytes()
    assert sha(src/'glmm_input.csv')==read(cal/'power_feasibility/plan.json')['input_sha256']
    sets=[(pre,src,cal/f'power_feasibility/{t}.csv') for t in TASKS]
    for sub in ['e2_c11_alf_msq','lme_oracle_pilot','lme10_pilot']:
        folder=cal/sub/'E2'
        prefix=folder.relative_to(PACKAGE).as_posix()+'/'
        files=[PACKAGE/k for k in registry().files if k.startswith(prefix+'power_') and k.endswith('.csv')]
        sets.extend((now,folder,p) for p in sorted(files))
    assert len(sets)==7 and len({v[2] for v in sets})==7
    summary={}
    for code,data,p in sets:
        label=str(p.relative_to(RES))
        D=table(p)
        task=D[0]['task']
        sizes=','.join(r['n'] for r in D)
        print('运行',label,task,sizes,flush=True)
        with tempfile.TemporaryDirectory(dir=CALC,prefix='power-') as tmp:
            td=Path(tmp)
            (td/'E2').mkdir()
            file=data/'glmm_input.csv'
            shutil.copyfile(file,td/'E2/glmm_input.csv')
            (td/'power.R').write_bytes(code)
            cmd=[R,'--vanilla',str(td/'power.R'),'500',os.environ.get('RECONCILE_CORES','8'),'--diagnostic',task,sizes,str(td/'out.csv')]
            rr=subprocess.run(cmd,cwd=tmp,env={**os.environ,'IDIOLECTS_RESULTS':tmp,'HOME':tmp,'TMPDIR':tmp},capture_output=True,text=True)
            if rr.returncode:raise RuntimeError(rr.stderr[-2000:])
            rec=table(td/'out.csv')
            assert len(rec)==len(D)
            def val(x):
                try:return float(x)
                except ValueError:return x
            diff=list(cmp_tree([{k:val(v) for k,v in r.items()} for r in rec],[{k:val(v) for k,v in r.items()} for r in D]))
            print('复算',[(r['power'],r['instance_sd']) for r in rec],diff[:6],flush=True)
            summary[label]=dict(sha_input=sha(file),sha_R=sha(code),rows=rec,diff=diff,warnings=rr.stderr[-1000:])
            save('power/'+p.stem+'.json',summary[label])
    assert set(summary)==set(read(OLD/'power.json'))
    save('power.json',summary)
if __name__=='__main__': powers()

