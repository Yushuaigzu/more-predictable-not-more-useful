"""从冻结记录核验全部设计行，在输出目录内独立运行 R/lme4。"""
from auditlib import *
from dialects_v2 import audit,refit
import subprocess,shutil,concurrent.futures
RBIN=Path.home()/'.local/share/machine-idiolects/r-env/bin'
if not (RBIN/'Rscript').exists():RBIN=Path(shutil.which('Rscript')).parent
def run():
    with tempfile.TemporaryDirectory(dir=CALC,prefix='glmm-') as tmp, audit.snapshot() as z:
        root=Path(tmp)
        res=root/'results'
        env=dict(os.environ,IDIOLECTS_RESULTS=str(res),PATH=str(RBIN)+':'+os.environ['PATH'],TMPDIR=str(root))
        def r(*args):
            cmd=[str(RBIN/'Rscript'),'--vanilla',*map(str,args)]
            p=subprocess.run(cmd,cwd=root,env=env,capture_output=True,text=True)
            if p.returncode:print(p.stdout,p.stderr,flush=True)
            p.check_returncode()
            return [p.stdout.strip(),p.stderr.strip()]
        version=r('-e','cat(R.version.string,"\\n"); for(p in c("lme4","glmmTMB","data.table")) cat(p,as.character(packageVersion(p)),"\\n")')[0]
        print(version,flush=True)
        inputs,n=refit.stage(z,root)
        print('按键核对',n,flush=True)
        assert inputs==read(REFIT)['inputs']
        for k in ['E4/glmm_input.csv','E7/glmm_input.csv','E9/glmm_input.csv','E11/glmm_style.csv','E12/mediation_input.csv','E2/glmm_input.csv']:
            assert sha(RES/k)==sha(z.read(audit.RESULT+k)),k
            if not (res/k).exists():
                (res/k).parent.mkdir(exist_ok=True)
                (res/k).write_bytes(z.read(audit.RESULT+k))
        assert sha(LIB/'analysis/glmm.R')==inputs['idiolects/analysis/glmm.R']
        with (root/'flags.csv').open('w') as ff:
            w=csv.writer(ff)
            w.writerow(['abort','is_train'])
            train={v['instance_id'] for v in audit.cases(z,'musique','test') if v['meta']['source_split']=='train'}
            abort={audit.key(x) for x in audit.rows(z,'E4/runs.jsonl') if x['task']=='alfworld' and x['error']=='parse'}
            assert len(train)==308 and len(abort)==66
            for x in table(res/'E4/glmm_input.csv'):w.writerow([int(audit.key(x) in abort),int(x['instance_id'] in train)])
        # 副本只追加足够精度的系数、标准误和对比输出。被拟合的公式、样本和优化方法不变。
        src=(root/refit.SRC.removeprefix('idiolects/')).read_text()
        header="""
extra <- function(label, term, beta, se, m1=NA_real_,m2=NA_real_) {
  line <- paste(c(label,term,sprintf("%.17g",c(beta,se,m1,m2))),collapse=",")
  cat(line,"\\n",file=file.path(RES,paste0(EXP,"-raw.csv")),append=TRUE,sep="")
}
ex_fit <- function(m, name, term) extra(name, term, fixef(m)[term],sqrt(diag(vcov(m)))[term])
"""
        src=header+src
        def after(line,extra,count=1):
            nonlocal src
            assert src.count(line)==count, line
            src=src.replace(line,line+'\n'+extra)
        for name,m,d,txt in [('t','m','d','    r12 <- c(r12, rep(LBL[t], 6))'),('"pooled"','mp','D','  r12 <- c(r12, rep("Pooled", 6))')]:
            after(txt,f'''    ex_fit({m},{name},"self")
    ex_fit({m},{name},"same_family")
    extra({name},"diff",diff,sed,ame({m},{d},"self"),ame({m},{d},"same_family"))''')
        after('    b <- fixef(m)["self:lb"]; se <- sqrt(diag(vcov(m)))["self:lb"]','    extra(t,"budget",b,se)')
        after('    b <- fixef(m)["self:large"]; se <- sqrt(diag(vcov(m)))["self:large"]','    extra(t,"size",b,se)')
        after('    p <- lrt(m0, m1)','    extra(t,"subgroup",p,NA_real_)')
        after('    b <- fixef(m)["dz"]; se <- sqrt(diag(vcov(m)))["dz"]','    extra(i,"dz",b,se)')
        after('    b <- fixef(m1)["dz"]; se <- sqrt(diag(vcov(m1)))["dz"]','    extra(t,"dz",b,se)\n    ex_fit(m2,t,"self")')
        after('    b <- fixef(m1)\n    se <- sqrt(diag(vcov(m1)))','    ex_fit(m0,t,"self")'+'\n    extra(t,"adjusted",b["self"],se["self"])')
        (root/'analysis/detail.R').write_text(src)
        hist=read(REFIT)
        assert hist['source']==audit.SERVER
        assert sha(REFIT)==sha(V/'refit.json')
        def one(exp):
            print('开始',exp,flush=True)
            if exp=='supp':
                data={}
                with zipfile.ZipFile(P/'Supplement.zip') as package, np.load(io.BytesIO(package.read('outcomes.npz')),allow_pickle=False) as npz:
                    with (root/'panel.csv').open('w') as output:
                        writer=csv.writer(output)
                        writer.writerow(['task','item','writer','reader','success'])
                        for task in TASKS:
                            for (i,w,rd),v in np.ndenumerate(npz[task+'_test']):
                                writer.writerow([task,i+1,w+1,rd+1,int(v)])
                log=r(LIB/'manuscript/mixed.R',root/'panel.csv',root/'mixed.csv')
                mixed={d['task']:{k:float(v) for k,v in d.items() if k!='task'} for d in table(root/'mixed.csv')}
                save('mixed.json',mixed)
                print('补充包混合模型差',list(cmp_tree(mixed,read(P/'mixed.json'),tol=1e-4)),flush=True)
            elif exp=='side':log=r(OUT/'sensitivity.R','side')
            else:log=r('analysis/detail.R',exp)
            print('结束',exp,log,flush=True)
            return log
        exps=['E11','E4','E7','E9','side','E12','supp','E2']
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            futs={k:pool.submit(one,k) for k in exps}
            logs={k:f.result() for k,f in futs.items()}
        ref=refit.compare(z,res)
        ref.update(inputs=inputs,rows=n,source=audit.SERVER,runtime=version,logs=logs)
        save('refit.json',ref)
        print('本机与已存服务器复算的显示差',[(k,v['different']) for k,v in ref['cells'].items()],flush=True)
        out={}
        for file in sorted(res.glob('*-raw.csv')):
            key=file.stem.split('-')[0]
            out[key]={}
            with file.open() as fp:
                for name,term,b,s,u,v in csv.reader(fp):
                    b=float(b)
                    vals=dict(beta=b)
                    if s!='NA':
                        from scipy import stats
                        s=float(s)
                        vals.update(se=s,ci95=[b-1.96*s,b+1.96*s],odds_ratio=math.exp(b),or_ci=[math.exp(b-1.96*s),math.exp(b+1.96*s)],
                                    p_one=stats.norm.sf(b/s),p_two=2*stats.norm.sf(abs(b/s)))
                    if u!='NA':vals.update(ame_self=float(u),ame_family=float(v))
                    out[key].setdefault(name,{})[term]=vals
        for k in ['E2/pilot_glmm','E9/kfr_hall_iw_sensitivity','E4/crossed_effects_sensitivity','E4/episode_sensitivity','E4/equivalence']:
            out[k]={x['task']:x for x in table(res/(k+'.csv'))}
        for p in sorted((res/'cells').glob('*.csv')):out[p.stem]=table(p)
        save('rfull.json',out)
if __name__=='__main__':run()
