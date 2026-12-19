"""旧表复算。把原来的字符串格式化器替换为未舍入数字，并把表写入函数替换为内存收集器。
只使用统计分支。归档的逐题成功、标签和事实判读视作固定输入。
"""
from auditlib import *
from dialects_v2 import audit
from idiolects import config,metrics as mx,stylometry
from idiolects.experiments import cells as c,analyses as a
from scripts import run_e8_msq_sensitivity as sens
import pandas as pd,types,inspect
def count_table(T,D):
    out={}
    for j,row in enumerate(table(RES/'cells'/(T+'.csv')),2):
        key=(row['row'],row['col'])
        if key not in D:continue
        v=D[key]
        if isinstance(v,str):
            try:v=float(v)
            except ValueError:continue
        out['L'+str(j)]=dict(row=key[0],col=key[1],raw=v)
    print('表',T,'原行',len(out),'新格',len(D),flush=True)
    return out
def core(z):
    capture={}
    C=capture
    def collect(t,d):
        C[t]=count_table(t,d)
    c.write_cells=a.write_cells=collect
    def percent(x):return 100*float(x)
    def full(x,ci,signed=False):return [percent(x),*map(percent,ci)]
    mx.num=lambda v,*args:float(v)
    mx.pp=mx.pct=percent
    mx.pct_ci=full
    mx.pval=float
    @lru_cache(None)
    def get(exp,what='runs'):
        return pd.DataFrame({k:v for k,v in r.items() if k not in ['meta','transcript','component_versions','raw_text']}
                        for r in audit.rows(z,f'{exp}/{what}.jsonl'))
    c.runs=a.runs=get
    c.summaries=a.summaries=lambda exp:get(exp,'summaries')
    c._kfr_index=lambda:get('E9','content')
    def meta(t,split='test'):
        return pd.DataFrame([dict(instance_id=x['instance_id'],**{k:x['meta'].get(k) for k in ['cut','hops','group']}) for x in audit.cases(z,t,split)])
    c.inst_meta=meta
    # E7 末尾的导出路径指向隔离目录，导出函数仅断言含 E4+E7 的 108000 格。
    prior=config.Paths
    config.Paths=lambda exp:types.SimpleNamespace(dir=CALC)
    def export(df,*args,**kw):assert len(df)==108000
    c.export_glmm=export
    c.E7()
    config.Paths=prior
    a.E6()
    c.E10()
    c.E14()
    d=get('E4'); e8=get('E8','errors')
    assert {audit.key(r) for r in d[d.success==0].to_dict('records')}=={audit.key(r) for r in e8.to_dict('records')}
    # 只执行 E8 的纯统计分支，原实验 human_labels 表为空，不生成任何标注。
    assert sha(RES/'E8/errors.jsonl')==sha(z.read(audit.RESULT+'E8/errors.jsonl'))
    a.E8(stage='score')
    cont=get('E9','content')
    base=c.primary_lme(cont[(cont.condition==a.SC_DEFAULT)&(cont.budget=='medium')])
    same([np.mean(v) for v in base.fact_hits],base.kfr)
    h={}; p={};tags={}
    for t in TASKS:
        b=base[base.task==t]
        for m in M:
            s=b[b.writer==m]
            h[(a.NAME[m],'KFR '+c.LBL[t]+' (%)')]=percent(s.kfr.mean())
            h[(a.NAME[m],'HALL '+c.LBL[t]+' (%)')]=percent(s.hall.mean())
        valid=b.dropna(subset=['kfr']).groupby('instance_id')
        all_full=sum((valid.writer.nunique()==6)&(valid.kfr.min()>=1))
        p[(c.LBL[t],'Instances where all 6 writers have KFR = 100%')]=int(all_full)
        mat=c.sel(d,t,'default','medium',exclude_lme_abs=True)
        _,arr=mx.cube(mat,'success',M)
        p[(c.LBL[t],'Δ_self, raw (pp)')]=percent(mx.delta_self(mx.cell_means(arr),M))
        tags[t]=dict(n=len(b),instances=b.instance_id.nunique(),na=int(b.kfr.isna().sum()),hall_na=int(b.hall.isna().sum()),kept=int(all_full))
    collect('T17',h);collect('T18',p)
    rec={}
    for t in TASKS:
        base_ids=[r['instance_id'] for r in audit.cases(z,t,'test')][:150]
        for role,df in [('R1',d[d.instance_id.isin(base_ids)]),('R2',get('E16_R2'))]:
            x=c.sel(df,t,None,'medium',exclude_lme_abs=True)
            ids,mat=mx.cube(x,'success',M)
            assert len(mat)==(143 if t=='longmemeval' else 150) and np.isfinite(mat).all()
            st=mx.delta_self(mx.cell_means(mat),M)
            ci=mx.bootstrap(mat,lambda x:mx.delta_self(x,M))
            name='R1 Main | Reference, copied from T09' if role=='R1' else c.R_ROWS['R2']
            rec[(name,c.LBL[t])]=full(st,ci)
    collect('T27',rec)
    B=c.bounds()
    gate=sum(int(np.sum(B[t,'none']>=B[t,'full'])) for t in TASKS)
    abst=get('E3')[get('E3').instance_id.str.endswith('_abs')]
    ab=dict(n_instances=abst.instance_id.nunique(),n_rows=len(abst),
            by_condition={cond:dict(mean_success=grp.success.mean()) for cond,grp in abst.groupby('condition')})
    records={}
    for exp in ['E3','E4','E5','E7','E8','E9','E10','E14','E15','E16_R2','E19_dev','E19_dev_v2','E19_dev_v3','E19_test']:
        data=get(exp,{'E8':'errors','E9':'content'}.get(exp,'runs'))
        record=dict(n=len(data),by_task=data.groupby('task').size().to_dict(),primary=len(c.primary_lme(data)))
        if 'condition' in data:record.update(arms=data.groupby('condition').size().to_dict())
        if exp in ['E7','E10','E14','E15']:record['notes']=len(get(exp,'summaries'))
        if exp=='E5':
            cd=data.probe_correct.map(len)
            assert cd.min()==cd.max()
            record.update(probes=int(cd.min()),p_total=int(cd.sum()),p_by_task=cd.groupby(data.task).sum().to_dict(),
                         p_acc=data.groupby('task').success.mean().to_dict())
        if exp=='E8':record.update(abs=int(data.instance_id.str.endswith('_abs').sum()))
        if exp=='E9':
            record['threshold']=int(re.search(r'if len\(full_ids\) >= (\d+)',inspect.getsource(a.E9))[1])
        if exp=='E15':
            record['panels']={t:len(set(data[data.task==t].writer)) for t in TASKS}
        records[exp]=record
    save('cellstats.json',dict(cells=C,gate=gate,abstention=ab,records=records,content=tags))
def error_sensitivity(z):
    with tempfile.TemporaryDirectory(dir=CALC) as tmp:
        dest=Path(tmp)
        for file in ['E8/errors.jsonl','E8/errors_msq_untruncated.jsonl','E4/runs.jsonl']:
            path=dest/file
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(z.read(audit.RESULT+file))
        out=sens.score_msq_sensitivity(results_root=dest)
        print('E8 比较',[(k,str(x)[:30]) for k,x,v in cmp_tree(out,read(RES/'E8/msq_taxonomy_sensitivity.json'))][:10])
        save('errors.json',out)
def style(z):
    # 复核已喂给 E11 的八列绝对距离，未读取权重。
    L=stylometry.FEATURES
    rows=[dict(task=x['task'],writer=x['writer'],instance_id=x['instance_id'],**stylometry.features(x['text'])) for x in audit.rows(z,'E4/summaries.jsonl')]
    f=pd.DataFrame(rows)
    mat=f.groupby(['task','writer'])[L].mean()
    df=pd.read_csv(z.open(audit.RESULT+'E11/glmm_style.csv'))
    df=df.merge(f,on=['task','writer','instance_id'],validate='many_to_one')
    assert len(df)==36000
    check={}
    for i,k in enumerate(L):
        vec=mat[k].reindex(list(zip(df.task,df.reader))).to_numpy()
        gap=np.abs(df[k].to_numpy()-vec)
        delta=float(np.abs(gap-df[f'dist_f{i+1}']).max())
        check[k]=delta
    print('八个风格特征距离',check,flush=True)
    save('style.json',dict(n_rows=len(df),n_notes=len(rows),max_dist_abs=check,features=L))
if __name__=='__main__':
    with zipfile.ZipFile(SV) as z:
        for name,fn in [('style',style),('errors',error_sensitivity),('cells',core)]:
            if len(sys.argv)==1 or name in sys.argv:fn(z)

