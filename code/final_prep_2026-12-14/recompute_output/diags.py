"""脚本 compute_paper_diagnostics 的行为诊断、成对版本差异和改写门槛，及 E12 中介重抽。"""
from auditlib import *
from dialects_v2 import audit,legacy
from scripts import compute_paper_diagnostics as d
from analysis import mediation as med
from idiolects.experiments.cells import primary_lme
import pandas as pd, gc
def compare(i,x):
    ref=read(RES/'diagnostics/diagnostics.json')['section'+str(i)]
    diff=list(cmp_tree(x,ref))
    print('section'+str(i),len(diff),str(diff[:3])[:450],flush=True)
    save('section'+str(i)+'.json',x)
def main():
    with zipfile.ZipFile(SV) as z:
        def data(exp,name='runs',condense=False):
            records=audit.rows(z,exp+'/'+name+'.jsonl')
            if condense:records=({k:v for k,v in x.items() if k not in ['transcript','meta','component_versions','raw_text']} for x in records)
            return pd.DataFrame(records)
        sec4=d.compute_section4(data('E15',condense=True))
        compare(4,sec4)
        e9=data('E9','content')
        e14=data('E14','summaries',True)
        s7=data('E7','summaries',True)
        sec5=d.compute_section5(e9,data('E10',condense=True),data('E10','summaries',True),data('E7',condense=True),s7,e14)
        compare(5,sec5)
        gc.collect()
        e3=data('E3')
        e4=data('E4')
        s4=data('E4','summaries')
        msq={x['instance_id']:x for x in audit.cases(z,'musique','test')}
        sec3={'msq':d._msq_forensics(e3,e4,s4,s7,e14,data('E8','errors'),e9,msq),
            'lme':d._lme_forensics(e3,e4,s4,e14,e9,audit.cases(z,'longmemeval','test')),
            'alf':d._alf_forensics(e3,e4,data('E5'),e9,list(audit.rows(z,'E1/source_episodes_alfworld_S.jsonl')))}
        compare(3,sec3)
def mediation():
    with zipfile.ZipFile(SV) as z:
        df=primary_lme(pd.read_csv(z.open(audit.RESULT+'E12/mediation_input.csv')))
        xs=legacy.records(z,'E12/xsur.jsonl',column='xsur')
        base=legacy.records(z,'E4/runs.jsonl')
        keys=list(zip(df.task,df.instance_id,df.writer,df.reader))
        assert len(set(keys))==len(keys)==35352
        raw=pd.Series([xs[k] for k in keys],index=df.index)
        zvals=raw.groupby(df.reader).transform(lambda v:(v-v.mean())/v.std())
        same(df.xsur,zvals);same(df.success,[base[k] for k in keys])
        assert (df.self==(df.writer==df.reader)).all()
    rng=np.random.default_rng(13)
    r=df.self.corr(df.dist)
    out=dict(pooled_corr_self_dist=r,pooled_vif=1/(1-r*r),by_task={})
    for t in TASKS:
        a=df[df.task==t].dropna(subset=['xsur']).reset_index(drop=True)
        coeff=np.array(med.effects(a))
        groups=a.groupby('instance_id').indices
        # 与原程序相同的排序、抽样顺序、OLS。实例的 36 个单元始终一起重抽。
        keys=list(groups)
        boots=[]
        for _ in range(2000):
            pick=rng.choice(len(keys),len(keys))
            idx=np.concatenate([groups[keys[i]] for i in pick])
            boots.append(med.effects(a.iloc[idx]))
        low,high=np.quantile(boots,[.025,.975],axis=0)
        r=a.self.corr(a.dist)
        rec=out['by_task'][t]=dict(n_rows=len(a),corr_self_dist=r,vif_self_dist=1/(1-r*r),
           corr_self_xsur=a.self.corr(a.xsur),corr_dist_xsur=a.dist.corr(a.xsur),
           diag_dist_unique=sorted(a[a.self==1].dist.unique()),off_diag_dist_min=a[a.self==0].dist.min(),
           off_diag_dist_max=a[a.self==0].dist.max(),total_self_effect_pp=100*coeff[0],
           total_pp=coeff[0]*100,indirect_pp=coeff[1]*100,direct_pp=coeff[2]*100,
           proportion=100*coeff[1]/coeff[0],indirect_ci=[100*low[1],100*high[1]],direct_ci=[100*low[2],100*high[2]])
        print(t,rec,flush=True)
    save('mediation.json',out)
if __name__=='__main__':
    if len(sys.argv)==1 or 'diag' in sys.argv:main()
    if len(sys.argv)==1 or 'med' in sys.argv:mediation()

