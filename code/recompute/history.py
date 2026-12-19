"""封存 E4、E12、E5、E3、E7、E16、E18 和 E19 的只读重算。"""
from auditlib import *
from dialects_v2 import audit,legacy,transfer,review
from idiolects import config,metrics as mx
from scripts import compute_paper_diagnostics as diag
import pandas as pd
from scipy.stats import spearmanr
import itertools
def store(p,data,**kw):
    save(p.name,data)
    diff=list(cmp_tree(data,read(V/p.name)))
    print('差异',p.name,len(diff),str(diff[:3])[:320],flush=True)
def matrices(z,base):
    data=pd.DataFrame([{k:x[k] for k in ('task','instance_id','writer','reader','success','error')} for x in audit.rows(z,'E4/runs.jsonl')])
    cases={x['instance_id']:x for x in audit.cases(z,'musique','test')}
    c={t:mx.cube(data[(data.task==t)&(~data.instance_id.str.endswith('_abs'))],'success',M)[1] for t in TASKS}
    c['longmemeval_all300']=mx.cube(data[data.task==TASKS[2]],'success',M)[1]
    c['pooled_primary']=np.concatenate([c[t] for t in TASKS])
    c['pooled_all1000']=np.concatenate([c[t] for t in TASKS[:2]+['longmemeval_all300']])
    ans=dict(matrices={t:diag.summarize_matrix_cube(x) for t,x in c.items()},
      anova_ss={t:diag.anova_ss_decomposition(mx.cell_means(x)) for t,x in c.items() if t!='pooled_all1000'},
      msq_chain_clustering=diag.compute_msq_chain_clustering(data[data.task=='musique'],cases),cross_task_rank_correlations={})
    abst=data[data.instance_id.str.endswith('_abs')]
    ans['lme_abs_secondary']=dict(n_instances=abst.instance_id.nunique(),n_rows=len(abst),mean_success_pct=100*abst.success.mean())
    for role in ['reader','writer']:
        means={t:[ans['matrices'][t][role+'_means_pct'][m] for m in M] for t in TASKS}
        rank=ans['cross_task_rank_correlations'][role]={}
        for a,b in itertools.combinations(TASKS,2):
            r,p=spearmanr(means[a],means[b])
            rank[a+'_vs_'+b]=dict(spearman_rho=r,p_two_sided=p)
    ref=read(RES/'diagnostics/diagnostics.json')['section1']
    diff=list(cmp_tree(ans,{k:ref[k] for k in ans}));print('section1',len(diff),str(diff[:3])[:350])
    save('section1.json',ans)
    summ=pd.DataFrame(list(audit.rows(z,'E4/summaries.jsonl')))
    assert (summ.n_words==summ.text.str.split().str.len()).all()
    info={}
    for t in TS:
        d=summ if t=='pooled' else summ[summ.task==t]
        info[t]={}
        for m in M+['all']:
            w=d if m=='all' else d[d.writer==m]
            info[t][m]=dict(n=len(w),words=w.n_words.mean(),first=w.first_try_ok.mean(),trunc=w.truncated.mean(),
               trunc_count=int(w.truncated.sum()),budget=sorted(w.budget_words.unique()))
    save('writing.json',info)
    meta=json.loads(z.read(audit.RESULT+'E4/protocol_alfworld.json'))
    models={k:v['family'] for k,v in meta['models'].items() if k in M}
    assert sorted(models)==sorted(M)==sorted(set(data.writer))==sorted(set(data.reader))
    n=len(models)
    same=sum(1 for a,b in itertools.permutations(M,2) if models[a]==models[b])
    e=read(CALC/'E2.json')['pooled']
    xs=np.array(e['xsur'])
    from dialects_v2.stats import delta
    v=c['pooled_primary']; mask=np.eye(n,dtype=bool)
    family=np.array([[models[a]==models[b] and a!=b for b in M] for a in M])
    alf=data[data.task==TASKS[0]]
    p=dict(models=n,families=len(set(models.values())),familynames=models,grid=n*n,off=n*(n-1),same=same,
      foreign=n*(n-1)-same,cross_pairs=(n*(n-1)-same)//2,tasks=len(TASKS),total_data=len(c['pooled_all1000']),
      primary=len(v),permutations=math.factorial(n),loo=math.factorial(n-1),
      own_first=e['own_rank'].count(1),own_mean=np.mean(e['own_rank']),lowest=xs.argmin(0)+1,
      neg_centered=int((np.array(e['centered_diagonal'])<0).sum()),chance=1/n,all_pairs=n*(n-1)//2,
      parse_fail=int((alf.error=='parse').sum()),self=v[:,mask].mean(),nonself=v[:,~mask].mean(),
      samefamily=v[:,family].mean(),cross=v[:,~(mask|family)].mean(),delta=delta(v).mean(),
      gains_by_task={t:delta(x).mean() for t,x in c.items()},nrow={t:x.size for t,x in c.items()},
      total_success={t:int(x.sum()) for t,x in c.items()})
    save('panel.json',p)
def main():
    audit.save=transfer.save=store
    audit.OUT=transfer.OUT=CALC
    audit.audit()
    with audit.snapshot() as z:
        base=legacy.records(z,'E4/runs.jsonl')
        ids=sorted({k[:2] for k in base if audit.primary(*k[:2])})
        for exp,fn in [('E2',legacy.familiarity),('E3',legacy.utility),('E9',review.extension),('E10',review.limitations)]:
            rec=fn(z,ids,base) if exp in ['E2','E3'] else fn(z,base)
            store(CALC/(exp+'.json'),dict(source=audit.SERVER,status='exploratory',**rec))
        matrices(z,base)
    transfer.run()
if __name__=='__main__': main()

