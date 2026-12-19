"""对齐 E2 各版原始运行。按题同时抽取九格、None、Full 复算 C11 区间。"""
from auditlib import *
from idiolects import config,metrics as mx
from idiolects.experiments import cells as c
import pandas as pd
import warnings
E=RES/'E2'
C=E/'calibration'
IDS=config.model_group('pilot')
def pair_ci(A,lo,hi):
    """与 metrics.bootstrap 相同的题序和随机数。两端控制也按相同题号重抽。"""
    n=len(A)
    ii=np.random.default_rng(13).integers(0,n,(2000,n))
    S=A[ii].mean(1)
    L=lo[ii].mean(1)[:,None,:]
    H=hi[ii].mean(1)[:,None,:]
    ratios=(S-L)/np.where(H-L>1e-9,H-L,np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        vals=np.nanmedian(ratios.mean(1),axis=1)
    return [np.nanquantile(vals,[.025,.975]),int(np.isfinite(vals).sum())]
def batch(path,ci=False):
    data=pd.DataFrame(rows(path/'runs.jsonl'))
    notes=pd.DataFrame(rows(path/'summaries.jsonl'))
    keys=['task','instance_id','condition','budget','writer','reader','sample']
    assert not data.duplicated(keys).any() and data.success.notna().all()
    assert not notes.duplicated(list(set(keys)-{'reader'})).any()
    mat=data[data.condition=='default']
    g=pd.read_csv(path/'glmm_input.csv')
    both=mat.merge(g,on=keys,validate='one_to_one',suffixes=('_1','_2'))
    assert len(g)==len(mat)==len(both)
    same(both.success_1,both.success_2)
    same(both.self,both.writer==both.reader)
    same(both.same_family,((both.writer!=both.reader)&(both.writer.map(config.family)==both.reader.map(config.family))))
    print('E2 逐题核对',path.parent.name,len(g),flush=True)
    out=dict(runs=len(data),notes=len(notes),checked_glmm_rows=len(g))
    for t,d in data.groupby('task'):
        primary=c.primary_lme(d)
        nt=notes[notes.task==t]
        spec=read(path/f'protocol_{t}.json')['task_config']
        bounds={}; controls={}
        for a in ['none','full']:
            w=primary[primary.condition==a].pivot(index='instance_id',columns='reader',values='success')[IDS]
            assert w.notna().all().all()
            bounds[a]=(100*w.mean()).to_dict(); controls[a]=w
        no=controls['none'];full=controls['full']
        budgets={};trunc={}; words={}
        for b,nb in nt.groupby('budget'):
            sub=primary[(primary.condition=='default')&(primary.budget==b)]
            ids,A=mx.cube(sub,'success',IDS)
            assert np.isfinite(A).all() and A.size==len(sub)
            S=mx.cell_means(A)
            lo,hi=no.loc[ids].values,full.loc[ids].values
            hr=mx.handoff_retention_summary(S,lo.mean(0),hi.mean(0),IDS)
            v=hr['median_reader_hr']
            stats=dict(n=len(sub),matrix_pct=100*S,mean_pct=100*float(sub.success.mean()),
                       delta_self_pp=100*mx.delta_self(S,IDS),median_reader_hr=v if np.isfinite(v) else None,
                       median_hr=v if np.isfinite(v) else None)
            if ci:
                h,n=pair_ci(A,lo,hi)
                stats.update(delta_self_ci95=100*np.array(mx.bootstrap(A,lambda x:mx.delta_self(x,IDS))),
                             median_hr_ci95=h,valid_draws=n)
                print(t,b,stats['delta_self_ci95'],h,flush=True)
            budgets[b]=stats
            assert nb.budget_words.nunique()==1
            words[b]=int(nb.budget_words.iloc[0])
            assert spec['budgets'][b]==words[b]
            trunc[b]=dict(all_truncated_pct=100*nb.truncated.mean())
        out[t]=dict(n_primary_qa_instances=primary.instance_id.nunique(),n_abstention_excluded=d.instance_id.nunique()-primary.instance_id.nunique(),
                    abstention_secondary=dict(n_rows=len(d)-len(primary)),n_dev=d.instance_id.nunique(),
                    bounds=bounds,budgets=budgets,truncation=trunc,words=words)
    return out
def reduce_arms(rows_,levels):
    groups={}
    for k in levels:
        entries=[r for cond,r in rows_ if cond==k]
        hits={r['instance_id']:int(r['success']) for r in entries}
        assert len(hits)==len(entries) and len(hits)>0
        groups[k]=hits
    a,b=groups.values()
    assert a.keys()==b.keys()
    n=len(a)
    doc=dict(n=n,paired=Counter(f'{a[i]}_to_{b[i]}' for i in a),delta_pp=100*(sum(b.values())-sum(a.values()))/n)
    for name,x in groups.items():doc[name]=dict(successes=sum(x.values()),rate=sum(x.values())/n)
    return doc
def pilot():
    prompt=list(rows(C/'pilot_alfworld_reader_prompt/runs.jsonl'))
    perf={m:reduce_arms([(r['condition'],r) for r in prompt if r['reader']==m],['baseline','revised']) for m in M}
    assert all(p['n']==perf['M1']['n'] for p in perf.values())
    report=dict(models=perf,total_runs=len(prompt),n=perf['M1']['n'])
    ab=list(rows(C/'ab_mistral_system_role/runs.jsonl'))
    AB={m:{c:reduce_arms([(r['meta']['ab_arm'],r) for r in ab if r['reader']==m and r['meta']['ab_condition']==c],
                   ['separate_system','folded_system']) for c in ['full','summary_M1_medium']} for m in ['M3','M4']}
    assert sum(2*v['n'] for x in AB.values() for v in x.values())==len(ab)
    old=[r for r in rows(E/'runs.jsonl') if r['condition']=='full' and r['task']=='alfworld' and r['reader']=='M3']
    new=list(rows(C/'alfworld_cap50/E2/runs.jsonl'))
    m4=list(rows(C/'pilot_alfworld_m4_full/runs.jsonl'))
    assert len(old)==len(new)==len(m4) and len({r['instance_id'] for r in old+new+m4})==len(old)
    cap=dict(instances=len(new),old_cap=max(r['steps'] for r in old),candidate_cap=max(r['steps'] for r in new),
             baseline_successes=int(sum(r['success'] for r in old)),successes=int(sum(r['success'] for r in new)))
    limits=read(C/'pilot_alfworld_reader_prompt/plan.json')['acceptance']
    assert limits==read(C/'alfworld_cap50/measurement.json')['acceptance']
    multiline=pd.DataFrame(rows(C/'full_multiline_v2/E2/runs.jsonl'))
    assert set(multiline.condition)=={'full'} and not multiline.duplicated(['instance_id','task','reader']).any()
    ml={t:(100*g.groupby('reader').success.mean()).to_dict() for t,g in multiline.groupby('task')}
    return dict(prompt=report,ab=dict(models=AB),cap=cap,m4=dict(instances=len(m4),successes=int(sum(r['success'] for r in m4)),acceptance=limits),
                multiline=dict(bounds=ml,runs=len(multiline)))
def choices():
    out={}
    source=(LIB/'analysis/power.R').read_text()
    threshold=float(re.search(r'which\(pw >= ([\d\.]+)\)',source)[1])
    for t in TASKS:
        name='power_lme_oracle' if t==TASKS[2] else f'power_{t}_c11'
        grid=read(CALC/f'power/{name}.json')['rows']
        j=next(i for i,r in enumerate(grid) if float(r['power'])>=threshold)
        n=int(grid[j]['n'])
        out[t]=dict(effective=n,nominal=([300,400,440][j] if t==TASKS[2] else n))
    out['max_su']=float(re.search(r'MAX_SU <- ([0-9.]+)',source)[1])
    old_spec=read(C/'lme10_pilot/E2/protocol_longmemeval.json')['task_config']
    out['sessions']={k:old_spec[k] for k in ['sessions_per_chunk','max_sessions']}
    return out
def main():
    d=pilot()
    for name,path in [('old',E),('c11',C/'e2_c11_alf_msq/E2'),('lme10',C/'lme10_pilot/E2'),('oracle',C/'lme_oracle_pilot/E2')]:
        d[name]=batch(path,ci=name=='c11')
    d['selected_runs']=d['c11']['runs']+d['oracle']['runs']
    d['selected_notes']=d['c11']['notes']+d['oracle']['notes']
    d['selected_cells']=len(IDS)**2
    d['chosen']=choices()
    save('calibration.json',d)
if __name__=='__main__':main()
