"""Independent cross-checks using a direct least-squares fit and cluster totals."""
from pathlib import Path
import csv,json,re
import numpy as np
from scipy import stats
from zipfile import ZipFile

root=Path(__file__).resolve().parent
def load(name):
    with (root/(name+'.csv')).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def same(x,y):
    np.testing.assert_allclose(x,y,rtol=0,atol=2e-11)
def effect(x):
    # Sum-to-zero factor coding, with a separate non-self family indicator.
    q=np.r_[np.eye(5),-np.ones((1,5))]
    w,r=np.indices((6,6)).reshape(2,-1)
    f=np.array([0,0,1,1,2,3])
    design=np.column_stack([np.ones(36),q[w],q[r],(w!=r)&(f[w]==f[r]),w==r])
    coef,_,rank,_=np.linalg.lstsq(design,x.reshape(len(x),36).T,rcond=None)
    assert rank==13
    return coef[-1]
def norm(x):
    return stats.zscore(x.reshape(-1,6),axis=0,ddof=1).reshape(x.shape)
def triple(row,k):
    return [float(row[k+suffix]) for suffix in ('','_lo','_hi')]
def boot(x,gs,seed=13):
    lab,k=np.unique(gs,return_inverse=True)
    denom=np.bincount(k)
    totals=np.bincount(k,weights=x)
    i=np.random.default_rng(seed).integers(len(lab),size=(2000,len(lab)))
    draws=totals[i].sum(1)/denom[i].sum(1)
    return [x.mean(),*np.percentile(draws,[2.5,97.5])]
def check():
    assert __debug__
    with np.load(root/'derived.npz',allow_pickle=False) as z: d=dict(z)
    p=json.loads((root/'A1_primary.json').read_text())
    graph=d['graph'][0,0,:,:,:,0]
    for x,key in [(graph,'raw'),(norm(graph),'sd')]:
        v=effect(x)
        same(v.mean(),p[key]['estimate'])
        same(stats.t.interval(.95,len(v)-1,loc=v.mean(),scale=stats.sem(v)),p[key]['ci95'])
    same(2*stats.t.cdf(-abs(v.mean()/stats.sem(v)),239),p['p'])
    for i,row in enumerate(load('A1_graphs')):
        block=d['graph'][i//2,i%2,:,:,:,0]
        same(effect(norm(block)).mean(),float(row['pred_sd']))
        same(effect(block).mean(),float(row['pred_nat_token']))
        same(100*effect(d['acc'][i//2]).mean(),float(row['accuracy_self_pp']))
    print('A1 OK. All 12 graph conditions, controlled t-test, intervals and baseline accuracy.')
    for row in load('A2_contexts'):
        co=row['cohort']
        base=d['matched'] if co.startswith('matched') else np.ones(982,bool)
        clean=d['clean'][base] if co.endswith('_clean') else np.ones(int(base.sum()),bool)
        x={'N':d['pred'][0,base],'R':d['pred'][1,base],'H1':d['history'][0],'H2':d['history'][1]}[row['context']][clean]
        tasks=d['tasks'][base][clean]
        use=(tasks==row['task']) if row['task']!='pooled' else np.ones(len(x),bool)
        assert int(use.sum())==int(row['items'])
        g=d['groups'][base][clean][use]
        assert len(np.unique(g))==int(row['clusters'])
        y=d['success'][base][clean][use]
        z=norm(x)[use]
        same(effect(z).mean(),float(row['pred_sd']))
        same(effect(x[use]).mean(),float(row['pred_nat_token']))
        same(100*effect(y).mean(),float(row['success_self_pp']))
        picks=x[use].argmax(1)
        acc=y[np.arange(len(y))[:,None],picks,np.arange(6)]
        gap=100*(acc-np.einsum('ijj->ij',y)).mean(1)
        same(gap.mean(),float(row['pick_minus_own_pp']))
        if row['task']=='pooled':
            same(boot(effect(z),g),triple(row,'pred_sd'))
            same(boot(effect(x[use]),g),triple(row,'pred_nat_token'))
            same(boot(gap,g,0),triple(row,'pick_minus_own_pp'))
            same(boot(100*effect(y),g),triple(row,'success_self_pp'))
    print('A2 OK. All 48 task and sample summaries. Independently redrew pooled intervals.')
    lm=d['tasks']=='longmemeval'
    for row in load('A3_judges'):
        y=d['success'].copy()
        if row['rule']=='J2': y[lm]=d['glm']
        if row['rule']=='both': y[lm]*=d['glm']
        ix=lm if row['scope']=='longmemeval' else np.ones(982,bool)
        v=effect(y[ix])*100
        same(boot(v,d['groups'][ix]),triple(row,'self_pp'))
        same(boot((y[ix,5]-y[ix,4]).mean(1)*100,d['groups'][ix]),triple(row,'gemma_minus_llama_pp'))
        if row['scope']=='longmemeval':
            p1=stats.ttest_1samp(v,-2,alternative='greater').pvalue
            p2=stats.ttest_1samp(v,2,alternative='less').pvalue
            same(max(p1,p2),float(row['tost_p']))
            same(stats.t.interval(.9,281,loc=v.mean(),scale=stats.sem(v)),
                 [float(row['tost90_lo']),float(row['tost90_hi'])])
    for row in load('A3_agreement'):
        a,b,c,e=[int(row[k]) for k in ('both_yes','only_J1','only_J2','both_no')]
        n=a+b+c+e
        assert n==int(row['n_answers'])
        same((a+e)/n*100,float(row['agreement_pct']))
        same(2*(a*e-b*c)/((a+b)*(b+e)+(a+c)*(c+e)),float(row['kappa']))
    print('A3 OK. All rules, pooled and memory effects, margins, kappas and separate one-sided tests.')
    with ZipFile(root/'A1-A3.xlsx') as book: assert book.testzip() is None
    for name in ['README.md','RESULTS.md']:
        for link in re.findall(r'\]\(([^)]+)\)',(root/name).read_text()):
            assert (root/link).is_file(),link
    print('Workbook and all local links OK.')
if __name__=='__main__': check()
