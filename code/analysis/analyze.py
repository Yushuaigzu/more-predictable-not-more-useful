"""Analysis of the three frozen experiments. No generation or changes to the delivery."""
import csv
import json
import numpy as np
from scipy import stats
from sources import a, OUT, MS, TASKS, ARMS, graph_stats, standard, boot
from refit import panels

def save(name,tab):
    keys=dict.fromkeys(k for r in tab for k in r)
    with (OUT/(name+'.csv')).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(keys))
        w.writeheader()
        for row in tab:
            assert all(not isinstance(v,(float,np.floating)) or np.isfinite(v) for v in row.values())
            w.writerow(row)

def bounds(name,est,dist):
    assert np.isfinite(dist).all()
    lo,hi=np.quantile(dist,[.025,.975])
    return {name:float(est),name+'_lo':float(lo),name+'_hi':float(hi)}

def iv(name,x,B):
    assert np.isfinite(x).all() and x.ndim==1
    return bounds(name,x.mean(),a.boot_mean(B,x))

def tiv(name,v):
    d=a.interval(v)
    return {name:d['estimate'],name+'_lo':d['ci95'][0],name+'_hi':d['ci95'][1]}

def agreement_one(label,x,y,B):
    x=x.reshape(len(x),-1)
    y=y.reshape(len(y),-1)
    assert np.isin(x,[0,1]).all() and np.isin(y,[0,1]).all()
    rates=np.column_stack([(x==y).mean(1),x.mean(1),y.mean(1)])
    obs,p1,p2=np.vstack([rates.mean(0),a.boot_mean(B,rates)]).T
    expected=p1*p2+(1-p1)*(1-p2)
    k=(obs-expected)/(1-expected)
    return dict(group=label,n_questions=len(x),n_answers=x.size,
                both_yes=int((x*y).sum()),only_J1=int((x*(1-y)).sum()),
                only_J2=int(((1-x)*y).sum()),both_no=int(((1-x)*(1-y)).sum()),
                **bounds('agreement_pct',100*obs[0],100*obs[1:]),**bounds('kappa',k[0],k[1:]))

def names(means):
    return '/'.join(m for m,v in zip(MS,means) if abs(v-max(means))<1e-12)

def best(mat):
    return '|'.join(names(v) for v in mat.T)

def top_ranks(z):
    zavg=z.mean(0)
    rank=a.identity_rank(zavg)
    return dict(all_self_first=rank[0],all_self_last=rank[1],best_writer=names(zavg.mean(1)),
                best_for_each_reader=best(zavg))

def family_coeff():
    # Compare the fitted self coefficient to the fitted same-family coefficient.
    design=np.array([[1,w==r,w!=r and a.FAMILY[w]==a.FAMILY[r],
                      *[int(w==i) for i in range(1,6)],*[int(r==i) for i in range(1,6)]]
                     for w,r in np.ndindex(6,6)],float)
    mat=np.linalg.pinv(design)
    np.testing.assert_allclose(mat[1],a.H.ravel(),atol=1e-14,rtol=0)
    return mat[2].reshape(6,6)
F=family_coeff()

def family_stats(z,B):
    paired=(np.diagonal(z,axis1=1,axis2=2)[:,:4]-z[:,[1,0,3,2],np.arange(4)]).mean(1)
    return {**iv('self_minus_family_coef_sd',a.delta(z)-(z*F).sum((1,2)),B),
            **iv('own_minus_sibling_direct_sd',paired,B)}

def swaps(key,z,B,details):
    p=a.pair_report(z,B)
    for pair,v in p['pairs'].items():
        data=dict(**key,pair=pair,weight=v['weight'])
        for k in ('first','second','swap'):
            data.update({k:v[k]['estimate'],k+'_lo':v[k]['ci95'][0],k+'_hi':v[k]['ci95'][1]})
        details.append(data)
    return {k:p[k] for k in ('both_self','both_other','same_winner','ties')}

def select(x,y,B):
    # Follow check_handoffs.py. First writer in model order breaks ties.
    k=x.argmax(1)
    own=np.diagonal(y,axis1=1,axis2=2)
    pick=np.take_along_axis(y,k[:,None,:],axis=1)[:,0,:]
    winners=x==x.max(1,keepdims=True)
    avg=(winners*y).sum(1)/winners.sum(1)
    return dict(pick_pct=100*pick.mean(),own_pct=100*own.mean(),picked_self_pct=100*(k==np.arange(6)).mean(),
                tied_reads=int((winners.sum(1)>1).sum()),reads=k.size,
                **iv('pick_minus_own_pp',100*(pick-own).mean(1),B),
                **iv('tie_avg_minus_own_pp',100*(avg-own).mean(1),B))

def writer_rows(rows,key,z,B):
    v=z.mean(2)
    boots=a.boot_mean(B,v)
    for i,m in enumerate(MS):
        rows.append(dict(**key,writer=m,**bounds('mean_sd',v[:,i].mean(),boots[:,i]),
                         boot_first_pct=100*(boots[:,i]>=boots.max(1)-1e-12).mean(),
                         **{'reader_'+r:val for r,val in zip(MS,z[:,i].mean(0))}))

def association(p,q,B):
    # Descriptive across-graph correlation between paired self coefficients.
    moments=np.column_stack([p,q,p*p,q*q,p*q])
    x,y,x2,y2,xy=np.vstack([moments.mean(0),a.boot_mean(B,moments)]).T
    r=(xy-x*y)/np.sqrt((x2-x*x)*(y2-y*y))
    return bounds('r_delta_pred_accuracy',r[0],r[1:])

def a1(d):
    top,details,robust,readers=[],[],[],[]
    dom=d['domain']
    B=boot(np.arange(len(dom)),dom)
    with np.load(OUT/'non_id.npz') as sub:
        words=sub['score']
        counts=sub['count']
    for i,arm in enumerate(ARMS):
        y=d['acc'][i]
        for j,context in enumerate(('N','R')):
            key=dict(arm=arm,context=context)
            v=d['graph'][i,j,:,:,:,0]
            total=d['graph'][i,j,:,:,:,1]
            z=standard(v)
            sd,raw=a.delta(z),a.delta(v)
            primary=(i==0 and j==0)
            row=dict(**key,graphs=len(v),primary=primary,**iv('pred_sd',sd,B),**iv('pred_nat_token',raw,B),
                     **iv('total_sd',a.delta(standard(total)),B),**iv('total_nats',a.delta(total),B),
                     accuracy_pct=100*y.mean(),**tiv('accuracy_self_pp',100*a.delta(y)),
                     **family_stats(z,B),**swaps(key,z,B,details),**top_ranks(z),
                     **association(sd,a.delta(y),B),**select(v,y,B))
            if primary:
                tst=stats.ttest_1samp(sd,0)
                row.update(**tiv('primary_sd',sd),**tiv('raw_t_nat_token',raw),
                           primary_t=float(tst.statistic),primary_df=int(tst.df),primary_p=float(tst.pvalue))
                primary_out=dict(n=len(z),t=float(tst.statistic),p=float(tst.pvalue),
                                 se=a.interval(sd)['se'],sd=a.interval(sd),raw=a.interval(raw),
                                 accuracy_fraction=a.tests(a.delta(y)))
                # Scores are in fractions for the original equivalence test, in pp in the output table.
                assert abs(primary_out['accuracy_fraction']['estimate']*100-.67)<.005
                (OUT/'A1_primary.json').write_text(json.dumps(primary_out,indent=2,allow_nan=False)+'\n')
                reader_contrib=a.H[None,:,:]*v
                for r,m in enumerate(MS):
                    scale=v[:,:,r].std(ddof=1)
                    contrib=reader_contrib[:,:,r].sum(1)
                    readers.append(dict(reader=m,reader_scale=scale,**iv('raw_contribution',contrib,B),
                                        **iv('standardized_contribution',contrib/scale,B)))
                assert np.isclose(sum(k['standardized_contribution'] for k in readers),sd.mean())
            eligible=counts[i,j]>0
            row.update(no_wording_cells=int((~eligible).sum()),
                       complete_wording_graphs=int(eligible.all((1,2)).sum()))
            # No arbitrary filling, and no changes to the study cohort for ID-only notes.
            if eligible.all():
                words_v=words[i,j]
                row.update(**iv('non_id_sd',a.delta(standard(words_v)),B),
                           **iv('non_id_nat_token',a.delta(words_v),B))
            top.append(row)
            for topic in np.unique(dom):
                sub=dom==topic
                b=boot(np.arange(sub.sum()))
                robust.append(dict(**key,subset=topic,graphs=int(sub.sum()),
                                   **iv('pred_sd',sd[sub],b),**iv('pred_nat_token',raw[sub],b)))
            for idx,m in enumerate(MS):
                keep=[k for k in range(6) if k!=idx]
                coef=graph_stats.weights([MS[k] for k in keep])
                def drop(x):
                    return (x[:,keep][:,:,keep]*coef).sum((1,2))
                robust.append(dict(**key,subset='omit_'+m,graphs=len(z),
                                   **iv('pred_sd',drop(z),B),**iv('pred_nat_token',drop(v),B)))
    save('A1_graphs',top)
    save('A1_sensitivity',robust)
    save('A1_contributions',readers)
    save('A1_swaps',details)

def a2(d):
    table,details,writers=[],[],[]
    matched=d['matched']
    # Reader standardization is across tasks separately within each context and cohort.
    # Task breakdowns keep those scales. Bootstrap samples do not re-estimate them.
    for history in [False,True]:
        base=matched if history else np.ones_like(matched)
        ctx=dict(zip(('N','R'),d['pred'][:,base]))
        if history:ctx.update(zip(('H1','H2'),d['history']))
        for clean in (False,True):
            keep=d['clean'][base] if clean else np.ones(int(base.sum()),bool)
            cohort=('matched' if history else 'full')+('_clean' if clean else '')
            tasks=d['tasks'][base][keep]
            gs=d['groups'][base][keep]
            scores=d['success'][base][keep]
            z={c:standard(x[keep]) for c,x in ctx.items()}
            for task in ('pooled',*TASKS):
                take=np.ones(len(tasks),bool) if task=='pooled' else tasks==task
                B=boot(gs[take])
                # The exact note-selection comparator quoted in the plan uses seed 0.
                Bs=a.resample(gs[take],np.random.default_rng(0)).astype(float)
                y=scores[take]
                for c,x in ctx.items():
                    raw=x[keep][take]
                    v=z[c][take]
                    key=dict(cohort=cohort,task=task,context=c)
                    groups=len(np.unique(gs[take]))
                    rank=a.identity_rank(raw.mean(0))
                    row=dict(**key,items=len(y),clusters=groups,**iv('pred_sd',a.delta(v),B),
                             **iv('pred_nat_token',a.delta(raw),B),**top_ranks(v),
                             raw_rank_first=rank[0],raw_rank_last=rank[1],
                             **family_stats(v,B),**swaps(key,v,B,details),
                             **iv('success_self_pp',100*a.delta(y),B),**select(raw,y,Bs),
                             success_pct=100*y.mean(),best_success_writer=names(y.mean((0,2))),
                             best_success_by_reader=best(y.mean(0)))
                    table.append(row)
                    writer_rows(writers,key,v,B)
    ref=next(r for r in table if (r['cohort'],r['task'],r['context'])==('full','pooled','N'))
    assert np.allclose([ref['pick_minus_own_pp'+k] for k in ('','_lo','_hi')],[-1.97,-3.42,-.51],atol=.005)
    assert abs(ref['pred_sd']-.159)<.0005 and ref['raw_rank_first']==7
    assert ref['all_self_first']==1 and ref['best_for_each_reader']=='|'.join(['M5']*6)
    save('A2_contexts',table)
    save('A2_swaps',details)
    save('A2_writers',writers)

def a3(d):
    lm=d['tasks']=='longmemeval'
    labels,summary,writers=[],[],[]
    groups=d['groups'][lm]
    B=boot(groups)
    j1=d['success'][lm]
    j2=d['glm']
    ca=d['controls'][:,lm]
    cb=d['glmctrl']
    for k,j in (('E4',(j1,j2)),('E3_none',(ca[0],cb[0])),('E3_full',(ca[1],cb[1])),
                ('E3+E4',tuple(np.concatenate([y.reshape(len(y),-1),*c],axis=1)
                          for y,c in ((j1,ca),(j2,cb))))):
        labels.append(agreement_one(k,*j,B))
    for i,m in enumerate(MS):
        labels.append(agreement_one('E4_writer_'+m,j1[:,i],j2[:,i],B))
        labels.append(agreement_one('E4_reader_'+m,j1[:,:,i],j2[:,:,i],B))
    for q in np.unique(d['qtype']):
        pick=d['qtype']==q
        labels.append(agreement_one('E4_type_'+q,j1[pick],j2[pick],boot(groups[pick])))
    assert sum(r['n_answers'] for r in labels if r['group'].startswith('E4_type_'))==10152
    for rule,panel in panels(d):
        controls=d['controls'].copy()
        controls[:,lm]={'J1':ca,'J2':cb,'both':ca*cb}[rule]
        with (OUT/f'mixed_{rule}.csv').open() as f:
            fit={r['task']:{k:float(v) for k,v in r.items() if k!='task'} for r in csv.DictReader(f)}
        for scope in ('longmemeval','pooled'):
            mask=lm if scope=='longmemeval' else np.ones(len(panel),bool)
            y=panel[mask]
            b=boot(d['groups'][mask])
            yhat=y.mean(2)
            key=dict(rule=rule,scope=scope)
            matrix=y.mean(0)
            effects=a.delta(y)
            results=dict(**key,items=len(y),clusters=len(np.unique(d['groups'][mask])),
                       **iv('success_pct',100*y.mean((1,2)),b),
                       **iv('none_pct',100*controls[0,mask].mean(1),b),
                       **iv('full_pct',100*controls[1,mask].mean(1),b),
                       **iv('self_pp',100*effects,b),**iv('gemma_minus_llama_pp',100*(yhat[:,5]-yhat[:,4]),b),
                       best_writer=names(matrix.mean(1)),best_for_each_reader=best(matrix))
            if scope=='longmemeval':
                t=a.tests(effects)
                results.update(tost90_lo=100*t['ci90'][0],tost90_hi=100*t['ci90'][1],
                               tost_p=t['tost'],tost_pass=t['tost']<.05,**fit[scope])
                assert (min(t['ci90'])>-.02 and max(t['ci90'])<.02)==results['tost_pass']
                if rule=='J1':
                    assert abs(t['tost']-.0159342100148954)<1e-12
                    assert abs(results['self_pp']-.696182728410514)<1e-10
                    assert round(results['self_pp_lo'],2)==-.49 and round(results['self_pp_hi'],2)==1.91
            summary.append(results)
            for i,m in enumerate(MS):
                writers.append(dict(**key,writer=m,**iv('success_pct',100*yhat[:,i],b),
                                    **{'reader_'+r+'_pct':100*val for r,val in zip(MS,matrix[i])}))
    save('A3_agreement',labels)
    save('A3_judges',summary)
    save('A3_writers',writers)

if __name__=='__main__':
    with np.load(OUT/'derived.npz',allow_pickle=False) as arrays:d=dict(arrays)
    a1(d)
    a2(d)
    a3(d)
    print('Reproduced the baseline estimates and finished A1, A2 and A3 analyses.')
