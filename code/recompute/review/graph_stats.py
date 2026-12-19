"""Independent inference on the rebuilt endpoints. Replicate the original order of resampling."""
from graph_build import *
import io
from scipy.stats import ttest_ind
def resamples(dom0,dom):
    rng=np.random.default_rng(13)
    def consume(n):rng.integers(n,size=(2000,n))
    with zipfile.ZipFile(v1) as z:
        for t in tasks:
            def cases(split):
                return [x['instance_id'] for x in map(json.loads,io.BytesIO(z.read(f'idiolects/data/instances/{t}/{split}.jsonl'))) if not x['instance_id'].endswith('_abs')]
            dev,test=cases('dev'),cases('test')
            for ss in (dev,test):consume(len({group(t,i) for i in ss}))
            if t=='musique':
                union=dev+test
                consume(len({i.split('_')[-1] for i in union}))
                # Components of overlapping MuSiQue subquestions. The earlier resampling consumes these random numbers.
                paths=[set(x.split('__')[1].split('_')) for x in union]
                unseen=set(range(len(paths)));comps=[]
                while unseen:
                    cluster={unseen.pop()}
                    while True:
                        atoms=set.union(*(paths[k] for k in cluster))
                        other={i for i in unseen if paths[i]&atoms}
                        if not other:break
                        cluster.update(other);unseen-=other
                    comps.append(cluster)
                ns=sum(bool(sorted(c)[0]<len(dev)) for c in comps)
                size=sum(len(c) for c in comps if min(c)>=len(dev))
                nr=len(comps)-ns
    consume(ns);consume(nr)
    for lab in np.unique(dom0):consume((dom0==lab).sum())
    return count(range(len(dom)),rng,dom),{'dev_components':ns,'disjoint_test_components':nr,'disjoint_test_n':size}
def pairing(hist,arm,domain):
    results,pred,rng=transfer({t:tuple(hist[k][hist['tasks']==t] for k in ('x','y','gs')) for t in tasks})
    sel=['explicit','b50']
    scores=100*np.stack([arm[k][:,A,B] for k in sel],axis=1)
    scores=np.concatenate((scores,np.diff(scores,axis=1)),axis=1)
    out={};by=[]
    for label in ['meeting','shipping']:
        data=scores[domain==label]
        c=count(range(len(data)),rng,method='multinomial')
        by.append(means(np.vstack([np.ones(len(data)),c]),data))
        out[label]=by[-1][0]@pred[0]/26
    evaluation=(by[0]+by[1])/2
    paired=(evaluation*pred[:,None,:]).mean(2);fixed=evaluation@pred[0]/26
    out.update(est=paired[0],joint=ci(paired[1:]),fixed=ci(fixed[1:]))
    for j,m in enumerate(names):
        keep=(A!=j)&(B!=j);smaller=np.arange(6)!=j
        Z=np.c_[np.eye(6)[A],np.eye(6)[B]][keep]
        f=pred[0][keep]
        resid=f-Z@np.linalg.pinv(Z)@f
        out[m]=dict(slopes=scores.mean(0)[:,keep]@resid/(resid@resid),
                    own=[100*delta(arm[k].mean(0)[smaller][:,smaller],family[smaller]) for k in sel])
    return out
def swaps(mat):
    a=mat[:,J,J]-mat[:,K,J]
    b=mat[:,K,K]-mat[:,J,K]
    swap=.5*(a+b)
    err=np.max(abs(delta(mat)-swap@q))
    assert err<1e-12
    x,y=a.mean(0),b.mean(0)
    return dict(n=len(mat),mean=delta(mat).mean(),same=np.sum(x*y<0),both_self=np.sum((x>0)&(y>0)),both_other=np.sum((x<0)&(y<0)),ties=np.sum(x*y==0),
                directions=np.stack([x,y,swap.mean(0)]).T,weighted_pp=swap.mean(0)*q*100,maxerr=err),np.stack([a,b,swap],axis=2)
def go():
    hinfo=np.load(here/'history_matrices.npz',allow_pickle=False)
    test=np.load(here/'test-d.npz',allow_pickle=False);pilot=np.load(here/'pilot-d.npz',allow_pickle=False)
    di=js(here/'test-d_check.json')
    ans={};res={}
    dom=test['domain']
    mat={k:test[k].mean(3) for k in arms}
    res['counts']={k:int(test[k].size) for k in basearms+arms}
    res['acc']={k:mat[k].mean() for k in arms};res['effect']={k:stats(delta(y)) for k,y in mat.items()}
    res['domain']={d:{k:stats(delta(u[dom==d])) for k,u in mat.items()} for d in ['shipping','meeting']}
    res['secondary']={}
    for k,(a,b) in enumerate([('implicit','explicit'),('b5','b50'),('turn5','fresh5'),('own_label','other_label')],5):
        diff=mat[a]-mat[b]
        res['secondary'][f'E{k}']=dict(interaction=stats(delta(diff)),acc=stats(diff.mean((1,2))))
    ps=[val['interaction']['p'] for val in res['secondary'].values()]
    res['holm']=np.minimum(1,np.maximum.accumulate(np.sort(ps)*np.arange(4,0,-1)))[np.argsort(np.argsort(ps))]
    ctr=mat['explicit'];free=mat['b50']
    res['R34']={d:stats(delta((free-ctr)[sel])) for d,sel in [('all',np.ones(len(dom),bool)),('meeting',dom=='meeting'),('shipping',dom=='shipping')]}
    # Descriptive sensitivities. Do not treat paths as independent for inference.
    res['R28_other_bounds']={str(b):stats(delta(ctr),b)['tost'] for b in (.01,.015,.02)}
    res['R28_notied_pairgraphs']=int((~test['tie'].any((1,2))).sum())
    res['R28_untied_documents']=int((~test['tie'].any(2)).sum())
    res['R28_unadjusted']=np.diag(ctr.mean(0)).mean()-ctr.mean(0)[~np.eye(6,dtype=bool)].mean()
    res['heterogeneity']={}
    for k,x in [('b50',free),('explicit',ctr),('gap',free-ctr)]:
        a,b=[100*delta(x)[dom==d] for d in ('shipping','meeting')]
        contrast=ttest_ind(a,b,equal_var=False)
        res['heterogeneity'][k]=dict(diff=a.mean()-b.mean(),ci=list(contrast.confidence_interval()),p=contrast.pvalue)
    res['swaps']={};raw={}
    c,meta=resamples(pilot['domain'],dom)
    res['bootstrap_inputs']=meta
    yhist={t:hinfo['y'][hinfo['tasks']==t] for t in tasks}
    for k,y in {**yhist,**{k:mat[k] for k in ['explicit']+budgets}}.items():
        res['swaps'][k],raw[k]=swaps(y)
    for domain in ['meeting','shipping']:
        res['swaps'][domain],_=swaps(free[dom==domain])
    total=sum(a['n'] for k,a in res['swaps'].items() if k not in ('meeting','shipping'));res['matrices']=total
    r35=res['swaps']['b50'];boot=means(c,raw['b50']);r35['ci']=ci(boot);r35['weights']=q
    r35['same_winner_distribution']=dict(Counter(map(int,np.sum(boot[:,:,0]*boot[:,:,1]<0,axis=1))))
    r35['same_winner_robust']=sum(x*y<0 and (r35['ci'][0,j,:2]*r35['ci'][1,j,:2]>0).all() for j,(x,y,_) in enumerate(r35['directions']))
    r35['top2']=np.sort(r35['weighted_pp'])[-2:].sum()
    r35['negative']=np.sum(r35['weighted_pp'][r35['weighted_pp']<0])
    layout=test['layout_b50'];x=layout[:,J];y=layout[:,K];ok=(x*y)>0
    res['checked']={}
    for k,sel in [('all',x>=0),('exact',ok),('chains',(x==2)&(y==2)),('edges',(x==1)&(y==1)),('mixed',ok&(x!=y))]:
        w=sel*q
        den=w.sum(1);both=np.stack([raw['b50'][:,:,2],raw['explicit'][:,:,2]],axis=2)
        nums=(np.concatenate([both,-np.diff(both,axis=2)],axis=2)*w[:,:,None]).sum(1)
        res['checked'][k]=dict(graphs=sel.any(1).sum(),n=sel.sum(),mass=den.mean(),shipping=den[dom=='shipping'].sum()/den.sum(),
                                mean=nums.sum(0)/den.sum(),ci=ci((c@nums)/(c@den)[:,None]))
    res['graph_transfer']=pt=pairing(hinfo,mat,dom)
    res['changes']={}
    for a,b in [('own_label','other_label'),('own_label','explicit'),('other_label','explicit')]:
        old,new=test['choices_'+b],test['choices_'+a]
        changed=old!=new;x,y=test[b],test[a]
        res['changes'][a+'/'+b]=dict(n=x.size,bad=((old<0)|(new<0)).sum(),changed=np.sum(changed),change_rate=changed.mean(),
                win=np.sum(y>x),loss=np.sum(y<x),wrong=np.sum(changed&(x==0)&(y==0)),correct=[x.sum(),y.sum()],by_reader=(y-x).mean((0,1,3))*100,
                paired=stats((y-x).mean((1,2,3))*100,2))
    pri=res['effect']['explicit'];mt=ctr.mean(0);p0=res['changes']['own_label/other_label'];p1=res['changes']['own_label/explicit']
    last=test['last'];mask=np.eye(4,dtype=bool)
    dc=last[:,:,:,mask].mean((1,2,3))-last[:,:,:,~mask].mean((1,2,3))
    s=di['paths']['explicit']
    ans.update({'R26.1':100*js(here/'bridge_check.json')['paths']['none']['correct3']/js(here/'bridge_check.json')['paths']['none']['n'],
                'R26.2':100*js(here/'bridge_check.json')['paths']['implicit']['orig2']/js(here/'bridge_check.json')['paths']['implicit']['orig'],
                'R27.1':100*stats(delta(pilot['own_label'].mean(3)))['ci95'][1],'R27.2':stats(delta(pilot['b5'].mean(3)))['p'],
                'R28.2':100*pri['ci90'][0],'R28.7':sum(len(ly) for ly in js(v/'test-d/cases.json')[0]['stages'][0]),
                'R29.1':100*stats(dc)['ci95'][1],'R29.2':100*res['secondary']['E5']['interaction']['est'],
                'R30.1':100*stats(delta(free[~test['clip_b50'].any(1)]))['ci95'][1],'R30.2':di['b30']['menu'],
                'R30.3':100*res['domain']['shipping']['b50']['est'],'R30.4':js(v/'test-d/write_M1.json')['rows'][0]['notes']['b20']['budget'],
                'R30.5':js(v/'test-d/write_M1.json')['rows'][0]['notes']['b10']['budget'],'R30.6':di['b50']['menu'],
                'R30.7':100*res['domain']['shipping']['b5']['est'],'R30.8':100*di['b5']['ok'],
                'R31.1':di['change']['ci95'][1],'R31.2':di['same'],
                'R32.1':p1['n'],'R32.2':p1['bad'],'R32.3':res['effect']['other_label']['p'],'R32.4':100*pri['ci95'][0],
                'R32.5':100*mat['own_label'].mean(),'R32.6':p0['n'],'R32.7':p0['paired']['p'],'R32.8':p0['paired']['est'],
                'R33.1':pt['shipping'][0],'R33.2':pt['M2']['own'][0],'R33.3':pt['joint'][0,1],'R33.4':pt['meeting'][0],
                'R33.5':pt['M5']['slopes'][0],'R33.6':pt['M5']['slopes'][1],'R33.7':pt['M3']['own'][0],'R33.8':pt['shipping'][1],
                'R34.1':np.sum(layout[:,0]==2),'R34.2':100*res['effect']['b50']['ci95'][1],
                'R35.1':100*r35['directions'][0,0],'R35.2':100*r35['ci'][1,6,0],'R35.3':res['swaps']['b5']['both_other'],
                'R35.4':100*r35['ci'][1,10,2],'R35.5':100*r35['ci'][1,2,2],'R35.6':100*r35['ci'][0,9,0],'R35.7':100*r35['directions'][10,1],
                'R36.1':100*res['checked']['exact']['ci'][1,1],'R36.2':100*res['checked']['mixed']['ci'][1,2],
                'R45.1':sum(d['groups'] for d in di['checks'].values()),'R45.2':sum(d['answer_disagreement'] for d in di['checks'].values()),
                'R47.1':di['positions']['M4']['table']['A'],'R47.2':di['positions']['M1']['implicit']['A'],
                'R48.1':100*mat['other_label'][:,:,2].mean(),'R48.2':100*mat['implicit'][:,:,2].mean()})
    for j,a,b in [(1,0,3),(3,0,5),(4,0,0),(5,5,3),(6,5,0),(8,4,2)]:ans['R28.'+str(j)]=100*mt[a,b]
    select=pilot['b10'].sum((0,3)).argmax(axis=0)
    ans['R37.2']=mat['b10'][:,select,range(6)].mean()*100
    save('正式图核查.json',res);save('G.json',ans)
    print('Replications',len(ans),'D',pri,'b50',res['effect']['b50'],'gap',res['R34']['all'])
    print('Swaps',r35['same_winner_distribution'],r35['same_winner_robust'],r35['top2'],r35['weighted_pp'])
    print('Target vs visible',stats(dc),'Change',p0,'transfer',pt['est'],pt['joint'])
    print('Errors not exceeding',max(s['maxerr'] for s in res['swaps'].values()))
if __name__=='__main__':go()
