"""审查者附加的敏感性分析。只用已核对矩阵，不估计生成模型。"""
from records import *
from statcheck import *
hist=np.load(here/'history_matrices.npz',allow_pickle=False)
x,y,gs,ts,keep=[hist[k] for k in ('x','y','gs','tasks','keep')]
z=(x-x.mean((0,1)))/x.std((0,1),ddof=1)
perm=np.array(list(itertools.permutations(range(6))))
matrix=np.zeros((36,len(perm)))
for k,p in enumerate(perm):matrix[p*6+np.arange(6),k]=1/6
def ranks(u):
    d=u.reshape(len(u),-1)@matrix
    order=(d>d[:,:1]+1e-12).sum(1)+1
    gap=d[:,0]-d[:,1:].max(1)
    return dict(rank=int(order[0]),next_author_by_reader=(perm[d[0,1:].argmax()+1]+1),gap=gap[0],gap_interval=ci(gap[1:]),
              bootstrap_first=(order[1:]==1).sum(),median=np.median(order[1:]),limits=ci(order[1:]))
def task_association(i):
    # Pearson across instances, using resampled weights and a common standardization.
    a=-delta(z)[i];b=delta(y)[i]*100
    C=count(gs[i])
    u,v,aa,bb,ab=means(np.vstack([np.ones(len(a)),C]),np.stack([a,b,a*a,b*b,a*b],1)).T
    cor=(ab-u*v)/np.sqrt((aa-u*u)*(bb-v*v))
    return (cor[0],ci(cor[1:]))
def check(i):
    C=np.vstack([np.ones(sum(i)),count(gs[i])])
    a,b,c,d=[means(C,s[i]) for s in (x,y,z,x*x)]
    avg=a.mean(1,keepdims=True)
    n=6*C.sum(1)[:,None,None]
    sd=np.sqrt((d.mean(1,keepdims=True)-avg**2)*n/(n-1))
    return dict(n=i.sum(),fixed=ranks(-c),within_scales=ranks(-(a-avg)/sd),raw=ranks(-a),success=ranks(b),
                corr=task_association(i),check=[delta(c[0]),delta(b[0])])
res={'pooled':check(np.ones(len(ts),bool)),'heldout':check(keep)}
def group_t(arm,labels):
    # Intercept-only CR1 on instance contrasts. Keep instance weights, finite-G factor G/(G-1).
    from scipy.stats import t as tdist
    d=delta(arm)
    g,idx=np.unique(labels,return_inverse=True)
    n=len(g)
    influence=np.bincount(idx,weights=d-d.mean())
    se=np.linalg.norm(influence)*np.sqrt(n/(n-1))/len(d)
    low=tdist.sf((d.mean()+.02)/se,n-1)
    high=tdist.cdf((d.mean()-.02)/se,n-1)
    return dict(n=n,estimate=d.mean()*100,se_pp=se*100,ci90=tdist.interval(.9,n-1,loc=100*d.mean(),scale=100*se),tost=max(low,high))
for t in tasks:
    ix=ts==t
    res[t]=check(ix)
    res[t]['review_group_t']=group_t(y[ix],gs[ix])
dom=np.load(here/'test-d.npz',allow_pickle=False)
pilot=np.load(here/'pilot-d.npz',allow_pickle=False)
res['policy']={}
from graph_stats import resamples
boot_original,_=resamples(pilot['domain'],dom['domain'])
for a in ['explicit','b50','b30','b20','b10','b5']:
    train=pilot[a].mean((0,3))
    score=dom[a].mean(3)
    common=train.mean(1).argmax()
    individual=train.argmax(0)
    one=score[:,common,:].mean(1)
    different=score[:,individual,np.arange(6)].mean(1)
    own=np.diagonal(score,axis1=1,axis2=2).mean(1)
    boot=count(range(len(own)),strata=dom['domain'])
    res['policy'][a]={'choose':common+1,'select':individual+1,'accuracy':[own.mean(),one.mean(),different.mean()],'gain':one.mean()-own.mean(),
                      'gain_ci':ci(means(boot_original,one-own)),'fresh_stream_ci':ci(means(boot,one-own)),'personalized':different.mean()-one.mean(),'per_domain':{j:np.mean((one-own)[dom['domain']==j]) for j in ['shipping','meeting']}}
save('sensitivity.json',res)
for k,p in res.items():
    if k=='policy':print('policy',p['b50']);continue
    print(k,p['fixed'],p['corr'],p['within_scales']['bootstrap_first'],p['success']['limits'])
