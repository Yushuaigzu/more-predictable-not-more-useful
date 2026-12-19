"""Reconstruct linear contrasts, exact permutations and t statistics without fitting or calling any model."""
import itertools
import numpy as np
from scipy.stats import t
tasks=('alfworld','musique','longmemeval')
names=tuple('M'+str(i+1) for i in range(6))
family=np.array([0,0,1,1,2,3])
n=6
A,B=np.nonzero(family[:,None]!=family)
J,K=np.nonzero(np.triu(family[:,None]!=family,1))
def group(task,i):
    return task+'/'+(i.rsplit('-c',1)[0] if task==tasks[0] else i.rsplit('_',1)[-1] if task==tasks[1] else i)
def weights(f=family,extra=False):
    # Solve normal equations for the last row of (X'X)^-1 X' using a baseline code.
    m=len(f)
    a,b=np.indices((m,m)).reshape(2,-1)
    x=np.column_stack([np.eye(m)[a],np.eye(m)[b,1:], (f[a]==f[b]) & (a!=b),a==b])
    inv=np.linalg.solve(x.T@x,x.T)
    return (x,inv) if extra else inv[-1].reshape(m,m)
h=weights()
q=-2*h[J,K]
# An additional exact rational check on the full six-by-six panel
den=np.array([[11,0,-3,-3,-2.5,-2.5],[0,11,-3,-3,-2.5,-2.5],[-3,-3,11,0,-2.5,-2.5],[-3,-3,0,11,-2.5,-2.5],[-2.5,-2.5,-2.5,-2.5,12,-2],[-2.5,-2.5,-2.5,-2.5,-2,12]])/68
assert np.max(abs(h-den))<1e-13
def delta(y,f=family):
    return np.sum(y*(den if np.array_equal(f,family) else weights(f)),axis=(-2,-1))
def perreader(m):
    x,inv=weights(extra=True)
    return np.diag(m-(x[:,:-2]@inv[:-2]@m.ravel()).reshape(6,6))
def ranking(m):
    a=np.arange(m.shape[0])
    s=np.array([sum(m[j,k] for j,k in enumerate(p)) for p in itertools.permutations(a)])/len(a)
    higher=int(np.sum(s>s[0]+1e-12));ties=int(np.sum(abs(s-s[0])<1e-12))
    return [higher+1,higher+ties,(higher+ties)/len(s)]
def stats(u,bound=.02):
    u=np.asarray(u,dtype=float)
    n=len(u)
    m=u.mean()
    if n<2 or u.std()==0:return {'n':n,'est':m}
    se=u.std(ddof=1)/n**.5
    low=t.sf((m+bound)/se,n-1)
    high=t.cdf((m-bound)/se,n-1)
    return dict(n=n,est=m,se=se,ci95=t.interval(.95,n-1,loc=m,scale=se),ci90=t.interval(.90,n-1,loc=m,scale=se),p=2*t.sf(abs(m/se),n-1),tost=max(low,high))
def count(groups,rng=None,strata=None,method='integers',boot=2000):
    if rng is None:rng=np.random.default_rng(13)
    size=len(groups)
    if strata is None:strata=np.zeros(size)
    out=np.zeros((boot,size),dtype=int)
    for s in np.unique(strata):
        ix=strata==s
        uni,cc=np.unique(np.array(groups)[ix],return_inverse=True);n=len(uni)
        if method=='integers':
            a=rng.integers(n,size=(boot,n))+n*np.arange(boot)[:,None]
            b=np.bincount(a.flatten(),minlength=n*boot).reshape(boot,n)
        else:b=rng.multinomial(n,np.ones(n)/n,size=boot)
        out[:,ix]=b[:,cc]
    return out
def ci(arr):return np.percentile(arr,[2.5,97.5],axis=0)
def means(c,y):
    return ((c @ y.reshape(len(y),-1))/c.sum(axis=1)[:,None]).reshape((len(c),)+y.shape[1:])
def transfer(info):
    # 26 cross-family cells. Projection via centering both sets of indicators and removing their joint span.
    eye=np.eye(6)
    X=np.c_[eye[A],eye[B,:-1]]
    M=np.eye(len(A))-X@np.linalg.solve(X.T@X,X.T)
    assert np.linalg.matrix_rank(M,tol=1.e-10)==15
    rng=np.random.default_rng(13)
    trainrows={}
    for task in tasks:
        x,y,groups=info[task]
        x=x[:,A,B];y=y[:,A,B]
        c=count(groups,rng,method='multinomial')
        trainrows[task]=means(np.vstack([np.ones(len(x)),c]),np.stack([x,x**2,y],axis=1))
    def proj(reference,target):
        s=np.column_stack([np.sqrt(reference[:,1,B==j].mean(1)-reference[:,0,B==j].mean(1)**2) for j in range(6)])
        return -(target[:,0]/s[:,B])@M, target[:,2]@M
    def norm(m):return m/np.sqrt(np.mean(m**2,axis=1,keepdims=True))
    ans={}
    for task,held in trainrows.items():
        others=[trainrows[k] for k in tasks if k!=task]
        ref=(others[0]+others[1])/2
        f,y=map(norm,proj(ref,ref))
        g,z=proj(ref,held)
        ans[task]=np.array([(f*g).mean(1),100*(f*z).mean(1),100*(y*z).mean(1)]).T
    ans['equal']=np.mean(list(ans.values()),axis=0)
    ref=sum(trainrows.values())/3
    pred=norm(proj(ref,ref)[0])
    out={k:np.vstack((d[0],ci(d[1:]))) for k,d in ans.items()}
    return out,pred,rng
