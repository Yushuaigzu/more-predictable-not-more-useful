import json,csv,numpy as np,re,collections
from sources import DATA, HIST, OUT, rows as read_rows
M=[f'M{i}' for i in range(1,7)]
fam=[0,0,1,1,2,3]; I=range(6)
X=np.array([[1,w==r,w!=r and fam[w]==fam[r],*[w==m for m in range(1,6)],*[r==m for m in range(1,6)]] for w in I for r in I],float)
pv=np.linalg.pinv(X); W=pv[1].reshape(6,6);F=pv[2].reshape(6,6); D=lambda A:(A*W).sum((-1,-2))
rows=list(csv.DictReader(open(HIST/'E12/mediation_input.csv'))); 
succ=collections.defaultdict(lambda:np.full((6,6),np.nan)); nll=collections.defaultdict(lambda:np.full((6,6),np.nan))
for r in rows:
    k=(r['task'],r['instance_id']);w,q=M.index(r['writer']),M.index(r['reader']);succ[k][w,q]=float(r['success']);nll[k][w,q]=float(r['xsur'])
keys=[k for k in succ if np.isfinite(succ[k]).all()]
print('complete',collections.Counter(k[0] for k in keys))
Y=np.array([succ[k] for k in keys]);N=np.array([nll[k] for k in keys]);T=np.array([k[0] for k in keys])
Zs=(N-N.mean((0,1)))/N.transpose(0,1,2).reshape(-1,6).std(0,ddof=1)
print('nll delta self %.4f fam %.4f'%(D(Zs.mean(0)),(Zs.mean(0)*F).sum()))
def ci(x,c,B=2000,seed=0):
    u,inv=np.unique(c,return_inverse=True);s=np.bincount(inv,x);n=np.bincount(inv);r=np.random.default_rng(seed)
    b=[];
    for _ in range(B):
        i=r.integers(0,len(u),len(u));b.append(s[i].sum()/n[i].sum())
    return '%.3f [%.3f, %.3f] n=%d'%(x.mean(),*np.percentile(b,[2.5,97.5]),len(x))
cl=np.array([re.sub(r'-c\d$','',k[1]) if k[0]=='alfworld' else (k[1].split('__')[1].split('_')[-1] if k[0]=='musique' else k[1]) for k in keys])
print('clusters',{t:len(set(cl[T==t])) for t in set(T)})
dz=D(Zs);fz=(Zs*F).sum((1,2)); print('self-fam contrast nll',ci(dz-fz,np.char.add(T,cl)))
d=100*D(Y)
for t in set(T): print(t,ci(d[T==t],cl[T==t]))
# MuSiQue dev/train
dev={r['instance_id'] for r in read_rows(DATA/'inputs/musique/test.jsonl') if r['meta']['source_split']=='dev'}
isd=np.array([k[1] in dev for k in keys]); m=T=='musique'
print('MSQ dev',ci(d[m&isd],cl[m&isd]),'train',ci(d[m&~isd],cl[m&~isd]),'acc',Y[m&isd].mean(),Y[m&~isd].mean())
none=collections.defaultdict(dict)
for r in read_rows(HIST/'E3/runs.jsonl'):
    if r['condition']=='none': none[r['task'],r['instance_id']][r['reader']]=r['success']
for t in ['musique','alfworld']:
    s=np.array([sum(none[k].values()) for k in keys]); 
    for lab,c in [('none solved by 0',s==0),('<=1',s<=1),('<=2',s<=2)]:
        q=(T==t)&c
        if q.sum()>5: print(t,lab,ci(d[q],cl[q]),'acc %.3f'%Y[q].mean())
    q=m&isd; 
print('none acc MSQ dev/train',np.mean([list(none[k].values()) for k,a in zip(keys,m&isd) if a]),np.mean([list(none[k].values()) for k,a in zip(keys,m&~isd) if a]))
# choose note with lowest NLL per reader-item
best=np.argmin(N,1); pick=np.take_along_axis(Y,best[:,None,:],1)[:,0,:]; selfY=np.einsum('ijj->ij',Y); avg=Y.mean(1)
for t in [None,'alfworld','musique','longmemeval']:
    q=np.ones(len(T),bool) if t is None else T==t
    c=np.char.add(T,cl)[q]
    print(t,'lowestNLL-self',ci(100*(pick-selfY).mean(1)[q],c),'| -avg',ci(100*(pick-avg).mean(1)[q],c),'pick acc %.3f'%pick[q].mean(), 'writers',np.bincount(best[q].ravel(),minlength=6))
# drop tasks: writer means
for t in ['alfworld','musique','longmemeval']:
    q=T!=t; print('drop',t,(100*Y[q].mean((0,2))).round(2),'best per reader',Y[q].mean(0).argmax(0)+1,'delta',ci(d[q],np.char.add(T,cl)[q]))
eq=np.mean([Y[T==t].mean(0) for t in set(T)],0); print('equal-task',(100*eq.mean(1)).round(2),eq.argmax(0)+1)
# LME answers
inst={}
for r in read_rows(DATA/'inputs/longmemeval/test.jsonl'):
    inst[r.get('instance_id')]=r
r0=next(iter(inst.values()));print({a:str(b)[:80] for a,b in r0.items()})
L=collections.defaultdict(list)
norm=lambda s:re.sub(r'[^a-z0-9 ]','',str(s).lower()).split()
for r in read_rows(HIST/'E4/runs.jsonl'):
    if r['task']=='longmemeval' and ('longmemeval',r['instance_id']) in succ: L[r['writer']].append((r['instance_id'],r['reader'],r['success'],r['answer']))
json.dump({'L':L},open(OUT/'lme.json','w'))
for w in M: print(w,len(L[w]),'succ %.3f'%np.mean([a[2] for a in L[w]]),'ans words %.1f'%np.mean([len(str(a[3]).split()) for a in L[w]]))
