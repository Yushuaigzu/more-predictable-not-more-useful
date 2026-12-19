"""Analyses requested by questions about confounding in use and elicited wording."""
from records import *
from statcheck import *
from graph_stats import resamples
h0=np.load(here/'history_matrices.npz',allow_pickle=False);d=np.load(here/'test-d.npz',allow_pickle=False)
d0=np.load(here/'pilot-d.npz',allow_pickle=False)
out={}
# E5 answers and E4 note alignment.
notes={key(x)[:3]:x['text'] for x in jl(r/'E4/summaries.jsonl')}
probe={}
for x in jl(r/'E5/summaries.jsonl'):
    assert x['text']==notes[key(x)[:3]]
for x in jl(r/'E5/runs.jsonl'):
    hits=x['probe_correct'];assert len(hits)==4 and sum(hits)/len(hits)==x['success']
    assert key(x) not in probe
    probe[key(x)]=x['success']
assert len(probe)==25200
for tt in tasks:
    ix=h0['tasks']==tt
    bs={s:h0[s][ix].mean() for s in ('full','none','y')}
    if tt!=tasks[2]:
        all4=np.array([[[probe[tt,j,a,b] for b in names] for a in names] for j in h0['ids'][ix]])
        bs.update(probe=all4.mean(),change=delta(all4).mean()*100,ci95=ci(means(count(h0['gs'][ix]),delta(all4)))*100)
    out[tt]=bs
# Ties in elicited styles and collisions in content. Selection made on votes only.
ballots=[js(v/f'test-d/write_{m}.json')['rows'] for m in names]
codes=np.array([[rows[i]['style']['code'] for rows in ballots] for i in range(240)])
votes=np.array([[rows[i]['style']['counts'] for rows in ballots] for i in range(240)])
assert np.all(votes.sum(-1)==6)
tied=(votes==votes.max(-1,keepdims=True)).sum(-1)>1
assert (tied==d['tie']).all()
tied_any=tied.any(-1);same=(codes[:,J]==codes[:,K]).all(-1)
both_clear=~(tied_any[:,J]|tied_any[:,K])
major=(votes.max(-1)>3).all(-1)
both_major=major[:,J]&major[:,K]
flat=votes.max(-1)==1
raw=np.array([[list(rows[i]['style']['raw']) for rows in ballots] for i in range(240)]).reshape(240,6,4,6)
const=(raw==raw[:,:,:,:1]).all(-1)
assert np.all(~const|flat)
notflat=~flat.any(-1)
both_notflat=notflat[:,J]&notflat[:,K]
P=~tied[:,:,:3].any(-1)
both_link=P[:,J]&P[:,K]
world=d['domain']
counts,_=resamples(d0['domain'],world)
mat=d['explicit'].mean(-1)
u=(mat[:,J,J]+mat[:,K,K]-mat[:,K,J]-mat[:,J,K])/2
assert np.max(abs(delta(mat)-u@q))<1e-12 and (u[same]==0).all()
def pair(sel):
    weight=sel*q
    y=(u*weight).sum(1)*100
    x=weight.sum(1)
    if not x.sum():return dict(n=0)
    den=counts@x
    rep=(counts@y)[den>0]/den[den>0]
    return dict(n=sel.sum(),graphs=sel.any(1).sum(),pairs=sel.any(0).sum(),models=sorted({names[j] for j in list(J[sel.any(0)])+list(K[sel.any(0)])}),
                share=x.mean(),eff=y.sum()/x.sum(),ci=ci(rep) if sel.any(1).sum()>1 else None,valid_draws=len(rep),retained_by_pair=sel.sum(0))
out['menu']=dict(tied=tied.sum(),notes=tied_any.sum(),graphs=tied_any.any(1).sum(),notes_all_majority=major.sum(),per_author_nontie=(~tied_any).sum(0),
                 all_equal_six=flat.sum(),flat_per_author=flat.sum((0,2)),constant_letter=const.sum(),constant_by_author=const.sum((0,2)),
                 flat_notes=flat.any(2).sum(),flat_notes_per_author=flat.any(2).sum(0),both_notflat=pair(both_notflat),links_clear=pair(both_link),both_clear=pair(both_clear),both_different=pair(~same),both_majority=pair(both_major),same=pair(same),all=pair(same|~same),
                 selected_votes={str(k):int((votes.max(-1)==k).sum()) for k in range(1,7)})
# reader response movement, conditioned on true owner vs all other authors. Descriptive only.
o=d['own_label'];a=d['other_label'];ch=d['choices_own_label']!=d['choices_other_label'];dif=o.astype(float)-a.astype(float)
out['label']={}
for group,mask in [('self',np.eye(6,dtype=bool)),('other',~np.eye(6,dtype=bool))]:
    changed=ch[:,mask,:];g=dif[:,mask,:]
    out['label'][group]=dict(n=changed.size,changed=changed.sum(),change_pct=100*changed.mean(),mean_change_pp=100*g.mean(),ci95=100*np.asarray(stats(g.mean((1,2)))['ci95']))
print(out)
save('探针与受控措辞敏感性.json',out)
