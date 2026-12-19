"""补齐二次派生量，独立按笔记和计分矩阵检查口径。"""
from auditlib import *
from dialects_v2 import audit,stats,design
from manuscript import analyze
from sklearn.model_selection import GroupKFold
from scipy.stats import t as tdist
import pandas as pd, itertools
from idiolects import attribution
def variants(z):
    from scripts import compute_paper_diagnostics as diag
    out={}
    for t in TASKS:
        d=audit.cases(z,t,'test')
        if t=='longmemeval':
            w=[sum(len(u['content'].split()) for session in doc['history'] for u in session['turns']) for doc in d]
        else:
            w=[sum(len(s[k].split()) for s in doc['prefix'] for k in ['thought','action','observation']) for doc in d]
        out[t]=dict(content=np.mean(w),sd0=np.std(w),sd1=np.std(w,ddof=1))
    e=pd.DataFrame(list(audit.rows(z,'E4/summaries.jsonl')))
    g=attribution.instance_groups(e)
    splits=list(GroupKFold(n_splits=5).split(e,e.writer,g))
    assert all(not set(np.array(g)[a]) & set(np.array(g)[b]) for a,b in splits)
    assert len(np.unique(np.concatenate([b for _,b in splits])))==len(e)
    counts=Counter()
    ok=0
    for (t,i),d in e.groupby(['task','instance_id']):
        if not audit.primary(t,i):continue
        words=[re.findall('[a-z]+',doc.lower()) for doc in d.text]
        if min(map(len,words))<12:continue
        ok+=1
        for w in words:
            start=(len(w)-12)//2
            counts[len(w[start:start+12])]+=1
    assert len(counts)==1
    out.update(folds=len(splits),labels=e.writer.nunique(),kept=ok,width=min(counts),texts=sum(counts.values()),
        rewrites=sum(1 for _ in audit.rows(z,'E10/summaries.jsonl')))
    return out
def paperproof():
    doc=STORY.read_text().splitlines()
    bib=(DOCUMENTS/'02ACL_引用核对_2026-12-14.bib').read_text()
    years={k:int(re.search(r'\byear\s*=\s*\{(\d{4})\}',s)[1]) for k,s in re.findall(r'@article\{(.*?),\n([\s\S]*?)\n\}',bib)}
    stat=(LIB/'dialects_v2/stats.py').read_text()
    prereg=(REPO/'docs/prereg_v1.md').read_text()
    one=re.search(r'α = ([\d.]+).*?Supported if ≥ (\d+) of (\d+) tasks',prereg)
    assert one
    alpha=float(one[1]); tasks=int(one[3])
    assert 'm+.02' in stat and 'm-.02' in stat and 'ppf(.975' in stat
    assert 'qt(.95,df)' in (LIB/'analysis/glmm.R').read_text()
    a=read(CALC/'analysis.json')
    panel=read(CALC/'panel.json')
    models=list(panel['familynames'].values())
    writer,reader=np.indices((6,6)).reshape(2,-1)
    model_design=[np.eye(len(M))[writer,1:],np.eye(len(M))[reader,1:],(writer==reader).astype(float)[:,None]]
    X=np.column_stack((np.ones(36),*model_design,[(models[w]==models[r] and w!=r) for w,r in zip(writer,reader)]))
    assert np.linalg.matrix_rank(X)==X.shape[1]==13
    assert np.allclose(np.linalg.pinv(X)[-2].reshape(6,6),stats.weights())
    p=read(CALC/'E2.json')['pooled']
    rankp=stats.ranks(-np.array(p['xsur']))
    ranks=stats.ranks(np.array(p['success']))
    result=dict(year=years,abstract_words=len(doc[16].split()),paragraphs=len(re.findall(r'^\*\*¶[0-9]+ ', '\n'.join(doc[:55]),re.M)),
       findings=len(re.findall(r'Finding [1-4]:','\n'.join(doc))),contributions=len(re.findall(r'\([1-4]\)',doc[53])),
       roles=len(model_design),outcomes=sum(k in p for k in ['xsur','success']),rank_nll=rankp,rank_success=ranks,
       tasks=tasks,min_pass=int(one[2]),alpha=alpha,ci95=95,ci90=90,tost_pp=2,passes=sum(read(CALC/'mixed.json')[t]['holm']<alpha for t in TASKS),
       narrow_pp=min(float(x.split('_')[1].removesuffix('pp')) for x in read(CALC/'section1.json')['matrices']['alfworld']['paired_t_tost']['tost']))
    mask=~np.eye(6,dtype=bool)
    with zipfile.ZipFile(P/'Supplement.zip') as z, np.load(io.BytesIO(z.read('outcomes.npz')),allow_pickle=False) as npz:
        own,other=[npz['graph_'+k+'_label_test'].astype(int) for k in ['own','other']]
        diff=own-other
        n=own.size
        b20=read(CALC/'paper_checks.json')['replay']['test']
        assert own.sum()==read(CALC/'graphs/test-d/details.json')['hits']['own_label']
        assert n==b20['paired_frame_endpoints']
        result['framing']=dict(total=n,own=int(own.sum()),other=int(other.sum()),net=int(diff.sum()),effect=diff.mean(),
            plus=int((diff==1).sum()),minus=int((diff==-1).sum()),wrong_change=int(b20['frame_switches']-np.abs(diff).sum()))
        result['order']={k:dict(n=v.size,hits=int(v.sum()),mean=v.mean()) for k in ['shuffled','adjacent','aligned','compact'] for v in [npz['order_'+k]]}
        od=npz['order_adjacent'].astype(int)-npz['order_shuffled'].astype(int)
        result['order'].update(n=od.size,gain=od.mean(),extra=int(od.sum()))
        result['pairs']={}
        for k,v in a['posthoc']['swaps'].items():
            terms=defaultdict(list)
            for names,pair in v['pairs'].items():
                fs=[pair[x]['estimate'] for x in ('first','second')]
                name='same' if np.prod(fs)<0 else 'tie' if np.prod(fs)==0 else 'both_self' if min(fs)>0 else 'both_other'
                avg=sum(fs)/2
                assert abs(avg-pair['swap']['estimate'])<1e-12
                terms[name].append((pair['weight']*avg,avg,int(all(np.prod(pair[r]['ci95'])>0 for r in ['first','second']))))
            rec={c:dict(count=len(q),contribution=sum(x[0] for x in q),positive=sum(x[1]>0 for x in q),negative=sum(x[1]<0 for x in q),both_out=sum(x[2] for x in q)) for c,q in terms.items()}
            total=sum(x['contribution'] for x in rec.values())
            assert abs(total-v['estimate'])<1e-12
            result['pairs'][k]=dict(groups=rec,n=len(v['pairs']),estimate=total,weight=sum(x['weight'] for x in v['pairs'].values()))
        pairs=a['posthoc']['swaps']['b50']['pairs']
        result['weights']=Counter(round(q['weight']*68) for q in pairs.values())
        result['denominator']=math.lcm(*[__import__('fractions').Fraction(q['weight']).limit_denominator().denominator for q in pairs.values()])
    return result
def main():
    with zipfile.ZipFile(SV) as z:out=variants(z)
    out.update(paperproof())
    save('cross.json',out)
if __name__=='__main__':main()

