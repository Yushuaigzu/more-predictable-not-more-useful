"""将 E1 与早先的独立复算逐叶比较，并重复 E11 对 MSQ 改写的逐折统计。"""
from auditlib import *
from dialects_v2 import audit
from idiolects import attribution as att
from sklearn.model_selection import GroupKFold
import scipy,sklearn,pandas as pd
def main():
    arch=read(ARC/'acl02-v2-replication-20261212/E1.json')
    local=read(CALC/'E1.json')
    original=read(V/'E1.json')
    differences={}
    for name,v in arch['variants'].items():
        for t,old in v.items():
            now=local['variants'][name][t]
            diffs=list(cmp_tree({k:now[k] for k in old},old))
            frozen=original['variants'][name][t]
            if diffs or old!=frozen:
                differences[name+'/'+t]=dict(previous_vs_now=diffs,now_hits=now['hits'],
                    previous_hits=int(np.trace(old['confusion'])),original_hits=int(np.trace(frozen['confusion'])))
    with zipfile.ZipFile(SV) as z:
        def load(exp,sort):
            return pd.DataFrame(r for r in audit.rows(z,exp+'/summaries.jsonl') if r['task']=='musique').sort_values(sort).reset_index(drop=True)
        a=load('E4',['task','instance_id','writer']);b=load('E10',['task','transform','instance_id','writer'])
    g=att.instance_groups(a);gb=att.instance_groups(b)
    info=defaultdict(list)
    for train,test in GroupKFold(n_splits=5).split(a,a.writer,g):
        hold={g[i] for i in test}
        assert not hold & {g[i] for i in train}
        fit=att.fit_char_ngram(a.iloc[train].text.tolist(),a.iloc[train].writer.tolist())
        for term in ['P1','P2']:
            part=b[b['transform'].eq(term)&pd.Series(gb).isin(hold)]
            scores=np.sort(fit.decision_function(part.text),axis=1)
            guess=fit.predict(part.text)
            info[term].append(dict(n=len(guess),correct=int((guess==part.writer).sum()),min_margin=float(np.min(scores[:,-1]-scores[:,-2]))))
    out={}
    for k,records in info.items():
        n=sum(t['n'] for t in records)
        hits=sum(t['correct'] for t in records)
        d=read(CALC/'char.json')['musique']['extra'][k]
        assert n==d['n'] and hits==d['hits']
        out[k]=dict(n=n,hits=hits,folds=records)
    print(differences,out)
    save('repeat.json',dict(E1=differences,E11=out,versions=dict(scipy=scipy.__version__,sklearn=sklearn.__version__,numpy=np.__version__)))
if __name__=='__main__':main()

