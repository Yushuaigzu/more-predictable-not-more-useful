"""R04、R05。字符和格式用 CPU 数值逻辑回归。神经网络只重算已归档的混淆矩阵指标。"""
from auditlib import *
from dialects_v2 import audit,legacy
from idiolects import attribution as att
from sklearn.model_selection import GroupKFold
import pandas as pd
def metrics(cm):
    m=np.asarray(cm,int)
    assert m.shape==(6,6) and (m>=0).all()
    n=m.sum()
    diag=m.diagonal()
    a=m+m.T
    np.fill_diagonal(a,0)
    i,j=np.unravel_index(a.argmax(),a.shape)
    return dict(hits=diag.sum(),n=n,accuracy=diag.sum()/n,macro_f1=(2*diag/(m.sum(0)+m.sum(1))).mean(),
                recall=dict(zip(M,diag/m.sum(1))),confused=M[i]+'–'+M[j])
def corpus_hash(df,extra):
    h=hashlib.sha256()
    for row in zip(df.task,df.instance_id,df.writer,df.text):
        h.update((json.dumps(list(row),ensure_ascii=False)+'\n').encode())
    for name in sorted(extra):
        x,y,g=extra[name]
        h.update(f'EXTRA:{name}\n'.encode())
        for row in zip(g,y,x):h.update((json.dumps(list(row),ensure_ascii=False)+'\n').encode())
    return h.hexdigest()
def v1(z):
    summary,para=[pd.DataFrame(audit.rows(z,exp+'/summaries.jsonl')) for exp in ('E4','E10')]
    assert set(summary.writer)==set(M) and set(summary.budget)==set(para.budget)=={'medium'}
    def pack(pc):return list(pc.text),list(pc.writer),att.instance_groups(pc)
    bert={}
    for t in TASKS+['all']:
        raw=summary if t=='all' else summary[summary.task==t]
        meta=read(RES/'E11'/f'modernbert_cv_{t}.json')
        extra={'para_'+tr:pack(para[para['transform']==tr]) for tr in ['P1','P2']} if t=='all' else {}
        digest=corpus_hash(raw,extra)
        assert digest==meta['corpus_sha'] and len(raw)==meta['n_texts']
        info={k:metrics(r['confusion']) for k,r in meta['reports'].items()}
        bert[t]=dict(n_texts=len(raw),corpus_sha=digest,reports=info)
        for k,d in info.items():
            assert d['n']==(len(raw) if k=='cv' else len(extra[k][0]))
            for field in ('accuracy','macro_f1','confused','recall'):
                assert not list(cmp_tree(d[field],meta['reports'][k][field]))
    save('bert_counts.json',bert)
    summary=summary.sort_values(['task','instance_id','writer']).reset_index(drop=True)
    para=para.sort_values(['task','transform','instance_id','writer']).reset_index(drop=True)
    out={}
    for t in TASKS+['all']:
        raw=summary if t=='all' else summary[summary.task==t]
        extra={tr:pack(para[(para.task==t)&(para['transform']==tr)]) for tr in ['P1','P2']} if t!='all' else {}
        x,y,g=pack(raw)
        folds=list(GroupKFold(n_splits=5).split(x,y,g))
        assert all(not set(np.array(g)[train]) & set(np.array(g)[test]) for train,test in folds)
        rep,pred=att.char_ngram_cv(x,y,g,test_texts=extra)
        rep.update(n=len(x),folds=len(folds),hits=int(np.trace(rep['confusion'])),chance=sum((np.mean(np.array(y)==m))**2 for m in M))
        for k,e in rep['extra'].items():e.update(n=sum(map(sum,e['confusion'])),hits=int(np.trace(e['confusion'])))
        print(t,rep['accuracy'],rep['macro_f1'],flush=True)
        out[t]=rep
    save('char.json',out)
def v2(z):
    report=legacy.attribution(z)
    ref=read(V/'E1.json')
    for v,tasks in report['variants'].items():
        for t,a in tasks.items():
            old=ref['variants'][v][t]
            print(v,t,'新/旧命中',np.trace(a['confusion']),np.trace(old['confusion']),flush=True)
            a['hits']=np.trace(a['confusion'])
            a['frozen_recount']=metrics(old['confusion'])
            a['instances']=a['n']//len(M)
    save('E1.json',report)
if __name__=='__main__':
    with audit.snapshot() as z:
        if 'v2' in sys.argv or len(sys.argv)==1:v2(z)
        if 'v1' in sys.argv or len(sys.argv)==1:v1(z)
