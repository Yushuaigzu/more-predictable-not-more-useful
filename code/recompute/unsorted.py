"""按早期 run_e11_post_e10_safe.py 保留 E4 与 E10 写入次序，诊断字符 LR 的差异。"""
from auditlib import *
from dialects_v2 import audit
from idiolects import attribution as att
import pandas as pd
def original_order(z):
    a,b=[pd.DataFrame(audit.rows(z,exp+'/summaries.jsonl')) for exp in ('E4','E10')]
    assert a.shape[0]==6000 and b.shape[0]==5400
    assert set(a.writer)==set(b.writer)==set(M)
    assert set(a.budget)==set(b.budget)=={'medium'}
    assert a.condition.nunique()==1
    def pack(x):return list(x.text),list(x.writer),att.instance_groups(x)
    result={}
    for t in ['musique','all','alfworld','longmemeval']:
        s=a if t=='all' else a[a.task==t]
        extra={tr:pack(b[(b.task==t)&(b['transform']==tr)]) for tr in ('P1','P2')} if t!='all' else {}
        d,p=att.char_ngram_cv(*pack(s),test_texts=extra)
        d['hits']=int(np.trace(d['confusion']))
        for k,v in d['extra'].items():v['hits']=int(np.trace(v['confusion']))
        result[t]=d
        print(t,d['hits'],[v['hits'] for v in d['extra'].values()],np.diag(d['confusion']),flush=True)
    return result
if __name__=='__main__':
    with zipfile.ZipFile(SV) as z:save('ordercheck.json',original_order(z))

