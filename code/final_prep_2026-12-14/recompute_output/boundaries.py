"""对位于十进制半单位边界的三个统计量，独立计数或作有理数插值。"""
from auditlib import *
from fractions import Fraction
from decimal import Decimal, ROUND_HALF_UP
def e19():
    from scripts import run_e19_protocol as p
    def off(batch,arm):
        d=defaultdict(dict)
        for u in rows(RES/batch/'runs.jsonl'):
            if u['condition']!=arm or u['task']!='musique' or u['writer']==u['reader']:continue
            w,r=u['writer'],u['reader']
            assert (w,r) not in d[u['instance_id']] and u['success'] in (0,1)
            d[u['instance_id']][w,r]=int(u['success'])
        assert len(d)==60 and all(len(k)==30 for k in d.values())
        return d
    a=off('E19_dev','default');b=off('E19_dev_v3','focused_2slot')
    assert a.keys()==b.keys()
    offdiff=np.array([sum(b[i].values())-sum(a[i].values()) for i in sorted(a)])
    n=len(a)
    q=np.random.default_rng(p.SEED).integers(0,n,size=(p.BOOT_DRAWS,n))
    totals=np.sort(offdiff[q].sum(axis=1))
    h=Fraction(p.BOOT_DRAWS-1,40)
    j=int(h)
    pair=list(map(int,totals[j:j+2]))
    frac=(pair[0]*(1-h+j)+pair[1]*(h-j))*Fraction(100,30*n)
    as_float=p.bootstrap_pp(offdiff/30)[0]
    stored=read(RES/'E19_dev_v3/summary.json')['tasks']['musique']['focused_2slot']['off_diagonal_gain_ci95_pp'][0]
    assert abs(stored-float(frac))<1e-12 and as_float==stored
    return dict(seed=p.SEED,draws=p.BOOT_DRAWS,denom=n*30,h=str(h),integer_neighbors=pair,exact=str(frac),pp=float(frac),stored=stored)
def order():
    with zipfile.ZipFile(P/'Supplement.zip') as z, np.load(io.BytesIO(z.read('outcomes.npz')),allow_pickle=False) as f:
        a,b=(f['order_'+t].astype(int)[:,5,:] for t in ('compact','adjacent'))
    d=a-b
    assert d.shape==(160,6)
    raw=read(V/'order/score.json')['comparisons']['compact_minus_adjacent']['by_connector'][5]['estimate']
    assert abs(d.mean()-raw)<1e-14 and d.mean(axis=1).mean()==raw
    return dict(compact=a.sum(),adjacent=b.sum(),net=d.sum(),n=d.size,exact=str(Fraction(int(d.sum()),d.size)),share=d.mean(),stored=raw)
def char():
    with zipfile.ZipFile(SV) as z:
        cnt=Counter(json.loads(l)['writer'] for l in z.open('idiolects/results/E4/summaries.jsonl'))
    assert set(cnt)==set(M) and set(cnt.values())=={1000}
    raw=table(RES/'cells/T20.csv')[29:35]
    counts=[]
    for m,row in zip(M,raw):
        assert row['col']=='Recall '+m and row['row']=='Char n-gram LR | All tasks original'
        ok=[v for v in range(cnt[m]+1) if (100*Decimal(v)/cnt[m]).quantize(Decimal('.1'),rounding=ROUND_HALF_UP)==Decimal(row['value'])]
        assert len(ok)==1
        counts+=ok
    n=sum(cnt.values())
    return dict(n=n,class_n=cnt,by_class=counts,total=sum(counts),share=sum(counts)/n,exact=str(Fraction(sum(counts),n)))
def layout():
    s=STORY.read_text()
    en,zh=s.split('## 引言中文对照')
    sub,tail=zh.split('## 写作时需要守住的边界')
    return dict(introduction=int(re.search(r'## (\d+) Introduction',en)[1]),
       english=[int(x) for x in re.findall(r'^\*\*¶(\d+)',en,re.M)],chinese=[int(x) for x in re.findall(r'^\*\*¶(\d+)',sub,re.M)],
       findings=[int(x) for x in re.findall(r'Finding (\d+):',en)],
       contributions=[int(x) for x in re.findall(r'\(([1-4])\)',en)],
       cautions=[int(x) for x in re.findall(r'^(\d+)\.',tail,re.M)],
       future_section=int(re.search(r'第 (\d+) 节',tail)[1]),
       hops=len(read(V/'order/cases.json')[0]['stages'][0]) if 'stages' in read(V/'order/cases.json')[0] else None)
if __name__=='__main__':
    result=dict(e19=e19(),order=order(),char=char(),layout=layout())
    print(result,flush=True)
    save('boundaries.json',result)

