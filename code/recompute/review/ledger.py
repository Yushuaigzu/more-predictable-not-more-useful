"""Compare at the printed precision. Inputs are our own checks and the numbers' direct references only."""
from records import *
import ast
from sample import seed
import numpy as np
def dnum(s):return Decimal(str(s).replace(',','').replace('−','-').strip('%'))
def q(a,b):
    conv=Decimal(1).scaleb(b.as_tuple().exponent)
    return dnum(a).quantize(conv,rounding=ROUND_HALF_UP)
def judge(raw,upstream,shown):
    if any(x is None for x in [raw,upstream]):return '无法核对'
    b=dnum(shown)
    return '一致' if q(raw,b)==q(upstream,b)==b else '不一致'
def clean(x):return format(float(x),'.10g').replace('-','−')
def scale(k):
    prefix,u=k.split('.')
    return 100 if u in {'R01':'1','R04':'58','R05':'3578','R09':'2','R10':'1358','R21':'2','R24':'2','R26':'12','R27':'1','R28':'1234568','R29':'12','R30':'1378','R32':'458','R35':'124567','R36':'12','R37':'12','R38':'12','R39':'123567','R40':'12','R46':'12','R48':'12'}.get(prefix,'') else 1
def unpack(i,d):
    first=d[0]
    if i=='R01.2':return int(re.search(r'range\((\d+)\)',first)[1])
    if i=='R04.4':return 100/len(first)
    if i=='R06.4':return sum(t<0 for t in first.values())
    if i=='R07.2':
        def dist(a):
            return np.array(a)/np.sum(a,axis=1,keepdims=True)
        e=dist(first)-dist(d[1])
        return np.sum(abs((e+e.T)[np.triu_indices(6,1)])>1e-12)
    if i=='R16.1':return first*36
    if i=='R28.7':
        assert 'zip(nodes, nodes[1:])' in first
        return int(re.search(r'range\(10, 100\), (\d+)',first)[1])*(len(js(v/'test-d/cases.json')[0]['roles'])-1)
    if i in ('R30.4','R30.5','R25.2'):
        return ast.literal_eval(first.split('=')[1].strip())[2 if i=='R30.4' else 3]
    if i=='R39.8':return first*d[1]*6
    if i=='R44.1':
        assert first==d[1]
        return first
    if i in ('R45.1','R45.2'):
        what='duplicated_groups' if i=='R45.1' else 'answer_disagreement'
        return sum(x[what] for x in first.values())
    if i=='R04.5':first=float(first.split('":')[1].rstrip(','))
    if isinstance(first,list):
        first=first[{'R03.2':1,'R17.1':6,'R19.1':17,'R19.2':28}.get(i,2)]
    if isinstance(first,str):
        choice={'R02.1':2,'R10.4':1,'R12.2':2,'R13.1':2,'R13.2':2,'R20.2':1}.get(i,0)
        first=re.findall(r'[-+]?\d+(?:\.\d+)?',first.replace('92d+','92d '))[choice]
    return dnum(first)*scale(i)
B=set('R01.1 R04.3 R04.8 R05.4 R05.5 R05.7 R10.2 R10.7 R43.1 R46.1 R46.2'.split())
C=set('R03.2 R04.2 R04.5 R04.6 R04.7 R05.3 R05.8 R10.4 R12.1 R12.2 R13.2 R14.1'.split())
def op(i):return 'C' if i in C else 'B' if i in B else 'A'
def main():
    attrs={}
    for row in (audit_root/'逐项指标.txt').read_text().splitlines():
        k,names=row.split(' ',1)
        for j,n in enumerate(names.split('|'),1):attrs[k+'.'+str(j)]=n
    z={};series={}
    for f in 'HOGX':
        for k,x in js(here/(f+'.json')).items():
            assert k not in z
            z[k]=x;series[k]=f
    seg={};rows=[];md=[]
    for i,label,pool,l,j,val,src,sha,txt in sample():
        original=[reference(q) for q in src.split(' | ')]
        x=unpack(i,original);y=z[i];status=judge(x,y,val)
        s=op(i)
        rows.append([i,label,l,j,attrs[i],val,str(x),str(y),s,series[i]+'.json',status,src,txt])
        if status!='一致':print('CHECK',i,l,val,x,y)
        seg[i[:3]]=pool
        if i.endswith('.1') and (i[:3] in ('R01','R09','R17','R25','R33','R41')):
            md+=['',f'#### {i[:3]}–R{int(i[1:3])+7:02d}','',
             '| 编号 | 位置 | 结果行·序 | 核对项 | 稿值 | 引用折算 | 独立核值或回读 | 层 | 结论 |',
             '|---|---|---|---|---:|---:|---:|:---:|---|']
        md.append(f'| {i} | {label} | {l}·{j} | {attrs[i]} | {val} | {clean(x)} | {clean(y)} | {s} | {status} |')
    assert set(z)==set(attrs)=={x[0] for x in rows}
    with (here/'逐数核对.tsv').open('w',encoding='utf-8',newline='') as f:
        w=csv.writer(f,delimiter='\t',lineterminator='\n')
        w.writerow('编号 位置 行 行内序 核对项 稿值 引用折算 审查值 层 核值文件 判断 原文引用 去出处原行'.split())
        w.writerows(rows)
    (here/'明细.md').write_text('\n'.join(md)+'\n')
    print('seed',seed)
    print('pool',sum(seg.values()),len(seg),'n',len(rows),Counter(x[10] for x in rows),Counter(x[8] for x in rows))
    print('by level',Counter((x[1],x[8]) for x in rows))
    print('unique lines',len(set(x[2] for x in rows)),len(set(x[2] for x in rows if x[1]=='正文')))
if __name__=='__main__':main()
