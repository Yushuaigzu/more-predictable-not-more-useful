"""联结实验、数字、文件、逐项证据。保留旧版行号，单列 D15–D21 后的定位和来源。"""
from local_check import *
import re,ast,dataclasses,functools,decimal,fractions,difflib,statistics
from collections import Counter,defaultdict
DOC=TAB.parents[2]
REC=DOC/'recompute_output'
RDOC=DOC/'实验结果记录.md'
NDOC=DOC/'数字对账表.md'
ALL=tuple(f'R{i:02d}' for i in range(1,49))
def rseq(*ids):return tuple('R%02d'%v for v in ids)
def ls_r(rs):return ','.join(sorted(set(rs)))
tag=re.compile(r'\[来源[:：]\s*((?:[^\[\]]|\[[^\[\]]*\])*)\]')
title=re.compile(r'^### (R\d\d)\s+(.+)$',re.M)
def grouped():
    text=RDOC.read_text()
    levels={line[3:6]:line.rstrip('| ').rsplit('|',1)[-1].strip()[:2] for line in text.splitlines()[22:70] if line.startswith('| [R')}
    titles=dict(title.findall(text))
    assert set(titles)==set(ALL)==set(levels) and Counter(levels.values())=={'正文':18,'附录':30}
    return levels,titles
def bodymapping():
    return {v[2:5]:tuple(dict.fromkeys(re.findall(r'\[(R\d\d)\]',v))) for v in (DOC/'代码数据索引.md').read_text().splitlines()if re.match(r'^\| B\d\d \| ',v)}
bmap=bodymapping()
assert len(bmap)==29
def units(uid):
    if uid[0]=='B':return bmap[uid[:3]]
    if uid[:3]!='R00':return (uid[:3],)
    line,n=map(int,uid.split('.L')[1].split('.'))
    return {5:rseq(6),7:rseq(10 if n<3 else 28),9:rseq(30 if n==1 else 35),11:rseq(39),15:ALL,74:rseq(6),75:rseq(10 if n<7 else 28),76:rseq(32),77:rseq(28 if n==1 else 39),79:ALL}[line]
def expand(expr):
    out=[]
    for s in expr.split('、'):
        m=re.fullmatch(r'F(\d{4})(?:–F(\d{4}))?',s)
        assert m is not None,expr
        out.extend('F%04d'%i for i in range(int(m[1]),int(m[2] or m[1])+1))
    assert out and len(set(out))==len(out)
    return out
def original():
    finger=readtsv(TAB/'文件指纹.tsv');f={r['编号']:r['相对路径或绝对外部路径']for r in finger}
    bypath={p:k for k,p in f.items()}
    assert len(f)==len(bypath)==len(finger)==3450
    expected={r['编号']:r['SHA256'] for r in finger}
    for l in (TAB/'SHA256SUMS').read_text().splitlines():
        h,p=l.split('  ');assert sha(TAB/p)==h
    exp=readtsv(TAB/'实验文件.tsv')
    er=defaultdict(set);eu=defaultdict(set)
    for r in exp:
        unit,usage,expr,k,p,digest=r.values()
        assert f[k]==p and expected[k]==digest
        er[unit].add(p);eu[k].add(unit+'·'+usage)
    for row in finger:assert eu[row['编号']]==set(row['关联实验与用途'].split())
    assert set(ALL)<=er.keys()
    for unit,h in json.loads((TAB/'文件组校验.json').read_text()).items():
        entries=sorted(expected[bypath[p]]+'  '+p for p in er[unit])
        assert hashlib.sha256(('\n'.join(entries)+'\n').encode()).hexdigest()==h,unit
    numbers=readtsv(TAB/'数字对账.tsv')
    refs=readtsv(TAB/'数字文件.tsv')
    details=[json.loads(line) for line in (TAB/'逐项数字.jsonl').read_text().splitlines()]
    joined=[]
    for n,ref,d in zip(numbers,refs,details,strict=True):
        assert n['编号']==d['uid']==ref['数值编号']
        assert n['判定']==d['status'] and n['计数范围']==d['section'] and n['稿面显示']==d['shown']
        rs=units(d['uid'])
        assert rs and set(rs)<=set(ALL)
        cols=list(ref.values())[1:]
        for role,expr in zip(('result','script','up','reproduction'),cols,strict=True):
            assert {f[i] for i in expand(expr)}==set(d['paths'][role]),(n['编号'],role)
        joined.append((n,ref,d,rs))
    assert len(joined)==len({r[0]['编号']for r in joined})==5311
    assert sum(r[0]['计数范围']!='旁证' for r in joined)==5287
    return f,bypath,exp,joined
def current():
    raw=RDOC.read_text()
    # 保留原提取规则。把原脚本在未收录表前终止而漏掉的两张正文合表单独送进相同解析器。
    ns={'__name__':'parse_only','re':re}
    src=(REC/'parse.py').read_text().replace('from auditlib import *','import re')
    exec(compile(src,'parse.py','exec'),ns)
    first,_,_,_=ns['parse'](raw)
    start=raw.index('## 正文合表')
    supplement,_,_,_=ns['parse']('\n'*raw[:start].count('\n')+raw[start:raw.index('## 裁定落实索引')])
    assert (len(first),len(supplement))==(5320,40)
    A=[dataclasses.asdict(x) for x in first]
    assert A==json.loads((AUD/'读取追踪/计算/locations.json').read_text())['rows']
    B=[dataclasses.asdict(x) for x in supplement]
    old=json.loads((TAB.parent/'locations.json').read_text())['rows']
    assert len(old)==5249
    index={}
    for no,l in enumerate(NDOC.read_text().splitlines(),1):
        if not l.startswith('| 实验 L'):continue
        col=[v.strip()for v in l.strip('|').split('|')]
        j,k=map(int,re.findall(r'\d+',col[0]))
        rs=re.findall(r'\bR\d\d',col[1]) or (list(ALL) if j==15 else list(rseq(29,30,31,32)))
        assert (j,k) not in index and len(col)==5
        index[j,k]=(no,'新增或变更'if no<6258 else '仅来源',rs,col)
    assert len(index)==124
    assert {(x['line'],x['nth'])for x in B}=={p for p in index if p[0]>=1877}
    return old,A+B,index
def crosswalk(old,now,add):
    remaining=defaultdict(list)
    sig=lambda x:tuple(x[s] for s in ('rid','val','src','key'))
    oid=lambda x:'R%02d.L%d.%d'%(x['rid'],x['line'],x['nth'])
    for x in old:remaining[sig(x)].append(x)
    matches={}
    # 先锁定原行原序号且值与键均相同的位置，其余以同一 R 内原来源为界，不做跨结果猜测。
    for phase in range(2):
        for x in now:
            ix=x['line'],x['nth']
            if ix in add or ix in matches:continue
            candidates=remaining[sig(x)]
            def rank(q):
                return (q['line']==x['line'] and q['nth']==x['nth'],q['line']==x['line'],q['row']==x['row'],q['header']==x['header'],q['extra']==x['extra'],difflib.SequenceMatcher(None,q['near'],x['near'],autojunk=False).ratio(),-abs(q['line']-x['line']))
            assert candidates,ix
            best=max(candidates,key=rank)
            if phase==0 and not rank(best)[0]:continue
            candidates.remove(best);matches[ix]=oid(best)
    unmatched=[oid(x) for v in remaining.values() for x in v]
    assert len(matches)==len(set(matches.values()))==5236 and len(unmatched)==13
    return matches,unmatched
if __name__=='__main__':
    f,idx,e,items=original()
    old,now,add=current()
    matches,unmatched=crosswalk(old,now,add)
    print(len(f),len(e),len(items),len(now),len(matches),unmatched)
