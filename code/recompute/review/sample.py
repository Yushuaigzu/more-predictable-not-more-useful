"""只读两个原始文本，打印可复现的分层随机抽样。"""
from pathlib import Path
from collections import defaultdict
import csv, hashlib, re, sys
from catalog import FROZEN,OLD
import json
here=FROZEN.parent/"review_recompute"
directory=here.parent
brief=directory/'brief_codex_review.md'
record=directory/'实验结果记录.md'
seed=hashlib.sha256(brief.read_bytes()).hexdigest()
body=set('R02 R04 R05 R06 R08 R10 R28 R30 R32 R33 R35 R39'.split())
number=re.compile(r'(?<![a-zA-Z0-9_.])(?:[+−-])?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?(?:[eE][+−-]?\d+)?%?(?=\[来源:)')
ref=re.compile(r'\[来源: *((?:[^\[\]]|\[\d+\])*)\]')
def current_draw():
    pool=defaultdict(list)
    k=None
    for i,s in enumerate(record.read_text().splitlines(),1):
        if s.startswith('### R'):k=s[4:7]
        if s.startswith('## 未收录'):break
        if k is None:continue
        for j,x in enumerate(number.finditer(s),1):
            h=hashlib.sha256(f'{seed}/{k}/{i}/{j}'.encode('ascii')).hexdigest()
            sources=[]; offset=x.end()
            while (t:=ref.match(s,offset)) is not None:
                sources.append(t[1]); offset=t.end()
            assert sources,(i,s)
            pool[k].append((h,i,j,x[0],' | '.join(sources),ref.sub('',s)))
    assert len(pool)==48
    for k in sorted(pool):
        n=8 if k in (body|{'R09','R11','R29','R31','R34','R37'}) else 2
        assert len(pool[k])>=n
        for z,(h,i,j,x,src,line) in enumerate(sorted(pool[k])[:n],1):
            yield (f'{k}.{z}', '正文' if k in (body|{'R09','R11','R29','R31','R34','R37'}) else '附录',len(pool[k]),i,j,x,src,h,line)
def sample():
    # 原稿全文缺版。抽签键可用已签名的 5,249 项定位复核，历史层容量与邻文只引用冻结样本。
    pool=defaultdict(list)
    for t in json.loads((OLD/'locations.json').read_text())['rows']:
        if t['line']<=70 or not t['rid']:continue
        k='R%02d'%t['rid']
        h=hashlib.sha256(f"{seed}/{k}/{t['line']}/{t['nth']}".encode('ascii')).hexdigest()
        pool[k].append((h,t))
    assert len(pool)==48 and sum(map(len,pool.values()))==5139
    with (here/'随机样本.tsv').open(encoding='utf-8-sig',newline='') as f:
        rows=list(csv.reader(f,delimiter='\t'))[1:]
    assert len(rows)==168 and len({r[0] for r in rows})==168
    counts=defaultdict(int)
    for code,layer,capacity,line,nth,value,sources,h,text in rows:
        k,j=code.split('.')
        counts[k]+=1
        assert layer==('正文' if k in body else '附录')
        expected,t=sorted(pool[k])[int(j)-1]
        assert expected==h and (int(line),int(nth),value)==(t['line'],t['nth'],t['val'])
        assert sources.split(' | ')[0]==t['src']+'::'+t['key']
        yield code,layer,int(capacity),int(line),int(nth),value,sources,h,text
    assert all(counts[k]==(8 if k in body else 2) for k in pool)
if __name__=='__main__':
    w=csv.writer(sys.stdout,delimiter='\t',lineterminator='\n')
    w.writerow('编号 位置 层容量 行 行内序 显示值 来源 抽签键 去出处原行'.split())
    w.writerows(sample())
    import os
    with (Path(os.environ['REVIEW_SUBDIR'])/'D16定向抽样.tsv').open('x',encoding='utf8',newline='') as f:
        samples=list(current_draw())
        assert len(samples)==204
        out=csv.writer(f,delimiter='\t',lineterminator='\n')
        out.writerow('编号 位置 层容量 行 行内序 显示值 来源 抽签键 去出处原行'.split())
        out.writerows(samples)
