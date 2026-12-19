"""只读两个原始文本，打印可复现的分层随机抽样。"""
from pathlib import Path
from collections import defaultdict
import csv, hashlib, re, sys
here=Path(__file__).resolve().parent
directory=here.parent
brief=directory/'brief_codex_review.md'
record=directory/'实验结果记录.md'
seed=hashlib.sha256(brief.read_bytes()).hexdigest()
body=set('R02 R04 R05 R06 R08 R10 R28 R30 R32 R33 R35 R39'.split())
number=re.compile(r'(?<![a-zA-Z0-9_.])(?:[+−-])?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?(?:[eE][+−-]?\d+)?%?(?=\[来源:)')
ref=re.compile(r'\[来源: *((?:[^\[\]]|\[\d+\])*)\]')
def sample():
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
        n=8 if k in body else 2
        assert len(pool[k])>=n
        for z,(h,i,j,x,src,line) in enumerate(sorted(pool[k])[:n],1):
            yield (f'{k}.{z}', '正文' if k in body else '附录',len(pool[k]),i,j,x,src,h,line)
if __name__=='__main__':
    w=csv.writer(sys.stdout,delimiter='\t',lineterminator='\n')
    w.writerow('编号 位置 层容量 行 行内序 显示值 来源 抽签键 去出处原行'.split())
    w.writerows(sample())
