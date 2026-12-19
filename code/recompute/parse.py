"""把带来源的记录分解为显示值，保留原行号、原键、表头和单元格。"""
from auditlib import *
from dataclasses import dataclass,asdict
ORIGINAL_BODY={2,4,5,6,8,10,28,30,32,33,35,39}
BODY=ORIGINAL_BODY|{9,11,29,31,34,37}
tag=re.compile(r'\[来源[:：]\s*((?:[^\[\]]|\[[^\[\]]*\])*)\]')
number=re.compile(r'(?:[<>≤≥≈]\s*)?[+±−–-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][+−-]?\d+|×10[⁰¹²³⁴⁵⁶⁷⁸⁹⁻]+)?[%％]?')
endnum=re.compile('('+number.pattern+r')(\*{0,2}|\x60)$')
@dataclass
class Source:
    rid:int
    line:int
    nth:int
    val:str
    src:str
    key:str
    header:str
    row:str
    near:str
    extra:str=''
    @property
    def sid(self):return f'{self.line}.{self.nth}'
    @property
    def body(self):return self.rid in BODY or self.rid==0
    @property
    def group(self):return f'R{self.rid:02}'
    @property
    def display(self):return self.val.replace('−','-').replace('–','-').replace(',','').replace('％','%').replace(' ','')
    @property
    def num(self):
        x=self.display.strip('≈±+<>≤≥%').replace('×10','e').translate(str.maketrans('⁰¹²³⁴⁵⁶⁷⁸⁹⁻','0123456789-'))
        return float(x)
def _segment(text):
    lines=text.splitlines()
    r=0;heading=''; out=[]; skipped=[]; gaps=[];titles={}
    for no,l in enumerate(lines,1):
        if l.startswith('## 未收录') or l.startswith('## 待协调'):break
        m=re.match(r'### R(\d+)\s+(.+)',l)
        if m:r=int(m[1]);titles[r]=m[2].strip()
        ri=r
        m=re.match(r'\| \[R(\d+)\]',l)
        if m:ri=int(m[1])
        if not l.strip():heading='';continue
        s=tag.sub('',l).replace('**','').replace('\x60','')
        if s.startswith('|') and len(lines)>no and re.match(r'\|[ :]*---',lines[no]):
            heading=[f.strip() for f in s.strip('|').split('|')]
        if l.startswith(('#','<a','| --')):continue
        idx=0; prev=0; chunks=[]
        for a in tag.finditer(l):
            pre=l[prev:a.start()]
            prev=a.end()
            pos=len(tag.sub('',l[:a.start()]).replace('**','').replace('\x60',''))
            k=endnum.search(pre.rstrip())
            context=s[max(0,pos-30):pos+24]
            if not k:
                if not pre.strip() and idx:out[-1].extra+=' '+a[1]
                else:skipped.append([no,context,a[1]])
                chunks.append(pre);continue
            val=k[1]
            if val.startswith('>') and pre[:k.start()].endswith('<br'):val=val[1:]
            if re.search(r'(?:[a-zA-Z]\s*|Phi)$',pre[:k.start()].rstrip()) and re.search(r'(?:M|P|R|V|Phi|X|C|T|E|F|B|S|Q|L|A|D|b)$',pre[:k.start()]) and '=' not in pre[-2:]:
                chunks.append(pre);skipped.append([no,'标识 '+context,a[1]]);continue
            idx+=1
            chunks.append(pre[:k.start()]+'@')
            field=s[:pos].count('|')-1
            if s.startswith('|'):
                h=heading[field] if heading and 0<=field<len(heading) else ''
                name=s.split('|')[1].strip()
                if '](#R' in name and no<=70:h='总表 '+h;name=f'R{ri:02}'
            else:
                h=''
                name=''
            f,_,key=a[1].partition('::')
            out.append(Source(ri,no,idx,val,f.strip(),key.strip(),h,name,context))
        chunks.append(l[prev:])
        other=''.join(chunks)
        other=re.sub(r'\[[^\]]+\]\([^)]+\)|\x60[^\x60]*\x60|(?:Phi-|[MRPQFTSEXCLVBHD]|b|v)\d+(?:[.-]\d+)*|\b[A-Za-z_]*\d+[A-Za-z_]+','',other)
        if number.search(other) and '---' not in other:gaps.append([no,other])
    return out,skipped,gaps,titles
def parse(text):
    first,skipped,gaps,titles=_segment(text)
    begin=text.index('## 正文合表')
    end=text.index('## 裁定落实索引')
    assert text.index('## 未收录')<begin<end
    later,skip2,gaps2,none=_segment('\n'*text[:begin].count('\n')+text[begin:end])
    assert len(first)==5320 and len(later)==40 and not none
    assert Counter(t.line for t in later)=={1887:3,1888:3,1889:3,1890:3,1891:3,1901:1,1903:5,1904:7,1905:6,1906:5,1908:1}
    assert len(titles)==48 and len({t.sid for t in first+later})==5360
    return first+later,skipped+skip2,gaps+gaps2,titles
def main():
    raw=REC.read_bytes();out,skipped,gaps,titles=parse(raw.decode())
    save('locations.json',dict(sha256=sha(raw),rows=[asdict(x) for x in out],skipped=skipped,gaps=gaps,titles=titles))
    print(len(out),sum(x.body for x in out),len(skipped),len(gaps),sha(raw))
    print(sorted(Counter(x.rid for x in out).items()))
    print(Counter(x.src for x in out if x.body).most_common())
    print('未附签',[(a,b[:80]) for a,b in gaps if a>62][:30])
def loadsrc():
    src=[Source(**x) for x in read(CALC/'locations.json')['rows']]
    for x in src:
        if x.val.startswith('>') and '<br>' in x.near:x.val=x.val[1:]
    return src
if __name__=='__main__':main()

