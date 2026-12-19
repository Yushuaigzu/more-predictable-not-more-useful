"""12 月 14 日晚追加的 120 个数字和 4 处来源改动，回读原表并核对显示，不改历史对账资料。"""
from index_check import *
from decimal import Decimal as D,ROUND_HALF_UP
from fractions import Fraction
V=Path('idiolects/results/dialects_v2')
from boundaries import confine
sys.path.insert(0,str(ROOT/'idiolects'))
from dialects_v2 import design
@functools.lru_cache(maxsize=32)
def obj(p):return json.loads(Path(p).read_bytes(),parse_float=D)
def get(p,key):
    if re.fullmatch(r'L\d+(-L?\d+)?',key):
        i,*tail=map(int,re.findall(r'\d+',key))
        if '!' in p:
            z,n=p.split('!',1)
            with zipfile.ZipFile(z) as zp:lines=zp.read(n).splitlines()
        else:lines=Path(p).read_bytes().splitlines()
        end=tail[0]if tail else i
        assert 1<=i<=end<=len(lines),(p,key,len(lines))
        if p.endswith('.jsonl'):return len(lines)
        return '\n'.join(l.decode('utf8') for l in lines[i-1:end])
    x=obj(p)
    for t in re.findall(r'[^.\[\]]+',key):x=x[int(t) if isinstance(x,list) else t]
    return x
def ballots():
    cases=obj(V/'test-d/cases.json');lens=Counter();ties=0
    for model in design.MODELS:
        for c,y in zip(cases,obj(V/f'test-d/write_{model}.json')['rows'],strict=True):
            assert c['uid']==y['uid']
            note=design.render(c,y['style']['code'])
            lens[len(note.split())]+=1
            ties+=any(counts.count(max(counts))>1 for counts in y['style']['counts'])
    assert len(lens)==1 and sum(lens.values())==1440
    return next(iter(lens)),ties,sum(lens.values())
def main():
    confine(AUD)
    _,now,idx=current()
    real={(x['line'],x['nth']):x for x in now}
    levels,_=grouped()
    words,ties,n=ballots()
    rows=[]
    for pos,(line,mode,rs,col) in idx.items():
        j,i=pos
        x=real[pos]
        srcs=tag.findall(col[3])
        assert x['src']+'::'+x['key'] in srcs,(pos,x)
        token=x['val'].replace('−','-').replace('–','-')
        if pos==(5,15):token=token.removeprefix('-')
        assert token in col[2].replace('−','-'),pos
        display=D(token.strip('±%+').replace(',',''))
        values=[get(*s.split('::',1)) for s in srcs]
        v=get(x['src'],x['key'])
        method='读取来源值'
        def pct(q):return D(q)*D(100)
        if pos==(5,1):v=len({q['family'] for q in v.values()});method='按 family 去重'
        elif pos==(5,2):v=len(v);method='模型键计数'
        elif pos==(5,4):v=abs(v);method='负号由“低”表达，取绝对值'
        elif pos==(5,5):v=sum(i<0 for i in v.values());method='按读者数负残差'
        elif pos==(5,8):assert all(t==v for t in values);method='三个名次分别读取并比对'
        elif pos==(5,13):
            assert v and 'middle12' in x['key']
            v=int(re.search(r'words\[start:start\+(\d+)\]',values[-1])[1]);method='读提取代码的窗宽'
        elif pos in [(5,16),(283,1)]:v=D(100)/len(v);method='均衡机会率 100 ÷ 类别数'
        elif pos==(7,5):assert D(values[0])==-D(values[1]);method='对称界限的绝对值'
        elif pos==(7,7):v=words;method='按 240 图和六作者渲染，逐份按空白切分'
        elif j==15:v=Counter(levels.values())['正文'if i==2 else '附录'];method='按定稿总表分层计数'
        elif j==42:
            assert len(set(values))==1
            assert sha(x['src'].split('!')[-1])==obj('archives/acl02-v1-20261212-8bc86f2/server-manifest.json')['files'][x['src'].split('!')[-1]][1]
            method='按本地与归档两个文件分别统计行数并比对摘要'
        elif x['src'].endswith('T01.csv'):
            v=next(csv.reader([v]))[-1].split(' ± ')[int(i in (10,11))];method='原 CSV 均值或标准差'
        elif pos in [(240,1),(247,2),(254,1)]:
            recalls=[D(row[-1])for row in csv.reader(get('idiolects/results/cells/T20.csv','L31-L36').splitlines())]
            hits=sum(q*10 for q in recalls)
            if pos==(254,1):assert sum(v)==hits;v=hits
            else:assert v==hits/60
            method='按六类召回率和每类 1000 篇还原'
        elif x['src'].endswith('T20.csv'):v=next(csv.reader([v]))[-1];method='原 CSV 百分数列'
        elif j==459:
            if isinstance(v,list):v=sum(v)/len(v);method='六读者均值'
            v=pct(v);method+=' × 100'
        elif pos in [(1022,3),(1644,3)]:
            fr=Fraction(v);v=D(fr.numerator)/D(fr.denominator);method='以有理数精确换算'
        elif pos==(1185,2):
            v=v*len(values[1]);assert v==n;method='图数 × 作者数，回查逐稿总数'
        elif pos in [(1185,3),(1185,4)]:
            assert ties==v;method='逐稿统计至少一项最高票并列'
            if i==4:
                assert values[1]*len(values[2])==n
                v=D(ties)*100/n;method+='，除以总稿数 × 100'
        elif pos==(1901,1):
            assert len(v)==2 and '95' in values[-1];v=int(x['key'][-2:]);method='区间字段和计划交叉核对'
        elif (pos in [(5,14),(5,15),(7,10),(7,11),(7,12),(7,13),(9,3),(9,4),(11,4),(240,2),(1480,3),(1480,4),(1644,2),(1908,1)] or j==614 or (1903<=j<=1906 and ' pp' in col[2])):
            v=pct(v);method+=' × 100'
        if pos==(5,15):method+='，原句中连接号为区间符'
        assert type(v) in [D,int,str],(pos,type(v))
        raw=D(v)
        value=raw.quantize(D(1).scaleb(display.as_tuple().exponent),rounding=ROUND_HALF_UP)
        assert value==display,(pos,raw,value,display,col[3])
        rows.append([line,mode,ls_r(rs),'L%d·%d'%pos,col[1],col[2],' | '.join(srcs),str(raw),method,'按原位数直舍一致'])
    assert len(rows)==124
    save(AUD/'定稿增补核验.tsv',['对账表行','类型','R编号','现稿位置','含义','登记显示','来源及键','换算后未舍入值','核对方法','判定'],rows)
    print('逐来源核对通过',Counter(r[1]for r in rows),'受控稿',n,'并列',ties,'词数',words)
if __name__=='__main__':main()
