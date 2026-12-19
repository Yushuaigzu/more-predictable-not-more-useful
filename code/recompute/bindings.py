"""复查 124 个新增、改值或换源位置。原文定位、源字段和本批重算值三方独立核对。"""
from auditlib import *
from parse import parse, asdict
from lineage import bind_plan, fields
from decimal import Decimal as D, ROUND_HALF_UP
from fractions import Fraction
from book import equal
from phase4 import ORIGINAL, verify_refits
from dialects_v2 import design
import yaml
from functools import lru_cache

def poskey(pos):
    return pos.replace('·','_')

@lru_cache(maxsize=16)
def decimals(path):
    return json.loads(path.read_bytes(),parse_float=D)

@lru_cache(maxsize=16)
def source(name):
    file,sep,key=name.partition('::')
    assert sep and key,name
    identity='project/'+file
    reg=registry()
    reg.record(identity)
    if re.fullmatch(r'L\d+(?:-L?\d+)?',key):
        numbers=list(map(int,re.findall(r'\d+',key)))
        raw=reg.read_bytes(identity)
        lines=raw.splitlines()
        assert 1<=numbers[0]<=numbers[-1]<=len(lines),name
        if file.endswith('.jsonl'):
            assert numbers==[1,len(lines)]
            return len(lines)
        return '\n'.join(l.decode('utf8') for l in lines[numbers[0]-1:numbers[-1]])
    assert '!' not in file and file.endswith('.json')
    return peek(decimals(reg.path(identity)),key)

def fresh(expr):
    file,sep,key=expr.partition('::')
    assert sep and key and file.endswith('.json') and '..' not in Path(file).parts
    p=CALC/file
    assert p.resolve().is_relative_to(CALC)
    return peek(decimals(p),key)

def ballots():
    cases=read(V/'test-d/cases.json')
    assert len(cases)==240
    rows=[]
    for mid in design.MODELS:
        actual=read(V/f'test-d/write_{mid}.json')['rows']
        for case,y in zip(cases,actual,strict=True):
            assert case['uid']==y['uid']
            style=y['style']
            text=design.render(case,style['code'])
            votes=style['counts']
            assert all(sum(v)==6 for v in votes)
            tied=any(v.count(max(v))>1 for v in votes)
            note=y['notes']
            rows.append([mid,case['uid'],len(text.split()),int(tied),note['b5']['budget'],note['b50']['budget'],
                         note['turn5']['turn'],sha(text.encode())])
    assert len({(m,uid) for m,uid,*_ in rows})==len(rows)==1440
    assert {r[2] for r in rows}=={60} and sum(r[3] for r in rows)==1012
    assert {tuple(r[4:7]) for r in rows}=={(5,50,5)}
    dump_table(CALC/'逐稿核对.tsv',['作者','稿件','空白词数','最高票并列','短预算','长预算','更新轮次','稿件SHA-256'],rows)
    return rows

def exact(v):
    if isinstance(v,Fraction):return D(v.numerator)/D(v.denominator)
    return D(str(v))

def percent(v):
    return exact(v)*100

def display(token,position):
    if position==(5,15):
        assert token=='–32%'
        token=token[1:]
    return D(token.replace('−','-').replace('–','-').strip('±%+').replace(',',''))

def convert(value,position,fields,review,items,proofs):
    """同一量在原字段、复算文件上分别执行单位换算，核验定义和分母。"""
    j,i=position
    x=value
    if position==(5,1):x=len({v['family'] for v in value.values()})
    elif position==(5,2):x=len(value)
    elif position==(5,4):
        assert value<0
        x=abs(value)
    elif position==(5,5):
        assert set(value)==set(M)
        x=sum(q<0 for q in value.values())
    elif position==(5,8):assert all(q==x for q in fields)
    elif position==(5,13):
        assert value and 'middle12' in items['稿内来源及键']
        x=int(re.search(r'words\[start:start\+(\d+)\]',fields[-1])[1])
    elif position in [(5,16),(283,1)]:
        assert set(value)==set(M)
        x=D(100)/len(value)
    elif position==(7,5):
        assert D(fields[0])==-D(fields[1])
        x=abs(D(value))
    elif position==(7,7):x=proofs[0][2]
    elif j==15:
        rows=value.splitlines()
        levels=Counter(row.rstrip(' |').rsplit('|',1)[-1].strip()[:2] for row in rows)
        assert len(rows)==48 and set(levels)=={'正文','附录'}
        x=levels[{2:'正文',3:'附录'}[i]]
    elif j==42:
        assert len(set(fields))==1 and x==16200
        p='idiolects/results/E16_R2/runs.jsonl'
        assert sha(ROOT/p)==read(SV.parent/'server-manifest.json')['files'][p][1]
    elif j==128 and i in (7,9,10,11):
        row=next(csv.reader([value]))
        assert row[0]=={7:'T1 ALF',9:'T2 MSQ',10:'T2 MSQ',11:'T3 LME'}[i]
        x=row[-1].split(' ± ')[int(i in (10,11))]
    elif position in [(240,1),(247,2),(254,1)]:
        recalls=[D(row[-1]) for row in csv.reader(source('idiolects/results/cells/T20.csv::L31-L36').splitlines())]
        hits=sum(v*10 for v in recalls)
        assert len(recalls)==6 and hits==fresh('boundaries.json::char.total')
        if position==(254,1):
            assert sum(value)==hits and list(value)==fresh('boundaries.json::char.by_class')
            x=hits
        else:
            assert value==hits/60
            x=value
    elif position==(254,2):assert len(set(fields))==1
    elif position==(254,3):
        row=next(csv.reader([value]))
        assert row[:2]==['Char n-gram LR | All tasks original','Accuracy (%)']
        x=row[-1]
    elif j==459:
        if isinstance(value,list):
            assert len(value)==6
            x=sum(value)/len(value)
        x=percent(x)
    elif position in [(1022,3),(1644,3)]:
        x=exact(Fraction(value))
        if j==1022:assert Fraction(value)==Fraction(fresh('boundaries.json::e19.exact'))
        else:assert Fraction(value)==100*Fraction(fresh('boundaries.json::order.exact'))
    elif position==(1185,2):
        x=value*len(fields[1])
        assert x==len(proofs)
    elif position in [(1185,3),(1185,4)]:
        assert value==sum(r[3] for r in proofs)
        if i==4:
            assert fields[1]*len(fields[2])==len(proofs)
            x=D(value)*100/len(proofs)
    elif position==(1901,1):
        assert len(value)==2 and '95' in fields[-1]
        for k in range(5,9):
            assert len(fresh(f'analysis.json::graph.secondary.E{k}.ci95'))==2
        x=int(items['稿内来源及键'].split(' | ')[0][-2:])
    elif position in [(5,14),(5,15),(7,10),(7,11),(7,12),(7,13),(9,3),(9,4),(11,4),(240,2),
                      (1480,3),(1480,4),(1644,2),(1908,1)] or j==614 or (1903<=j<=1906 and ' pp' in review['登记显示']):
        x=percent(value)
    return exact(x)

def evaluate(r,review,proofs):
    pos=tuple(map(int,re.findall(r'\d+',r['现稿位置'])))
    keys=r['对账来源及键'].split(' | ')
    primary=r['稿内来源及键'].split(' | ')[0]
    refs=[source(k) for k in keys]
    v=source(primary)
    expr=r['新算依据'].split(' | ')
    j,i=pos
    base=convert(v,pos,refs,review,r,proofs)
    if j==5 and i in (1,2):
        models=yaml.safe_load((LIB/'configs/models.yaml').read_bytes())['models']
        assert set(v)==set(M) and set(M)<=set(fresh(expr[0]))
        for m in M:
            assert v[m]['family']==models[m]['family'] and v[m]['revision']==models[m]['revision']
        y=len(M) if i==2 else len({models[m]['family'] for m in M})
    elif pos==(5,13):y=fresh(expr[0])
    elif pos==(7,7):
        assert {q[2] for q in proofs}=={fresh(expr[0])}
        y=fresh(expr[0])
    elif j==15:y=fresh(expr[0])
    elif j==42:
        left,right=(registry().read_bytes(t.split('::')[0]) for t in expr)
        assert left==right
        y=sum(1 for line in left.splitlines() if json.loads(line))
    elif j==128 and i in (7,9,10,11):
        record,=[x for x in ts(CALC/'审查/CSV列定位.tsv') if (x['记录行'],x['序'])==('128',str(i))]
        assert record['文件']+'::'+record['来源行']==primary
        y=D(record['折算值'])
    elif pos==(254,3):y=percent(fresh(expr[0]))
    elif pos==(1185,2):
        y=fresh(expr[0])
        assert y==len(proofs)
    elif pos==(1905,1):
        y,={q[6] for q in proofs}
    else:
        current=fresh(expr[0])
        if pos in [(5,8),(7,5)]:
            refs=[fresh(f) for f in expr]
        if pos==(1480,3):
            assert refs[0]==refs[1] and fresh(expr[1])==current
        if pos in [(5,14),(5,15)]:
            bounds=[fresh(f'E1.json::variants.middle12.{t}.estimate') for t in TASKS]
            assert current==(min(bounds) if i==14 else max(bounds))
        if pos in ((1022,1),(1022,2)):
            assert exact(current)==exact(fresh('boundaries.json::e19.stored'))
        if pos in ((1644,1),(1644,2)):
            assert exact(current)==exact(fresh('boundaries.json::order.stored'))
        if pos in ((9,1),(1904,1),(1904,2)):
            assert {r[4 if pos==(1904,1) else 5] for r in proofs}=={current}
        y=convert(current,pos,refs,review,r,proofs)
    actual=exact(y)
    assert base==D(review['换算后未舍入值']),(pos,base,review)
    target=display(r['现稿显示'],pos)
    if pos==(5,14):
        # 同时核对本机、历史复跑、冻结矩阵、原环境重跑。未舍入的百分数分别保留。
        prefix='variants.middle12.longmemeval.'
        original=source('idiolects/results/dialects_v2/E1.json::'+prefix+'confusion')
        local=fresh(expr[2])
        prior=source(expr[3].removeprefix('project/'))
        def tally(matrix):
            assert len(matrix)==6 and all(len(r)==6 and sum(r)==279 for r in matrix)
            return sum(r[i] for i,r in enumerate(matrix)),sum(map(sum,matrix))
        assert tally(prior)==(342,1674) and tally(original)==(343,1674)
        assert base==percent(fresh(expr[1])) and equal(base,D(34300)/1674)
        assert equal(percent(source('archives/acl02-v2-replication-20261212/E1.json::'+prefix+'estimate')),D(34200)/1674)
        assert equal(actual,D(tally(local)[0]*100)/1674)
        proof=fresh('原环境核验.json::values.L5_14')
        assert actual==D(proof['local_default']) and base==D(proof['reference'])
        actual=D(fresh(expr[4]))
        assert (base==actual)==proof['server_exact']
    else:
        assert equal(base,actual),(pos,base,actual)
    for raw in (base,actual):
        assert raw.quantize(D(1).scaleb(target.as_tuple().exponent),rounding=ROUND_HALF_UP)==target,(pos,raw,target)
    return {'source':str(base),'computed':str(actual),'shown':str(target),'position':r['现稿位置'],
            'unit':r['R编号'],'key':primary,'evidence':r['新算依据'],'method':r['取数及换算'],'status':proof['status'] if pos==(5,14) else '一致' if equal(base,actual) else '不一致'}

def run():
    tokens=[asdict(x) for x in parse(REC.read_text())[0]]
    assert tokens==read(CALC/'locations.json')['rows']==read(CALC/'scope.json')['rows']
    static=ts(registry().path('recompute/现稿绑定.tsv'))
    assert static==bind_plan(tokens)
    lookup={v['现稿位置']:v for v in ts(AUDIT/'核查/定稿增补核验.tsv')}
    refits=verify_refits()
    proofs=ballots()
    outcomes={}
    resolved=[]
    for r in static:
        p=r['现稿位置']
        result=outcomes[poskey(p)]=evaluate(r,lookup[p],proofs)
        resolved.append(dict(r,原始换算值=result['source'],新算值=result['computed'],判定=result['status']))
    assert len(outcomes)==len(resolved)==124
    assert all(v['status']==(refits[k]['status'] if k=='L5_14' else '一致') for k,v in outcomes.items())
    dump_table(CALC/'增补逐项.tsv',fields+['原始换算值','新算值','判定'],resolved)
    save('bindings.json',dict(values=outcomes,record=sha(REC),count=len(outcomes),
                                verified_notes=len(proofs),ties=sum(r[3] for r in proofs)))
    print('已按语境逐项绑定',len(resolved),'处。旧签名仅供核对。')
if __name__=='__main__':run()
