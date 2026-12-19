"""逐项比对的共用逻辑。原始值保留来源的数值单位。输出栏另标换算和复算键。"""
from auditlib import *
from parse import Source,loadsrc,parse,BODY
from decimal import Decimal,ROUND_HALF_UP
from fractions import Fraction
from dataclasses import asdict
from typing import Any
R='idiolects/results/'
V2=R+'dialects_v2/'
DIAG=R+'diagnostics/'
PP=R+'paper/'
IA='idiolects/'
TNAME={'ALF':'alfworld','MSQ':'musique','LME':'longmemeval','合并':'pooled'}
def short(p):
    for long,alias in [(V2,'V/'),(PP,'P/'),(DIAG,'D/'),(R,'R/'),(IA+'dialects_v2/','v/'),(IA+'manuscript/','m/'),(IA+'idiolects/','i/'),(IA+'scripts/','s/'),(IA+'analysis/','a/'),('final_prep_2026-12-14/recompute_output/','o/')]:
        if p.startswith(long):return alias+p[len(long):]
    return p
@lru_cache(None)
def js(f):return read(project_file(f))
@lru_cache(None)
def calc(f):
    p=CALC/(f+'.json')
    return read(p)
@lru_cache(None)
def csvsrc(f):
    return table(project_file(f))
def csvrow(x,offset=0):
    n=int(re.match(r'L(\d+)',x.key)[1])
    return csvsrc(x.src)[n-2+offset]
def get(f,k=''):
    return peek(calc(f),k)
def old(x,k=None):return peek(js(x.src),x.key if k is None else k)
def asnum(v):
    if isinstance(v,(np.integer,np.floating)):v=v.item()
    if isinstance(v,(int,float,Fraction,Decimal)):return v
    if isinstance(v,str):
        v=v.strip().replace('−','-').replace(',','').rstrip('%')
        if re.fullmatch('[+-]?[0-9]+',v):return int(v)
        try:return float(v)
        except ValueError:pass
    return None
def scalar(v):return asnum(v) is not None
def ntext(v):
    if v is None:return '—'
    if isinstance(v,(np.integer,np.floating)):v=v.item()
    return str(v)
def dec(v):
    if isinstance(v,Fraction):return Decimal(v.numerator)/Decimal(v.denominator)
    return Decimal(str(v))
def valunit(x):
    return x.display.strip('≈±+<>≤≥%').replace('×10','e').translate(str.maketrans('⁰¹²³⁴⁵⁶⁷⁸⁹⁻','0123456789-'))
def fmt(x,v,scale=1):
    if v is None:return '—'
    num=dec(v)*dec(scale)
    if x.display.startswith(('<','>','≤','≥')):
        sign=x.display[0];bound=Decimal(valunit(x))
        matched={'<':num<bound,'>':num>bound,'≤':num<=bound,'≥':num>=bound}[sign]
        return x.val if matched else str(num)
    exemplar=valunit(x)
    quant=Decimal(1).scaleb(Decimal(exemplar).as_tuple().exponent)
    vv=num.quantize(quant,rounding=ROUND_HALF_UP)
    if not vv:vv=abs(vv)
    txt=format(vv,'f') if 'e' not in exemplar else format(vv,'E')
    if x.display[0]=='+' and vv>0:txt='+'+txt
    if x.display.startswith('±'):txt='±'+txt
    if x.display.endswith('%'):txt+='%'
    return txt.replace('-','−')
def match(x,v,scale):
    if v is None:return False
    z=fmt(x,v,scale)
    if x.display.startswith(('<','>','≤','≥')):return z==x.val
    return Decimal(z.replace('−','-').strip('±+%'))==Decimal(valunit(x))
def equal(v,w):
    if v is None or w is None:return False
    # 处理极小 p 时禁止用一般绝对容差将 0 视作相等
    if min(abs(float(v)),abs(float(w)))<1.e-8 and v*w>=0 and v and w:
        return math.isclose(float(v),float(w),rel_tol=1e-7,abs_tol=1.e-30)
    return math.isclose(float(v),float(w),abs_tol=1.e-10,rel_tol=1e-10)
def origin(x):
    # 仅数值叶可作为原值。字典、数组和行号均走明确的推导式。
    if x.src.endswith('.json'):
        try:return asnum(old(x))
        except (KeyError,IndexError,TypeError,ValueError):pass
    return None
def default_label(x):
    if x.header or x.row:
        z=(x.row+' · '+x.header).strip(' ·')
        if len(z)<62:return z
    return x.near.replace('<br>',' ').strip(' |')
def neutral(x):
    return f'{short(x.src)}::{x.key}' if x.key else short(x.src)
def assess(x,group,script,up,actual,*,ref='auto',key='',why='',raw='',note='',scale=1,
           label=None,mode='strict',tolerance=None,only_display=False,fn=None,recorded=None):
    """strict 精确叶，derived 由输入现场还原，rounded 老表有限位，fit 按 D9，missing 只有凭据。"""
    if ref=='auto':ref=origin(x)
    if actual is not None:assert scalar(actual),(x.sid,key,str(actual)[:100])
    new=asnum(actual)
    base=asnum(ref)
    if mode=='derived':
        if base is None:base=new
        if not raw:raw='推导'
    if mode=='rounded':
        if base is None:base=new
        if not raw:raw='重建'
    if mode=='missing':
        new=None
    assert (new is None and mode=='missing') or (base is not None and new is not None),(x.sid,neutral(x),new,ref,mode)
    if mode=='missing':
        assert note,x.sid
        status='未复算';cause='证据不足'
    else:
        agree=equal(base,new)
        disp=match(x,base,scale)
        rep=match(x,new,scale)
        if not disp:status='不一致';cause='显示'
        elif not rep:status='不一致';cause='复拟合' if mode=='fit' else '复算'
        elif not agree and ((mode=='fit' and abs(float(new)-float(base))<=float(tolerance if tolerance is not None else 1.e-4)) or only_display):
            status='一致';cause='有限位' if only_display else '拟合容差'
        elif not agree:status='不一致';cause='复拟合' if mode=='fit' else '复算'
        else:status='一致';cause='通过'
        if recorded is not None and not match(x,recorded,scale):
            # 旧结果列与稿中读数有异文，需人工确认是旧表被替代还是误引
            note+=f'。原表展示 {ntext(recorded)}'
    src=why or neutral(x)
    if x.extra and not why:src+=' + '+' + '.join(short(q) for q in x.extra.strip().split() if '::' in q)
    return dict(rid=x.rid,loc=x.sid,shown=x.val,label=label or default_label(x),source=src,script=script,up=up,
          group=group,ref=ntext(base),raw=raw,calc=ntext(new),evidence=key,scale=scale,expected=fmt(x,base,scale),recomputed=fmt(x,new,scale),
          status=status,cause=cause,mode=mode,note=note.strip('。 '),recorded=ntext(recorded) if recorded is not None else None)
def use(x,file,key,route,**kwargs):
    v=get(file,key)
    fn=kwargs.pop('fn',None)
    if fn:v=fn(v)
    evidence=kwargs.pop('evidence',file+'.json::'+key)
    return assess(x,*route,v,key=evidence,**kwargs)
def sameleaf(x,file,route,**kwargs):
    return use(x,file,x.key,route,**kwargs)
def mis(x,route,note,**kw):
    return assess(x,*route,None,mode='missing',note=note,**kw)
def derive(x,file,key,route,**kw):
    kw.setdefault('mode','derived');kw.setdefault('ref',None)
    return use(x,file,key,route,**kw)
def hist(x,file,key,route,**kw):
    kw.setdefault('mode','rounded');kw.setdefault('ref',None)
    return use(x,file,key,route,**kw)
def info(x):
    return x.sid+' '+x.val+' '+neutral(x)+' '+(x.row+' '+x.header if x.header else x.near)
def rawinput(group,names):
    return group+'/'+','.join(names)


def recovery_row(x,route):
    proof=get('九项/复核证据','recovery')
    expected=sum(a['disagreements'] for a in js('idiolects/results/dialects_v2/test-d/recovery.json')['attempts'])
    assert sum(a['conflicts'] for a in proof['comparisons'])==proof['summary']['disagreements']
    raw='@/server/cache/dialects_v2/recovery-test-d-20261213/*/*.sqlite*'
    return use(x,'九项/复核证据','recovery.summary.disagreements',
        ('nine '+route[0],route[1]+' + o/nine.py::recovery_test + v/recovery.py::verify',route[2]+' + '+raw),
        ref=expected,note='两组 SQLite、WAL、SHM 在批次内逐键核验，含未完成块。R28 与 R44 复用同一恢复事实')
