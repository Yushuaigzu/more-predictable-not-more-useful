"""从导出行回读证据。显式处理数组、区间变换及复算后的少量二次运算。"""
from makebook import *
def back(q):
    fp,_,expr=q['evidence'].partition('::')
    assert fp.endswith('.json'),(q['uid'],fp)
    key=fp.removesuffix('.json')
    if q['status']=='未复算':
        k=expr.split('（')[0]
        if '[*]' in k:
            a,b=k.split('[*].')
            assert all(t[b]==0 for t in get(key,a))
        else:assert get(key,k) is not None
        return None,'局部凭据'
    if '{' in key:
        seq=[]
        for f in variants(key):
            v=get(f,expr)
            if expr=='writing':v=sum(x['menu_hits'] for k,x in v.items() if k.startswith('b'))
            seq.append(v)
        assert min(seq)==max(seq)
        return max(seq),'三批交叉核验'
    op=''
    factor=1
    if ' ×' in expr:
        expr,m=expr.rsplit(' ×',1)
        factor=int(m)
        op='乘法'
    if expr.startswith('len('):return len(get(key,expr[4:-1])),'计数'
    if expr.startswith('Σ '):
        e=expr[2:]
        if e.startswith('writing.b*.'):
            return sum(v[e.split('.')[-1]] for t,v in get(key,'writing').items() if re.fullmatch('b[0-9]+',t))*factor,'求和'
        else:
            assert e.startswith('tasks.*.')
            return sum(peek(v,e[8:]) for v in get(key,'tasks').values())*factor,'求和'
    if ' exp(' in expr:
        x,formula=expr.split(' exp(')
        v=get(key,x)
        side=0 if formula=='β)' else -1 if '−' in formula else 1
        return math.exp(float(v['beta_self'])+side*1.96*float(v['se_self'])),'系数指数化'
    if '["pm_' in expr:
        x,k=expr.split('["')
        v=get(key,x)[k.split('"')[0]]['p_tost']
    else:v=get(key,expr)
    idx=q.get('version_id','')
    if idx=='70.1':return v//6,'÷6'
    if re.fullmatch(r'27[3-5]\.3',idx):return v//6,'÷6'
    if idx=='459.5':return v*12,'×12'
    if idx=='469.6':return v/100,'÷100'
    if re.fullmatch(r'80[4-9]\.2',idx):return v*36,'×36'
    if asnum(v) is not None:return asnum(v)*factor,op or '直接值'
    if expr in ['checks.equivalence.refit','arms.explicit.matrix']:return len(v),'计数'
    if expr=='token_nll.pooled.cell_fit_per_reader':
        return (len(v) if idx.endswith('.1') else sum(a<0 for a in v.values())),'读者计数'
    if expr=='coverage':return sum(d['turns'] for d in v.values()),'求和'
    if key=='sample' and not expr:return sum(d['test'] for d in v.values()),'合计测试量'
    if '.baselines.' in expr:return np.mean(v),'读者均值'
    if expr=='gates':return (len(v) if '总数' in q['note'] else sum(v.values())),'门槛计数'
    if expr=='parse':return min(a for b in v.values() for a in b.values()),'解析率下界'
    if expr=='writer_check.distinct_histogram':return sorted(map(int,v),reverse=True)[0 if idx.endswith('.3') else 1],'直方图有序类别'
    if expr=='counts':return sum(v),'求和'
    if expr=='balanced':
        assert len(set(v.values()))==1
        return min(v.values()),'同额分组'
    raise KeyError((q['uid'],q['evidence']))
def check_values(data,verbose=False):
    wrong=[];counts=Counter()
    for q in data:
        try:v,how=back(q)
        except Exception as e:
            wrong.append((q['uid'],q['evidence'],str(e)[:120]))
            continue
        if q['status']=='未复算':
            assert q['calc']=='—' and v is None
        else:
            if not equal(asnum(q['calc']),asnum(v)):
                wrong.append((q['uid'],q['calc'],str(v)[:60],q['evidence']))
        counts[how]+=1
        q['readback']=how
        if how in ('÷6','÷100','×12','×36'):q['evidence']+=' '+how
        if how=='合计测试量':q['evidence']+='Σ *.test'
    if verbose:print('回读',counts,'差异',len(wrong),wrong[:10])
    return dict(counts),wrong
def reread_display(data):
    from decimal import Decimal
    hist=Counter()
    diffs=[]
    for q in data:
        if q['status']=='未复算':continue
        d=q['shown'].replace('−','-').replace('–','-').replace('％','%').replace(',','').replace(' ','')
        if q['version']=='现稿' and q['current_position']=='L5·15':
            assert d=='-32%' and q['shown']=='–32%'
            d=d[1:]
            hist['区间连接号']+=1
        if q['loc'] in ('B21.01','B10.01'):
            assert q['status']=='不一致'
            hist['字面命题']+=1
            continue
        a=dec(asnum(q['ref']))*q['scale'];b=dec(asnum(q['calc']))*q['scale']
        mask=d.strip('≈<>≤≥±%+').replace('×10','e').translate(str.maketrans('⁰¹²³⁴⁵⁶⁷⁸⁹⁻','0123456789-'))
        target=Decimal(mask)
        if d.startswith(('<','>','≤','≥')):
            comp=lambda z:{'<':z<target,'>':z>target,'≤':z<=target,'≥':z>=target}[d[0]]
            good=comp(a) and comp(b)
            hist['不等式']+=1
        else:
            step=Decimal(1).scaleb(target.as_tuple().exponent)
            def half_up(z):
                # 二次核查不调用原格式化函数
                return (int(abs(z)/step+Decimal('0.5'))*step).copy_sign(z)
            good=half_up(a)==half_up(b)==target
            hist['直舍']+=1
        if not good and q['status'] in MATCHES:diffs.append((q['uid'],q['shown'],q['ref'],q['calc']))
        if good and q['status']=='不一致':hist['同显示仍原值有差']+=1
    return dict(hist),diffs
def linkcheck(items,x,base,strict=True):
    scriptlist,missing=scripts(items)
    links,unfound=tracefile(items,base)
    counts,err=check_tag_sources(x,base,items[0]['version'])
    inspected,wrong=check_values(items)
    disp,issues=reread_display(items)
    scriptlinks={'scripts':scriptlist,'unresolved_script':missing,'unresolved_path':unfound,
        'sources':counts,'invalid_tags':err,'readback':inspected,'mismatches':wrong,'display':disp,'rounding_errors':issues}
    print('检查', {k:v for k,v in scriptlinks.items() if k!='scripts'},flush=True)
    if strict:
        assert not (missing or unfound or err or wrong or issues)
        assert len(links)==len(items)
    return links,scriptlinks
if __name__=='__main__':
    items,x=gather()
    print('合计',pack(items)['total'],flush=True)
    linkcheck(items,x,sourcefiles(),False)

