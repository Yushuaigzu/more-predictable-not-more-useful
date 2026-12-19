"""把现稿的每个值绑定到两份定位快照。正文修订后不会仅凭旧行号对号。"""
from revisions import *
from difflib import SequenceMatcher
from parse import Source,asdict
def atoms(path):
    vals=[Source(**q) for q in read(path)['rows']]
    for v in vals:
        if v.val.startswith('>') and '<br>' in v.near:v.val=v.val[1:]
    return vals
def sig(x):
    return (x.rid,x.val,x.src,x.key)
def candidates(data):
    a=defaultdict(list)
    for x,j in seqidx(data):a[sig(x)].append((x,j))
    return a
def pick(target,j,opts):
    if len(opts)==0:return None
    def metric(opt):
        y,p=opt
        return (int(target.row==y.row and bool(target.row)),int(target.header==y.header and bool(target.header)),
               int(j==p),int(target.nth==y.nth),int(target.extra==y.extra),SequenceMatcher(None,target.near,y.near,autojunk=False).ratio())
    return max(opts,key=metric)
@lru_cache(None)
def references():
    return candidates(atoms(ORIG)),candidates(atoms(CUR))
def entry(x,j,strict=True):
    source,recent=references()
    bind=pick(x,j,recent[sig(x)])
    if not bind:
        raise KeyError('新改的位置尚未绑定 '+info(x))
    m,idx=bind
    oldbind=pick(m,idx,source[sig(m)])
    if m.src.endswith('/order/score.json') and m.key=='comparisons.compact_minus_adjacent.by_connector[5].estimate':
        v=use(m,'boundaries','order.share',('boundaries','v/order.py::summarize + o/boundaries.py::order','P/Supplement.zip!outcomes.npz::order_{compact,adjacent}[:,5,:] ← '+ORDER),
            scale=100,note='原脚本浮点值可重现。逐项计数 (867−717)/960=5/32，恰在半单位。原文件直接舍入 +15.62，精确比例 +15.63')
        if v['status']=='不一致':v['cause']='数值边界'
        source_id='有理数'
    elif m.src.endswith('/E19_dev_v3/summary.json') and m.key=='tasks.musique.focused_2slot.off_diagonal_gain_ci95_pp[0]':
        v=use(m,'boundaries','e19.pp',('boundaries','s/run_e19_protocol.py::matrix_metrics,bootstrap_pp + o/boundaries.py::e19','R/{E19_dev,E19_dev_v3}/runs.jsonl'),
            note='原脚本浮点值可重现。种子 13，2,000 次，序号 49.975（从 0 开始）邻点 −51、−49，分母 1,800。精确分位 −109/40，半入 −2.73')
        if v['status']=='不一致':v['cause']='数值边界'
        source_id='有理数'
    elif m.rid>=41:
        v=latest(m,idx) or json_row(m)
        source_id='增补'
    elif short(m.src)=='V/refit.json':
        v=refit_row(m,idx)
        source_id='服务器原表'
    elif oldbind:
        src,subidx=oldbind
        v=oldrow(src,subidx)
        source_id=src.sid
        if v and neutral(src) in v['source'] and src.extra!=x.extra and v['source'].startswith(neutral(src)) and ' ← ' not in v['source']:
            if v['source']==neutral(src) or v['source'].startswith(neutral(src)+' + '):
                v['source']=neutral(x)+(' + '+' + '.join(short(q) for q in x.extra.strip().split() if '::' in q) if x.extra else '')
    else:
        source_id='修订'
        v=rev_old(m,idx) or rev_graph(m,idx) or json_row(m)
    if v is None: raise ValueError('空映射')
    v.update(label=default_label(x),loc=x.sid,orig_id=source_id,version_id=m.sid,raw_key=x.key,raw_file=x.src,extra=x.extra,near=x.near)
    return v
def resolve(data,check=True):
    vals=[];issues=[]
    for x,j in seqidx(data):
        try:q=entry(x,j)
        except Exception as e:
            issues.append((info(x)[:146],repr(e)[:130]))
            continue
        vals.append(q)
    print('行数',len(vals),'未定位',len(issues),flush=True)
    if issues:
        for x,v in issues[:58]:print(x,v)
    print(Counter((v['status'],v['cause']) for v in vals))
    print('差异',[(a['loc'],a['shown'],a['ref'][:10],a['calc'][:10]) for a in vals if a['status']=='不一致'][:60],flush=True)
    if check:assert not issues
    return vals
if __name__=='__main__':resolve(parse(REC.read_text())[0],False)
