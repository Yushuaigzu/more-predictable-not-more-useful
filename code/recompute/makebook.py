"""对账文件、索引共用的结构化明细与显示工具。所有对账栏可独立导出。"""
from auditlib import *
from matchrows import *
from story import story
from verifyloc import *
from parse import tag,ORIGINAL_BODY
from catalog import AUDIT as AUDIT_ROOT, REFIT_DIR, RETEST_DIR
from phase4 import FITS, MATCHES, MIDPOINTS, ORIGINAL, RERUNS, midpoint
from collections import OrderedDict
import html
TARGET=CALC/'报表'
BATCH=run_rel(CALC)
LINK='.'
TITLES={int(k):v for k,v in get('scope','titles').items()}
TITLES[0]='记录导语、通用规模与阅读说明'
SOURCE_HEAD=sha(REC)
STORY_HEAD=sha(STORY)
COMMAND='''```bash
# 在 code 根目录运行，默认生成唯一新批次
duizhang() {
  /home/user/.venvs/machine-idiolects/bin/python -I -B recompute/recompute.py "$@"
}
duizhang all report --jobs 3
```'''
ALIAS=[
('I/','idiolects/'),('i/','idiolects/idiolects/'),('a/','idiolects/analysis/'),('s/','idiolects/scripts/'),
('m/','idiolects/manuscript/'),('v/','idiolects/dialects_v2/'),('R/','idiolects/results/'),
('D/','idiolects/results/diagnostics/'),('V/','idiolects/results/dialects_v2/'),('P/','idiolects/results/paper/'),
('A/','archives/'),('o/','脚本对应 @/recompute/，冻结数据对应 final_prep_2026-12-14/recompute_output/'),('S!',str(SV.relative_to(ROOT))+'!'),
('本轮复算键','@/'+BATCH+'/')]
def safe(s):
    return html.escape(' '.join(str(s).replace('<br>',' ').split()),quote=False).replace('|','&#124;').replace('\u0060','&#96;')
def mono(s):
    return '\u0060'+' '.join(str(s).replace('\u0060','′').split()).replace('|',r'\|')+'\u0060'
def block(s):
    return '<br>'.join(mono(p) for p in s.split(' + '))
def row(cells):
    return '| '+' | '.join(map(str,cells))+' |'
def head(*labels):
    return row(labels)+'\n'+row(['---']*len(labels))
def mdtable(labels,values):
    return '\n'.join([head(*labels),*(row(q) for q in values)])
def alias_md():
    pairs=[(mono(x),mono(y)) for x,y in ALIAS]
    return mdtable(('代号','项目内相对路径','代号','项目内相对路径'),[pairs[i]+pairs[i+7] for i in range(7)])
def shortname(name):
    return name.replace(str(SV.relative_to(ROOT))+'!','S!').replace('archives/','A/').replace('idiolects/configs/','I/configs/').replace('idiolects/data/','I/data/')
def route_text(q):
    return 'duizhang '+q['group']
def uid(q):return 'R%02d.L%s'%(q['rid'],q['loc']) if 'raw_file' in q else q['loc']
def idsort(q):
    return tuple(map(int,q['loc'].lstrip('B').split('.')))
def scale(q):return '×100' if q['scale']==100 else ''
def section(q):
    if q['loc'].startswith('B'):return '旁证' if q['aux'] else '新故事'
    if q['rid']==0:return '记录通用'
    return '正文' if q['rid'] in ORIGINAL_BODY else '附录'
def title(q):return 'B' if q['loc'].startswith('B') else f"R{q['rid']:02}"
def scope_label(q):
    if q['loc'].startswith('B'):return '摘要与引言'
    return TITLES[q['rid']]
def detail(q):
    if q['status']=='未复算':return '缺逐条输入'
    if q['cause']=='拟合容差':return '容差内'
    if q['raw'] in ('原表有限位','重建'):return '原表有限位'
    if q['raw']=='候选口径':return '口径复查'
    if q['mode']=='derived' or q['raw'] in ('推导','按分母还原'):return '推导或计数'
    return '原值比对'
def result_label(q):
    if q['loc'].startswith('B'):return q['label']
    e=q['evidence'].split('::')[-1]
    rat=q['near'].replace('<br>',' ').replace('　',' ').strip()
    label=q['label']
    if q['version_id'] in RINTRO:return RINTRO[q['version_id']]
    if '总表' in label:
        return '总表 · '+rat.split('|')[-3].strip() if rat.count('|')>=3 and q['shown'] in rat.split('|')[-3] else '总表 · '+rat.strip(' |')
    if ' · ' not in label or len(label)>74:
        # 按句读压缩散文片段，保留直接上下文。行号及来源键给出完整定位。
        s=q.get('sentence','').replace('<br>',' ').strip('* |−')
        if s and len(s)<=80:label=s
        else:label='…'+label.strip('• …-|。，')+'…'
    if re.search(r'(?:ci|ci95|ci90|ci95_pp|ci90_pp|or_ci|bounds|interval|ci_95|fixed|reselected|individual_tie_range)\[[01]\]$',e,re.I):
        tag2='下限' if e.endswith('[0]') else '上限'
    elif re.search(r'\.macro_f1$',e):tag2='宏 F1'
    elif re.search(r'\.estimate$',e):tag2='点估计'
    elif re.search(r'\.accuracy$',e):tag2='准确率'
    elif re.search(r'\.(sd|sd0|sd1)$',e):tag2='SD'
    elif re.search(r'\.(p|p_|p_two|p_one|p_two_sided|p_one_sided)$',e):tag2='p'
    elif re.search(r'\.n$',e):tag2='n'
    elif re.search(r'\.beta$',e):tag2='系数' if '似然比' not in q['note'] else 'p'
    elif re.search(r'\.odds_ratio$',e):tag2='OR'
    else:tag2=''
    if q['rid']==5 and e.startswith('variants.'):
        variant={'middle12':'中段','first12':'开头','format':'格式','full':'全文'}.get(e.split('.')[1])
        if variant and variant not in label:label=variant+' · '+label
    if q['rid']==2 and ('均值 ± 标准差' in label):
        label=label.replace('均值 ± 标准差','标准差' if e.endswith('.sd') else '均值')
        tag2=''
    if q['rid']==4 and '／宏 F1' in label and tag2 in ('准确率','宏 F1'):
        label=label.split('／')[0] if tag2=='准确率' else label.split('／')[0].replace('准确率（%）','').replace('准确率','').strip()+' 宏 F1'
    if tag2 and tag2 not in label and '…' not in label:label+=' · '+tag2
    return label
RINTRO={'5.1':'预测 · 合并自读差 SD','5.2':'预测 · 指派分母','5.3':'预测 · 全自读名次',
 '7.1':'使用 · 正向主检验通过数','7.2':'使用 · 检验任务数','7.3':'受控措辞 · 自读差 pp','9.1':'50 词上限 · 自读差 pp',
 '9.2':'互换 · 异家族对数','9.3':'互换 · 两个方向共胜数','11.1':'重排 · 随机分层','11.2':'重排 · 同路相邻',
 '15.1':'实验单元 · 合计','15.2':'实验单元 · 正文','15.3':'实验单元 · 附录','74.1':'加性比较 · 读者总数','74.2':'自写 NLL 低于加性预测的人数',
 '74.3':'标准化指派 · ALF 名次','74.4':'标准化指派 · LME 名次','74.5':'标准化指派 · MSQ 名次',
 '74.6':'原始 NLL 指派 · 合并名次','74.7':'任务等权、字节、词归一 · 名次'}
def sentence(x,raw):
    s=raw[x.line-1]
    t=tag.sub('',s).replace('**','').replace('\u0060','')
    if t.startswith('|') and '总表' in x.header:return t.split('|')[6].strip()
    if t.startswith('|'):return ''
    near=x.near
    at=t.find(near)
    if at<0:return ''
    mid=at+(near.rfind(x.val) if x.val in near else min(len(near),26))
    left=max(t.rfind(c,0,mid) for c in '。！？；')+1
    right=min([p for c in '。！？；' if (p:=t.find(c,mid))>=0]+[len(t)])
    return t[left:right].strip(' -')
def augment(q,x=None,raw=None):
    a=dict(q)
    if x:
        a['sentence']=sentence(x,raw)
        a['line']=x.line;a['nth']=x.nth
        if '总表' in x.header:a['label']='规模 · '+a['sentence']
    if a.get('version_id')=='27.1':
        a['source']='V/E1.json::variants.middle12.alfworld.{train_n,n} = Σ variants.middle12.*.n'
        a['note']='同一折训练篇数与测试篇数相加。留任务后不重复计入多折'
    if a.get('version_id')=='74.7':
        assert all(get('normalizations','results.'+k+'.rank.first')==1 for k in ['utf8_byte_nll','per_word_nll'])
        a['group']='history lengths'
        a['script']+=' + v/normalizations.py::analyze'
        a['up']+=' + '+NOTES+' + I/data/tokenizers/M*/'
        a['note']='三种名次均逐一复核。归一化另见 normalizations.json'
    if a.get('version_id') in ['11.2']:
        a['note']='第二条来源为协议对照，同图相邻版正确率见第一条'
    if a.get('raw_file','').endswith('/cache_audit.json') or a['evidence']=='more_graphs.json::cache.test-d.cap':
        split=a['raw_file'].split('/')[-2] if a['raw_file'].endswith('/cache_audit.json') else 'test-d'
        assert split in ('pilot_b','pilot-c','pilot-d','test-d')
        a['script']+=' + o/caches.py::main + v/cache_audit.py::audit_stage'
        a['up']+=' + @/server/cache/dialects_v2/mi2_'+split+'_*.sqlite'
        a['group']+=' caches'
        a['extra_outputs']=['caches.json','上游/缓存逐库_'+split+'.tsv']
    if a.get('raw_file','').endswith('/recovery.json'):
        if 'o/nine.py::recovery_test' not in a['script']:
            a['script']+=' + o/nine.py::recovery_test'
            a['up']+=' + @/server/cache/dialects_v2/recovery-test-d-20261213/*/*.sqlite*'
            a['group']+=' nine'
        a['extra_outputs']=['九项/复核证据.json']
    if a.get('loc')=='B10.01':a['cause']='字面断言' if a['status']=='不一致' else '通过'
    if a['mode']=='missing' and not a['evidence']:
        m=Path(a['raw_file']).stem.split('_')[1]
        k='run_e15_prep' if m in ('X2','X3') else 'tier2_common'
        a['evidence']=f'additional.json::E0.{k}.prompts（仅分母）'
    a['uid']=uid(a);a['section']=section(a);a['basis']=detail(a)
    a['item']=result_label(a)
    a['command']=route_text(a)
    return a
def ids_data():
    refrows=list(rows(OLD/'报表/逐项数字.jsonl'))
    frozen={q['uid']:q for q in refrows}
    prior=ts(AUDIT_ROOT/'数字索引/原数字关联.tsv')
    refs={q['原编号']:q for q in prior}
    assert len(frozen)==len(refrows)==5311 and len(refs)==len(prior)==5311
    assert set(frozen)==set(refs) and sum(q['原范围']!='旁证' for q in prior)==5287
    return frozen,refs

def gather():
    """先按交付版快照重建 5,249 项及故事，再按当前记录单独重建 5,360 项。"""
    historic=atoms(OLD/'locations.json')
    assert len(historic)==5249 and read(OLD/'locations.json')['sha256']==get('历史分层','sha256')
    frozen,refs=ids_data()
    allrows=[augment(q) for q in story()]
    restored={}
    for q,x in zip(resolve(historic),historic,strict=True):
        key=uid(q)
        prev=frozen[key]
        assert (x.val,x.src,x.key,x.rid,x.sid)==(prev['shown'],prev['raw_file'],prev['raw_key'],prev['rid'],prev['loc'])
        # 旧全文 F3450 不在，句段只标明来自随交付版保存的上下文，不以现稿填缺。
        q.update(line=x.line,nth=x.nth,sentence=prev['sentence'])
        a=augment(q)
        a['item']=prev['item']
        assert a['uid'] not in restored
        restored[a['uid']]=a
    allrows=[q for q in allrows if not q['aux']]+[q for q in allrows if q['aux']]
    for i in [0]+sorted(ORIGINAL_BODY)+sorted(set(TITLES)-ORIGINAL_BODY-{0}):
        allrows.extend(q for q in restored.values() if q['rid']==i)
    assert [q['uid'] for q in allrows]==list(frozen)
    additions={'R01.L114.3':199,'R01.L114.4':200,'R28.L1214.9':0,'R44.L1743.12':0}
    for q in allrows:
        key=q['uid']
        prev=frozen[key]
        fields=['shown','scale','section','ref']
        r=refs.get(key,{})
        if key in additions:
            assert prev['status']=='未复算' and q['status']=='一致'
            assert int(q['calc'])==additions[key] and q['evidence'].startswith('九项/')
        else:
            fields+=['status','cause','expected','recomputed']
            assert q['calc']==prev['calc'] or equal(asnum(q['calc']),asnum(prev['calc'])),(key,q['calc'],prev['calc'])
        for field in fields:
            assert q[field]==prev[field],(key,field,q[field],prev[field])
        if key in refs:
            assert (r['原显示'],r['旧判定'],r['差异类型'])==(prev['shown'],prev['status'],prev['cause'])
        if q.get('raw_file')==project_rel(REC):
            assert key in ('R00.L15.1','R00.L15.3')
            q['note']+='。旧稿 F3450 缺版，按 5,249 项定位快照核计数'
        if q['status']=='未复算':
            assert q['note']=='仅有汇总回执，无法独立复算' and q['calc']=='—'
        q.update(version='旧口径',unit_list=r.get('R编号',title(q)),relation=r.get('对应方式','旁证'),
                 old_uid=key,prior_status=prev['status'],current_position=r.get('现稿位置',''),
                 original_F={k:v for k,v in r.items() if k.endswith('F') and v})
    assert sum(q['status']=='未复算' for q in allrows)==5
    required(allrows)
    return allrows,historic

def required(items):
    assert len(items)==len({q['uid'] for q in items})
    assert all(q['item'] and q['command'] and q['source'] and q['evidence'] and q['up'] and q['script'] for q in items)

def addition_route(d):
    """按本批实际产物追溯计算分组与原始输入，另保留稿内和对账表的全部来源。"""
    import routes as rt
    source=d['新算依据'].split('::',1)[0]
    route={
        'E1.json':rt.E1,'E2.json':rt.E2,'E3.json':rt.E3,'audit.json':rt.AUDIT,
        'section2.json':rt.SPANS,'cross.json':rt.PROTO,'混合/refit.json':rt.PGLMM,
        'graphs/test-d/score.json':rt.GPR,'graphs/order/score.json':rt.GORD,
        'analysis.json':('paper','m/analyze.py::analyze + o/paper.py::run','P/Supplement.zip!{outcomes.npz,analyze.py} + '+rt.TEST+' + '+rt.HIST),
        'scope.json':('scope','o/scope.py::inventory','final_prep_2026-12-14/{实验结果记录,协调者裁定_2026-12-14}.md'),
        'project/idiolects/results/E16_R2/runs.jsonl':('bindings','o/bindings.py::evaluate','R/E16_R2/runs.jsonl + S!R/E16_R2/runs.jsonl'),
        'project/idiolects/results/cells/T01.csv':('review_run','o/review/csvfields.py::selected','R/cells/T01.csv'),
        'bert_counts.json':('authors','o/authors.py::v1','R/E11/modernbert_cv_all.json + R/E11/modernbert_confusion.json + '+rt.NOTES),
        'order_replay.json':('legacy_order','o/legacy_order.py::run',rt.NOTES+' + R/cells/T20.csv'),
        '审查/方法与定向复核.json':('review_run','o/review/targeted.py::code_and_runs,directed','I/configs/models.yaml + '+rt.HIST+' + '+rt.TEST),
        '审查/探针与受控措辞敏感性.json':('review_run','o/review/controls.py::pair + o/bindings.py::ballots',rt.TEST),
        'interventions/E19_dev_v3.json':('interventions','o/interventions.py::run19 + o/boundaries.py::e19','R/{E19_dev,E19_dev_v3}/runs.jsonl'),
        'graphs/test-d/details.json':('graphs','o/graphs.py::analyze_d + o/bindings.py::ballots',rt.TEST),
        'graphs/test-d/diagnostics.json':('graphs','o/graphs.py::analyze_d',rt.TEST),
        'graphs/sensitivity.json':('graphs','o/graphs.py::synth',rt.TEST),
        'extras.json':('extras','o/extras.py::extra + o/bindings.py::ballots',rt.TEST),
        '逐稿核对.tsv':('bindings','o/bindings.py::ballots',rt.TEST)}[source]
    script='o/bindings.py::evaluate,source,convert + o/lineage.py::reference,bind_plan + '+route[1]
    up=route[2]+' + @/recompute/现稿绑定.tsv + @/audit/核查/定稿增补核验.tsv'
    if d['现稿位置']=='L5·14':
        script+=' + o/authors.py::v2,metrics'
        up+=' + A/acl02-v2-replication-20261212/E1.json + V/E1.json'
    if d['现稿位置']=='L5·8':
        script+=' + v/normalizations.py::analyze'
        up+=' + '+rt.NOTES+' + I/data/tokenizers/M*/'
    return 'bindings',script,up

def retested(point,prev):
    model=RERUNS[point.line]
    proof=get('九项/重测证据',model)
    assert point.src==proof['receipt'] and point.key==prev['raw_key']
    assert point.key==('n_pairs','identical','determinism')[point.nth-1]
    base=point.src.rsplit('/',1)[0]
    up=proof['files']+[base+'/'+name for name in ('deployment.json','runtime.json','inference.json','status.json',
                                                'launch.json','ready.json','run.log')]
    up+=[RETEST_DIR+'/'+f for f in ('调度明细.tsv','部署尝试.tsv','逐对核验.tsv')]
    for event in proof['dispatch']:
        up.append(RETEST_DIR+'/'+event['log'])
        if event['attempt']:
            up.append(RETEST_DIR+'/'+event['access_log'])
    up+=[RETEST_DIR+'/specs/'+model+'.json',RETEST_DIR+'/locks/'+model+'.json',
         RETEST_DIR+'/source.sha256',RETEST_DIR+'/接收记录.tsv','I/configs/models.yaml',
         '@/server/models/'+('M1' if model=='X1' else model)+'/VERIFIED.json']
    script='s/run_e15_prep.py::run_e15_determinism' if model in ('X2','X3') else 's/tier2_common.py::run_model_determinism'
    script+=' + retest/one.py::run + i/llm.py::chat,strip_thinking + o/nine.py::prompts0,dbrows + o/retest_pairs.py::verify_model,compare,audit_dispatch'
    field=model+'.'+point.key
    q=assess(point,'nine',script,' + '.join(up),proof[point.key],key='九项/重测证据.json::'+field,
             scale=100 if point.key=='determinism' else 1,
             note=f"同修订、同提示、同解码重测。逐对比较 {proof['identical']}/{proof['n_pairs']}，"
                  +('通过' if proof['passed'] else '未通过')+' 98% 门槛。历史批次另列')
    assert q['status']=='一致'
    q.update(version_id='current.'+point.sid,orig_id=prev['uid'],basis='重测逐对核验',
             extra_outputs=['九项/重测逐对.tsv'])
    return q

def rounded_midpoint(point,pos,prev):
    name,leaf,multiplier=MIDPOINTS[pos]
    exact=midpoint(calc('boundaries'),name,old(point))
    assert Decimal(str(get('boundaries',name+'.'+leaf)))==exact
    note=f"归档浮点值 {old(point)}，按逐题复算的精确分数 {get('boundaries',name+'.exact')} 换算后半入"
    q=assess(point,'boundaries',prev['script']+' + o/phase4.py::midpoint',prev['up'],exact,
             ref=exact,key='boundaries.json::'+name+'.'+leaf,scale=multiplier,note=note,raw='精确有理数')
    q.update(version_id='current.'+point.sid,orig_id=prev['uid'],basis='精确分数半入',stored=str(old(point)))
    return q

def original_environment(point,pos,q):
    key=pos.replace('·','_')
    proof=get('原环境核验','values.'+key)
    assert proof['field']==FITS[pos] and Decimal(q['ref'])==Decimal(proof['reference'])
    if pos!='L5·14':
        assert q['evidence']==proof['file']+'::'+proof['field']
        assert Decimal(q['calc'])==Decimal(proof['local_default'])
    up=q['up']+' + '+proof['server_file']+' + '+REFIT_DIR+'/INPUT_C.sha256 + '+REFIT_DIR+'/接收记录.tsv'
    if pos in {'L525·4','L668·10','L670·10'}:
        up+=' + '+REFIT_DIR+'/native/results/dialects_v2/refit.json'
    if pos=='L790·13':
        up+=' + '+REFIT_DIR+'/native/results/E9/kfr_hall_iw_sensitivity.csv'
    note=f"本机默认 {proof['local_default']}，原环境 {proof['server']}。"
    if proof['condition']=='BLAS 双线程':
        note+=f"本机 E1 固定 BLAS 双线程得 {proof['local']}。"
    if proof['precision']=='.3f':
        note+=f"T13 原件仅存三位，本机按原 C 排序得 {proof['local']}。"
    if proof['precision']=='.15g':note+='按原始 R 文件的 15 位有效数字核对。'
    if pos=='L5·14':note+='同 L275·5，按导语单位换算。'
    check=assess(point,'bindings',q['script']+' + o/phase4.py::verify_refits,compare_value',up,
        Decimal(proof['server']),ref=Decimal(proof['reference']),scale=q['scale'],mode='fit',
        only_display=proof['precision']=='.3f',tolerance=0,key='原环境核验.json::values.'+key+'.server',
        note=note,why=q['source'],raw=q['raw'],label=q['label'])
    # 只有归档精度逐位相等且稿面显示也相符才归入一致。
    if proof['server_exact'] and check['status']=='一致':
        check.update(status=proof['status'],cause='通过')
    else:
        check.update(status='不一致',cause='复拟合')
    q.update(check,basis='两端复拟合',local=proof['local_default'],original_check=proof,
             extra_outputs=[proof['file'],'原环境逐项.tsv','本机环境复核.json'])
    return q

def gather_current(legacy):
    raw=REC.read_text(encoding='utf8')
    x,_,_,titles=parse(raw)
    assert sha(raw.encode())==SOURCE_HEAD==get('scope','sha256') and STORY_HEAD==get('scope','story')
    assert len(x)==get('scope','tokens') and len(titles)==get('scope','groups')
    lines=raw.splitlines()
    old={a['uid']:a for a in legacy}
    links=ts(AUDIT_ROOT/'数字索引/现稿数字定位.tsv')
    add={v['现稿位置']:v for v in ts(registry().path('recompute/现稿绑定.tsv'))}
    used=set();bound=set();same_extra=0
    items=[]
    for point,r in zip(x,links,strict=True):
        pos=f'L{point.line}·{point.nth}'
        assert pos==r['现稿位置'] and (point.val,point.src,point.key)==(r['现稿显示'],r['来源路径'],r['来源键'])
        old_id=r['关联原编号']
        units=r['R编号'].split(',')
        rid=int(units[0][1:]) if len(units)==1 else 0
        if r['增补对账表行']:
            d=add[pos]
            valkey=pos.replace('·','_')
            data=get('bindings','values.'+valkey)
            assert data['key']==point.src+'::'+point.key and data['position']==pos and data['unit']==r['R编号']
            cited=list(dict.fromkeys(d['稿内来源及键'].split(' | ')+d['对账来源及键'].split(' | ')))
            token=replace(point,rid=rid)
            if pos=='L5·15':
                assert token.val=='–32%'
                token=replace(token,val='32%')
            fitting=pos=='L5·14'
            q=assess(token,*addition_route(d),Decimal(data['computed']),ref=Decimal(data['source']),
                mode='fit' if fitting else 'strict',tolerance=1.e-10,
                key='bindings.json::values.'+valkey+'.computed',label=d['含义'],why=' + '.join(cited),
                note=d['语境核对']+' '+d['取数及换算'],raw='按稿面单位换算')
            q.update(shown=point.val,version_id='current.'+point.sid,orig_id='',basis='增补逐键核对',
                     citations=cited,fresh_keys=data['evidence'],change_row=d['对账表行'])
            if not fitting:assert q['status']==data['status']=='一致',(pos,q)
            bound.add(pos)
        elif point.line in RERUNS or pos in MIDPOINTS:
            prev=old[old_id]
            assert prev['current_position']==pos and prev['loc']==point.sid and old_id not in used
            if pos in MIDPOINTS:
                assert r['与原表关系']=='精确分数半入' and point.src==prev['raw_file'] and point.key==prev['raw_key']
                q=rounded_midpoint(point,pos,prev)
            else:
                assert r['与原表关系']=='同位重测' and not r['原F编号']
                q=retested(point,prev)
            used.add(old_id)
        else:
            assert r['与原表关系'] in {'同位同值同来源','迁位同值同来源'} and old_id not in used
            prev=old[old_id]
            assert sig(point)==(prev['rid'],prev['shown'],prev['raw_file'],prev['raw_key']),(pos,old_id)
            assert (point.sid==prev['loc'])==(r['与原表关系']=='同位同值同来源')
            assert prev['current_position']==pos and prev['prior_status']==r['旧判定_仅历史']
            q=prev.copy()
            if prev['extra']!=point.extra:
                q.update(source=neutral(point)+''.join(' + '+short(s) for s in point.extra.split() if '::' in s))
                q['note']=(q['note']+'。附加来源按现稿登记').lstrip('。')
                same_extra+=1
            if point.sid=='15.1':
                assert q['calc']==str(get('scope','groups'))=='48'
                q.update(evidence='scope.json::groups',script='o/scope.py::inventory',
                         up='final_prep_2026-12-14/{实验结果记录,协调者裁定_2026-12-14}.md',note='D16 与现稿总表、独立标题核对')
            used.add(old_id)
        if pos in FITS:
            q=original_environment(point,pos,q)
            if pos=='L5·14':assert q['status']==data['status']
        q.update(version='现稿',rid=rid,loc=point.sid,raw_file=point.src,raw_key=point.key,extra=point.extra,
             near=point.near,line=point.line,nth=point.nth,sentence=sentence(point,lines),item=r['含义'],
             unit_list=r['R编号'],section=r['现单元分层'],relation=r['与原表关系'],old_uid=old_id,
             prior_status=r['旧判定_仅历史'],current_position=pos,original_F={'现稿原F编号':r['原F编号']},area=r['区域'])
        q.update(command=route_text(q),uid=uid(q))
        items.append(q)
    assert len(used)==5236 and len(bound)==124 and bound==set(add) and same_extra==6
    assert len(items)==5360 and len({q['current_position'] for q in items})==5360
    assert Counter(q['section'] for q in items)=={'正文':2568,'附录':2787,'正文,附录':5}
    assert {q['current_position'] for q in items if 'original_check' in q}==set(FITS)
    assert sum(q['relation']=='同位重测' for q in items)==15
    assert sum(q['relation']=='精确分数半入' for q in items)==2
    assert all(q['status'] in MATCHES or q['current_position'] in FITS for q in items)
    lower,=[q for q in items if q['current_position']=='L5·14']
    detail,=[q for q in items if q['current_position']=='L275·5']
    assert lower['raw_key']==detail['raw_key'] and lower['raw_file']==detail['raw_file']
    assert Decimal(lower['calc'])==100*Decimal(detail['calc']) and lower['status']==detail['status']
    required(items)
    return sorted(items,key=lambda q:(q['rid'],idsort(q))),x
def breakdown(items):
    summary=Counter(q['status'] for q in items)
    ok=summary['一致']+summary[ORIGINAL]; bad=summary['不一致'];na=summary['未复算']
    assert len(items)==ok+bad+na
    return dict(total=len(items),computed=ok+bad,matched=ok,different=bad,unverified=na)
def bycategory(items,name):
    return {c:breakdown([q for q in items if q[name]==c]) for c in dict.fromkeys(q[name] for q in items)}
def pack(items):
    actual=[q for q in items if q['section']!='旁证']
    rec=[q for q in items if q['section'] not in ('旁证','新故事')]
    version=items[0]['version']
    assert all(q['version']==version for q in items)
    return dict(version=version,story_sha256=STORY_HEAD,record_sha256=SOURCE_HEAD if version=='现稿' else get('历史分层','sha256'),
        record_basis='现稿实物' if version=='现稿' else 'F3450 旧稿缺版，仅按签名快照与交付版上下文重建',total=breakdown(actual),
        record=breakdown(rec),sections=bycategory(items,'section'),origins=bycategory(actual,'basis'),
        reasons=bycategory(actual,'cause'),experiments={f'R{i:02}':breakdown([q for q in rec if q['rid']==i]) for i in range(len(TITLES))},
        main_and_story=breakdown([q for q in actual if q['section']!='附录']),
        different=[q['uid'] for q in actual if q['status']=='不一致'],
        unverified=[q['uid'] for q in actual if q['status']=='未复算'])
def tsv(path,rows):
    with path.open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f,delimiter='\t',lineterminator='\n')
        for r in rows:w.writerow(r)
def put_text(name,s,target):
    with (target/name).open('x',encoding='utf8',newline='\n') as f:f.write(s.strip()+'\n')
def keep(name,obj,target):
    put_text(name,json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False,default=native),target)
def pformat(n):
    return f'{n:,}'


# 在长段落和同一表头内重复出现的数字，改用指向单个统计量的短标题。
def labelset(line,seq,start=1):
    RINTRO.update({f'{line}.{j}':v for j,v in enumerate(seq,start)})
labelset(76,['自称对他称 · 改答率','自称对他称 · 准确率差 pp','准确率差 · 区间下限','准确率差 · 区间上限'])
labelset(116,['A6000 · M5 并发上限','A6000 · M5 一致率','A6000 · M6 并发上限','A6000 · M6 一致率','L20 · M6 同配置一致率'])
labelset(118,['任务与划分组合','默认中档笔记数','全量交叉格','主分析交叉格','归档可比值数','最大绝对误差'])
labelset(128,['全量实例','中档笔记','成功与 NLL 各自全量格数','配对主实例','配对主分析格数'])
labelset(175,['ALF · M1 的中档 HR','初案 HR 目标下界','初案 HR 目标上界','ALF Full · M3','ALF Full · M5','初案 Full 关注线'])
labelset(218,['LME 长历史 · 块数','Oracle 开发 · 单块','Oracle 开发 · 双块','Oracle 测试 · 单块','Oracle 测试 · 双块','Oracle 总块数','先导各版评价数','LME 长历史 Full · 截断运行','LME 长历史 Full · 主分析截断运行','Oracle Full · 截断运行'])
labelset(319,['自写笔记 · 列内名次均值','M1 与 M2 互换 · 标准化 NLL 增量','M3 与 M4 互换 · 标准化 NLL 增量'])
labelset(529,['ALF · C19 保留格数','ALF · 局级截距单侧 p','ALF · 解析中止格数','ALF 排除解析中止 · OR','ALF 排除解析中止 · OR 下限','ALF 排除解析中止 · OR 上限','ALF 排除解析中止 · 单侧 p','ALF 去掉读者 M4 · 单侧 p'])
labelset(530,['MSQ · 训练题主效应双侧 p','MSQ · 训练来源与自读交互 logit','MSQ · 交互双侧 p'])
labelset(753,['MSQ 题数','M1 自读 · 精确匹配','M1 无笔记 · 精确匹配','M1 自读减无笔记 pp','M1 配对差 · 重抽下限','M1 配对差 · 重抽上限','M1 配对差 · McNemar 双侧 p'])
labelset(775,['中档默认原文 · 主分析篇数','中档默认主样本 · fact_hits 合计','中档默认主样本 · n_claims 合计'])
labelset(1175,['受控笔记 · 有向边','受控笔记 · 空白词数','对角减其他格 · 未调整 pp','受控措辞 · 调整差 pp','图级 95% 下限','图级 95% 上限','调整差 · 双侧 p','等效区间水平','图级 90% 下限','图级 90% 上限','等效界 pp','等效检验 p','去掉同家族异模型 · 调整差 pp','去掉同家族异模型 · 双侧 p'])
labelset(1177,['会议图数','物流图数','每图起点数','分段逻辑格','单读者去重提示数','不同读者提示组合数','复用格数','全部组合终点数'])
for n,ctx in [(1226,'缺边减显式'),(1246,'5 词减 50 词'),(1288,'连续更新减重写'),(1317,'自称减他称')]:
    labelset(n,[ctx+' · '+key for key in ('平均准确率差 pp','准确率差下限','准确率差上限','准确率差双侧 p','自读交互 pp','交互下限','交互上限','交互双侧 p','交互 Holm p')])
labelset(1276,['最长档 · 掩码命中','最长档 · 掩码分母','记法留出 · 可提取','记法留出 · 未见','记法留出 · 平分并列','记法留出 · 作者等权'])
labelset(1307,['末次与首次更新 · 作者相似度交互','作者相似度交互下限','作者相似度交互上限','作者相似度交互 p'])
labelset(1542,['MSQ 全量自读差 pp','全量下限','全量上限','去关联自读差 pp','去关联下限','去关联上限'])
labelset(1572,['链式记法数','整链减逐边 pp','整链减逐边下限','整链减逐边上限','定空格版空白词数'])
labelset(1585,['记法估频 · 全员可提取图差 pp','记法估频 · 标准表格补缺差 pp','记法估频 · 排除同款差 pp'])
labelset(1718,['主检验 Holm p 最大绝对偏差','ALF 轨迹项 p 最大绝对偏差','交叉效应 p 最大绝对偏差'],12)
labelset(1019,['MSQ · focused_2slot 增益下限 pp'],5)
labelset(1642,['单字符箭头 · 紧凑减相邻 pp'],10)

