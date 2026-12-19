"""对账文件、索引共用的结构化明细与显示工具。所有对账栏可独立导出。"""
from auditlib import *
from matchrows import *
from story import story
from verifyloc import *
from parse import tag
from collections import OrderedDict
import html
STAGE=os.environ.get('RECONCILE_REPORT','报表')
assert Path(STAGE).name==STAGE and STAGE not in ('.','..','')
TARGET=CALC/STAGE
LINK=str(TARGET.relative_to(DOC))
BATCH=str(CALC.relative_to(OUT))
TITLES={int(k):v for k,v in get('scope','titles').items()}
TITLES[0]='记录导语、通用规模与阅读说明'
SOURCE_HEAD=sha(REC)
STORY_HEAD=sha(STORY)
CODE='''\u0060\u0060\u0060bash
duizhang() {
  /home/user/.venvs/machine-idiolects/bin/python -B \\
    "/path/to/project/final_prep_2026-12-14/recompute_output/recompute.py" "$@"
}
duizhang report --jobs 3
\u0060\u0060\u0060'''
ALIAS=[
('I/','idiolects/'),('i/','idiolects/idiolects/'),('a/','idiolects/analysis/'),('s/','idiolects/scripts/'),
('m/','idiolects/manuscript/'),('v/','idiolects/dialects_v2/'),('R/','idiolects/results/'),
('D/','idiolects/results/diagnostics/'),('V/','idiolects/results/dialects_v2/'),('P/','idiolects/results/paper/'),
('A/','archives/'),('o/','final_prep_2026-12-14/recompute_output/'),('S!',str(SV.relative_to(ROOT))+'!'),
('本轮复算键','final_prep_2026-12-14/recompute_output/'+BATCH+'/')]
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
    return '正文' if q['rid'] in BODY else '附录'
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
    if a.get('loc')=='B10.01':a['cause']='字面断言' if a['status']=='不一致' else '通过'
    if a['mode']=='missing' and not a['evidence']:
        m=Path(a['raw_file']).stem.split('_')[1]
        k='run_e15_prep' if m in ('X2','X3') else 'tier2_common'
        a['evidence']=f'additional.json::E0.{k}.prompts（仅分母）'
    a['uid']=uid(a);a['section']=section(a);a['basis']=detail(a)
    a['item']=result_label(a)
    a['command']=route_text(a)
    return a
def gather():
    raw=REC.read_text()
    x,_,gaps,titles=parse(raw)
    assert sha(raw.encode())==SOURCE_HEAD==get('scope','sha256')
    assert STORY_HEAD==get('scope','story')
    assert len(x)==get('scope','tokens') and len(titles)==get('scope','groups')
    lines=raw.splitlines()
    data=[augment(q,s,lines) for q,s in zip(resolve(x),x,strict=True)]
    bs=[augment(q) for q in story()]
    allrows=[v for v in bs if not v['aux']]+[v for v in bs if v['aux']]
    sets=[0]+sorted(BODY)+sorted(set(titles)-BODY)
    for i in sets:allrows.extend(q for q in data if q['rid']==i)
    assert len(allrows)==len({q['uid'] for q in allrows})==len(data)+len(bs)
    assert all(q['item'] and q['command'] and q['source'] and q['evidence'] and q['up'] and q['script'] for q in allrows)
    return allrows,x
def breakdown(items):
    summary=Counter(q['status'] for q in items)
    ok=summary['一致']; bad=summary['不一致'];na=summary['未复算']
    assert len(items)==ok+bad+na
    return dict(total=len(items),computed=ok+bad,matched=ok,different=bad,unverified=na)
def bycategory(items,name):
    return {c:breakdown([q for q in items if q[name]==c]) for c in dict.fromkeys(q[name] for q in items)}
def pack(items):
    actual=[q for q in items if q['section']!='旁证']
    rec=[q for q in items if q['section'] not in ('旁证','新故事')]
    return dict(story_sha256=STORY_HEAD,record_sha256=SOURCE_HEAD,total=breakdown(actual),
        record=breakdown(rec),sections=bycategory(items,'section'),origins=bycategory(actual,'basis'),
        reasons=bycategory(actual,'cause'),experiments={f'R{i:02}':breakdown([q for q in rec if q['rid']==i]) for i in range(len(TITLES))},
        main_and_story=breakdown([q for q in actual if q['section']!='附录']),
        different=[q['uid'] for q in actual if q['status']=='不一致'],
        unverified=[q['uid'] for q in actual if q['status']=='未复算'])
def tsv(path,rows):
    with path.open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f,delimiter='\t',lineterminator='\n')
        for r in rows:w.writerow(r)
def put_text(name,s):
    with (TARGET/name).open('x',encoding='utf8',newline='\n') as f:f.write(s.strip()+'\n')
def keep(name,obj):
    put_text(name,json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False,default=native))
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

