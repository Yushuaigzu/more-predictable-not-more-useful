"""生成中文数字明细。主表内保留两个来源的精度、显示规则与recompute_output键。"""
from makebook import *
H=('编号','数字含义与稿面值','原值及精度','按原值直舍','原始结果文件与键','生成或还原脚本及入口','直接上游','复算命令','复算值、显示值与输出键','结论','备注')
S_LABEL={'通过':'','有限位':'按原表可见位核对','拟合容差':'复拟合容差内','统计口径':'当前脚本与历史口径有别',
         '显示':'稿面与原值直舍有别','复拟合':'复拟合差异','复算':'复算差异','数值边界':'精确计数或插值恰在舍入中点','字面断言':'逐字解释与计算结果冲突','证据不足':'仅列能复核的旁证'}
TH=('分层','已核对','实际复算','一致','不一致','未复算')
def counts(p):return [pformat(p[k]) for k in ['total','computed','matched','different','unverified']]
def counts_table(groups):return mdtable(TH,[[k]+counts(v) for k,v in groups])
def note(q):
    v=q['note']
    add=S_LABEL[q['cause']]
    if add and add not in v:v=add+('。'+v if v else '')
    if not v and q['mode']=='derived':v='按所列输入推导'
    elif not v and q['mode']=='rounded':v='冻结表未保留更多小数'
    return v or '—'
def raw_type(q):
    mode=q['raw']
    if mode=='重建':return '从输入重建'
    if mode=='原表有限位':return '存档仅此精度'
    if mode=='候选口径':return '旧表整数的可行还原'
    return mode
def main_fields(q):
    ref=mono(q['ref'])
    if raw_type(q):ref+=' · '+safe(raw_type(q))
    if scale(q):ref+='<br>显示前 ×100'
    rep='—' if q['status']=='未复算' else mono(q['calc'])+' → '+safe(q['recomputed'])
    rep+='<br>'+mono(q['evidence'])
    result=q['status']
    if result!='一致':result='**'+result+'**'
    src=shortname(q['source'])
    txt=(safe(q['current_position']+' · '+q['unit_list'])+'<br>' if q['version']=='现稿' else '')+safe(q['item'])+'<br>**'+safe(q['shown'])+'**'
    if q['loc']=='B10.01':txt=safe(q['item'])+'<br>**每一位，即 6**'
    if q['loc']=='B21.01':txt=safe(q['item'])+'<br>**不变，即 0**'
    if q['loc']=='B08.01':txt=safe(q['item'])+'<br>**低 0.159**'
    return [q['uid'],txt,ref,safe(q['expected']),block(src),block(q['script']),block(q['up']),
            mono(q['command']),rep,result,safe(note(q))]
def main_table(group):
    # 控制单表长度，长表每 65 项重复表头。
    rows=[]
    for k in range(0,len(group),65):
        rows.append(mdtable(H,[main_fields(q) for q in group[k:k+65]]))
    return '\n\n'.join(rows)
def export_numbers(allrows,target):
    def body():
        yield ['编号','计数范围','单元','单元名称','含义','稿面显示','未换算原值','原值来源','显示倍率','原值直舍','原始结果文件::键','生成或复核脚本::函数',
              '上游记录','复算命令','复算原值','复算显示','复算结果相对路径::键','判定','类型','备注','原文片段','版本','现稿位置','关联单元','与原表关系','关联原编号','旧判定_仅历史','原F编号与用途','增补依据','稿内原键','区域']
        for q in allrows:
            yield [q['uid'],q['section'],title(q),scope_label(q),q['item'],q['shown'],q['ref'],raw_type(q) or '保存值',q['scale'],q['expected'],
                q['source'],q['script'],q['up'],q['command'],q['calc'],q['recomputed'],q['evidence'],q['status'],q['cause'],note(q),q.get('near',''),
                q['version'],q['current_position'],q['unit_list'],q['relation'],q['old_uid'],q['prior_status'],
                ' | '.join(k+' '+v for k,v in q['original_F'].items()),q.get('fresh_keys',''),
                q['raw_file']+'::'+q['raw_key'] if 'raw_file' in q else q['source'],q.get('area','')]
    tsv(target/'数字对账.tsv',body())
def opening(allrows,p):
    legacy=p['version']=='旧口径'
    summary=[(k,v) for k,v in p['sections'].items() if k!='旁证']
    summary.append(('**主计数合计**',p['total']))
    if legacy:summary.append(('旁证，另列',p['sections']['旁证']))
    if legacy:
        basis='5,249 个原记录位置与 38 个故事数字合计 5,287 项。另列 24 个旁证数字和 16 个编辑位置。分层保留交付时正文 12 项、附录 36 项。F3450 旧稿完整字节缺失，位置、语境与签名来自当时保存的定位快照和逐项明细。'
    else:
        basis='按 D16 区分正文 18 项与附录 30 项。5,320 处来自记录前段，40 处来自后置两张合表，未收录区不计。跨单元共用的位置仅计一次，按 R00 列出，关联单元均见 TSV。124 处增补与变更通过稿面、来源键与本次重算三方核对。'
    return '\n\n'.join(['# 数字对账表 · '+p['version'],basis,
        '对应记录 SHA-256 为 '+mono(p['record_sha256'])+'。'+p['record_basis']+'。故事版本 SHA-256 为 '+mono(p['story_sha256'])+'。',
        counts_table(summary),
        ('历史批次的恢复快照与 M5、M6 串行缓存补足 4 处。R01 的 P1、P2、X1、X2、X3 原始回答缺失，旧回执无法独立复算。'
         if legacy else 'R01 五个辅助模型使用新批的[两轮逐对证据](../../九项/重测逐对.tsv)。[原环境逐项表](../../原环境逐项.tsv)保留 22 处两端拟合结果。原环境精确复现按原件存储精度核查，合计时计入一致。R22、R39 各一处按精确分数半入。'),
        '原值与本次未舍入值分栏。显示按原位数十进制半入。先核未舍入值，再核稿面，极小 p、有限位数、预先规定的拟合容差和不等式沿用冻结程序。增补表的换算细节见[增补逐项](../../增补逐项.tsv)，其中 L5·15 的连接号表示区间。',
        '[实验目录](#records) · [差异与缺口](#issues) · [来源索引](代码数据索引.md) · [完整数字表](数字对账.tsv) · [按编号查文件](数字文件.tsv) · [旧差异保留表](../旧差异逐条.tsv)',
        '命令从 code 根目录执行。定义下列函数后可单独运行明细中的分组命令，默认使用新的批次目录。',
        COMMAND,'路径从 project/ 起算。'+mono('@/')+' 表示原核验包逻辑根。压缩包成员以 ! 分隔。查[文件指纹](文件指纹.tsv)和[实物路径](../../../../baseline/实物路径.tsv)，runs/ 对应数据根下的acceptance/。',alias_md()])
def story_guide(bs):
    groups=defaultdict(list)
    for q in bs:groups[q['loc'][:3]].append(q)
    alt=[
        ('B06–B07','六选一机会率与识别对照','稿面只有“高于机会水平”的表述。三任务中段识别率均高于 1/6，完整的区间及拟合差见 R05。'),
        ('B10','列内排名与全局指派','每位读者都把 M5 排第一。全局分配只允许每位作者被使用一次，最优指派的意义不同。'),
        ('B14','跨家族复现','按配对方向有 26 个格。熟悉度预测熟悉度的斜率为正，预测任务成功的区间含零。'),
        ('B17','等长的单位','显式措辞每份含 12 条边，每条 5 个空白词。可改变分隔符。顺序实验另按完整提示的词元数核查。'),
        ('B23–B24','互换及机制','核验 2,422 张矩阵，调整差与互换加权和最大绝对误差约 1.21×10⁻¹⁵。没有独立的能力与笔记质量交互检验。见 more_graphs.json::swap。'),
        ('B27–B28','等长重排','随机、对齐、相邻三种逐边布局逐组等长。紧凑整链另列。六位读者的均值都提高，未主张每一道题都改善。'),
        ('B29','“超过一个数量级”','顺序实验有 160 张图，直接三跳作答。受控批有 240 张新图，采用拆步组合。两项点估计可以各自复核，不能据此核定跨协议倍数。按 D7 删除。')]
    y=get('cross','year')
    names={'pickering2013integrated':'Pickering 与 Garrod','clark2013whatever':'Clark','keller2007pianists':'Keller 等',
            'knoblich2001predicting':'Knoblich 与 Flach','tyemurray2013reading':'Tye-Murray 等'}
    l=get('boundaries','layout')
    assert l['english']==l['chinese']==list(range(1,10)) and l['hops']==3 and get('cross','paragraphs')==9
    assert l['findings']==l['contributions']==list(range(1,5)) and l['cautions']==list(range(1,6))
    assert set(groups)=={f'B{i:02}' for i in range(1,29)}
    story_ref=mono(STORY.name)
    textrows=[['B30.01','英文摘要约 250 词',mono(STORY.name+'::L17,L19'),mono('o/cross.py::paperproof'),mono('duizhang cross'),f"{get('cross','abstract_words')} 个空白分隔项，含独立符号。"+mono('cross.json::abstract_words'),'写作估数，按此切分多 10 项'],
        ['B30.02','200–250 词',mono(STORY.name+'::L19'),'无实验脚本','—','外部投稿规则未核验','原稿中的写作提醒，未据此推断 ACL 规则']]
    for i,(k,v) in enumerate(names.items(),1):
        year=int(re.search(r'\d{4}',k)[0])
        assert y[k]==year
        textrows.append([f'B31.{i:02}',v+' '+str(year),mono('02ACL_引用核对_2026-12-14.bib::'+k+'.year'),
            mono('o/cross.py::paperproof'),mono('duizhang cross'),str(y[k])+' · '+mono('cross.json::year.'+k),'本地书目年份相符，未外查文献结论'])
    textrows.append(['B32.01','一个预测器、两个系统、最大似然',mono(STORY.name+'::L34–L36'),'理论陈述','—','无实验观测量','按 D13，逐词贪心不能保证整段最优，生成和计分条件也不同'])
    fields=[('introduction','引言 1','引言标题'),('english','英文段落 1–9','逐段提取'),('chinese','中文段落 1–9','逐段提取'),
            ('findings','发现 1–4','四个标题'),('contributions','贡献 1–4','四项贡献'),('cautions','边界 1–5','写作提醒'),
            ('future_section','第 7 节','只核原稿中的拟定章节号，非终稿位置'),('hops','直接三跳','图的三层边，另见 R39')]
    for j,(k,name,msg) in enumerate(fields,2):
        ref='V/order/cases.json::[0].stages' if k=='hops' else STORY.name+'::引言及边界'
        textrows.append([f'B32.{j:02}',name,mono(ref),mono('o/boundaries.py::layout'),mono('duizhang boundaries'),safe(l[k])+' · '+mono('boundaries.json::layout.'+k),msg])
    return '\n\n'.join(['<a id="story"></a>\n## 新故事的逐项证据',
        '同一数字在两种语言中措辞相同时合并。段落号按草稿中的 ¶ 标记。区间以 95% 为主，等效检验的对应区间为 90%。',
        main_table([q for q in bs if not q['aux']]),'### 为定性叙述补做的核查',
        '以下补充数字用于说明原稿定性断言的依据。它们不增加主计数。识别率的三项差异也出现在 R05。',
        main_table([q for q in bs if q['aux']]),mdtable(('条目','核查主题','结论'),alt),
        '<a id="text-only"></a>\n### 文字、书目及结构中的数字',
        '以下为编辑核对。原始文本或书目字段同时充当输入。来源路径从项目根目录起算。章节、图号、文件名日期和排版范围不作为实验观测。',
        mdtable(('编号','稿面内容','本地输入与定位','核查脚本','命令','复核值或输出键','归类与限制'),textrows)])
def nav(p):
    active=ORIGINAL_BODY if p['version']=='旧口径' else BODY
    order=[0]+sorted(active)+sorted(set(TITLES)-active-{0})
    rows=[]
    for j in order:
        name=f'R{j:02}'
        pos='通用' if j==0 else '正文' if j in active else '附录'
        rows.append([f'[{name}](#{name})',pos,safe(TITLES[j]),*counts(p['experiments'][name])])
    return '<a id="records"></a>\n## 实验结果记录的核对范围\n\n'+mdtable(['单元','范围','名称',*TH[1:]],rows)
def guide(group,p):
    rid=group[0]['rid']
    label=f'R{rid:02}'
    s=p['experiments'][label]
    return f"""<a id="{label}"></a>
### {label}　{TITLES[rid]}

共 {s['total']} 项，一致 {s['matched']} 项，不一致 {s['different']} 项，未复算 {s['unverified']} 项。[实验路径和指纹](代码数据索引.md#{label}) · [返回目录](#records)

{main_table(group)}"""
def issue(q):
    location=q['uid']
    label=q['item'][:62]
    if q['loc']=='B10.01':label='“每位读者”都把自己排第一'
    if q['loc']=='B21.01':label='归属改变后“准确率不变”'
    chosen='保留冻结值，另报复拟合差异' if q['cause']=='复拟合' else {
        '显示':'按原值直舍','统计口径':'明确标签和 SD 定义','字面断言':'改写绝对表述','数值边界':'列明两种末位及依据'}.get(q['cause'],'对照来源')
    if q.get('version_id')=='247.2':chosen='旧表按召回率还原得 80.9%。历史入口重拟合为 80.8%'
    if q.get('version_id') in ['525.4','538.2','668.10','670.10','790.13']:chosen='D9 优先保留服务器值，必要时降低显示精度'
    return [location,safe(label),safe(q['shown']),mono(q['ref'])+' → '+safe(q['expected']),mono(q['calc'])+' → '+safe(q['recomputed']),q['cause'],chosen]
def issues(allrows,p):
    bad=[issue(q) for q in allrows if q['status']=='不一致' and q['section']!='旁证']
    gap=[[q['uid'],safe(q['item']),q['shown'],mono(q['source']),safe(q['note'])] for q in allrows if q['status']=='未复算']
    assert len(bad)==p['total']['different'] and len(gap)==p['total']['unverified']
    if not bad and not gap:
        return '<a id="issues"></a>\n## 不一致清单与未复算位置\n\n本口径全部通过。历史判定与去向见[旧差异逐条](../旧差异逐条.tsv)和[九项复核](../九项复核.tsv)。'
    return '\n\n'.join(['<a id="issues"></a>\n## 不一致清单与未复算位置',
        '仅列本口径主计数。所有 31 处交付版不一致的原始判定及现稿去向另见[保留表](../旧差异逐条.tsv)。',
        mdtable(('编号','含义','稿面','原值与直舍','复算与直舍','差异类别','判读依据'),bad),
        f'### 缺少成对响应原文的位置共 {len(gap)} 处',
        mdtable(('编号','含义','稿面','来源','限制'),gap)])
def render_numbers(allrows,p):
    pieces=[opening(allrows,p)]
    if p['version']=='旧口径':pieces.append(story_guide([q for q in allrows if q['section'] in ('新故事','旁证')]))
    pieces.append(nav(p))
    for rid in dict.fromkeys(q['rid'] for q in allrows if q['rid']>=0):
        pieces.append(guide([q for q in allrows if q['rid']==rid],p))
    pieces.append(issues(allrows,p))
    return '\n\n'.join(pieces)
