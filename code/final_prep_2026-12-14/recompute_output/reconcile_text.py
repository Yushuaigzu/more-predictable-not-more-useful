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
    txt=safe(q['item'])+'<br>**'+safe(q['shown'])+'**'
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
def export_numbers(allrows):
    def body():
        yield ['编号','计数范围','单元','单元名称','含义','稿面显示','未换算原值','原值来源','显示倍率','原值直舍','原始结果文件::键','生成或复核脚本::函数',
              '上游记录','复算命令','复算原值','复算显示','复算结果相对路径::键','判定','类型','备注','原文片段']
        for q in allrows:
            yield [q['uid'],q['section'],title(q),scope_label(q),q['item'],q['shown'],q['ref'],raw_type(q) or '保存值',q['scale'],q['expected'],
                q['source'],q['script'],q['up'],q['command'],q['calc'],q['recomputed'],q['evidence'],q['status'],q['cause'],note(q),q.get('near','')]
    tsv(TARGET/'数字对账.tsv',body())
def opening(allrows,p):
    a=p['total'];s=p['sections']
    raw=Counter(q['raw'] for q in allrows if q['section']!='旁证')
    outcome=counts_table([(k,s[k]) for k in ['新故事','正文','记录通用','附录']]+[('**主计数合计**',a),('旁证，另列',s['旁证'])])
    return f"""# 数字对账表

对照 [{STORY.name}](../{STORY.name})、[实验结果记录](实验结果记录.md) 和 [协调者裁定](协调者裁定_2026-12-14.md)。项目根目录为 {mono(ROOT)}。本表只核验数字及其直接支撑的表述。原稿和原始结果保持原样。

**共核对 {a['total']:,} 项，实际复算 {a['computed']:,} 项。一致 {a['matched']:,} 项，不一致 {a['different']:,} 项，未复算 {a['unverified']:,} 项。** 报告先给可直接用于定稿的判断，再给逐项证据。复拟合差异和原稿误写分别标注。

[新故事](#story) · [非实验数字](#text-only) · [正文与附录导航](#records) · [不一致清单](#issues) · [代码数据索引](代码数据索引.md) · [可筛选明细]({LINK}/数字对账.tsv) · [机器可读明细]({LINK}/逐项数字.jsonl)

{outcome}

### 定稿时优先处理

1. **摘要的逐读者说法需要改。** 六列中仅 M5 给自己的笔记最低 NLL。M1–M6 的自写名次为 2、4、3、6、1、2。控制作者、读者和同家族后，合并自读差为 −0.159 SD。六个读者的自写值都低于加性预测。全自读按标准化 NLL 在 720 种一一指派中唯一第一。未标准化合并排名第 7。按任务，ALF、MSQ、LME 分别第 1、50、1。见 B08–B10、R06 与 R00.L74。
2. **成功率结论要保留检验边界。** 预设正向检验通过 0/3，成功率的全自读排名为 483–487/720。三项历史交接任务中只有 LME 通过 ±2 pp 等效检验。受控图自读差为 +0.67 pp，TOST p 为 {mono(get('graphs/test-d/score','arms.explicit.effect.tost'))}，通过等效检验。ALF 和 MSQ 不能宣称等效。按 D3 使用“测试前内部锁定的预设检验”。见 B11–B19。
3. **归属声明的平均准确率有很小的净差。** 从“他写”到“自写”，4,104/34,560 个组合终点改答。平均准确率差为 −0.04 pp，95% 区间 [−0.42, +0.34]。可以写“未见明确的平均准确率变化”。见 B20–B21。
4. **顺序实验写为 36.1% → 69.2%，增加 33.1 pp。** 起点为 2,082/5,760，直接保留一位。摘要写 33 pp 按整数成立。受控措辞实验与顺序实验的样本和读法不同，按 D7 删除倍数判断。见 B25–B29。
5. **自由写作报告点估计和方向。** 50 词上限下的自读系数为 +2.71 pp。13 对跨家族组合中，12 对由同一作者在两个方向胜出。此项为事后分解。它不能识别“强读者从好笔记获益更多”的机制。见 B22–B24、R35–R36。

### 计数与判定

- 新故事按 B01–B29 的不同实证读数计数。英文、中文和同一统计量的复述合并。点估计、区间端点、并列名次两端和分子分母分别记。另含“每位读者”与“准确率不变”两项能精确检验的隐含数值。B29 是协议比较，不构造倍数。B30–B32 的年份、字数和结构编号另表，不混入实证合计。
- 记录逐个保留带来源的数值位置，包括实验总表与分表的重复展示。全表 {p['record']['total']:,} 个位置，12 个正文单元和 36 个附录单元均覆盖。原记录导语、分层总数和通用说明单列 R00。R 编号取记录编号，按裁定第三节区分正文实验，正文实验内部的附录诊断也核对。另列的 {s['旁证']['total']} 项用来检验定性叙述，已经能在记录中找到相应证据，不再次计入主计数。合计代表核对工作量，不能解释成独立统计检验数。
- 范围到记录的“未收录实验”之前。模型编号、表号、批次号、提示名、显卡名和来源标签中的索引只用于定位。没有重做语言模型生成、神经网络训练、裁判打分或远程推理。分类统计、分层重抽、数值回归、R 混合模型、符号环境回放和词表长度核对均在本机执行。
- 比例与百分点按原字段单位处理。标注 ×100 的行只在显示前乘一次 100。以保存的十进制读数或可还原的精确计数为起点，按稿面小数位作 {mono('ROUND_HALF_UP')}，负数中点向远离零的方向取。p 上界按严格不等式检查。数字表中“按原值直舍”与“复算显示”均保留稿面精度。B21 把“不变”解释为精确零，实际净差展示两位。ALF、MSQ、LME 分别代表 ALFWorld、MuSiQue-Ans、LongMemEval-Oracle。pp 代表百分点。
- 已保存全值时分别比较原值和复算值，并要求显示一致。普通复算采用 {mono('abs_tol=1e-10, rel_tol=1e-10')}，两边非零且较小绝对值低于 10⁻⁸ 的同号数改用相对 10⁻⁷ 和绝对 10⁻³⁰。拟合行一般允许绝对差 10⁻⁴ 且显示不能变。离散命中、召回率和留任务拟合使用严格比较。拟合容差内且显示一致的有 {p['reasons']['拟合容差']['matched']} 项。区间和宏 F1 共用同一批预测时，某一处差异可能带动多处读数。
- 原始资料的精度有上限。{raw['重建']} 项显示“从输入重建”，表示历史表未给出未舍入值，列示从原始观测或对应统计输入重建的数。另有 {raw['原表有限位']} 项原表只留显示精度，复算栏给出本机未舍入结果。{raw['候选口径']} 项仅可用其他统计口径还原旧表的整数。按分母还原的 {raw['按分母还原']} 项使用能唯一确定的整数命中。没有补造旧环境的尾数。推导项给出可重算的操作数或键。回执比率一致只确认分子分母的除法，不能替代逐条输出。
- 原始结果以 D8 为准。按 D9 以原环境复算为准，核对 {mono('V/refit.json')} 与 {mono('A/acl02-v2-refit-20261212/server-refit.json')} 的 SHA-256 相同。本机末位差异单列，未据此改写原结果。D10 指定的 T12 保留双侧 p。

### 定位与复跑

{alias_md()}

路径相对项目根目录，区分大小写。{mono('!')} 左侧是压缩包，右侧是成员。{mono('::')} 后接键、入口、列名或行号。JSON 点号分层、数组从 0 起，L 行号从 1 起，CSV 含表头。花括号表示列举，星号表示同目录内匹配，{mono('{task}')} 为三个任务。逗号可并列同一文件的入口。箭头指向追溯的更早输入，Σ、len、×、÷ 和 exp 标明二次运算。脚本路径前缀 o/ 表示本次复算代码。历史采集脚本仅用于定位，实际执行限于命令列列出的本地统计阶段。

在 Bash 中定义以下函数。最后一行可在全新子目录生成全套统计文件和两份报告副本。单行复核可将最后一行替换为表内命令，同组无需重复跑。默认不覆盖已有目录。{mono('duizhang all')} 只做全套数值复算，{mono('duizhang report')} 还会做路径核验、导出和舍入检查。运行依赖和每个分组的输出见[代码数据索引](代码数据索引.md#run)。

{CODE}

以 {mono('R02.L132.7')} 为例，表示《实验结果记录》中 R02 单元、第 132 行第 7 个带来源数值。B 编号对齐《实验清单_独立盘点》第三节，点后为该主张的子项。展示的是来源文件中的原单位。复算栏先给未按稿面格式收窄的值，再给显示值和本轮文件键。未复算时的键只指向旁证。每项展开路径见[数字文件映射]({LINK}/数字文件.tsv)。

| 核验版本 | SHA-256 |
| --- | --- |
| 新故事 | {mono(STORY_HEAD)} |
| 实验结果记录 | {mono(SOURCE_HEAD)} |
| 协调者裁定 | {mono(sha(DOC/'协调者裁定_2026-12-14.md'))} |"""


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
    order=[0]+sorted(BODY)+sorted(set(TITLES)-BODY-{0})
    rows=[]
    for j in order:
        name=f'R{j:02}'
        pos='通用' if j==0 else '正文' if j in BODY else '附录'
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
    bad=[q for q in allrows if q['status']=='不一致' and q['section']!='旁证']
    aux=[q for q in allrows if q['status']=='不一致' and q['section']=='旁证']
    unknown=[q for q in allrows if q['status']=='未复算']
    st=[x for x in bad if x['loc'].startswith('B')]
    count=p['total']
    assert len(bad)==count['different'] and len(unknown)==count['unverified']
    h=('编号','含义','稿面','原单位原值 → 直舍','原单位复算 → 显示','差异','定稿处置')
    groups=[('<a id="issues"></a>\n## 不一致清单'),
        f"主计数共 {len(bad)} 项，其中新故事 {len(st)} 项，记录 {len(bad)-len(st)} 项。“原值 → 直舍”和“复算 → 显示”的百分数及百分点换算同明细。复算值有差也可能显示相同。拟合末位变化不自动构成原稿误写。",
        '### 新故事的数字或精确断言',
        mdtable(h,[issue(q) for q in st]),
        'B10 的 6 与 B21 的 0 来自文字的严格含义。B25 的 36.2% 则是直接写出的百分数。B27 的 33 pp 在整数精度成立，按 D6 统一到一位时写 +33.1 pp。B24 的因果解释与 B29 的跨协议倍数缺少对应检验。另按 D3 统一内部锁定措辞，按 D13 删除整段最大似然的保证。以上文字问题没有新增实证读数。',
        '### 实验结果记录的全部差异',
        mdtable(h,[issue(q) for q in sorted([x for x in bad if x not in st],key=idsort)]),
        '### 如何区分历史舍入、复算与版本差异',
        f"""- **R02 的前缀长度。** ALF 逐题平均 466.5，按要求为 467。MSQ 若只计原始三栏内容，可得到 360.135，按总体计算的 SD 为 167.79429899433413。按样本计算的 SD 为 168.0044359570697。两者均显示 168。当前 {mono('i/experiments/cells.py::E1')} 用 {mono('render_prefix')} 并计入标签，均值和总体 SD 显示 376 ± 172。LME 的样本 SD 为 2411.860577362979，可还原旧表 2,412，当前总体 SD 显示 2,408。缺少历史未舍入尾数，不能从旧 CSV 单独判定其实际算法。
- **R04 的分类输入顺序。** {mono('s/advance_tier2_stages.py::L313-L324')} 指向历史评分入口。用它按归档顺序复算，{mono('R/E11/attribution_by_condition.json')} 的九个准确率和文件 SHA-256 均复现。总表 T20 的六类召回率可唯一还原为 718、679、769、817、937、931 次命中，合计 4,851/6,000，即 80.85%，直接保留一位为 80.9%。历史入口在本机重拟合共 4,848 次命中，M1、M2、M4 各少一篇。另按当前 {mono('i/experiments/analyses.py::E11')} 排序得到 4,849，六类命中为 719、678、768、817、937、930，MSQ 的 P1 为 420/900，历史入口为 421/900。主计数使用历史执行入口，排序敏感性仅作旁证。
- **R05 的留任务识别。** 冻结与本机的命中数分别为开头 ALF 645 与 644、开头 LME 510 与 512、中段 LME 343 与 342。其余九组命中数相同。当前拟合与 {mono('A/acl02-v2-replication-20261212/E1.json')} 对应项相符。准确率、区间、宏 F1 和重复表位均逐项列出。此处的三组命中差影响多行，未改变中段三任务均高于机会水平的判断。仅有旧混淆矩阵时，可还原点估计和宏 F1，无法从汇总矩阵单独重建按实例聚类的历史区间。
- **R10、R13、R16 的本机拟合。** R10 交叉效应和敏感性检验、R13 预算交互、R16 事实敏感性中的五处显示有差。按 D9 优先用冻结环境的值。V1 的 T09、T12、T13、T14、T15 共 49 个输出单元，服务器复算与历史表一致 49 个，本机一致 47 个。T13 两个交互 p 的三位显示有别。计数单位是表格单元，和这里拆开的数字位置不同。
- **R22 和 R39 的半单位。** R22 保留 2,000 次抽样与线性插值，两个相邻整数差为 −51、−49，分母 1,800，精确下界为 −109/40 pp。R39 逐项比较 867 与 717 个正确终点，差为 150/960。原脚本浮点结果都能复现。按 D8 对存档十进制值直舍分别是 −2.72 与 +15.62，按精确运算是 −2.73 与 +15.63。本表将此两项列作数值边界差，保留原文件的全部有效位供作者裁定。见 {mono('boundaries.json::{e19,order}')}。""",
        '### 定性旁证中的重复差异',
        '这些数字在原稿中未作为识别率明写，已经纳入 R05 的记录计数。下表只保留 B 编号到原命题的联系。',
        mdtable(h,[issue(q) for q in aux]),
        '### 仍不能独立复算的项目',
        mdtable(('编号','稿面值','留存凭据','缺口'),[[q['uid'],safe(q['shown']),block(q['source']),safe(q['note'])] for q in sorted(unknown,key=idsort)]),
        'P1、P2、X1、X2、X3 的复测只存临时比较结果。M5、M6 的原始初测缓存可以复核初测速率，未保留串行重测的两套逐项输出。七个命中数的分母和回执除法另行核算。R28、R44 两处复用同一条恢复结论，M5 与 M6 的 45 和 56 个完整块均未发现差异。2,471 与 373 条未成块输出缺中断时的原始缓存，不能把整块的零差异扩展到全部保留项。']
    return '\n\n'.join(groups)
def render_numbers(allrows,p):
    bs=[q for q in allrows if q['loc'].startswith('B')]
    parts=[opening(allrows,p),story_guide(bs),nav(p)]
    for name,rids in [('通用数字',[0]),('正文实验',sorted(BODY)),('附录实验',sorted(set(TITLES)-BODY-{0}))]:
        parts.append('## '+name)
        for i in rids:
            subset=[q for q in allrows if q['rid']==i]
            parts.append(guide(subset,p))
    parts.append(issues(allrows,p))
    return '\n\n'.join(parts)

