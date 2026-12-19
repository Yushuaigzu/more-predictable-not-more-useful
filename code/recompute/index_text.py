"""按实验编排可交付文件和复算说明。"""
from makebook import *
from materials_index import Catalog,B_TO_R,NOTE,xname
from stages import groups,ARTIFACT,needs
import importlib.metadata as meta
STEPS={
 'parse':'拆分记录中的数值、单位、同格多值与来源标签。',
 'power':'按对应 R 版本的算法及随机种子重跑功效表。19 个非空点各 500 次。LME-10 三个退化点按原脚本保留空值。',
 'mixed':'逐行核对 E4、E7 的设计矩阵，重跑 V1 多组混合模型、额外敏感性与补充包 R 计算。',
 'environment':'只读核对缓存与回执，重放 100 局 ALF 动作，复测 100 道 MSQ 检索，重算解析率。',
 'graphs':'从图、投票、笔记及逐段回答重建先导、正式 D 批、记法和顺序实验。',
 'authors':'重建留任务识别和排序版字符逻辑回归，核验 ModernBERT 语料指纹及冻结混淆矩阵。',
 'history':'按任务、实例、作者、读者对齐成功与 NLL。重算排名、对角差、重复链、跨任务迁移和对照。',
 'sample':'重建交接样本、切点、字数、开发与测试拆分、来源筛选和补样。',
 'diags':'复算失败分解、新旧版本差分、内容门槛、共线性与中介分析。',
 'lengths':'用本地分词文件核对计分跨度、替代归一、LME 分块和顺序实验中完整提示的词元等长性。',
 'interventions':'重放 MSQ 保留题干预及 E19 四个批次的选择、条件评分和区间。只用冻结回答。',
 'cells_local':'从逐条记录重建 V1 的表格，截取形成展示单元之前的精度，并另核分类与风格特征。',
 'repeat':'重核 E11 的 MSQ 改写逐折命中，并与 12 月 12 日独立复跑的 E1 逐项比对。',
 'paper':'运行补充包检查、分类统计及回答回放，重新抽取 107 组数组并独立重放论文分析。',
 'extras':'补计投票、预算、图边、预检、模板和提示审查所需的设计量。',
 'calibration':'重建各版开发先导、保留率及成对区间。与功效阶段分开保存。',
 'cross':'从设计、读数和逐例结果推导故事数字，核对字数、书目年、指派、代数分解及改答方向。',
 'extra_data':'重建复测提示列表，按题对照 MSQ 受控笔记，复核面板和改写分母。',
 'more_history':'再算来源提示配对、R2 及 LME 历史版本、旧矩阵距离和先导口径。',
 'more_graphs':'重建恢复计数、重复提示、互换恒等式及分读者分布。核查复算版本差异。',
 'scope':'检查记录总表、章节和正文裁定是否相符，保存输入版本指纹。',
 'boundaries':'在原浮点程序之外重建计数、精确分位和十进制舍入边界，另核章节序号。',
 'integrity':'只读计算代码、配置、记录、压缩包和归档成员的 SHA-256，复核归档自带清单。',
 'legacy_order':'在临时副本重放 E10 历史评分入口的字符统计，捕获合并与分任务混淆矩阵。'}
STEPS.update(nine='复核历史九项。现稿按请求键、时间窗和双份文本重算辅助模型的 1,000 对回答。',
             caches='以只读方式复算四批 48 个上游缓存库的逐臂计数。',
             review_run='执行 16 项审查，复核 13 份原件版本、定向结果及抽样。',
             bindings='逐项核对 124 个位置的语境和换算。对照 22 处原环境与本机重拟合，单列原表精度。')
assert set(STEPS)==set(groups)
def version_data():
    def ver(k):
        try:return meta.version(k)
        except meta.PackageNotFoundError:return '未检出'
    return dict(python=sys.version.split()[0],packages={k:ver(k) for k in ('numpy','pandas','scipy','scikit-learn','statsmodels','transformers','tokenizers','mistral-common','textworld','alfworld','PyYAML')},
                r=read(CALC/'混合/refit.json')['runtime'])
def tab(keys,rows):
    return mdtable(keys,rows)
def intro(c,p,versions):
    running=versions['python']
    return '\n\n'.join(['# 代码数据索引 · '+p['version'],
        '本次录入 '+pformat(p['total']['total'])+' 个主计数数字。按编号查[数字明细](数字对账表.md)、[数字与文件对应关系](数字文件.tsv)及[实验文件表](实验文件.tsv)。',
        'N 编号只在本版本本批次内有效。旧 F 编号沿用[原 F 表](../../../../audit/数字索引/原F到拟发布.tsv)。71 个历史项只保留散列，F3450 旧稿缺版。旧稿分层按 12/36 核，现行 D16 分层按 18/30 核。归档成员和现行同名文件分别校验。',
        '在 code 根目录运行。软件版本为 Python '+running+'。R 的本轮运行记录见[重拟合原始输出](../../混合/refit.json)。详细版本列在完整性检查 JSON。解释器与系统库由本机提供，模型权重不在包内。',
        COMMAND,
        '以 project/ 为相对根，'+mono('@/')+' 指原核验包逻辑根。静态文件查[实物路径](../../../../baseline/实物路径.tsv)，runs/ 对应数据根下的acceptance/。编号、绝对外部路径的旧记录和包内实物分别核对。',alias_md(),
        '[实验目录](#experiments) · [文件指纹](#hashes) · [批次清单](SHA256SUMS)',
        '## 复算分组及自动依赖',stage_table()])
def guide_table(c):
    body=ORIGINAL_BODY if c.version=='旧口径' else BODY
    nav=[]
    for unit,items in c.byname.items():
        if unit=='B':name='故事与旁证';place='故事'
        else:
            rid=int(unit[1:])
            name=TITLES[rid]
            place='通用' if rid==0 else '正文' if rid in body else '附录'
        nav.append([f'[{unit}](#{unit})',place,safe(name),len(items),len(c.use[unit])])
    assert sum(v[-2] for v in nav)==len(c.items)
    return '\n\n'.join(['<a id="experiments"></a>\n## 实验目录',
        '每项列出配置或设计锁、提示、脚本、上游输入、结果依据和本次输出。分析单元沿用其实际采集单元的提示。跨单元数字另计入 R00，精确的关联单元见数字对账 TSV。',
        tab(('单元','分层','题名','数字位置含旁证','关联路径数'),nav)])
def stage_table():
    body=[]
    for name in groups:
        output='、'.join(mono(x+('/' if x in ('graphs','interventions','九项') else '.json')) for x in ARTIFACT[name].split())
        body.append([mono('duizhang '+name),mono('o/'+name+'.py'),STEPS[name],output,'、'.join(needs.get(name,[])) or '—'])
    body.append([mono('duizhang report'),mono('o/report.py'),'全套复算、证据回读、来源与显示核验、导出两表及清单。',mono('报表/'),'全部阶段'])
    return tab(('命令','本次脚本','工作内容','主要输出','自动依赖'),body)


def single(c,unit):
    data=c.byname[unit]
    if unit=='B':
        name='新故事的直接证据'
        text='正文中的数字按命题合并英中重复。识别率、配对数和等长条件等旁证单列，跨协议倍数判断见 B29。'
        back='story'
    else:
        i=int(unit[1:])
        name=TITLES[i]
        text='多单元共用位置，关联单位见数字对账 TSV。' if c.version=='现稿' and i==0 else NOTE[i]
        back=unit
    parts=[]
    prefix=f'<a id="{unit}"></a>\n### {unit}　{name}'
    cmd=' '.join(sorted({k for v in data for k in v['group'].split()}))
    legend='同一文件可兼作上游和另一项结果。' if unit=='R00' else ''
    parts.extend([prefix,text+legend+f' [逐行核对](数字对账表.md#{back}) · [返回目录](#experiments)',
        '本组统计入口为 '+mono('duizhang '+cmd)+'。'])
    order=['脚本','配置','提示','原始输入','结果及依据','复算脚本','复算值']
    rows=[[kind,c.display(unit,kind)] for kind in order]
    parts.append(tab(('用途','路径和文件编号'),rows))
    return '\n\n'.join(parts)
def hashes(c):
    names=sorted(c.labels)
    lines=['<a id="hashes"></a>\n## 文件编号与完整 SHA-256',
           f'下表列出 {len(names):,} 个直接关联或共用文件。未关联的交叉核对材料仍列于[完整清单](文件指纹.tsv)。每个编号都指向实际包内路径，含历史版 power.R 的离线副本。'
           '按实验复查可用[分组摘要](文件组校验.json)。从 code 运行 '+mono('/home/user/.venvs/machine-idiolects/bin/python -I -B recompute/checklist.py '+CALC.name)+'。',
           '[返回实验目录](#experiments)']
    for i in range(0,len(names),100):
        section=names[i:i+100]
        lines.append('### '+c.ids[section[0]]+'–'+c.ids[section[-1]])
        lines.append(tab(('编号','包内路径','字节','SHA-256'),
            [[c.ids[n],mono(identity(n)),pformat(c.src[n][0]),mono(c.src[n][1])] for n in section]))
    return '\n\n'.join(lines)
def render_index(c,p,versions):
    return '\n\n'.join([intro(c,p,versions),guide_table(c),*(single(c,k) for k in c.byname),hashes(c)])
