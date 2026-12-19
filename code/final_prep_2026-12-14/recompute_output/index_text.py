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
def version_data():
    def ver(k):
        try:return meta.version(k)
        except meta.PackageNotFoundError:return '未检出'
    return dict(python=sys.version.split()[0],packages={k:ver(k) for k in ('numpy','pandas','scipy','scikit-learn','statsmodels','transformers','tokenizers','mistral-common','textworld','alfworld','PyYAML')},
                r=read(CALC/'混合/refit.json')['runtime'])
def tab(keys,rows):
    return mdtable(keys,rows)
def intro(c,p,versions):
    r=calc('integrity')
    f=get('paper_checks')
    rep=get('more_graphs','replication')
    base_key=str(SV.relative_to(ROOT))
    assert c.src[base_key][1]==sha(SV)
    assert len(f['raw_arrays'])==107 and f['leaves']==3462
    assert get('scope','sha256')==sha(REC)==c.src[str(REC.relative_to(ROOT))][1]
    assert c.src[str(STORY.relative_to(ROOT))][1]==sha(STORY)
    folders={'pilot':'A 批','pilot_b':'B 批','pilot-c':'C 批','bridge':'拆步诊断','pilot-d':'D 先导','test-d':'D 正式','notation':'记法移植','order':'等长重排'}
    locked=tab(('采集批次','冻结文件','锁文件记录的提交','文件编号'),
        [[s,mono('V/'+b+'/lock.json'),mono(r['locks'][b]),c.ids[original('V/'+b+'/lock.json')]] for b,s in folders.items()])
    links=tab(('材料','用途'),[
        (f"[数字对账表](数字对账表.md)",'由论文数字定位原值、原始文件键、函数、复算命令、复算值与判定'),
        (f"[文件指纹.tsv]({LINK}/文件指纹.tsv)",f"共 {len(c.src):,} 项，含用于交叉核验的归档文件。每项保留完整路径、字节数、SHA-256 和使用范围。"),
        (f"[实验文件.tsv]({LINK}/实验文件.tsv)",'每项实验按脚本、配置、提示、上游、结果及本次复算拆行，组内路径已展开。'),
        (f"[数字文件.tsv]({LINK}/数字文件.tsv)",'每个位置对应的结果、代码、输入及复算文件编号，可与文件指纹表连接。'),
        (f"[逐项数字.jsonl]({LINK}/逐项数字.jsonl)",'每行一个数值位置，保留原始键、文内位置、精度来源、显示规则和完整数据路径。'),
        (f"[核对统计.json]({LINK}/核对统计.json)",'按来源、实验及差异类型统计，含不一致与未复算的全部编号。'),
        (f"[缓存与恢复证据.json]({LINK}/缓存与恢复证据.json)",'本地缓存行数、26 个归档的文件名核查及保留块与未成块记录的区别。'),
        (f"[完整性检查.json]({LINK}/完整性检查.json)",'输入定位、脚本入口、路径、单行命令、二次取值、舍入、导出文件及复跑一致性核查。'),
        (f"[文件组校验.json]({LINK}/文件组校验.json)",'精确到实验文件组的 SHA-256。对每项唯一的“文件 SHA-256、两个半角空格、路径”行排序，加 LF 后以 UTF-8 散列。')])
    versionstr='、'.join(k+' '+v for k,v in versions['packages'].items() if v!='未检出')
    return f"""# 代码数据索引

本索引按《实验结果记录》的 R01–R48 编排，并把新故事 B01–B29 映射回对应实验。R00 汇总导语与通用说明。路径以 {mono(ROOT)} 为起点。按文件编号在本页末尾或清单中查完整 SHA-256。**打包时先按实验和用途筛选，保留文件内容对应的 SHA-256 与运行时锁文件。**

[运行入口](#run) · [新故事对应关系](#claims) · [实验目录](#experiments) · [指纹附表](#hashes) · [投稿整理建议](#pack)

{links}

## 版本与来源

- 工作区 HEAD 为 {mono(r['head'])}。其中 {len(r['tracked_changes'])} 个已跟踪的论文脚本与该提交有内容差异，另有未跟踪材料。本表以实读字节为准。涉及的已跟踪脚本为 {'、'.join(mono(short(s)) for s in r['tracked_changes'])}。未改动这些文件。
- V1 服务器归档记录的代码提交为 {mono(r['v1'])}，计划提交为 {mono(r['prereg'])}。{mono(base_key)} 的 SHA-256 为 {mono(c.src[base_key][1])}。已在本地校验外层摘要与 {r['checks']['server_manifest']:,} 个清单成员。另有一个包内元数据文件。V2 批次自带校验和中，本次清单覆盖的 {r['checks']['v2_sums']} 项均相同。
- 与 V1 归档具有同名路径的入表文件中，{r['mirror']['same']} 项相同，{r['mirror']['different']} 项不同。差异在 {'、'.join(mono(xname(s)) for s in r['changed'])}。本机 LME 旧数据总计 3,180 段，归档 Oracle 为 371 段。正式分析使用 {mono('S!I/data/instances/longmemeval/{dev,test}.jsonl')}。{mono('I/data/instances/longmemeval/')} 仅用于核对历史版本。归档以只读方式使用，未运行部署脚本。
- {mono('V/refit.json')} 与 {mono('A/acl02-v2-refit-20261212/server-refit.json')} 同指纹。按 D9 原环境结果优先。原复算涉及 49 个表格单元，原环境与历史展示一致 {rep['server']['matched']} 个，本地一致 {rep['local']['matched']} 个。原值仅有限位的单元在数字对账表中有标识。
- 新故事文件 SHA-256 为 {mono(STORY_HEAD)}。实验结果记录 SHA-256 为 {mono(SOURCE_HEAD)}。并行修订过的行号只对这个版本有效。{mono('o/计算/locations.json')} 与 {mono('o/记录修订_1/locations.json')} 是两份只读定位快照，负责将旧行号映射到修订后的来源键、行内容和指标。复跑脚本会核对当前记录与各实验分层。新增加且未绑定的值会引起报错，避免误配旧行。

{locked}

### 路径约定

{alias_md()}

{mono('!')} 分隔包与成员。包成员 SHA-256 计算解压后的字节。{mono('::')} 连接文件与键、行号、函数或入口，数组从零起。{mono('{a,b}')} 枚举分支，{mono('{task}')} 为 alfworld、musique、longmemeval，星号只匹配一层。F 编号区间含两端。文件编号按实际路径排序，只在本版索引内有效。单元内“复算值”一栏的文件均相对 {mono('o/'+BATCH+'/')}。本机 ALF 环境的 100 个文件用绝对路径单列。

<a id="run"></a>
## 离线复算入口

下面的命令只做本地统计，写入 {mono('o/')} 内的新子目录。无需更改原代码的结果目录。{mono('report')} 包括完整统计与报告，{mono('all')} 只重跑统计。{mono('--name')} 可以指定一个尚不存在的子目录名。资源较紧时可用 {mono('--jobs 1')}。最终交付使用的统计批次为 {mono(BATCH)}。

{CODE}

本机使用 Python {versions['python']}，{versionstr}。R 入口为 {mono('/home/user/.local/share/machine-idiolects/r-env/bin/Rscript')}，本轮环境为 {'、'.join(a.strip() for a in versions['r'].splitlines())}。版本详情见 {mono('混合/refit.json')} 与 {mono('repeat.json')}。运行 R 的阶段在输出目录创建隔离副本并追加未格式化数值的输出，模型式和分组不改。所有新文件均位于本次复算目录及指定的两份交付文件中。

{mono('o/auditlib.py')} 设置离线变量、固定线程和临时路径，禁止 Python 联网与在输出目录外写文件。{mono('o/recompute.py')} 根据分组自动补齐前置依赖。只运行表中列出的本地入口。历史采集脚本及其提示用来追溯来源，未启动模型服务、GPU 任务、远程操作或裁判重打分。逻辑回归、混合模型和功效模拟均是本地 CPU 数值计算。分词只读取本地词表与配置。

### 分组、命令与输出

{stage_table()}

### 从索引反查实物

在项目根目录运行 {mono('/home/user/.venvs/machine-idiolects/bin/python -B final_prep_2026-12-14/recompute_output/checklist.py '+BATCH+'/'+STAGE+' R02 R04')} 可校验指定实验。省略尾部的实验号即核验全部关联材料及通用依赖。程序从文件清单中取路径和字节数，逐文件计算 SHA-256，再核对每个文件组。可直接读取压缩包成员，不解压到项目目录。

### 统计证据的强度

1. **逐条重建。** 历史交接从 {mono('S!R/E4/runs.jsonl')}、{mono('S!R/E4/summaries.jsonl')}、{mono('S!R/E12/xsur.jsonl')} 对齐主键。图实验从问题、逐作者笔记、原始答案、投票与路由重建。正式 D 批重放 {get('paper_checks','replay.test.answers'):,} 个逻辑回答。顺序实验核对 {get('order_length','comparisons'):,} 组等长提示，最大词元差 {get('order_length','token_gap_max')}。
2. **补充包交叉核验。** 比对 {len(f['raw_arrays'])} 组 {mono('P/Supplement.zip!outcomes.npz')} 数组。重新分析后，{f['leaves']:,} 个分析值及标签与 {mono('P/analysis.json')} 和包内 {mono('expected.json')} 对应。独立交叉核验 {f['checks']['compared']:,} 项，最大绝对误差 {mono(f['checks']['max_absolute_error'])}。其中 T09 有展示精度限制，E1 数组沿用冻结矩阵。分类器的实际复拟合另报 R04、R05。
3. **冻结记录的统计复核。** ModernBERT 仅重算矩阵指标和语料摘要。已经保存的 NLL、裁判判定和原始回答沿用旧观测，复核其统计变换。复测回执只支持其所保存的计数和比率。缺失的七个逐对命中数以及两处复用的中断恢复结论见[不一致清单](数字对账表.md#issues)。
4. **恢复记录。** 早期试跑的一次环境回放在动态库卸载前清理临时文件时报错。此后由子进程回放，退出后由父进程清理隔离副本。{mono('o/全流程记录.txt')} 为旧日志，未用作本版的完成凭据。{mono('o/'+BATCH+'/games.json')} 给出最终 100 局逐局核验结果，{mono('o/'+BATCH+'/日志/')} 保存各阶段的运行输出。"""
def stage_table():
    body=[]
    for name in groups:
        output='、'.join(mono(x+('/' if x in ('graphs','interventions') else '.json')) for x in ARTIFACT[name].split())
        body.append([mono('duizhang '+name),mono('o/'+name+'.py'),STEPS[name],output,'、'.join(needs.get(name,[])) or '—'])
    body.append([mono('duizhang report'),mono('o/report.py'),'全套复算、证据回读、来源与显示核验、导出两表及清单。',mono('报表/'),'全部阶段'])
    return tab(('命令','本次脚本','工作内容','主要输出','自动依赖'),body)


CLAIMS=['模型、家族和交叉规模','任务与主实例','评估行数','效应与测量层面','中段 12 词','机会率与中段识别','其他识别条件',
        '标准化预测差','似然指派排名','列内名次','成功率指派','主检验通过数','合并自读差','熟悉度迁移','预测新任务成功',
        '正式图规模','事实和词数控制','措辞效应','等效界与 TOST','归属改答率','平均准确率变化','最长档自由笔记','互换分解',
        '能力与质量解释的界限','随机分层','同路相邻','排序增益与词元相等','逐读者改进','跨实验的口径界限']
def guide_table(c):
    h=[]
    for k,rs in B_TO_R.items():
        labels='、'.join(f'[R{i:02}](#R{i:02})' for i in rs)
        h.append([f'B{k:02}',CLAIMS[k-1],labels])
    h.append(['B30–B32','字数、年份、段落与理论边界','[原文与本地书目](数字对账表.md#text-only)'])
    nav=[]
    for i in [0]+sorted(BODY)+sorted(set(TITLES)-{0}-BODY):
        label=f'R{i:02d}'
        pos='通用' if i==0 else '正文' if i in BODY else '附录'
        num=len(c.byname[label])
        nav.append([f'[{label}](#{label})',pos,safe(TITLES[i]),str(num),f'[{label} 数字](数字对账表.md#{label})'])
    return '\n\n'.join(['<a id="claims"></a>\n## 新故事和实验的对应关系',
        'B 编号与《实验清单_独立盘点》第三节相同。下列实验给出数字或判断所需的证据。B24 与 B29 只列可支持的比较范围。',
        tab(('主张','内容','相关单元'),h),
        '<a id="experiments"></a>\n## 按实验整理材料',
        '各单元列出生成和核验的脚本、配置或设计锁、可定位到的提示、上游数据、结果及复算键所在文件。无独立推理的分析沿用上游实验用过的提示。路径可含多个分支，实际文件名以编号对应的 SHA 表为准。具体到一个数字的导出函数、键和原始数据分别见同号[数字对账表](数字对账表.md)和文件映射。附录仅记录仍有本地凭据的材料。',
        tab(('单元','位置','名称','数值位置','反查'),nav)])
def single(c,unit):
    data=c.byname[unit]
    if unit=='B':
        name='新故事的直接证据'
        text='正文中的数字按命题合并英中重复。识别率、配对数和等长条件等旁证单列，跨协议倍数判断见 B29。'
        back='story'
    else:
        i=int(unit[1:])
        name=TITLES[i]
        text=NOTE[i]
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
    header=f"""<a id="hashes"></a>
## 文件编号与完整 SHA-256

本附表列出 {len(names):,} 个直接关联或通用依赖文件，编号与[文件指纹清单]({LINK}/文件指纹.tsv)一致。编号跳跃表示直接使用范围之外的交叉核验文件，仍可在完整清单中找到。压缩包和成员各有单独摘要。{mono('@6dba79a')} 表示从本地 Git 对象读取的历史文件。绝对路径仅用于本机复现。

[回到实验目录](#experiments) · [整理建议](#pack)"""
    tables=[header]
    for i in range(0,len(names),100):
        section=names[i:i+100]
        tables.append('### '+c.ids[section[0]]+'–'+c.ids[section[-1]])
        tables.append(tab(('编号','文件路径','字节','SHA-256'),
          [[c.ids[n],mono(xname(n)),pformat(c.src[n][0]),mono(c.src[n][1])] for n in section]))
    return '\n\n'.join(tables)
def packaging():
    return f"""<a id="pack"></a>
## 投稿材料整理建议

- **可独立运行的统计材料。** 以 {mono('P/Supplement.zip')} 为现成入口，保留包内 {mono('README.md')}、{mono('requirements.txt')}、{mono('SHA256SUMS')}、{mono('outcomes.npz')}、{mono('synthetic_notes.json')}、{mono('classification.json')}、{mono('task_prompts.json')} 与分析、回放脚本。结果参照 {mono('expected.json')}、{mono('mixed.json')} 与 {mono('replay.json')}。提交前按本表核验实际采用版本，重新计算打包后的外层 SHA。
- **需要单独说明的依赖。** 留任务识别的历史包只保留混淆矩阵。完全复拟合还需笔记、作者、题号与分组信息。历史轨迹、原始问题、LME 原文、分词器词表、部署或中断回执只按用途列名。应分清可发布的派生数组和需依据原始数据条款决定的材料，避免将绝对路径、日志或设备标识直接放入匿名投稿包。
- **建议保留的复核材料。** 将 R02、R04、R05 的口径与分类差异、R07 的新旧矩阵、R10 与 R13 等的 R 版本差异、R22 与 R39 的半单位、R28 与 R44 的缺失缓存单独说明。冻结服务器值、本机未舍入值与可重复生成的显示值各自保留。
- **本次复算工具的依赖。** 核对工具位于 {mono('o/*.py')} 和 {mono('o/sensitivity.R')}。若要重建这两份核对文档，还需定位快照、两份源稿、裁定文件、本地书目和实验材料。完整依赖和逐个文件的实际摘要见[文件指纹清单]({LINK}/文件指纹.tsv)。本索引没有向外分发任何原始材料。"""
def render_index(c,p,versions):
    pages=[intro(c,p,versions),guide_table(c),single(c,'B')]
    for x in [0]+sorted(BODY)+sorted(set(TITLES)-{0}-BODY):
        pages.append(single(c,f'R{x:02}'))
    pages.extend([packaging(),hashes(c)])
    return '\n\n'.join(pages)

