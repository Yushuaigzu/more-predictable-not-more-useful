"""按来源文件和键确定增补位置的复算证据。编号相同也不继承旧定义。"""
import re
from pathlib import Path
from collections import Counter, defaultdict
from catalog import CODE,PROJECT,OLD,AUDIT,FROZEN,ts,dump_table,sha256
import json,hashlib

TAG=re.compile(r'\[来源[:：]\s*((?:[^\[\]]|\[[^\[\]]*\])*)\]')
fields='现稿位置 R编号 现单元分层 区域 变动类别 现稿显示 含义 稿内来源及键 对账来源及键 对账表行 取数及换算 新算依据 对照旧编号 旧候选数 同签名旧位置 语境核对 列头 行名 邻文 现稿行SHA-256'.split()
standard={
    'paper/analysis.json':'analysis.json',
    'dialects_v2/E1.json':'E1.json','dialects_v2/E2.json':'E2.json','dialects_v2/E3.json':'E3.json',
    'dialects_v2/refit.json':'混合/refit.json','dialects_v2/audit.json':'audit.json',
    'dialects_v2/test-d/score.json':'graphs/test-d/score.json',
    'dialects_v2/test-d/diagnostics.json':'graphs/test-d/diagnostics.json',
    'dialects_v2/order/score.json':'graphs/order/score.json','dialects_v2/sensitivity.json':'graphs/sensitivity.json',
    'E19_dev_v3/summary.json':'interventions/E19_dev_v3.json',
    'final_prep_2026-12-14/review_recompute/方法与定向复核.json':'审查/方法与定向复核.json',
    'final_prep_2026-12-14/review_recompute/探针与受控措辞敏感性.json':'审查/探针与受控措辞敏感性.json'
}

def reference(x):
    p=x['src'].removeprefix('idiolects/results/')
    key=x['key']
    j,k=x['line'],x['nth']
    if p=='E4/protocol_alfworld.json':
        return '审查/方法与定向复核.json::generators | project/idiolects/configs/models.yaml::models'
    if p=='diagnostics/diagnostics.json':
        return 'section2.json::'+key.removeprefix('section2.')
    if (j,k)==(5,8):
        return 'E2.json::equal_task_rank.first | normalizations.json::results.utf8_byte_nll.rank.first | normalizations.json::results.per_word_nll.rank.first'
    if (j,k)==(5,13):return 'cross.json::width'
    if (j,k)==(5,14):
        prefix='variants.middle12.longmemeval.'
        return ' | '.join(['E1.json::'+prefix+t for t in ('estimate','frozen_recount.accuracy','confusion')]+['project/archives/acl02-v2-replication-20261212/E1.json::'+prefix+'confusion','原环境核验.json::values.L5_14.server'])
    if (j,k)==(7,7):return 'graphs/test-d/details.json::words | 逐稿核对.tsv::空白词数'
    if (j,k)==(7,5):return '混合/refit.json::'+key+' | 混合/refit.json::'+key.replace('upper','lower')
    if j==15:return 'scope.json::'+{2:'body',3:'appendix'}[k]
    if j==42:return 'project/idiolects/results/E16_R2/runs.jsonl::L1-L16200 | project/'+p+'::'+key
    if p=='E11/modernbert_cv_all.json':return 'bert_counts.json::all.'+key
    if p=='cells/T01.csv':return 'project/idiolects/results/cells/T01.csv::'+key+' | 审查/CSV列定位.tsv::记录行128·'+str(k)
    if p=='cells/T20.csv':return 'order_replay.json::all.accuracy'
    if p=='dialects_v2/test-d/write_M1.json':
        if key.endswith('.turn'):return '逐稿核对.tsv::更新轮次'
        return 'graphs/test-d/details.json::budgets.'+key.split('.')[-2]
    if (j,k)==(1185,2):return 'extras.json::n.test-d.n | 逐稿核对.tsv::稿件'
    if (j,k) in [(1185,3),(1185,4)]:
        return '审查/探针与受控措辞敏感性.json::menu.notes | 逐稿核对.tsv::最高票并列'
    if (j,k)==(1480,3):
        return 'analysis.json::'+key+' | analysis.json::'+key.replace('common','individual')
    return standard[p]+'::'+key

def purpose(x,semantic):
    j,k=x['line'],x['nth']
    focus={
        (5,5):'计数负残差。L74·1 是读者总数，L74·2 才是低于加性预测的人数。',
        (5,8):'等任务权、按字节与按空白词的三个指派名次须相等。',
        (5,14):'区间下端是 LME。D9 核对冻结矩阵、本机与原环境逐篇复拟合及历史复跑。保留未舍入值。',
        (5,15):'区间上端，连接号不表示负值。对应 ALF，区间下端是 LME。',
        (5,12):'合并原始 NLL 排名，另列标准化排名，分别核对。',
        (7,5):'实用界限指预设的上下限绝对值，与拟合区间分开。',
        (7,7):'逐稿按空白切词，覆盖所有图和作者。',
        (11,4):'顺序实验内相邻减随机，正文的另一来源用来对照不同协议。',
        (42,1):'本地 F1257 与 V1 服务端成员 F0373，分别核字节和行数。',
        (128,8):'ALF 渲染后的未舍入均值，和原表展示值分列。',
        (240,2):'ModernBERT 冻结混淆矩阵准确率，与字符模型的准确率分开。',
        (254,2):'六作者的篇数总和，同时核对语料条数和输入总数。',
        (1480,3):'统一笔记作者的得分，附带检验逐位定制在该批等分。',
        (1901,1):'合表的区间水平，四个交互均使用 95% 区间。',
        (1908,1):'缺边条件下受遮路径的终点准确率，不借用交互或两臂之差。'}
    if (j,k) in focus:return focus[j,k]
    if j in (1022,1644):
        return {1:'归档未舍入浮点数',2:'按归档值直接舍入',3:'由逐题数据还原精确分数后换算'}[k]+'。'+semantic
    if j in (1887,1888,1889,1890,1891):
        return '熟悉度合表，'+{1:'点估计',2:'区间下限',3:'区间上限'}[k]+'。'+semantic
    if j in (1903,1904,1905,1906):
        return '预设次要交互合表，核对 E'+str(j-1898)+' 的行与列。'+semantic
    group={5:'导语第一项发现',7:'导语第二项发现',9:'导语第三项发现',11:'导语第四项发现',15:'D16 分层',
           76:'归属声明的对照终点',128:'旧 T01 与现行计量口径',132:'ALF 渲染前缀',133:'MSQ 渲染前缀',134:'LME 会话正文',
           240:'跨任务识别',247:'字符模型原稿识别',254:'逐类召回率还原',283:'六分类基准',459:'三任务的三种参照条件',
           614:'状态恢复探针',1185:'投票与并列决胜',1382:'自由减受控的题材分项',1480:'统一作者事后分析'}
    return group[j]+'，核对'+semantic+'。'

def bind_plan(tokens):
    inputs=ts(AUDIT/'数字索引/现稿数字定位.tsv')
    addition=ts(AUDIT/'核查/定稿增补核验.tsv')
    diag=ts(AUDIT/'核查/增补绑定诊断.tsv')
    details={v['现稿位置']:v for v in addition}
    candidates={v['现稿位置']:v for v in diag}
    assert len(candidates)==len(details)==len(addition)==len(diag)==124
    old=json.loads((FROZEN/'记录修订_1/locations.json').read_text())['rows']
    options=defaultdict(list)
    for t in old:
        value=t['val']
        if value.startswith('>') and '<br>' in t['near']:value=value[1:]
        options[t['rid'],value,t['src'],t['key']].append('L%d·%d'%(t['line'],t['nth']))
    text=(FROZEN.parent/'实验结果记录.md').read_text().splitlines()
    book=(FROZEN.parent/'数字对账表.md').read_text().splitlines()
    out=[]
    for x,r in zip(tokens,inputs,strict=True):
        pos='L%d·%d'%(x['line'],x['nth'])
        assert (pos,x['src'],x['key'],x['val'])==(r['现稿位置'],r['来源路径'],r['来源键'],r['现稿显示'])
        if not r['增补对账表行']:
            assert pos not in candidates and pos not in details
            continue
        d=details[pos]
        c=candidates[pos]
        assert c['增补表行']==d['对账表行']==r['增补对账表行']
        assert d['R编号']==c['R编号']==r['R编号'] and d['含义']==r['含义']
        idx=int(d['对账表行'])
        col=[v.strip() for v in book[idx-1].strip('|').split('|')]
        assert len(col)==5 and col[0]=='实验 '+pos and col[1]==d['含义'] and col[2]==d['登记显示'],(pos,col)
        refs=TAG.findall(col[3])
        primary=x['src']+'::'+x['key']
        assert primary in refs and ' | '.join(refs)==d['来源及键']==r['增补来源及键']
        assert (c['来源'],c['来源键'])==(x['src'],x['key'])
        related=[v for v in x['extra'].split() if '::' in v]
        raw=text[x['line']-1]
        assert all(q in TAG.findall(raw) for q in [primary]+related)
        opts=options[x['rid'],x['val'],x['src'],x['key']]
        assert len(opts)==int(c['旧候选数']) and '、'.join(opts)==c['旧候选位置']
        out.append([pos,r['R编号'],r['现单元分层'],r['区域'],r['与原表关系'],x['val'],r['含义'],
                    ' | '.join([primary]+related),d['来源及键'],str(idx),d['核对方法'],reference(x),
                    r['关联原编号'],str(len(opts)),c['旧候选位置'],purpose(x,r['含义']),
                    x['header'],x['row'],x['near'],hashlib.sha256(raw.encode()).hexdigest()])
    assert len(out)==124 and sum(v[13]=='0' for v in out)==46
    assert Counter(v[4] for v in out)=={'新增':112,'新增或变更':8,'仅来源':4}
    return [dict(zip(fields,v,strict=True)) for v in out]
