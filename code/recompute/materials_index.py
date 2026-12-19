"""按 R 单元整理版本、执行设置、提示和上下游文件。只列路径与指纹，不复制数据及服务配置。"""
from makebook import *
from functools import partial
# 指定具体采集单元。没有独立模型调用的分析单元继承它实际使用的提示。
V1={
1:'E0 E3',2:'E1 E4',3:'E2',4:'E4 E10',5:'E4',6:'E4',7:'E4',8:'E4',
9:'E3 E4',10:'E4',11:'E3 E4 E5',12:'E4',13:'E3 E4 E7',14:'E3 E4 E7',
15:'E4',16:'E4 E7',17:'E4 E10',18:'E4 E14',19:'E4 E15',20:'E4 E16_R2',
21:'E4 E18_msq_intervention',22:'E4 E19_dev E19_dev_v2 E19_dev_v3 E19_test',
33:'E4',35:'E4',37:'E4 E19_dev',41:'E1',42:'E19_dev',43:'E4 E7'}
GRAPH={
23:'pilot',24:'pilot_b',25:'pilot-c',26:'pilot-c bridge',27:'pilot-d',
28:'test-d',29:'test-d',30:'test-d',31:'test-d',32:'test-d',33:'test-d',34:'test-d',
35:'test-d',36:'test-d',37:'pilot-d test-d',38:'pilot_b notation',39:'order',40:'order',
43:'test-d notation order',44:'pilot pilot_b pilot-c notation bridge order pilot-d test-d',
45:'pilot_b pilot-c pilot-d test-d',46:'pilot_b pilot-c pilot-d',47:'test-d',48:'test-d'}
EXTRA_CODE={
1:'i/experiments/checks.py v/audit.py',2:'i/run.py i/tasks/{alfworld,musique,longmemeval}.py s/{build_lme_oracle,run_musique_resample,run_musique_train_expansion}.py',
3:'i/{reader,writer}.py i/experiments/cells.py s/build_lme10.py',
4:'s/{advance_tier2_stages,run_e11_post_e10_safe,run_e11_modernbert}.py i/experiments/analyses.py',
5:'i/attribution.py v/stats.py',6:'i/{surprisal,tokenization}.py i/experiments/analyses.py v/normalizations.py',
7:'i/{stylometry,attribution}.py i/experiments/analyses.py a/mediation.py',
8:'v/{transfer,stats}.py',9:'i/experiments/cells.py',10:'i/{metrics,reader,writer}.py v/refit.py',
11:'i/{metrics,reader}.py',12:'v/refit.py',13:'v/refit.py',14:'v/refit.py',15:'i/judge.py',
16:'i/judge.py',17:'s/run_e10_paraphrase.py i/{judge,paraphrase}.py',18:'i/{conditions,writer}.py',
19:'s/run_e15_prep.py',20:'s/run_e16_prep.py',21:'s/run_msq_reserve_intervention.py',
22:'s/run_e19_protocol.py',33:'v/pairing.py',35:'m/collect.py',36:'m/collect.py',37:'m/collect.py',
38:'v/notation_run.py',39:'v/order_run.py',40:'v/order_run.py',41:'s/run_musique_resample.py',
42:'s/run_e19_protocol.py',43:'m/{collect,analyze,validate,check,classify,replay}.py m/mixed.R v/refit.py',
44:'v/{preflight,ledger,recovery}.py',45:'v/{worker,cache_audit}.py'}
DPLAN={'pilot':'PLAN','pilot_b':'PLAN_B','pilot-c':'PLAN_C','notation':'NOTATION','bridge':'BRIDGE',
       'order':'ORDER','pilot-d':'PILOT_D','test-d':'PLAN_D'}
GCODE={'pilot':'v/design.py','pilot_b':'v/{phase_b,design}.py','pilot-c':'v/{phase_b,phase_c,design}.py',
       'notation':'v/{notation,notation_run,design}.py','bridge':'v/{routing,bridge}.py',
       'order':'v/{order,order_run,design}.py','pilot-d':'v/{phase_d,phase_b,routing,design}.py',
       'test-d':'v/{phase_d,phase_b,routing,design}.py'}
DUMMY={'E0':'','E1':'','E18_msq_intervention':''}
SUP='P/Supplement.zip!'
# 显示材料与分析口径。数字本身以逐项对账表为准。
NOTE={
0:'导语和阅读说明跨越多项实验。具体表头和行号可用数字表 R00 反查。',
1:'E0 逐条比对可用 SQLite 缓存，按固定动作回放环境并重建检索。M5、M6 串行命中数逐对重建。P1、P2、X1、X2、X3 的历史批次仅有回执，现稿使用重测批次的双份原文。',
2:'冻结交接实例来自归档。MSQ 合并开发与训练来源。LME 主分析只取可答子集。字数统计须区分标签和标准差定义。',
3:'包含旧先导、C11、LME-10 与 Oracle 方案。早期功效模拟使用 6dba79a 中的 power.R，后续按当前版本复算。',
4:'历史 E10 评分链执行 run_e11_post_e10_safe。对照现行 E11 的显式排序。ModernBERT 仅核验语料摘要和冻结矩阵。',
5:'逐任务留出。字符特征与格式特征分别重建。分别保留冻结矩阵、本机及原环境逐篇重拟合。',
6:'读取冻结的逐笔记 NLL 与实际任务成功，逐读者标准化，枚举完整指派并核对替代分母。',
7:'距离主分析沿用诊断文件中的旧归因矩阵。另用目前 E11 矩阵核查差异，保留两套值。',
8:'排除自读和同家族后，训练任务和新任务一起按簇重抽。',
9:'无笔记、完整前缀和默认交接使用可匹配实例，拒答另列。',
10:'E4 默认条件，按题、局和重复链做敏感性分析。正向主检验用单侧 Holm。等效检验另判。',
11:'状态探题按实际可答集合计分，探题量与完整交叉格数分别列明。',
12:'T12 差值保持执行时的双侧 Wald p，与方向性计划的差异见 D10。',
13:'预算由同题同格配对，主交互用对数预算。T13 两项按原表三位小数核对，同时列出两端复拟合值和本机 C 排序结果。',
14:'区分大读者、切点、题型与似然比检验。T15 的统一输出列 beta 记录的是检验 p。',
15:'按已存分类和未截断输出重计。保留原裁判结果，未重新生成标签。',
16:'按事实及断言的既有判定重算保留率和无依据率。混合模型与敏感性另列。',
17:'以实际配对的改写为分母。未完成或门槛未过的组合不可外推至全部实例。',
18:'对照默认、陌生读者和字段模板，保留旧表展示精度与重建统计量。',
19:'版本升级按题配对重建四种读写组合和双重差分，分开处理主分析与敏感性子集。',
20:'R2 来源变体只与同一匹配子集的 R1 对比。LME 要扣除子集中的拒答题。',
21:'对保留题核查受控文本和已存答卷，重算同题对比。该批与正式 MSQ 测试样本分离。',
22:'按各轮实际协议重放打分与提示选择，开发集默认臂在多轮复用。独立核查一项分位数的数值边界。',
23:'早期合并菜单的写作与放行记录，保留首次失败和复测。',
24:'轮换选项的先导，独立重建投票、笔记和直接三跳终点。',
25:'约束回答形式的先导，沿用逐图计分，按实际解析结果核查。',
26:'在早期图上拆分读取并与原直接三跳对照，涉及复用的图不可再次计为新图。',
27:'D 先导用于放行和样本量选择，分析集与正式批分开。',
28:'正式 D 批控制事实、顺序和空白词数。按图做等效检验。两份恢复快照与 R44 共用，逐键计算冲突数。',
29:'核对缺一条边的模板、可恢复路径及组合终点。对照取同图同起点。',
30:'从作者原始写作和截断记录重建各词数上限的表现。最长档的点估计与预定交互分开。',
31:'逐轮更新与从末态重写同图配对，保留过程指标与最终交互的区别。',
32:'主对照为声明自写与声明他写。组合改答率、净正确率和方向计数分别核算。',
33:'跨实验用历史笔记的熟悉度矩阵预测异家族新图表现，保留相同的有向格。',
34:'同图配对减法，读法保持一致。该项不能用于直接三跳与拆步之间的倍数比较。',
35:'后加的互换分解，重建方向、权重、加权和及模型对数，逐张矩阵核对恒等式。',
36:'后加的筛选比较，分母按每一对共同可核实的笔记确定。',
37:'开发集选作者，测试集评估。固定选择与重抽时重新选择的区间分开记录。',
38:'模板来自早期自由笔记，移植到新的图。对照包括无笔记和表格。',
39:'同图直接三跳的顺序比较。重建完整提示的词元数并逐读者核查，紧凑格式另列。',
40:'按实际用于选取格式的样本评估定制策略，保留共同格式对照。',
41:'在同一批原题上对照两版来源提示，按原始问题标识配对，独立重算合格条件。',
42:'开发集默认提示交叉矩阵，用作作者选择的基础。剔除拒答后另记主分析分母。',
43:'对照冻结结果、本机复算、历史独立复跑和公开包重放。仅作复核，不重复累计样本。',
44:'由原始部署、短答和分块核查放行与恢复。独立新图数按台账去重。',
45:'提示去重按同读者、同请求散列。四批共 48 个上游缓存库已按原算法只读重算。',
46:'三个先导使用同一套统计定义，按各题材复算，截断筛选另核。',
47:'按实际拆步回答计数字母分布。缺失选项补零，和组合准确率分列。',
48:'按读者聚合缺边与声明对照，先减未舍入值，再转换为百分点。'}
B_TO_R={1:[1,2],2:[2],3:[2,6,10],4:[6,10],5:[5],6:[5],7:[4,5],8:[6],9:[6],10:[6],11:[6,10],12:[10],13:[10],14:[8],15:[8],
       16:[28,44],17:[28],18:[28],19:[28],20:[32],21:[32,48],22:[30],23:[35],24:[35],25:[39],26:[39],27:[39],28:[39],29:[28,39]}


def xname(p):
    if p.startswith(str(SV.relative_to(ROOT))+'!'):return 'S!'+xname(p.split('!',1)[1])
    p=short(p)
    if p.startswith('idiolects/'):p='I/'+p[10:]
    if p.startswith('archives/'):p='A/'+p[9:]
    return p
def compressed(tags):
    """编号的连续区间。编号在全局 SHA 清单唯一。"""
    vals=sorted(set(int(i[1:]) for i in tags))
    if not vals:return '—'
    ranges=[]
    a=b=vals[0]
    for v in vals[1:]+[None]:
        if v is not None and v==b+1:b=v
        else:
            ranges.append(f'N{a:04}' if a==b else f'N{a:04}–N{b:04}')
            a=b=v
    return '、'.join(ranges)
def start_list(p):
    return [y for y in p.split() if y]
def protocol_paths(r):
    # 使用实际批次的冻结配置，当前配置 YAML 同列，区分结果输入与运行说明。
    cfg=[];prompt=[];code=start_list(EXTRA_CODE.get(r,''))
    if r in V1:
        cfg+=['I/configs/{models,experiments,analysis,tasks}.yaml','docs/prereg_v1.md']
        sets=V1[r].split()
        if r==1:
            cfg+=['R/E0/serial_adoption.json']
            prompt+=['i/experiments/checks.py','s/{tier2_common,run_e15_prep,bench_m5_m6_determinism}.py']
        if r in (2,41):
            cfg+=['S!R/E1/musique_source_{v2,train}/plan.json']
            prompt+=['i/prompts/{agent_alfworld,agent_musique,source/agent_musique}.txt']
        if r==3:
            cfg+=['R/E2/calibration/{e2_c11_alf_msq,lme10_pilot,lme_oracle_pilot}/E2/protocol_*.json',
                  'R/E2/calibration/power_feasibility/plan.json']
            prompt+=['i/prompts/reader/alfworld_action_feedback.txt','i/prompts/agent_*.txt']
        if len([x for x in sets if x not in ['E0','E1']]):
            prompt+=['i/prompts/writer_default_{agent,memory}.txt','i/prompts/reader_{full,lme_full,lme_default,notes_default}.txt']
        for t in sets:
            if t in DUMMY:continue
            spec='e19_protocol_' if t.startswith('E19') else 'protocol_'
            cfg.append('S!R/'+t+'/'+spec+'*.json')
        if r in (2,3,9,10,11,12,13,14,15,16,17,18,19,20,21,22,35,37,42):prompt+=['i/prompts/{judge_lme.txt,longmemeval_judge.json}']
        if r in (4,17):prompt+=['i/prompts/paraphrase.txt']
        if r in (6,7,8,33):prompt+=['i/surprisal.py','i/tokenization.py']
        if r==11:prompt+=['i/prompts/probe.txt']
        if r==15:prompt+=['i/prompts/judge_error.txt']
        if r in (16,17,18):prompt+=['i/prompts/judge_{claims,fact,support}.txt']
        if r==18:prompt+=['i/prompts/writer_{stranger,schema}_{agent,memory}.txt']
        if r in (19,20):cfg+=['S!R/E15/seed_manifest.json'] if r==19 else ['S!R/E16_R2/lme_seed.json']
        if r==21:
            cfg+=['R/E18_msq_intervention/build_controlled_manifest.json']
            prompt+=['s/run_msq_reserve_intervention.py']
        if r in (22,37,42):
            prompt+=['s/run_e19_protocol.py']
            if r==22:prompt+=['I/configs/e19_prompts/*.txt']
        if r in (1,2,3,10,19,20,21,22,41,42,43):cfg+=['docs/experimental_plan.md']
    if r in GRAPH:
        for t in GRAPH[r].split():
            cfg+=['V/'+t+'/{lock,protocol}.json','docs/dialects_v2/'+DPLAN[t]+'.md']
            if t in ('pilot_b','pilot-c','pilot-d','test-d'):cfg+=['V/'+t+'/analysis_lock.json']
            prompt+=start_list(GCODE[t])
            code+=start_list(GCODE[t])
        if r in (33,35):cfg+=['docs/dialects_v2/PAIRING.md']
        if r in (28,29,30,31,32,33,34,35,36,37,43,47,48):prompt+=[SUP+'materials.py']
        if r==38:cfg+=['V/notation/{profile,manifest}.json']
        if r in (23,24,25,26,27,28,38,39,40,44):code+=['v/ledger.py']
    if r in (35,36,37,40,43):cfg+=['paper/ANALYSIS.md']
    if r==43:prompt+=[SUP+'task_prompts.json',SUP+'synthetic_notes.json']
    return list(dict.fromkeys(cfg)),list(dict.fromkeys(prompt)),list(dict.fromkeys(code))
class Catalog:
    def __init__(self,items,links,base):
        self.items=items
        self.version=items[0]['version']
        self.src=base.copy()
        self.paths=defaultdict(lambda:defaultdict(lambda:defaultdict(set)))
        self.labels=defaultdict(set)
        self.use=defaultdict(set)
        self.proofs=defaultdict(set)
        self.indexlinks=links
        self.resultloc={}
        self.note_miss=[]
        self.byname={f'R{i:02}':[] for i in sorted(TITLES)}
        if self.version=='旧口径':self.byname={'B':[],**self.byname}
        for q in items:
            self.byname[title(q)].append(q)
            fp=q['evidence'].split('::')[0]
            outputs=list(variants(fp))+q.get('extra_outputs',[])
            for ref in q.get('fresh_keys','').split(' | '):
                if ref and not ref.startswith('project/'):
                    outputs.append(ref.split('::')[0])
            for f in outputs:
                p=CALC/f
                k=run_name(p)
                if k not in self.src:
                    assert p.is_file(),(fp,q['uid'])
                    self.src[k]=[p.stat().st_size,sha(p)]
                self.proofs[q['uid']].add(k)
        for p in [CALC/'scope.json',CALC/'integrity.json',CALC/'repeat.json',CALC/'boundaries.json',CALC/'char.json',
                  CALC/'order_replay.json',CALC/'混合/rfull.json',CALC/'混合/refit.json',CALC/'paper_checks.json',
                  CALC/'analysis.json',CALC/'order_length.json',CALC/'cross.json']:
            assert p.is_file(),p
            self.src[run_name(p)]=[p.stat().st_size,sha(p)]
        for f in ['caches.json','九项/复核证据.json','历史分层.json','review_run.json','bindings.json','增补逐项.tsv','逐稿核对.tsv']:
            p=CALC/f
            assert p.is_file(),p
            self.src[run_name(p)]=[p.stat().st_size,sha(p)]
        self.search=filemap(self.src)
        self.acquire()
        assert not self.note_miss,self.note_miss[:25]
        self.ids={k:f'N{j:04d}' for j,k in enumerate(sorted(self.src),1)}
        self.byid={v:k for k,v in self.ids.items()}
        self.fingerprint={k:hashlib.sha256(('\n'.join(sorted(self.src[i][1]+'  '+identity(i) for i in self.use[k]))+'\n').encode()).hexdigest() for k in self.use}
    def add(self,unit,kind,name,forced=None):
        files=[]
        for p in (variants(name) if forced is None else []):
            hits=self.search(p)
            if not hits:self.note_miss.append((unit,kind,name,p))
            files.extend(hits)
        if forced is not None:files=list(forced)
        assert all(p in self.src for p in files)
        self.paths[unit][kind][name].update(files)
        self.use[unit].update(files)
        for p in files:self.labels[p].add(unit+'·'+kind)
    def acquire(self):
        for group,rows_group in self.byname.items():
            put=partial(self.add,group)
            r=int(group[1:]) if group!='B' else -1
            if r>0:
                cfg,pr,co=protocol_paths(r)
                for c in cfg:put('配置',c)
                for p in pr:put('提示',p)
                for c in co:put('脚本',c)
            else:
                put('配置','final_prep_2026-12-14/协调者裁定_2026-12-14.md')
                put('配置','docs/prereg_v1.md')
                put('配置','docs/dialects_v2/PLAN_D.md')
                put('提示',SUP+'task_prompts.json')
                put('提示','v/{design,routing,order}.py')
            for q in rows_group:
                uid=q['uid']
                for f in splitpaths(q['script']):
                    is_self=f.startswith('o/')
                    put('复算脚本' if is_self else '脚本',f)
                for s in splitpaths(q['up']):put('原始输入',s)
                for p in self.indexlinks[uid]['result']:put('结果及依据',xname(p),[p])
                for p in self.proofs[uid]:put('复算值',Path(p).relative_to(run_name(CALC)).as_posix(),[p])
                for stage in q['group'].split():put('复算脚本','o/'+stage+'.py')
            if group=='R00' and self.version=='旧口径':
                put('结果及依据','o/交付验证/locations.json')
                put('结果及依据','@/audit/original/F3320.md')
            if group in ('R24','R45'):
                put('原始输入','@/server/cache/dialects_v2/mi2_*.sqlite')
                put('复算脚本','o/caches.py')
                put('复算值','caches.json',[run_name(CALC/'caches.json')])
            if group=='B' or (group=='R00' and self.version=='现稿'):
                put('结果及依据',project_rel(STORY if group=='B' else REC))
            if group=='B':
                put('结果及依据','02ACL_引用核对_2026-12-14.bib')
                put('复算脚本','o/story.py')
                put('复算脚本','o/boundaries.py')
            if group=='R04':
                put('复算脚本','o/{legacy_order,boundaries,repeat}.py')
                for n in ['char','repeat','boundaries']:
                    p=CALC/(n+'.json')
                    put('复算值',p.name,[run_name(p)])
            if group=='R43':
                put('原始输入',SUP+'{check.py,analyze.py,classify.py,mixed.R,replay.py,expected.json,classification.json,replay.json}')
                put('原始输入','A/acl02-v2-refit-20261212/{server,local}-refit.json')
                put('原始输入','A/acl02-v2-replication-20261212/E1.json')
            if group in ('R01','R10','R28','R44'):put('原始输入',str(SV.relative_to(ROOT)))
            if group in ('R23','R24','R44'):put('原始输入','A/acl02-v2-pilot-{a/pilot-a,b/pilot-b}.zip')
            assert all(self.paths[group][m] for m in ('脚本','配置','提示','原始输入','结果及依据','复算脚本','复算值')),group
        for p in [str(SV.relative_to(ROOT)),'A/acl02-v1-20261212-8bc86f2/server-manifest.json','V/refit.json',
                  'A/acl02-v2-refit-20261212/server-refit.json','P/Supplement.zip','P/verification.json','P/analysis.json',
                  'P/mixed.json','I/requirements.txt','final_prep_2026-12-14/{实验清单_独立盘点,brief_codex_reconcile}.md',
                  'o/计算/locations.json','o/记录修订_1/locations.json','o/*.py','o/*.R']:
            self.add('通用','依赖',p)
        for p in ['o/review/*.py','@/recompute/现稿绑定.tsv','@/recompute/缓存目录摘录.tsv',
                  '@/audit/数字索引/*.tsv','@/audit/核查/Git基准树.tsv','@/audit/核查/审查原件核对.tsv']:
            self.add('通用','依赖',p)
        for name in ['scope','integrity','历史分层','caches','九项/复核证据','review_run','bindings']:
            p=CALC/(name+'.json')
            self.add('通用','复算值',p.name,[run_name(p)])
    def fid(self,paths):return compressed(self.ids[x] for x in paths)
    def display(self,unit,kind):
        d=self.paths[unit][kind]
        bits=[]
        for label,paths in sorted(d.items()):
            if not paths:continue
            bits.append(mono(shortname(label))+' '+self.fid(paths))
        return '<br>'.join(bits)
    def export(self,target):
        def files():
            yield ['编号','包内路径','字节','SHA256','关联实验与用途','路径表达式']
            for name,num in self.ids.items():
                yield [num,identity(name),*self.src[name],' '.join(sorted(self.labels.get(name,()))),name]
        tsv(target/'文件指纹.tsv',files())
        def paths():
            yield ['单元','用途','路径表达式','文件编号','路径','SHA256']
            for unit,kinds in self.paths.items():
                for kind,names in kinds.items():
                    for label,parts in sorted(names.items()):
                        for f in sorted(parts):yield [unit,kind,label,self.ids[f],identity(f),self.src[f][1]]
        tsv(target/'实验文件.tsv',paths())
        def pointers():
            yield ['数值编号','结果文件与附加凭据','生成与核验脚本','直接上游','recompute_output']
            for uid,parts in self.indexlinks.items():
                yield [uid,*[self.fid(parts[k]) for k in ('result','script','up')],self.fid(self.proofs[uid])]
        tsv(target/'数字文件.tsv',pointers())
        with (target/'逐项数字.jsonl').open('x',encoding='utf8') as f:
            for q in self.items:
                uid=q['uid']
                paths={**self.indexlinks[uid],'reproduction':sorted(self.proofs[uid])}
                obj={**q,'paths':{k:[identity(v) for v in vs] for k,vs in paths.items()}}
                f.write(json.dumps(obj,ensure_ascii=False,separators=(',',':'),default=native,allow_nan=False)+'\n')
        keep('文件组校验.json',self.fingerprint,target)
if __name__=='__main__':
    items,x=gather()
    base=sourcefiles()
    links,misses=tracefile(items,base)
    assert not misses,misses
    cats=Catalog(items,links,base)
    print('列入',len(cats.ids),'关联',len(cats.labels))

