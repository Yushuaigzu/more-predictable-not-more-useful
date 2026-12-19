"""新版记录 R01–R40 的增补。在两个结构化快照上定位，最终行号来自当前原文。"""
from appendixmap import *
from calmap import CO,C11,EL,LO,L10
from bodymap import EX,CV
from dataclasses import replace
from functools import lru_cache
from parse import tag
CUR=OUT/'记录修订_1/locations.json'
ORIG=OUT/'计算/locations.json'
SVPATH=str(SV.relative_to(ROOT))+'!'
@lru_cache(None)
def server_oracle():
    with zipfile.ZipFile(SV) as z:return json.loads(z.read(auditname('operations/lme_oracle_audit.json')))
def auditname(f):return 'idiolects/results/'+f
RESAMPLE=('more_history','s/run_e16_prep.py::source_shard,finalize_source,seed_e16_from_e4 + o/more_history.py::source16','S!R/E16_R2/{source/*/shard_*.jsonl,runs.jsonl} + '+INST+' + '+HIST)
DIST=('more_history','i/experiments/analyses.py::E12 + o/more_history.py::dist','D/diagnostics.json::section2.e11_attribution.modernbert_all_tasks.confusion + R/E11/modernbert_confusion.json::confusion + S!R/E12/mediation_input.csv')
GCHK=('more_graphs','v/preflight.py::summarize + o/more_graphs.py::checks','V/{批次}/checks/*.json + V/{pilot,pilot_b}/check_M*.json')
GCACHE=('more_graphs','v/cache_audit.py::audit_stage + o/more_graphs.py::cache','V/{批次}/cache_audit.json::{read,write}.*.per_arm')
GREC=('more_graphs','v/recovery.py::compare_cache + o/more_graphs.py::recover','V/test-d/{attempts/read_*_recovery_*.json,deployments.json,checks/*.json,read_M*.json,blocks/read_M*/*.json}')
RR=('more_graphs','v/refit.py::compare + o/more_graphs.py::recheck','S!R/cells/T{09,12,13,14,15}.csv + A/acl02-v2-refit-20261212/server-refit.json + S!R/{E4,E7}/glmm_input.csv')
def more_up(code,data,fn='other'):
    added='o/more_history.py::'+fn
    return ('more_history',code if code==added else code+' + '+added,data)
def hist_more(x,key,code,src,**kwargs):
    if 'ref' not in kwargs and origin(x) is None:kwargs.update(ref=None,mode='derived')
    return use(x,'historical',key,more_up(code,src),**kwargs)
def rev_old(x,idx):
    s=short(x.src);k=x.key;l=x.line;n=x.nth
    if l==15:
        return derive(x,'scope',['groups','body','appendix'][n-1],('scope','o/scope.py::inventory','final_prep_2026-12-14/{实验结果记录,协调者裁定_2026-12-14}.md'),note='按实验总表和独立 R 标题交叉计数')
    if k=='section2.token_nll.pooled.cell_fit_per_reader':
        d=old(x)
        f=len if n==1 else lambda q:sum(y<0 for y in q.values())
        return use(x,'section2','token_nll.pooled.cell_fit_per_reader',SPANS,ref=f(d),fn=f,raw='推导',note='读者数' if n==1 else '按读者比较自写与加性预测，统计负差')
    if l==79:
        return derive(x,'cross','ci95' if n==1 else 'ci90',PROTO,note='核对区间水平')
    if s=='R/E4/protocol_alfworld.json' and x.rid==4:return derive(x,'panel','chance',PANEL,scale=100,note='平衡六分类')
    if l==93:
        if n==2:return derive(x,'additional','E0.checks.prompts',('extra_data',EL+'pre + o/extra_data.py::check_pairs',EL+'prompts'))
        if n==3:return derive(x,'env','minimum',('environment',EL+'report_pre + o/environment.py::checks0','i/experiments/checks.py'),scale=100)
    if l==114 and n>7:
        rt=('environment',EL+'parser_coverage + o/environment.py::checks0','S!R/E1/source_episodes_{alfworld,musique}_S.jsonl + S!R/E3/runs.jsonl')
        if n==8:return derive(x,'env','coverage',rt,fn=lambda d:sum(y['turns'] for y in d.values()),note='分组回合数求和')
        if n==9:return derive(x,'env','groups',rt)
        a=old(x,k.rsplit('.',1)[0])
        return use(x,'env','min_rate' if n==10 else 'cond_min',rt,scale=100,ref=a['parsed']/a['turns'],raw='推导',note='分组最低 parsed/turns，按有无条件拆分')
    if l==116:
        code=['M5A','M5A','M6A','M6A','M6L'][n-1]
        key='env.'+code+'.'+k.split('.')[-1]
        return hist_more(x,key,'s/bench_m5_m6_determinism.py::benchmark_config',s+'::results[*].{label,real_workers,e0_identical,e0_total}',scale=100 if '%' in x.val else 1,note='复核回执比率或并发标签，未重新发起请求')
    if s=='V/audit.json' and k=='splits':
        if l==517:return derive(x,'sample','longmemeval.test',SAMPLE)
        return derive(x,'sample','',SAMPLE,fn=lambda r:sum(t['test'] for t in r.values()),note='三个任务的测试量之和')
    if s=='R/E1/source_log_longmemeval.jsonl':return derive(x,'sample','longmemeval.source_n',('sample','o/sample.py::samples','I/data/raw/longmemeval/longmemeval_s.json'))
    if s=='R/E1/source_log_alfworld.jsonl':return derive(x,'sample','alfworld.won',SAMPLE)
    if l==136 and n in [4,5,6]:
        return hist_more(x,'origins.'+['valid_seen','valid_unseen','train'][n-4],'i/experiments/cells.py::E1',INST,note='去掉切点后按环境去重')
    if x.src.endswith('!idiolects/results/operations/lme_oracle_audit.json'):
        if k=='splits.dev.chunk_counts':
            return derive(x,'memory','n_oracle',more_up('s/build_lme_oracle.py::main',INST,'memory'),note='开发 63 块和测试 308 块相加')
        tail=k.removeprefix('splits.')
        ref=peek(server_oracle(),k)
        if tail.endswith('raw_session_id_leaks'):
            return use(x,'memory',tail,more_up('s/build_lme_oracle.py::main',INST,'memory'),ref=ref,note='重建全部会话头，按原判据检查')
        return use(x,'lme_length',tail,LENGTH,ref=ref,note='冻结实例及本地分词词表')
    if l==147 and n==2:return derive(x,'calibration','selected_cells',('calibration','i/metrics.py::cube + o/calibration.py::batch',C11+'runs.jsonl'),note='先导三写者×三读者')
    if l==167 and n==3:return hist_more(x,'cal.largest','a/power.R::nom_candidates','a/power.R')
    if l==175:
        if n==1:return hist_more(x,'cal.M1_hr','i/metrics.py::handoff_retention_summary',C11+'runs.jsonl')
        if n in [2,3,6]:return hist_more(x,'cal.'+(['hr_target[0]','hr_target[1]'][n-2] if n<4 else 'attention'),'i/experiments/cells.py::E2','docs/experimental_plan.md::L105,L348',note='校准目标或早期关注线')
    if l==207 and n==2:return use(x,'calibration','chosen.sessions.max_sessions',('calibration','s/build_lme10.py::main + o/calibration.py::choices',L10+'protocol_longmemeval.json'),note='冻结配置')
    if l==218:
        if n==1:return use(x,'memory','n_old_chunks',more_up('s/audit_memory.py::main','I/data/instances/longmemeval/{dev,test}.jsonl','memory'),note='旧长历史版，逐条调用 validate_chunks。与 Oracle 题号交集为全部 360 题')
        if n==7:return derive(x,'calibration','old.runs',('calibration','o/calibration.py::batch','R/E2/runs.jsonl'))
        if n>=8:return hist_more(x,'cal.'+['early.clip','early.primary_clip','oracle.clip'][n-8],
            's/run_lme10_pilot_step.py::summarize_lme10','R/E2/runs.jsonl + '+LO+'runs.jsonl',note='按 Full 的 meta.full_history_truncated 计运行')
    if l==220 and n>=3:
        key=['oracle.primary','lme10.default_abs','lme10.correct_abs','lme10.default_abs'][n-3]
        if n==4:return use(x,'calibration','lme10.longmemeval.abstention_secondary.n_rows',('calibration','i/experiments/cells.py::write_lme_abstention_secondary + o/calibration.py::batch',L10+'runs.jsonl'))
        return hist_more(x,'cal.'+key,'i/experiments/cells.py::write_lme_abstention_secondary',LO+'runs.jsonl + '+L10+'runs.jsonl',
                 ref=None,mode='derived',note='按 _abs 和条件直接计数，原字段为比例或补集' if n in [3,5] else '按 _abs 计数')
    if l==222:
        return hist_more(x,'cal.'+k.split('parse_failures.')[-1],'i/experiments/cells.py::E2',C11+'runs.jsonl',ref=None,mode='rounded',recorded=origin(x),
            note='分母为 steps 字段，解析中止有补足步数。实际转录默认 39,416、Full 4,354、无笔记 4,826')
    if s.startswith(CO) and s.endswith('_summary.json'):return calrow(x)
    if l==260:
        m=M[n-1];r=csvrow(x); assert m in r['col']
        count=int(sum(get('order_replay','all.confusion')[n-1]))
        q=float(Decimal(r['value'])/100)
        assert count==1000
        return use(x,'order_replay','all.recall.'+m,CV,scale=100,ref=q,mode='fit',tolerance=1e-10,raw='按分母还原',note='每类 1,000 篇，五折。另按现行 E11 排序得到 '+str(get('char','all.confusion')[n-1][n-1])+'/1,000')
    if l==261:return use(x,'bert_counts','all.reports.cv.'+k,('authors','i/attribution.py::_report + o/authors.py::metrics',
         'R/E11/modernbert_cv_all.json::reports.cv.confusion + '+NOTES),scale=100,note='仅从混淆矩阵复核召回率')
    if k=='pooled.own_rank':return use(x,'panel','own_mean',E2,ref=np.mean(list(old(x).values()) if isinstance(old(x),dict) else old(x)),raw='推导',note='六个列内名次均值')
    if l==409:
        return use(x,'distance',('archived.' if n<=2 else 'current.')+k.split('.')[-1],DIST,scale=100 if '%' in x.val else 1,note='从指定版本混淆矩阵重计')
    if l==411 and n in [2,3]:return derive(x,'distance','changed_pairs' if n==2 else 'changed_rows',DIST,note='替换混淆矩阵导致距离变化，不替换主分析输入')
    if l in range(415,424):
        a,b=re.findall(r'M\d',x.row)
        target='current' if n==3 else 'archived'
        opt={}
        if n==1:
            d=csvrow(x)
            assert {d['writer'],d['reader']}=={a,b}
            opt.update(ref=d['dist'],why=neutral(x)+'.dist')
        else:opt.update(ref=None,mode='derived')
        return use(x,'distance',target+'.dist.'+a+'.'+b,DIST,**opt,note='1 减两个方向的误认率均值，对角置零')
    if l==459 and n==5:return derive(x,'analysis',k,ppath(k),fn=lambda v:v*12,note='982×6×2')
    if s=='D/e4_confirmatory_sensitivity.csv' and l in [517,518,519]:
        t=csvrow(x)['cohort'];a='2.0' if n==6 else '1.5';col='p_tost_'+a.replace('.','_')+'pp'
        pref='matrices.'+t+'.paired_t_tost.tost'
        return use(x,'section1',pref,MATRIX,fn=lambda t:t['pm_'+a+'pp']['p_tost'],ref=csvrow(x)[col],why=neutral(x)+'.'+col,
                   evidence='section1.json::'+pref+'["pm_'+a+'pp"].p_tost')
    if l==529 and n==1:return hist_more(x,'flagged','i/experiments/cells.py::E4',HIST,note='每个读写格解析中止率 ≥2%，均为 M4 读取')
    if l==559 and n in [2,4]:return hist_more(x,'truncated' if n==2 else 'primary_truncated','i/experiments/cells.py::E4',NOTES)
    if l==673:return hist_more(x,'fragments','o/more_history.py::other',s,ref=None,mode='derived',note='对隔离清单计条，不恢复缺失正文')
    if s=='R/E9/content.jsonl':
        return hist_more(x,'content.'+('LME_P2' if l==843 else 'fact_hits' if n==2 else 'n_claims'),'i/experiments/analyses.py::E9','S!R/E9/content.jsonl',
                note='含 _abs 的 P2 记录，完整配对另计' if l==843 else 'medium 默认原文，排除 _abs')
    if l==796:
        name=['naive_se_kfr','se_kfr'][n-1]
        return use(x,'混合/rfull','E9/kfr_hall_iw_sensitivity.longmemeval.'+name,fit_route('E9'),ref=csvrow(x)[name],mode='fit',why=neutral(x)+'.'+name)
    if s.startswith('R/E15/protocol_'):return use(x,'additional','E15.n_items',('extra_data','o/extra_data.py::paneldata','S!R/E15/runs.jsonl'))
    if s.startswith('R/E16_R2/') or l==940:
        if l==940:
            key=['alfworld.processed','alfworld.eligible','musique.processed','alfworld.overlap','musique.overlap'][n-1]
            return derive(x,'source16',key,RESAMPLE,note='逐分片清点及与原测试前 150 题比 ID，MSQ 共 12 个分片')
        if k=='runs_seeded':return use(x,'source16','longmemeval.runs_seeded',RESAMPLE,note='逐键核验与 E4 的成功标记相同')
        t=Path(s).stem.removeprefix('protocol_')
        return use(x,'source16',t+'.n_items',RESAMPLE,note='实际换源集实例数，含拒答')

def gfroute(x,rt,folder=None):
    folder=folder or short(x.src).split('/')[1]
    if rt==GCHK:
        up=f'V/{folder}/check_M*.json' if folder in ('pilot','pilot_b') else f'V/{folder}/checks/*.json + V/{folder}/preflights.json'
        return rt[0],rt[1],up
    return (rt[0],rt[1],rt[2].replace('{批次}',folder))
def sumwrite(x,field,scope=None):
    split=scope or short(x.src).split('/')[1]
    root='graphs/'+split+'/diagnostics'
    fn=lambda u:sum(d[field] for b,d in u.items() if re.fullmatch('b[0-9]+',b))
    return derive(x,root,'writing',gpath(split+'/diagnostics.json'),fn=fn,note='五档初稿的 '+field+' 求和',evidence=root+'.json::Σ writing.b*.'+field)
def rev_graph(x,idx):
    s=short(x.src);k=x.key;l=x.line;n=x.nth
    if s=='v/design.py':
        if l in [77,1175,1372]:
            return derive(x,'graphs/test-d/details','edges' if l==1175 and n==1 else 'words',('graphs','v/design.py::verify_note + o/graphs.py::writer_check',TEST))
    if s=='v/stats.py':return derive(x,'cross','tost_pp',PROTO,note='等效边界按百分点表示')
    if l==1042:return derive(x,'extras',['preflight.first.correct','preflight.first.n','preflight.second.correct'][n-1],
             ('extras','o/extras.py::extra','V/pilot/{attempts/check_M3_initial,check_M3}.json::a,b'))
    if l==1044:return derive(x,'more_graphs','cache.pilot.'+['rows','notes','retry'][n-1],('more_graphs','v/worker.py::choose + o/more_graphs.py::cache','V/pilot/write_M*.json'))
    if l==1052 and n<3:return derive(x,'extras','n.pilot_b.'+('ballots' if n==1 else 'notes'),EX)
    if k=='gates' and l in [1054,1088]:
        split=s.split('/')[1]
        taken=n==(9 if l==1054 else 10)
        return derive(x,'graphs/'+split+'/score','gates',gpath(split+'/score.json'),fn=lambda a:sum(a.values()) if taken else len(a),
                   note='通过项数' if taken else '门槛总数')
    if l in [1054,1088] and k in ['power.sd','power.upper_sd']:
        return sameleaf(x,'graphs/'+s[2:-5],gpath(s[2:]),scale=100)
    if l==1118 and s=='v/routing.py':return derive(x,'extras','bridge',('extras','v/bridge.py::specs + o/extras.py::extra','V/bridge/read_M*.json'))
    if s=='v/preflight.py' and x.rid==27:return derive(x,'extras','guard',('extras','v/ledger.py::verify_preflights + o/extras.py::extra','V/pilot-d/checks/*.json'))
    if s=='v/verify_d.py' and x.rid==27:return derive(x,'extras','minimum_distinct',('extras','v/score.py::style_check + o/extras.py::extra','V/pilot-d/choices_M*.json'))
    if l==1228 and s=='m/analyze.py':return derive(x,'extras','spare_paths',('extras','m/analyze.py::missing_edge + o/extras.py::extra','V/test-d/cases.json'))
    if l==1278 and n<=3:return sumwrite(x,['n','menu_hits','selected_hits'][n-1])
    if l==1331 and n>=4:
        key=['plus','minus','wrong_change','own','other'][n-4]
        return derive(x,'cross','framing.'+key,CROSS,note='配对两个标签的逐终点正确性。换答仍错项另减去正负转移')
    if s=='V/pairing/predictor.json':
        return use(x,'panel','foreign',PANEL,ref=len(old(x)),raw='推导',note='跨家族有向单元数')
    if l==1434:
        if n==1:return sameleaf(x,'analysis',ppath(k))
        key='swap.'+('n' if n==2 else 'tolerance')
        return derive(x,'more_graphs',key,('more_graphs','m/analyze.py::swaps + o/more_graphs.py::swapcheck',
                     'P/Supplement.zip!outcomes.npz + m/analyze.py'),note='逐矩阵比较调整差和互换加权和，最大绝对误差 1.21×10⁻¹⁵')
    if l==1510 and s=='m/analyze.py':return derive(x,'extras','quantiles['+str(n-2)+']',('extras','m/analyze.py::bounds + o/extras.py::extra','m/analyze.py::bounds'))
    if l==1560 and n in [2,3]:
        return derive(x,'extras','notation.'+('domain_n' if n==2 else 'option_n'),('extras','v/notation.py::layout + o/extras.py::extra','V/notation/cases.json'))
    if l==1572 and n in [1,5]:
        return derive(x,'extras','notation.'+('chains' if n==1 else 'words'),('extras','v/notation.py::render,calibrate + o/extras.py::extra','V/notation/{cases,profile}.json + V/pilot_b/write_M*.json'))
    if l==1593 and n==3:return derive(x,'graphs/order/details','balanced',GORD,fn=lambda r:min(r.values()),note='按域和选项分组，全组相同')
    if l==1595 and n==1:return derive(x,'graphs/order/details','edges',GORD)
    if k=='comparisons.adjacent_minus_shuffled.by_reader':
        return derive(x,'graphs/order/details','reader_increases',GORD,note='按相邻减随机大于零计读者')
    if x.rid in [26,32,38] and s.startswith('V/') and s.endswith(('/score.json','/diagnostics.json')) and ('%' in x.val or k.endswith('.estimate')):
        return sameleaf(x,'graphs/'+s[2:-5],gpath(s[2:]),scale=100)
def latest(x,idx):
    s=short(x.src);k=x.key;l=x.line;n=x.nth
    if x.rid==41:
        r=('more_history','i/tasks/musique.py::MuSiQue.evaluate_episode + o/more_history.py::compare_source',
           'S!R/E1/source_episodes_musique_S.jsonl + S!I/data/instances/musique/{dev_source_v1,dev}.jsonl + I/data/raw/musique/musique_ans_v1.0_dev.jsonl')
        return sameleaf(x,'source41',r,note='按相同题号比较两个提示。两版独立冻结开发划分')
    if x.rid==42:
        rt=('interventions','s/run_e19_protocol.py::stage_score,matrix_metrics','R/E19_dev/{runs,summaries}.jsonl + '+INST)
        if l==64 or (l==1694 and n<3):
            field=('writer_stats.n' if n==1 else 'n_primary_runs') if l==64 else ('n_instances' if n==1 else 'n_primary')
            scale=1 if l==64 else (36 if n==1 else 30)
            def f(v):return sum(peek(v[t]['default'],field)*scale for t in TASKS)
            return derive(x,'interventions/E19_dev','tasks',rt,fn=f,ref=f(old(x,'tasks')),note=f'三任务 default.{field} 分别乘 {scale} 后相加',
                          evidence='interventions/E19_dev.json::Σ tasks.*.default.'+field+' ×'+str(scale))
        if l==1694 and n==4:return derive(x,'cross','ci95',('cross','s/run_e19_protocol.py::matrix_metrics + o/cross.py::paperproof','s/run_e19_protocol.py::L497-L508'))
    if x.rid==43:
        if l==1710:
            return derive(x,'more_graphs','replication.'+('conditions' if n==1 else 'differences'),RR,note='按各混淆矩阵对角和检测变化')
        if l in [1714,1715,1716]:
            prefix='replication.cv.'+k.split('.')[1]+'.'+k.split('.')[2]
            p=prefix+'.'+['n','frozen_hits','delta'][n-1]
            rt=('more_graphs','v/legacy.py::attribution + o/more_graphs.py::recheck',NOTES+' + V/E1.json::variants + A/acl02-v2-replication-20261212/E1.json')
            return derive(x,'more_graphs',p,rt,note='该列统计冻结命中或两次命中数之差，复拟合本身见 R05')
        if s=='V/refit.json':
            if k.startswith('rows.'):return sameleaf(x,'混合/refit',GLMM)
            if k.endswith('.generated'):return use(x,'more_graphs','replication.local.entries.'+k.split('.')[1],RR)
            return derive(x,'more_graphs','replication.server.'+('matched' if l==1718 and n==8 else 'total'),RR,note='逐格比对服务器输出和更早的 V1 原表')
        if s.endswith('local-refit.json'):
            if k=='cells':return derive(x,'more_graphs','replication.local.'+('matched' if n==10 else 'total'),RR,note='按本机重拟合文本和 V1 原表计完全一致数及格数')
            return sameleaf(x,'混合/refit',GLMM,note='相对 V1 原始数值表的本机最大绝对差')
    if x.rid==44:
        if l==1728:return derive(x,'more_graphs','checks.test-d.per_trial',gfroute(x,GCHK,'test-d'),note='每个短答复测的提示数')
        if l in range(1732,1740) and n in [4,5]:
            folder=['pilot','pilot_b','pilot-c','notation','bridge','order','pilot-d','test-d'][l-1732]
            return derive(x,'more_graphs','checks.'+folder+('.correct' if n==4 else '.n'),gfroute(x,GCHK,folder),note='逐次比较两轮短答。仅合计获准部署')
        if l==1741:
            if n in [1,2]:return use(x,'extras','preflight.'+('first' if n==1 else 'second')+'.correct',('extras','o/extras.py::extra','V/pilot/{attempts/check_M3_initial,check_M3}.json'))
            folder=s.split('/')[1]
            if n==7:return derive(x,'more_graphs','checks.test-d.accepted',gfroute(x,GCHK))
            return use(x,'more_graphs','checks.'+folder+'.'+k,gfroute(x,GCHK),note='按原始两列比较，拒绝部署另查块数')
        if l==1743:
            if n==12:
                return mis(x,GREC,'整块全部一致。缺失中断时的缓存 SQLite，无法核对 2,844 条未成块输出，不能确认全体零分歧',
                           key='graphs/test-d/details.json::recovery.attempts[*].block_disagreements（部分）')
            if n in [9,10,11]:
                return derive(x,'more_graphs','recovery.'+{9:'preserved',10:'partial',11:'min_short'}[n],GREC,
                      note='逐份短答重计，取四个结果的最小数' if n==11 else '按两个任务的归档未成块计数复核加总，未成块内容无法检验')
            opt={'scale':100,'note':'另核对 deployments 最后一次运行的平台回执'} if n<=2 else {}
            if n in [7,8]:opt.update(note='整块独立去重，未成块数采用已存 partial_prompts。只复核计数关系')
            return use(x,'more_graphs','recovery.'+k,GREC,**opt)
    if x.rid==45:
        if l==67 and n==2:return derive(x,'extras','n.test-d.notes',EX)
        if l in range(1755,1759):
            split=s.split('/')[1]
            field=['unique_prompts','duplicated_groups','text_disagreement','answer_disagreement','explicit_answer_disagreement','cache_diff'][n-1]
            rt=gfroute(x,GCACHE) if n==6 else ('more_graphs','v/diagnostics.py::run + o/more_graphs.py::cache',f'V/{split}/read_M*.json')
            return derive(x,'more_graphs',f'cache.{split}.'+field,rt,note='对 per_arm 计数求和并核对 main，缺原缓存，不检验单条文本' if n==6 else '逐读者汇总')
        if l==1760:
            name='pilot_b' if n<5 else 'test-d'
            key=['n','parse_failures.M1','parse_failures.M2','parse_failures.M3','per_reader_unique_prompts','per_reader_duplicated_groups'][n-1]
            return derive(x,'more_graphs',f'cache.{name}.'+key,('more_graphs','o/graphs.py::pilots,analyze_d + o/more_graphs.py::cache',f'V/{name}/read_M*.json'))
        if l==1762 and n<=3:
            k='cap' if n==1 else 'finishes.'+('M1' if n==2 else 'M5')
            if n==1:return derive(x,'more_graphs','cache.test-d.cap',('more_graphs','v/worker.py::summarize + o/more_graphs.py::cache','v/worker.py + V/test-d/cache_audit.json::write'))
            return use(x,'more_graphs','cache.test-d.'+k,gfroute(x,GCACHE),note='对分条件结束原因计数求和，未重判每次停止原因')
    if x.rid==46:
        if l==1770:return derive(x,'cross','ci95' if n==1 else 'tost_pp',('cross','v/verify_results.py::interval + v/stats.py::describe','v/verify_results.py::L114-L123'),note='图级 t 区间与双单侧等效检验界限')
        if l==68 and n==2:return sumwrite(x,'n')
        if s=='v/design.py':
            split=['pilot_b','pilot-c','pilot-d'][(l-1774)//5]
            i=(l-1774)%5
            return derive(x,'extras',f'n.{split}.budget[{i}]',('extras','v/design.py::BUDGETS + o/extras.py::extra',f'V/{split}/write_M*.json'))
        if l==1790:
            f='writing' if n==1 else k
            def total(rec):return sum(a['menu_hits'] for b,a in rec.items() if b.startswith('b')) if n==1 else rec
            a=[total(get('graphs/'+split+'/diagnostics',f)) for split in ['pilot_b','pilot-c','pilot-d']]
            assert min(a)==max(a)
            return assess(x,'graphs','v/diagnostics.py::run + o/revisions.py::latest','V/{pilot_b,pilot-c,pilot-d}/{write_M*,read_M*}.json',
                   max(a),ref=None,mode='derived',key='graphs/{pilot_b,pilot-c,pilot-d}/diagnostics.json::'+f,note='三个先导批各自核对后取最大数')
    if x.rid==47 and k.startswith('positions.'):
        val=k.split('.')
        absent=x.header.strip() in ('A','B','C','D') and len(val)==3
        field=x.header.strip() if absent else (val[3] if len(val)>3 else 'total')
        key=val[1]+'.positions.'+val[2]+'.'+field
        return derive(x,'more_graphs','readers.'+key,('more_graphs','v/score_d.py::score + o/more_graphs.py::reader','V/test-d/read_M*.json'),
              ref=(old(x).get(field,0) if absent else (sum(old(x).values()) if len(val)==3 else old(x))),note='按原始分段回答计，缺席字母按零')
    if x.rid==48:
        if l==70:return derive(x,'graphs/test-d/score',k,GPR,fn=lambda q:q//6,note='六位读者均分')
        if l==1835:
            if n==1:return sameleaf(x,'graphs/test-d/independent',gpath('test-d/independent.json'))
            if n==2:return derive(x,'graphs/test-d/score',k,GPR,fn=len,note='矩阵行数')
            return derive(x,'graphs/test-d/details','starts',GPR)
        if n in (3,6):
            a=k.split('.')[1]
            earlier=k.rsplit('.',1)[0]+('.explicit' if n==3 else '.other_label')
            return use(x,'more_graphs','readers.'+a+('.missing' if n==3 else '.frame'),
                  ('more_graphs','v/verify_d.py::run + o/more_graphs.py::reader',TEST),scale=100,
                  ref=old(x)-old(x,earlier),raw='推导',note='先相减后折算 pp')
        return sameleaf(x,'graphs/test-d/independent',gpath('test-d/independent.json'),scale=100)

