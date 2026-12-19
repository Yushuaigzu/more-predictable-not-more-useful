"""R01 和 R03。能从分子分母复核的比率与缺失逐对文本的命中数分开计。"""
from routes import *
Z0='R/E0/'
CO='R/E2/calibration/'
C11=CO+'e2_c11_alf_msq/E2/'
LO=CO+'lme_oracle_pilot/E2/'
L10=CO+'lme10_pilot/E2/'
EL='i/experiments/checks.py::'
def envrow(x):
    src=short(x.src)
    if src.endswith('/T00.csv'):
        k={'11.1':'resolved','71.1':'smoke','71.2':'models.M1.n','71.3':'minimum',
           '92.5':'cached','92.6':'retrieved','92.7':'matched','92.8':'groups','92.9':'threshold',
           '92.10':'min_rate','92.11':'cond_min'}[x.sid]
        if k=='matched':
            return derive(x,'games','matched',('environment',EL+'check_replay + o/environment.py::games','S!R/E1/source_episodes_alfworld_S.jsonl + S!I/data/instances/alfworld/test.jsonl + 本地 ALF 游戏文件'),note='前 100 个不同游戏逐动作回放，核对每步观察')
        pre=x.line<92 or k=='cached'
        inp='R/E0/model_*.json + I/configs/models.yaml' if pre else ('S!R/E1/source_episodes_{alfworld,musique}_S.jsonl + S!R/E3/runs.jsonl')
        if k=='retrieved':inp='S!I/data/instances/musique/test.jsonl'
        if k.endswith('.n'):inp='R/E0/check_M*_{a,b}.sqlite'
        rt=('environment',EL+('report_pre' if pre else ('check_retrieval' if k=='retrieved' else 'post,parser_coverage'))+' + o/environment.py::checks0',inp)
        msg={'smoke':'逐份检查版本与通过凭证，未重新推理','resolved':'汇总版本回执，未访问服务','cached':'加总六份 cache_replayed 回执，未重启推理服务',
             'threshold':'按检查脚本复核最低回合数','minimum':'通过门槛','models.M1.n':'六组初查缓存每对均有 200 个同键请求','retrieved':'每题独立建两次 BM25 索引'}.get(k,'按有效回合重计')
        return derive(x,'env',k,rt,scale=100 if '%' in x.val else 1,note=msg)
    if src==Z0+'serial_adoption.json':
        m=x.key.split('.')[1]
        if x.key.endswith('matched'):
            loc=f'@/server/operations/idle_pool/E0_serial_{m}/attempt_3/'
            rt=('nine','o/nine.py::prompts0,serial + o/extra_data.py::check_pairs',
                f'R/operations/idle_pool/E0_serial_{m}/status.json + R/E0/serial_adoption.json + '+loc+'{deployment,runtime}.json + '+loc+'checks/E0/check_'+m+'_{a,b}.sqlite')
            return use(x,'九项/复核证据',f'serial.{m}.identical',rt,note='重建 200 个请求键，核对修订、时窗、两轮响应标识并逐对比文本')
        return use(x,'env',f'models.{m}.rate',('environment',EL+'pre + o/environment.py::checks0',f'R/E0/check_{m}_{{a,b}}.sqlite'),scale=100,note='初测的两份缓存逐键比较 text')
    if '/model_' in src:
        m=Path(src).stem.split('_')[1]
        k=f'models.{m}.'
        if m in M:
            if m in ['M5','M6']:
                return use(x,'env',k+'from_receipt',('environment',EL+'report_pre + o/environment.py::checks0','R/E0/serial_adoption.json::models.'+m+'.{matched,compared}'),scale=100,note='固定串行重测计数，复核除法。命中数本身见 R01 的串行复测行')
            return use(x,'env',k+'rate',('environment',EL+'pre + o/environment.py::checks0',f'R/E0/check_{m}_{{a,b}}.sqlite'),scale=100,note='两份缓存逐键比较 text')
        fn='run_e15_prep' if m in ['X2','X3'] else 'tier2_common'
        code='s/'+fn+'.py::'+('run_e15_determinism' if m in ['X2','X3'] else 'run_model_determinism')
        rt=('extra_data',code+' + o/extra_data.py::check_pairs','s/'+fn+'.py::prompts + '+src)
        if x.key=='n_pairs':return use(x,'additional','E0.'+fn+'.prompts',rt,note='n_pairs 定义为提示列表长度，重建种子 13 列表并去重')
        if x.key=='identical':return mis(x,('nine',rt[1]+' + o/nine.py::auxiliary',rt[2]),'仅有汇总回执，无法独立复算')
        return use(x,'env',k+'from_receipt',('environment',code+' + o/environment.py::checks0',src+'::{identical,n_pairs}'),scale=100,note='按回执计数复核除法，命中数未复核')
def calrow(x):
    src=short(x.src);key=x.key
    fn='o/calibration.py::'
    def route(base,what='batch',script='i/experiments/cells.py::matrix_stats',raw='{runs,summaries}.jsonl'):
        return ('calibration',script+' + '+fn+what,base+raw)
    one=route(C11)
    joined=route(C11+'{runs,summaries}.jsonl + '+LO)
    typ=fn+'batch'
    if x.sid in ['13.1','121.2','121.3','121.4']:
        k='selected_'+('cells' if x.sid=='121.2' else 'notes' if x.sid=='121.3' else 'runs')
        return derive(x,'calibration',k,joined,note='按实际开发三人面板，ALF、MSQ 用 C11，LME 用 Oracle')
    if src.startswith(CO+'alfworld_cap50'):
        return use(x,'calibration','cap.'+key,('calibration','s/check_alfworld_cap.py::main + '+fn+'pilot','R/E2/runs.jsonl + '+CO+'alfworld_cap50/E2/runs.jsonl'),note='同题同读者。步数上限另核实最长轨迹')
    for base,k,code in [('pilot_alfworld_m4_full','m4','s/check_alfworld_prompt.py::setup'),('pilot_alfworld_reader_prompt','prompt','s/check_alfworld_prompt.py::measurement'),('ab_mistral_system_role','ab','s/ab_mistral_system_role.py::summarize_condition')]:
        if src.startswith(CO+base+'/'):
            path=CO+base+'/runs.jsonl'
            if x.sid=='157.3':path+=' + '+CO+'pilot_alfworld_reader_prompt/plan.json'
            rt=('calibration',code+' + '+fn+'pilot,reduce_arms',path)
            if key.endswith('delta_pp'):return hist(x,'calibration',k+'.'+key,rt,recorded=origin(x),note='逐题配对后按成功次数差除以题数')
            return use(x,'calibration',k+'.'+key,rt,scale=100 if '%' in x.val else 1,note='按同一实例编号配对' if k!='m4' else '以相同 60 题和预定通过区间核对')
    if src.endswith('_summary.json'):
        if src.startswith(C11):k='c11.'+key;rt=route(C11,'batch,pair_ci','i/metrics.py::bootstrap,handoff_retention_summary')
        else:
            o=src.startswith(LO)
            k=('oracle.' if o else 'lme10.')+'longmemeval.'+key.replace('budgets_primary','budgets')
            rt=route(LO if o else L10,'batch','s/run_lme10_pilot_step.py::summarize_lme10')
        if 'ci95' in key:note='按题配对重抽 2,000 次，种子 13。HR 的 None 和 Full 同步重抽'
        elif 'truncation' in key:note='截断分母含 _abs'
        elif 'longmemeval' in k:note='主分析排除 _abs，弃答另计'
        else:note='逐题重建三人面板，原汇总仅存有限小数位'
        if 'n_rows' in key or key.startswith('n_'):return use(x,'calibration',k,rt,note=note)
        return hist(x,'calibration',k,rt,recorded=origin(x),note=note)
    if src=='R/cells/T03.csv':
        t=TASKS[x.line-137]
        if x.nth<=3:
            return derive(x,'calibration',('oracle.' if t==TASKS[2] else 'c11.')+t+'.words.'+['tight','medium','loose'][x.nth-1],route(LO if t==TASKS[2] else C11),ref=csvrow(x)['value'],note='按 summaries.budget_words 核对相应档位和协议')
        which='nominal' if x.nth in [11,7] else 'effective'
        return derive(x,'calibration','chosen.'+t+'.'+which,('calibration','a/power.R::idx_ok + '+fn+'choices',CO+'{e2_c11_alf_msq,lme_oracle_pilot}/E2/glmm_input.csv'),ref=re.findall(r'\d+',csvrow(x)['value'])[int(which=='effective')],note='首个功效达到 0.8 的档，LME 报名义及有效数')
    if x.sid=='179.9':
        return derive(x,'calibration','chosen.max_su',('calibration','a/power.R::MAX_SU + '+fn+'choices','a/power.R + '+L10+'power_longmemeval_c9.csv'),note='脚本退化判定阈值')
    if x.sid in ['141.1','190.1','190.2'] or src.endswith('.csv'):
        early=x.line>=190
        if x.sid in ['141.1','190.1','190.2']:
            stem='alfworld' if early else 'power_alfworld_c11'
            f=CO+'power_feasibility/alfworld.csv' if early else C11+'power_alfworld_c11.csv'
            j=0;col='nsim' if x.sid=='190.1' else 'target_marginal_delta_pp'
            v=origin(x) or csvsrc(R+f[2:])[0][col]
        else:
            stem=Path(src).stem
            if x.sid=='141.2':col='nsim'
            elif x.sid in ['179.8','190.3'] or (x.nth==1 and not early):col='instance_sd'
            else:col='power' if '%' in x.val else 'n'
            v=csvrow(x)[col];j=int(x.key[1:])-2
        base='R/E2/' if early else L10 if 'c9' in stem else LO if 'oracle' in stem else C11
        rt=('power','a/power.R'+('@6dba79a' if early else '')+'::estimate_power,sim_one + o/power.py::powers',base+'glmm_input.csv ← '+base+'runs.jsonl')
        msg='退化拟合。只能作为开发史' if stem in ['longmemeval','power_longmemeval_c9'] else ('早期可行性，按 6dba79a' if early else '本地 R/lme4')
        return use(x,'power/'+stem,'rows['+str(j)+'].'+col,rt,ref=v,scale=100 if col=='power' else 1,
                 why=neutral(x)+('.'+col if src.endswith('.csv') else ''),mode='fit' if col=='instance_sd' else 'strict',note=msg)
    if x.sid in ['179.1','179.2']:
        return derive(x,'calibration','chosen.sessions.'+('sessions_per_chunk' if x.nth==1 else 'max_sessions'),('calibration',fn+'choices',L10+'protocol_longmemeval.json::task_config'),note='按限会话版协议复核')
    if '/protocol_' in src:
        t=Path(src).stem.removeprefix('protocol_')
        pref='old' if src.startswith('R/E2/protocol_') else 'lme10' if src.startswith(L10) else 'oracle' if t==TASKS[2] else 'c11'
        path=dict(old='R/E2/',lme10=L10,oracle=LO,c11=C11)[pref]
        return use(x,'calibration',pref+'.'+t+'.words.'+key.split('.')[-1],route(path),note='以实际笔记预算交叉核验')
    if x.sid in ['179.5','179.6']:
        return derive(x,'calibration',('lme10.' if x.nth==5 else 'oracle.')+'runs',route(L10 if x.nth==5 else LO))
    if x.line in [153,154,155,179]:
        t=TASKS[x.line-153] if x.line<156 else 'longmemeval'
        k='truncation.medium.all_truncated_pct' if x.line==179 else 'budgets.medium.'+('n' if x.nth==1 else 'mean_pct')
        return derive(x,'calibration','old.'+t+'.'+k,route('R/E2/'),note='原 E2，限 medium 主样本。截断率含弃答')
    if x.line in range(172,178) or x.line in [133,168]:
        multi=src.startswith(CO+'full_multiline_v2/') or x.sid=='133.2'
        t='alfworld' if x.line in range(172,175) else 'musique'
        m=['M1','M3','M5'][(x.line-172)%3] if x.line!=133 else 'M1'
        k=('multiline.bounds.'+t+'.' if multi else 'old.'+t+'.bounds.full.')+m
        if x.line==168:k='multiline.runs'
        base=CO+'full_multiline_v2/E2/runs.jsonl' if multi else 'R/E2/runs.jsonl'
        return derive(x,'calibration',k,('calibration',fn+('pilot' if multi else 'batch'),base),note='Full 按任务和读者筛选，行号为包络范围')

