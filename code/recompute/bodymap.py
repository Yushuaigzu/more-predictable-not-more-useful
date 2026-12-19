"""记录概览、R02/04/10 和通用设计值。优先取有完整精度的上游。"""
from routes import *
CV=('authors','s/run_e11_post_e10_safe.py::run_e11_post_e10_safe + i/attribution.py::char_ngram_cv + o/legacy_order.py::run','S!R/{E4,E10}/summaries.jsonl')
EX=('extras','o/extras.py::extra','V/{pilot_b,pilot-c,pilot-d,test-d}/write_M*.json')
def designs(x):
    if x.sid=='5.1':return derive(x,'extras','groups',('extras','o/parse.py::parse','final_prep_2026-12-14/实验结果记录.md'),note='数独立 R 标题')
    if x.sid in ('55.4','59.1','59.2','417.1','417.2','434.2','434.3','1076.6','1076.10'):
        k={'55.4':'tasks','59.1':'ci95','59.2':'ci90','417.1':'alpha','417.2':'min_pass',
            '434.2':'ci90','434.3':'narrow_pp','1076.6':'ci90','1076.10':'tost_pp'}[x.sid]
        return derive(x,'cross',k,PROTO,note='方案与实现复核，界限单位 pp' if k.endswith('pp') else '方案或区间水平')
    if x.src.endswith('/design.py'):
        if x.sid=='1185.3':return derive(x,'extras','updates',('extras','v/design.py::worlds + o/extras.py::extra','V/test-d/cases.json::[*].updates'))
        s={24:'pilot_b',25:'pilot-c',27:'pilot-d'}.get(x.rid,'test-d')
        if x.line==1145:index=0 if x.nth==3 else 4
        elif x.line==1267:index=0
        else:index=next(x.line-v for v in [969,1001,1052,1151,1161,1171,1333,1380,1395,1410,1423] if v<=x.line<v+5)
        return derive(x,'extras',f'n.{s}.budget[{index}]',('extras','v/design.py::BUDGETS + o/extras.py::extra','V/'+s+'/write_M*.json::rows[*].notes'),note='各作者、各图的词数上限')
    if x.sid=='1482.3':return derive(x,'graphs/order/details','balanced',GORD,fn=lambda v:min(v.values()),note='域×正确选项的八个数均相同')
    if x.sid=='1484.1':return derive(x,'graphs/order/details','edges',GORD)
    if x.sid in ('953.1','953.2','953.3'):
        return derive(x,'extras',['preflight.first.correct','preflight.first.n','preflight.second.correct'][x.nth-1],
             ('extras','o/extras.py::extra','V/pilot/{attempts/check_M3_initial,check_M3}.json::a,b'))
    if x.line==961 and x.nth<=2:return derive(x,'extras','n.pilot_b.'+['ballots','notes'][x.nth-1],EX)
    a={'1023.1':('bridge','v/bridge.py::specs','V/bridge/read_M*.json'),
         '1040.3':('guard','v/ledger.py::verify_preflights','V/pilot-d/checks/*.json'),
         '1042.4':('minimum_distinct','v/score.py::style_check','V/pilot-d/choices_M*.json'),
         '1129.1':('spare_paths','m/analyze.py::missing_edge','V/test-d/cases.json'),
         '1401.2':('quantiles[0]','m/analyze.py::bounds','m/analyze.py::resample'),
         '1401.3':('quantiles[1]','m/analyze.py::bounds','m/analyze.py::resample'),
         '1443.2':('n.pilot_b.n','v/notation.py::calibrate','V/pilot_b/write_M*.json'),
         '1451.2':('notation.domain_n','v/notation.py::layout','V/notation/cases.json'),
         '1451.3':('notation.option_n','v/notation.py::layout','V/notation/cases.json'),
         '1463.1':('notation.chains','v/notation.py::calibrate','V/pilot_b/write_M*.json'),
         '1463.5':('notation.words','v/notation.py::render','V/notation/cases.json + V/notation/profile.json')}
    if x.sid in a:
        k,code,up=a[x.sid];return derive(x,'extras',k,('extras',code+' + o/extras.py::extra',up))
    if x.sid=='1267.2':return derive(x,'graphs/test-d/details','words',('graphs','v/design.py::render,verify_note',TEST))
def samplemap(x):
    i=x.sid
    if x.src.endswith('/T01.csv'):
        key={'106.1':'alfworld.source_n','106.2':'alfworld.success','106.7':'alfworld.words','106.8':'alfworld.sd',
            '107.1':'musique.source_n','107.2':'musique.success','107.7':'musique.content','107.8':'musique.sd0',
            '108.6':'longmemeval.words','108.7':'longmemeval.sd1','110.3':'alfworld.steps','110.4':'alfworld.remain',
            '112.12':'musique.source_split.train','112.13':'musique.hops.3','112.14':'musique.hops.4','113.4':'longmemeval.test_abs'}[i]
        msg={'106.7':'T01 原用偶数舍入，按任务规则从 466.5 直接取整。','107.1':'官方开发与训练两批求和，单看 source_log_musique 不完整',
             '107.2':'(319+988)÷(1165+3000)','107.7':'按正文计。带 render_prefix 标签为 375.835',
             '107.8':'按正文总体 SD。正文样本 SD 168.0044359570697 也显示 168，带标签总体 SD 171.76436701190383',
             '108.7':'样本 SD 可复现，cells.E1 的默认总体 SD 为 2407.8374543330137'}.get(i,'')
        if i in ('107.7','107.8','108.7'):
            orig={'107.7':'musique.words','107.8':'musique.sd','108.7':'longmemeval.sd'}[i]
            result=use(x,'sample',orig,('sample cross','i/experiments/cells.py::E1 + o/sample.py::samples + o/cross.py::variants',INST),
                ref=get('cross',key),raw='候选口径',note='原 CSV 仅整数，候选还原见 cross.json::'+key+'。'+msg)
            if result['status']=='不一致':result['cause']='统计口径'
            return result
        return hist(x,'sample',key,MSAMPLE if i in ['107.1','107.2'] else SAMPLE,note=msg,scale=100 if key.endswith('success') else 1)
    if i=='108.1':return derive(x,'sample','longmemeval.source_n',('sample','o/sample.py::samples','I/data/raw/longmemeval/longmemeval_s.json'))
    if x.line==112:
        prefix='first' if x.nth==1 else 'dev2' if 2<=x.nth<=5 else 'train'
        return use(x,'sample','musique.'+prefix+'.'+x.key,MSAMPLE)
    if x.line==113 and x.nth<3:
        return use(x,'sample',['longmemeval.dev_qa','longmemeval.dev_abs'][x.nth-1],SAMPLE)
    if x.line==113 and x.nth>=5:
        return derive(x,'lme_length',['test.chunk_counts.1','test.chunk_counts.2','test.max_full'][x.nth-5],LENGTH,note='按测试历史复建，不读取权重')
def authors(x):
    i=x.sid
    if i=='14.2':return derive(x,'cross','rewrites',('cross','o/cross.py::variants','S!R/E10/summaries.jsonl'))
    if i=='206.1':return derive(x,'order_replay','all.folds',CV,note='按实例分组复核五折，ALF 两个切点同折')
    if i=='206.2':return derive(x,'panel','chance',PANEL,scale=100,note='六类等概率')
    if i=='228.2':return derive(x,'cross','width',('cross','v/legacy.py::attribution + o/cross.py::variants',NOTES),note='[a-z]+ 字母段')
    if x.src.endswith('/T20.csv'):
        t=(TASKS+['all'])[x.line-210]
        k='accuracy' if x.nth==2 else 'macro_f1'
        scale=100 if x.nth==2 else 1
        if k=='accuracy' and t=='all':
            return use(x,'order_replay','all.accuracy',('authors',CV[1]+' + i/experiments/analyses.py::_fill_attr + o/boundaries.py::char',CV[2]),
                scale=100,ref=get('boundaries','char.share'),raw='按分母还原',mode='fit',why=neutral(x)+' ← R/cells/T20.csv::L31–L36',
                note='每类 1,000，召回率各唯一对应整数，合计 4,851/6,000。见 boundaries.json::char。历史入口 4,848/6,000。另按现行 E11 排序后为 4,849/6,000')
        if k=='accuracy' and t!='all':
            label=t+'|default|-|S|words|t0.0'
            return use(x,'order_replay',t+'.'+k,CV,scale=scale,ref=js(R+'E11/attribution_by_condition.json')[label],
                why=neutral(x)+' ← R/E11/attribution_by_condition.json::'+label)
        return hist(x,'order_replay',t+'.'+k,CV,scale=scale,recorded=float(csvrow(x)['value'])/scale)
    if x.src.endswith('/attribution_by_condition.json'):
        t=TASKS[x.nth-2];p='P'+str(x.line-216);k=t+'|default|'+p+'|S|words|t0.0'
        return use(x,'order_replay',f'{t}.extra.{p}.accuracy',CV,scale=100,ref=js(x.src)[k],why=neutral(x)+' → '+k,mode='fit',note='历史入口 421/900，完整 JSON 同哈希。现行 E11 先排序为 420/900，详见 char.json 和 repeat.json' if x.sid=='217.3' else '')
    if 'modernbert_cv_' in x.src:
        t=x.src.split('modernbert_cv_')[-1][:-5]
        f='bert_counts'
        rt=('authors','i/attribution.py::_report + o/authors.py::metrics',short(x.src)+'::reports.*.confusion + S!R/{E4,E10}/summaries.jsonl')
        if x.key.endswith('confusion'):return derive(x,f,t+'.'+x.key.replace('.confusion','.n'),rt,note='混淆矩阵各格求和，语料哈希一致')
        return use(x,f,t+'.'+x.key,rt,scale=100 if x.key.endswith('accuracy') else 1,note='按冻结混淆矩阵重计，未重新推理' if x.key!='n_texts' else '折外语料与摘要 SHA-256 均已核')
def c10(x):
    src=short(x.src)
    if src=='R/cells/T05.csv':
        t=(TASKS+['pooled'])[(x.nth-1)//2]
        k='trunc' if x.nth==7 else 'words' if x.nth%2 else 'first'
        scale=1 if k=='words' else 100
        return hist(x,'writing',t+'.'+x.row+'.'+k,('history','i/experiments/cells.py::E4 + o/history.py::matrices',NOTES),
            scale=scale,recorded=float(csvrow(x)['value'])/scale,note='原写作样本含拒答')
    if src=='R/cells/T09.csv':
        if x.line==417:
            if x.nth==3:return derive(x,'混合/refit','holm_passes',GLMM)
            return derive(x,'混合/rfull','E4/equivalence',GLMM,fn=len,note='任务行计数')
        if x.line==425:
            k=['odds_ratio','or_ci[0]','or_ci[1]'][x.nth-1]
            return hist(x,'混合/rfull','E4.pooled.self.'+k,GLMM,note='合并固定任务项。原表仅两位，列本机未舍入值')
        t=TASKS[x.line-429] if x.line<=431 else 'pooled_primary'
        col=['diagonal_pct','same_family_pct','cross_family_pct','delta_self_pp','boot_ci95_low_pp','boot_ci95_high_pp'][x.nth-1]
        k=['diagonal_mean_pct','same_family_mean_pct','cross_family_mean_pct','delta_self_pp','delta_self_boot_ci95_pp[0]','delta_self_boot_ci95_pp[1]'][x.nth-1]
        ref=next(r for r in csvsrc(DIAG+'e4_confirmatory_sensitivity.csv') if r['cohort']==t)
        return use(x,'section1','matrices.'+t+'.'+k,MATRIX,ref=ref[col],
            why=neutral(x)+' ← D/e4_confirmatory_sensitivity.csv::'+t+'.'+col,note='按题重抽，不混用聚类区间')
    if src=='R/E4/equivalence.csv':
        t=csvrow(x)['task'];col='upper_bound_pp' if x.line==434 else ['ci90_low_pp','ci90_high_pp','p_tost'][x.nth-3]
        return use(x,'混合/rfull','E4/equivalence.'+t+'.'+col,GLMM,ref=csvrow(x)[col],why=neutral(x)+'.'+col)
    if src=='D/e4_confirmatory_sensitivity.csv':
        t=csvrow(x)['cohort'];k='matrices.'+t+'.paired_t_tost.tost'
        return use(x,'section1',k,MATRIX,ref=csvrow(x)['p_tost_1_5pp'],fn=lambda z:z['pm_1.5pp']['p_tost'],
             why=neutral(x)+'.p_tost_1_5pp',evidence='section1.json::'+k+'["pm_1.5pp"].p_tost')
    if src=='D/e4_crossed_effects_sensitivity.csv':
        t=csvrow(x)['task'];v='E4/crossed_effects_sensitivity.'+t
        if x.nth<=3:
            def f(a):return math.exp(float(a['beta_self'])+[0,-1,1][x.nth-1]*1.96*float(a['se_self']))
            label=['exp(β)','exp(β−1.96SE)','exp(β+1.96SE)'][x.nth-1]
            return use(x,'混合/rfull',v,GLMM,ref=f(csvrow(x)),fn=f,why=neutral(x)+'::beta_self,se_self',
                mode='fit',raw='推导',note=label,evidence='混合/rfull.json::'+v+' '+label)
        col=['p_one_sided','p_two_sided'][x.nth-4]
        return use(x,'混合/rfull',v+'.'+col,GLMM,ref=csvrow(x)[col],mode='fit',why=neutral(x)+'.'+col,note='D9，以归档为准')
    if src=='D/e4_msq_chain_clustering.csv':
        a=['unclustered','final_2_hop','final_1_hop'][x.line-457]
        k=['n_clusters','t_ci95_pp[0]','t_ci95_pp[1]','p_tost_2_0pp','equal_cluster_weighted_estimate_pp'][x.nth-1]
        orig=csvrow(x)[k.split('[')[0]]
        if '[' in k:orig=json.loads(orig)[int(k[-2])]
        return use(x,'section1','msq_chain_clustering.'+a+'.'+k,('history','s/compute_paper_diagnostics.py::compute_msq_chain_clustering',HIST+' + '+INST),
            ref=orig,why=neutral(x)+'.'+k)
    if src=='D/e4_matrix_anova_variance.csv':
        k=['writer_pct','reader_pct','self_plus_family_pct','other_interaction_pct'][x.nth-3]
        t=csvrow(x)['cohort']
        return use(x,'section1','anova_ss.'+t+'.'+k,dsroute('section1.anova_ss'),ref=csvrow(x)[k],why=neutral(x)+'.'+k)
def body_row(x):
    r=designs(x)
    if r:return r
    if x.rid==2:return samplemap(x)
    if x.rid in (4,5):return authors(x)
    if x.sid=='270.1':return hist(x,'panel','own_mean',E2,note='六个列内名次的均值')
    if x.rid==10:return c10(x)
if __name__=='__main__':
    from jsonmap import json_row
    a=[];un=[]
    for x in loadsrc():
        y=json_row(x) or body_row(x)
        if not y:un.append(x)
        else:a.append(y)
    print('完成',len(a),Counter(y['status'] for y in a))
    print('未接入',len(un),[info(x) for x in un if x.body][:10])
    print([(y['loc'],y['shown'],y['ref'],y['calc']) for y in a if y['status']!='一致'])

