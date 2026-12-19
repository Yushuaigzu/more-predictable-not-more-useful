"""主文、附录 JSON 叶节点和有固定定义的派生项。"""
from routes import *
def times(x,file,route,factor,desc):
    return derive(x,file,x.key,route,fn=lambda z:z*factor,note=f'×{factor}，{desc}',evidence=file+'.json::'+x.key+' ×'+str(factor))
def length(x,file,route,desc='计元素数'):
    return derive(x,file,x.key,route,fn=len,note=desc,evidence=file+'.json::len('+x.key+')')
def mixed_extra(x):
    f='混合/rfull'
    a=('mixed','a/glmm.R::fit + o/sensitivity.R::分组拟合',GLMM[2]+' + '+INST)
    keys={'452.1':'E4/episode_sensitivity.alfworld.p_one_sided','452.3':'side.excl_parse_aborts.self.odds_ratio',
      '452.4':'side.excl_parse_aborts.self.or_ci[0]','452.5':'side.excl_parse_aborts.self.or_ci[1]',
      '452.6':'side.excl_parse_aborts.self.p_one','452.7':'side.excl_reader_M4.self.p_one',
      '453.1':'side.source.is_train.p_two','453.2':'side.source.self:is_train.beta','453.3':'side.source.self:is_train.p_two',
      '461.2':'side.lme300_base.self.p_one','461.3':'side.lme300_crossed.self.p_one'}
    if x.sid in keys:return use(x,f,keys[x.sid],a,mode='fit',note='D9，以归档为准')
    if x.sid=='452.2':return use(x,'panel','parse_fail',PANEL)
    if x.sid=='461.1':return use(x,'sample','longmemeval.test',SAMPLE)
def analyses(x):
    k=x.key;r=ppath(k);f='analysis'
    if k in ['transfer.predictor','posthoc.swaps.b50.pairs']:return length(x,f,r,'有向异家族配对数' if k.startswith('transfer') else '无序跨家族对数')
    if x.sid=='228.4':return derive(x,'cross','kept',('cross','v/legacy.py::attribution + o/cross.py::variants',NOTES),
          why=neutral(x)+' − V/E1.json::n_excluded',note='以六篇最短者为准')
    if k.startswith('legacy.') and k.endswith('.n'):
        if x.rid in (8,33):return times(x,f,r,get('panel','foreign'),'每实例异家族有向配对')
        if x.rid==11 and x.nth==3:return times(x,f,r,144,'每格 4 道探题')
        if x.rid==15:return times(x,f,r,len(M),'每实例六篇')
        if x.sid in ('106.6','107.6','108.5','254.2','255.2','256.2','257.2','421.2','422.2','423.2','539.2','540.2','541.2','542.2'):
            return times(x,f,r,get('panel','grid'),'完整交叉')
    if '.baselines.' in k and isinstance(old(x),list):
        return use(x,f,k,r,fn=np.mean,ref=np.mean(old(x)),scale=100,note='六读者均值',raw='推导')
    if k.startswith('posthoc.policy.') and (k.endswith('.n_test') or k.endswith('.n_dev')) and x.nth in ((3,5) if 1380<=x.line<=1384 else (2,4)):
        return times(x,f,r,36 if x.line<1379 else 144,'每题 36 格，图题另按四起点展开' if x.line>=1379 else '完整交叉')
    return sameleaf(x,f,r,scale=pct(x))
def historical(x,s):
    if s=='audit.json':
        if x.key=='splits':return length(x,'audit',AUDIT,'任务×划分')
        if x.line==388:return times(x,'audit',AUDIT,12,'两种基准×六名读者')
        if x.sid=='23.1':return times(x,'audit',AUDIT,3,'三档预算')
        return sameleaf(x,'audit',AUDIT)
    if s=='E1.json':
        if x.sid=='15.1':return derive(x,'cross','texts',('cross','v/legacy.py::attribution + o/cross.py::variants',NOTES),note='合计三任务，不等于单折训练数',why='V/E1.json::Σ variants.middle12.*.n')
        if 232<=x.line<=234 and x.nth==3:
            return derive(x,'E1',x.key,E1,fn=lambda n:n//6,note='篇数÷六作者')
        note=''
        if re.search(r'(first12\.(alfworld|longmemeval)|middle12.longmemeval)\.(estimate|ci95|macro_f1)',x.key):
            prefix=x.key.rsplit('.',1)[0]
            a=get('E1',prefix)
            note=f"D9，冻结矩阵对角和 {a['frozen_recount']['hits']}，本机 {a['hits']}。区间取决于逐题预测"
        return sameleaf(x,'E1',E1,scale=pct(x),mode='fit',tolerance=1e-10,note=note)
    if s=='E2.json':return sameleaf(x,'E2',E2,scale=pct(x))
    if s=='E3.json':
        if x.key.startswith('sensitivity'):return mixed_extra(x)
        if x.key.startswith('abstention'):
            return use(x,'section1','lme_abs_secondary.'+('n_rows' if x.nth==5 else 'mean_success_pct'),MATRIX,
                    fn=(None if x.nth==5 else (lambda a:a/100)),scale=pct(x),note='' if x.nth==5 else '复算文件原字段为百分数，已÷100')
        return sameleaf(x,'E3',E3,scale=pct(x))
    if s=='E9.json':
        up='S!R/E18_msq_intervention/{controlled_pairs,runs}.jsonl' if not x.key.startswith('E19') else 'S!R/{E19_test,E4}/runs.jsonl + S!R/E19_dev_v3/summary.json'
        r=('history','v/review.py::extension',up)
        if x.nth==2 and x.line in (937,938,939):return times(x,'E9',r,30,'去对角')
        return sameleaf(x,'E9',r,scale=pct(x))
    if s=='E10.json':
        r=('history','v/review.py::limitations',('S!R/E12/mediation_input.csv' if x.key.startswith('collinearity') else 'S!R/{E4,E16_R2}/runs.jsonl + '+INST))
        if x.nth==2 and x.line in (847,848,849):return times(x,'E10',r,36,'完整交叉')
        return sameleaf(x,'E10',r)
    if s=='transfer.json':return sameleaf(x,'transfer',XFER,scale=pct(x))
    if s=='refit.json':return sameleaf(x,'混合/refit',GLMM)
    if s=='normalizations.json':return sameleaf(x,'normalizations',('lengths','v/normalizations.py::scale,analyze',SPANS[2]))
def graph(x,s):
    rt=gpath(s);f='graphs/'+s.removesuffix('.json'); k=x.key
    split=s.split('/')[0]; details='graphs/'+split+'/details'
    if s=='pilot/blocked.json':return derive(x,'graphs/pilot','[4].invalid',rt,note='M5 最后一次的无法解析数')
    if s=='ledger-test-d.json' and k=='cohorts':return length(x,f,rt,'按批次计数')
    if s=='notation/profile.json':
        if k in ('rows','templates'):return length(x,f,rt)
        if k=='counts':return derive(x,f,k,rt,fn=sum,note='六位作者的有效格式数求和')
    if s.endswith('/preflights.json'):
        sel={'1115.1':'accepted','1115.2':'pairs','1115.3':'correct','1115.4':'blocks'}
        if x.sid in sel:return derive(x,details,'preflight.'+sel[x.sid],rt,note='逐文件核对校验和与两次输出')
        return use(x,'extras','preflight.pilot-d[8].correct',('extras',rt[1]+' + o/extras.py::extra',rt[2]))
    if s.endswith('/recovery.json'):
        if 'disagreements' in k:
            return mis(x,rt,'仅能重放 45、56 个已完成块并证实两批各 0 差异。缺两份原缓存 SQLite，未完成块的 2,471、373 条无法逐条比较',
                 key=details+'.json::recovery.attempts[*].block_disagreements（部分）')
        return use(x,details,'recovery.'+k,rt)
    if s.endswith('/protocol.json'):
        if split=='test-d':return use(x,details,'starts',rt)
        if split=='order':
            field={'policy.connectors':'connectors','conditions':'layouts','records_per_world':'records_per_world'}[k]
            return derive(x,details,field,GORD,note='由笔记模板和逐图 jobs 实测')
    if s=='order/independent.json':
        if k.startswith('token_sensitivity.'):
            assert get('order_length','token_matched')==get('order_length','comparisons')
            _,c,v=k.split('.')
            return use(x,'graphs/order/score','comparisons.'+c+'.worlds.'+v,GORD,scale=100,
                note='等长筛选保留全体。另见 order_length.json')
        return sameleaf(x,'order_length',ORDERL)
    if s=='order/score.json' and 1488<=x.line<=1493 and x.nth in (1,2):
        arm=('none','table','shuffled','aligned','adjacent','compact')[x.line-1488]
        return derive(x,details,'arms.'+arm+('.hits' if x.nth==1 else '.n'),GORD,note='由逐题答案矩阵计数')
    if x.sid in ('50.3','1541.1'):return times(x,f,rt,6 if x.sid=='50.3' else 36,'读者数' if x.sid=='50.3' else '读者×连接符')
    if x.sid=='43.2':return times(x,f,rt,104,'26 个有向格×4 起点')
    if x.sid=='44.2':return times(x,f,rt,2,'两种条件')
    if x.sid in ('40.1','40.2'):return times(x,f,rt,5,'五档预算')
    if x.sid=='961.6':return times(x,f,rt,6,'每图六作者')
    if x.sid=='1129.2':return times(x,f,rt,3,'三次子问题')
    if x.sid in ('1078.6','1078.7'):return derive(x,details,'unique' if x.nth==6 else 'repeat',('graphs','o/graphs.py::analyze_d',TEST),note='每位读者内按提示 SHA-256 去重后汇总')
    if x.line==1086 and x.nth in (3,5):return derive(x,f,'writer_check.distinct_histogram',rt,fn=lambda v:sorted(map(int,v),reverse=True)[0 if x.nth==3 else 1],note='直方图的类别值，非图数')
    if x.sid in ('1101.2','1102.2'):return times(x,f,rt,144,'每图 4 起点×36 格')
    if k=='parse':
        assert min(u for v in get(f,k).values() for u in v.values())==1
        return derive(x,f,k,rt,fn=lambda vals:min(u for v in vals.values() for u in v.values()),scale=100,note='所有读者×条件的解析率均为 1')
    if k=='gates':return length(x,f,rt,'放行项目数')
    return sameleaf(x,f,rt,scale=pct(x))
def json_row(x):
    if not x.src.endswith('.json'):return
    s=short(x.src);k=x.key
    if s=='P/analysis.json':return analyses(x)
    if s=='P/mixed.json':return sameleaf(x,'混合/mixed',PGLMM,mode='fit')
    if s=='P/verification.json':
        rt=REPLAY if k.startswith('replay') else ('paper','m/validate.py::crosscheck','P/Supplement.zip!outcomes.npz + P/{analysis,mixed}.json')
        return sameleaf(x,'paper_checks',rt)
    if s=='D/diagnostics.json':
        head,tail=k.split('.',1)
        if k.startswith('section1.glmm'):return mixed_extra(x)
        if k.startswith('section2.t23_collinearity.'):return use(x,'mediation',tail.split('.',1)[1],MED)
        if k.startswith('section3.lme.question_type_n') and x.nth==2:
            return derive(x,head,tail,dsroute(k),fn=lambda v:v*36,note='每题 36 格')
        return use(x,head,tail,dsroute(k))
    if s.startswith('V/'):
        v=s[2:]
        if '/' not in v and v not in ('sensitivity.json','ledger-test-d.json'):return historical(x,v)
        return graph(x,v)
    if s.startswith('R/E18_msq_intervention/'):
        rt=('interventions','s/run_msq_reserve_intervention.py::score_intervention,_contrast_block',
            'R/E18_msq_intervention/{controlled_pairs,runs,summaries}.jsonl + R/E1/musique_source_train/test_unused_reserve_106.jsonl')
        if x.key=='matrix':return length(x,'interventions/E18',rt,'条件数')
        if x.key.startswith('build_controlled_audit'):return
        return sameleaf(x,'interventions/E18',rt)
    if s.startswith('R/E19') and s.endswith('/summary.json'):
        exp=s.split('/')[1];f='interventions/'+exp
        inp=f'R/{exp}/{{runs,summaries}}.jsonl + '+INST
        if exp=='E19_test':inp+=' + R/{E4,E10,E14}/runs.jsonl'
        elif exp!='E19_dev':inp+=' + R/E19_dev/runs.jsonl'
        rt=('interventions','s/run_e19_protocol.py::stage_score,matrix_metrics,select_winner',inp)
        if x.line==805:return times(x,f,rt,16,'每题 4×4')
        return sameleaf(x,f,rt)
if __name__=='__main__':
    ok=[];un=[];err=[]
    for x in loadsrc():
        try:r=json_row(x)
        except Exception as exc:err.append((x.sid,short(x.src),x.key,str(exc)[:80]));continue
        if r:ok.append(r)
        else:un.append(x)
    print('covered',len(ok),Counter(v['status'] for v in ok),'un',len(un),len(err),'err')
    print('err',err[:35])
    print('differences',[(v['loc'],v['shown'],v['ref'],v['calc']) for v in ok if v['status']!='一致'][:45])

