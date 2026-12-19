"""早期实验和附录的统计量逐格还原。"""
from routes import *
from calmap import calrow,envrow
from jsonmap import json_row
from bodymap import body_row
OR=['odds_ratio','or_ci[0]','or_ci[1]']
BETA=['beta','ci95[0]','ci95[1]','p_two']
def fit_route(exp):
    data={'E4':GLMM[2],'E7':'S!R/E7/glmm_input.csv ← S!R/{E4,E7}/runs.jsonl',
          'E9':'S!R/E9/glmm_input.csv ← S!R/E9/content.jsonl + '+HIST,
          'E11':'S!R/E11/glmm_style.csv ← '+NOTES+' + '+HIST,
          'E12':'S!R/E12/mediation_input.csv ← '+XS+' + '+HIST}
    return ('mixed','a/glmm.R::'+exp+'/fit + o/mixed.py::run',data[exp])
def readcell(v):
    return [asnum(q) for q in re.findall(r'[+−-]?\d+(?:\.\d+)?(?:[Ee][+−-]?\d+)?',str(v))]
def fitcell(x,k,index=0,arch=None,note=''):
    if arch is None:arch=csvrow(x)['value']
    original=readcell(arch)[index]
    exp=k.split('.')[0]
    ann='原表仅有限位，保留本机未舍入值。'+note
    if exp in ('E4','E7'):ann+='。D9 归档优先'
    return use(x,'混合/rfull',k,fit_route(exp),ref=original,raw='原表有限位',only_display=True,
               mode='fit',note=ann.strip('。'),recorded=original)
def rfits(x,T,j,idx,val):
    if T=='T09':
        if j<=5:
            k='E4.'+TASKS[j//2]+'.self.'+('p_one' if j%2 else OR[idx])
        elif j==12:k='E4.pooled.self.'+OR[idx]
        else:raise KeyError(j)
        note='按预定方向单侧' if j in [1,3,5] else ''
    if T=='T12':
        p=j%6
        k='E4.'+TS[j//6]+'.'
        if p in (0,1):k+=('self.' if p==0 else 'same_family.')+OR[idx]
        if p==2:k+='diff.'+BETA[idx]
        if p>=3:k+='diff.'+['p_two','ame_self','ame_family'][p-3]
        note='双侧 p，T12 方案与实际检验方向有别' if p==3 else ''
    if T=='T13':
        k='E7.'+TASKS[j//2]+'.budget.'+('p_two' if j%2 else BETA[idx])
        note='self × log₂ 预算'
    if T=='T14':
        k='E7.'+TASKS[j]+'.size.'+BETA[idx]
        note='self × 大读者'
    if T=='T15':
        k='E7.'+TASKS[j]+'.subgroup.beta'
        note='似然比检验 p。复算文件统一字段 beta 在此存 p'
    return fitcell(x,k,idx,arch=val,note=note)
def refit_row(x,idx):
    k=x.key
    m=re.fullmatch(r'cells\.(T\d+)\.output\[(\d+)\]\.value',k)
    if m:return rfits(x,m[1],int(m[2]),idx,old(x))
    if k=='checks.equivalence.refit':return use(x,'混合/refit',k,GLMM,fn=len,ref=len(old(x)),raw='推导',note='对任务键计数')
    if k.startswith('checks.') and '.refit.' in k:
        if k.endswith('.or_ci'):
            key=k.rsplit('.',1)[0]
            label=['exp(β)','exp(β−1.96SE)','exp(β+1.96SE)'][idx]
            def f(a):return math.exp(float(a['beta_self'])+[0,-1,1][idx]*1.96*float(a['se_self']))
            return use(x,'混合/refit',key,GLMM,fn=f,ref=f(old(x,key)),mode='fit',raw='推导',note=label+'。D9 归档优先',
                        why=neutral(x)+' ← '+key+'.{beta_self,se_self}',evidence='混合/refit.json::'+key+' '+label)
        return sameleaf(x,'混合/refit',GLMM,mode='fit',note='D9 归档优先')
    if k=='equivalent' and isinstance(old(x),(list,dict)):
        return use(x,'混合/refit',k,GLMM,fn=len,ref=len(old(x)),raw='推导')
    if k=='holm_passes':return sameleaf(x,'混合/refit',GLMM)
def cell_route(T):
    name,inputs={
      'T12':('analyses.py::E6',HIST),'T13':('cells.py::E7','S!R/{E3,E4,E7}/runs.jsonl'),
      'T14':('cells.py::E7','S!R/{E3,E4}/runs.jsonl'),'T15':('cells.py::E7',HIST+' + '+INST),
      'T16':('analyses.py::E8',HIST+' + S!R/E8/errors.jsonl'),'T17':('analyses.py::E9','S!R/E9/content.jsonl'),
      'T18':('analyses.py::E9','S!R/E9/content.jsonl + '+HIST),'T19':('cells.py::E10','S!R/{E4,E10}/runs.jsonl'),
      'T25':('cells.py::E14','S!R/{E4,E10,E14}/runs.jsonl + S!R/E9/content.jsonl'),
      'T27':('cells.py::E16','S!R/{E4,E16_R2}/runs.jsonl + '+INST)}[T]
    return ('cells_local','i/experiments/'+name+' + o/cells_local.py::core',inputs)
def table_row(x,idx):
    T=Path(x.src).stem
    if T in ['T10','T11']:
        t=TASKS[T=='T11']
        return hist(x,'cellstats','records.E5.p_acc.'+t,('cells_local','i/experiments/cells.py::E5 + o/cells_local.py::core','S!R/E5/runs.jsonl'),scale=100)
    if T=='T01' and x.rid==11:
        return derive(x,'cellstats','records.E5.probes',('cells_local','i/experiments/cells.py::E5 + o/cells_local.py::core','S!R/E5/runs.jsonl::probe_correct'))
    if T=='T21':
        i=get('style','features').index(csvrow(x)['col'])+1
        return fitcell(x,f'E11.{i}.dz.'+BETA[idx],idx,note='另从笔记复核风格距离，见 style.json')
    if T=='T23':
        t=TNAME[x.row]
        if int(x.key[1:])>=14:
            k=BETA[x.nth-2] if x.nth<=5 else OR[x.nth-6]
            return fitcell(x,'E12.'+t+('.dz.' if x.nth<=5 else '.self.')+k,idx)
        k=['indirect_pp','indirect_ci[0]','indirect_ci[1]','direct_pp','direct_ci[0]','direct_ci[1]','proportion'][x.nth-2]
        return hist(x,'mediation','by_task.'+t+'.'+k,MED,note='按实例 2,000 次重抽。中介占比在总效应接近零时不稳定')
    stats=get('cellstats','cells')
    if T in stats and x.key in stats[T]:
        key='cells.'+T+'.'+x.key+'.raw'
        v=get('cellstats',key)
        if isinstance(v,list):key+=f'[{idx}]'
        rec=readcell(csvrow(x)['value'])
        return hist(x,'cellstats',key,cell_route(T),recorded=rec[idx] if len(rec)>idx else None,
            note={'T27':'按每任务前 150 例重建，LME 可答 143。原表 R1 标签易与全样本混淆',
                  'T19':'只用 P1 的 150 题试验，LME 可答 143','T16':'失败类型来自已存标签，核对 E4 失败集',
                  'T17':'以既有事实与断言判读作为输入'}.get(T,''))
    if T in ['T12','T13','T14','T15']:
        tgt=csvrow(x)
        j=next(j for j,d in enumerate(read(REFIT)['cells'][T]['output']) if (d['row'],d['col'])==(tgt['row'],tgt['col']))
        return rfits(x,T,j,idx,tgt['value'])
    if T=='T18':
        k=['self.odds_ratio','adjusted.odds_ratio','adjusted.or_ci[0]','adjusted.or_ci[1]','adjusted.p_one'][x.nth-5]
        return fitcell(x,'E9.'+TNAME[x.row]+'.'+k,idx)
def diagnostic_rows(x):
    data=csvrow(x)
    if x.rid==16:
        t=data['task'];v='E9/kfr_hall_iw_sensitivity.'+t
        route=fit_route('E9')
        if x.nth in (10,11,12):
            def f(a):return math.exp(float(a['beta_self'])+[0,-1,1][x.nth-10]*1.96*float(a['se_self']))
            label=['exp(β)','exp(β−1.96SE)','exp(β+1.96SE)'][x.nth-10]
            return use(x,'混合/rfull',v,route,fn=f,ref=f(data),mode='fit',raw='推导',note=label,
                   why=neutral(x)+'.{beta_self,se_self}',evidence='混合/rfull.json::'+v+' '+label)
        col=['n_instances','n_summaries','n_rows'][x.nth-1] if x.nth<=3 else 'p_one_sided'
        return use(x,'混合/rfull',v+'.'+col,route,ref=data[col],mode='fit',why=neutral(x)+'.'+col)
    if x.rid==17:
        col=['paired_instances','paired_summaries','kfr_orig_pct','kfr_para_pct','kfr_delta_pp','n_hall_pairs','hall_delta_pp'][x.nth-1]
        ii=next(i for i,r in enumerate(get('section5','paraphrase_content_gate')) if all(data[a]==r[a] for a in ['task','paraphraser']))
        return use(x,'section5',f'paraphrase_content_gate[{ii}].'+col,dsroute('section5.paraphrase_content_gate'),
                   ref=data[col],why=neutral(x)+'.'+col,note='P2 的 LME 只含可配对的部分' if data['complete_n150']=='False' else '')
    if x.rid==19:
        pref='.'.join(data[d] for d in ['scope','pair','task'])
        if x.nth==1:col=k='n_instances'
        else:
            if x.line<824:
                name=['ON','NN','naive_ON_minus_NN','naive_ON_minus_NN','naive_ON_minus_NN','upgrade_penalty_did_pp','upgrade_penalty_did_pp','upgrade_penalty_did_pp'][x.nth-2]
                jj=(x.nth-4)%3 if x.nth>3 else 0
            else:
                name=['writer_new_minus_old','reader_new_minus_old','compat_delta_self_pp','upgrade_penalty_did_pp'][(x.nth-2)//3]
                jj=(x.nth-2)%3
            col=name+['','_ci95_low','_ci95_high'][jj]
            k=name+['.estimate_pct_or_pp','.ci95[0]','.ci95[1]'][jj]
        return use(x,'section4',pref+'.'+k,dsroute('section4'),ref=data[col],why=neutral(x)+'.'+col)
def extra_row(x):
    if x.rid==19 and x.line==805:
        m='E15.n_pairs' if x.nth==1 else 'E15.n_primary.'+TASKS[x.nth-2]
        rt=('extra_data','i/experiments/cells.py::E15 + o/extra_data.py::paneldata','S!R/E15/runs.jsonl + I/configs/experiments.yaml')
        return derive(x,'additional',m,rt,ref=None if x.nth==1 else 16*origin(x),note='直接按 E15 作者与读者逐题计数，另核对同一子集 16 倍关系')
    if x.rid==17 and x.src.endswith('e10_score_summary.json'):
        return use(x,'additional','E10.'+x.key,('extra_data','s/run_e10_paraphrase.py::score_e10_paired + o/extra_data.py::paneldata',
               'S!R/E10/runs.jsonl + s/run_e10_paraphrase.py::KFR_MAX_DROP_PP'))
    if x.rid==21 and x.key.startswith('build_controlled_audit'):
        return use(x,'additional',x.key.replace('build_controlled_audit','E18'),('extra_data','s/run_msq_reserve_intervention.py::build_controlled_pair + o/extra_data.py::controls',
            'S!R/E18_msq_intervention/{summaries,controlled_pairs}.jsonl + R/E1/musique_source_train/test_unused_reserve_106.jsonl'),note='106 题逐一重建，318 篇正文相同')
def oldrow(x,idx=0):
    s=short(x.src)
    val=extra_row(x) or json_row(x) or body_row(x)
    if val:return val
    if x.rid==1:return envrow(x)
    if x.rid==3:return calrow(x)
    if s.startswith('R/cells/'):return table_row(x,idx)
    if s.endswith('.csv') and x.rid in [16,17,19]:return diagnostic_rows(x)
    if s=='R/E8/msq_taxonomy_sensitivity.json':
        return sameleaf(x,'errors',('cells_local','s/run_e8_msq_sensitivity.py::score_msq_sensitivity','S!R/E8/{errors,errors_msq_untruncated}.jsonl + '+HIST))
    if s.endswith('.jsonl'):
        exp=s.split('/')[1]
        k='notes' if 'summaries' in s else 'n'
        if x.line==648:k='by_task.'+('alfworld' if x.nth==2 else 'longmemeval')
        return derive(x,'cellstats','records.'+exp+'.'+k,('cells_local','v/audit.py::rows + o/cells_local.py::core','S!'+s))
    if s.startswith('R/E3/'):
        return use(x,'cellstats','gate' if x.key=='n_failures' else 'abstention.'+x.key,
             ('cells_local','i/experiments/cells.py::E3,bounds + o/cells_local.py::core','S!R/E3/runs.jsonl'),scale=100 if '%' in x.val else 1)
    if x.line==701:
        if x.nth==3:return derive(x,'cellstats','records.E9.threshold',cell_route('T18'),note='触发分析的题数门槛')
        return derive(x,'historical','content.threshold',('more_history','i/experiments/analyses.py::E9 + o/more_history.py::other','S!R/E9/content.jsonl'),scale=100,note='按脚本 min_kfr ≥ 1.0，六人全部保留')
    if x.line==933:return derive(x,'panel','off',PANEL,note='六作者×五位其他读者')
def seqidx(src):
    ct=Counter()
    for x in src:
        k=(x.line,x.src,x.key)
        yield x,ct[k]
        ct[k]+=1
if __name__=='__main__':
    vals=[];left=[]
    for x,j in seqidx(loadsrc()):
        if x.sid=='92.7' and not (CALC/'games.json').exists():continue
        a=oldrow(x,j)
        if not a:left.append(info(x))
        else:vals.append(a)
    print('未映射',len(left),left[:10])
    print(Counter((a['status'],a['cause']) for a in vals))
    print([(a['loc'],a['shown'],a['ref'],a['calc']) for a in vals if a['status']=='不一致'])

