"""Check 200 displayed results at manuscript precision.
A record measurement is a frozen input. The numeric sources, display and location
of every check are compared with the release index. This does not compile LaTeX.
"""
from pathlib import Path
import collections,csv,gzip,json,sys,math,hashlib,re
import numpy as np
if not __debug__: raise SystemExit('Enable Python assertions.')
release,out=map(Path,sys.argv[1:])
r,o=release,out
draft=release/'results'
def data(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def records(p):
    with p.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f,delimiter='\t' if p.suffix=='.tsv' else ','))
expected=records(release/'docs/index/prose.tsv')
ledger={q['id']:q for q in records(release/'results/measurements.tsv')}
def raw(k):return float(ledger[k]['value'])*float(ledger[k]['scale'])
def report(name,location,raw,fmt,source,key):
    pos=('main.tex:' if location[0]=='m' else 'appendix.tex:')+location[1:]
    target=expected[len(checked)]
    assert target['manuscript_line']==pos and target['metric']==name,(name,pos)
    assert target['display']==fmt,(pos,fmt,target['display'])
    assert target['source']==source and (release/source).is_file(),(pos,source)
    assert target['field_or_operation']==key,(pos,key)
    val=json.loads(target['numerical_input'])
    if isinstance(val,str):
        assert val==raw
    else:
        try: np.testing.assert_allclose(val,raw,atol=1e-9,rtol=0)
        except (TypeError,ValueError):assert val==raw
    checked.append((pos,fmt))
checked=[]
a=data(r/'data/results/paper/analysis.json')
h=data(r/'results/human_check/summary.json')
x=data(o/'additional.json')
def signed(x,n=2):return f'{x:+.{n}f}'
def iv(a,n=2):return signed(a[0],n)+' ['+signed(a[1],n)+', '+signed(a[2],n)+']'
def ci(e):return [100*e['estimate']]+[100*y for y in e['ci95']]
def csvfield(e,k):return [float(e[k+s]) for s in ('','_lo','_hi')]
a0='data/results/paper/analysis.json'
extra='results/replication/additional.json'
human='results/human_check/summary.json'
p=a['legacy']['pooled']
assert p['n']==sum(a['legacy'][k]['n'] for k in ('alfworld','musique','longmemeval'))
report('交接样本总数','m38',p['n'],str(p['n']),a0,'legacy.pooled.n')
assert p['standardized_rank']==[1,1]
report('6 位模型一一分配','m39',math.factorial(6),str(math.factorial(6)),a0,'6!，legacy.pooled.standardized_rank 同为第 1')
report('成功率并列排名','m80',p['success_rank'],'%drd--%dth'%tuple(p['success_rank']),a0,'legacy.pooled.success_rank')
z=ci(p['clustered']['success'])
assert abs(z[0]-x['self_pp'])<1e-10
report('合并自读成功率差，百分点','m40',z,iv(z),a0,'legacy.pooled.clustered.success × 100')
s=r/'code/analysis'
a2=records(s/'A2_contexts.csv')
for cohort,k,l in [('full','N',244),('matched','R',245),('matched','H1',245),('matched','H2',245)]:
 row,=[e for e in a2 if (e['cohort'],e['task'],e['context'])==(cohort,'pooled',k)]
 assert row['all_self_first']==row['all_self_last']=='1'
 val=csvfield(row,'pred_sd')
 report(k+' 自读的可预测性增益，SD','m'+str(l),val,iv(val,3),'code/analysis/A2_contexts.csv',cohort+' / pooled / '+k+' / pred_sd')
 if k=='N':assert abs(val[0]+p['clustered']['nll']['estimate'])<1e-10
for k in ('N','R','H1','H2'):
 row,=[e for e in a2 if (e['cohort'],e['task'],e['context'])==('matched','pooled',k)]
 assert row['items']=='974' and row['all_self_first']==row['all_self_last']=='1'
 z=csvfield(row,'pick_minus_own_pp')
 report(k+' 选择最可预测笔记，百分点','m288',z,iv(z),'code/analysis/A2_contexts.csv','matched / pooled / '+k+' / pick_minus_own_pp')
report('同家族增益，SD','m246',x['family_sd'],signed(x['family_sd'],3),extra,'family_sd')
report('相对同家族差异，SD','m246',x['self_minus_family_sd'],iv(x['self_minus_family_sd'],3),extra,'self_minus_family_sd')
report('不含 LongMemEval-O，百分点','m284',x['no_memory_self_pp'],iv(x['no_memory_self_pp']),extra,'no_memory_self_pp')
report('不含 LongMemEval-O，作者差距','m421',x['no_memory_gap_pp'],f"{x['no_memory_gap_pp']:.2f}",extra,'no_memory_gap_pp')
for key in ('selected_pct','expected_pct'):
 z=x['shuffle_R'][key]
 report('按 R 选择' if key=='selected_pct' else '固定作者选择频率后的期望','m289',z,f'{z:.2f}',extra,'shuffle_R.'+key)
for e in records(s/'A3_judges.csv'):
 if e['scope']=='longmemeval' and e['rule'] in ('J1','J2'):
  z=float(e['gemma_minus_llama_pp'])
  report(e['rule']+' 作者差，百分点','m293',z,signed(z),'code/analysis/A3_judges.csv',e['rule']+' / longmemeval / gemma_minus_llama_pp')
e,=[row for row in records(s/'A3_agreement.csv') if row['group']=='E4']
for k,g,loc,fmt in [('agreement_pct','评审模型一致率','m295','.2f'),('kappa','评审模型 κ','m295','.3f'),('only_J2','仅 J2 接受','a1301','.0f')]:
 z=float(e[k]);report(g,loc,z,format(z,fmt),'code/analysis/A3_agreement.csv','E4 / '+k)
for key,loc,name in [('rows','m296','人工样本行'),('items','m456','人工唯一样本')]:
 z=h['checks'][key];report(name,loc,z,str(z),human,'checks.'+key)
z=h['initial_agreement']['disagree'];report('人工分歧','m456',z,str(z),human,'initial_agreement.disagree')
z=[h['contrast'][k] for k in ('estimate_pp','lo_pp','hi_pp')]
report('人工校正后 M6 减 M5，百分点','m293',z,iv(z),human,'contrast')
z=a['graph']['primary']
report('受控图任务，百分点','m301',ci(z)[0],signed(ci(z)[0]),a0,'graph.primary.estimate × 100')
report('受控图任务 95% 区间','m301',ci(z)[1:],iv(ci(z)).split(' ',1)[1],a0,'graph.primary.ci95 × 100')
report('受控图任务 p','m301',z['p'],f"{z['p']:.3f}"[1:],a0,'graph.primary.p')
z=a['posthoc']['swaps']['b50']
report('同一作者占优的模型对','m408',[z['same_winner'],len(z['pairs'])],f"{z['same_winner']} of {len(z['pairs'])}",a0,'posthoc.swaps.b50.same_winner / pairs')
g=x['graph']
for name,val in g['order_hits'].items():
 assert abs(val/5760-a['order']['levels'][name]['estimate'])<1e-12
z=ci(a['order']['differences']['adjacent_shuffled'])
report('相邻排列相对打乱顺序，百分点','m42',z,f'{z[0]:.0f}',a0,'order.differences.adjacent_shuffled × 100，另核 4 个正确数 / 5760')
for k,n in [('predicted_pp','无身份项的模型预测'),('observed_pp','50 词的观测值'),('rmse_pp','自读单元格 RMSE')]:
 z=g['b50'][k];report(n,'m410',z,(signed(z) if k!='rmse_pp' else f'{z:.2f}'),extra,'graph.b50.'+k)
for k in ('b30','b20','b10','b5'):
 z=g[k]['residual_pp'];report(k+' 观测减预测','a766',z,signed(z),extra,'graph.'+k+'.residual_pp')
for k in ('b50','b30','b20','b10','b5'):
 assert g[k]['floor_predicted_pp']>=g[k]['observed_pp']
z=g['controlled_path']
report('每一步正确，受控图任务','a771',z['estimate_pp'],signed(z['estimate_pp']),extra,'graph.controlled_path.estimate_pp')
for k in ('ci95_pp','ci90_pp'):
 report('每一步正确，'+k,'a771',z[k],iv([0]+z[k]).split(' ',1)[1],extra,'graph.controlled_path.'+k)
z=g['b50_path']['estimate_pp'];report('每一步正确，50 词','a771',z,signed(z),extra,'graph.b50_path.estimate_pp')
report('截断笔记数','a64',x['truncated_notes'],str(x['truncated_notes']),extra,'truncated_notes')
for k,gp in [('msq_train','训练集'),('msq_dev','开发集')]:
 z=x[k]
 for f,loc,fmt in [('n','a783',str(z['n'])),('no_note_pct','a782',f"{z['no_note_pct']:.1f}"),('self_pp','a783',iv(z['self_pp']))]:
  report('MuSiQue '+gp+' '+f,loc,z[f],fmt,extra,k+'.'+f)
report('MuSiQue 交互项 p','a783',x['msq_interaction_p'],f"{x['msq_interaction_p']:.3f}"[1:],extra,'msq_interaction_p')
z=x['string_match']
for k,loc,fmt in [('n','a779',str(z['n'])),('agreement_pct','a779',f"{z['agreement_pct']:.0f}"),('self_pp','a780',signed(z['self_pp'])),('judge_pp','a780',signed(z['judge_pp']))]:
 report('短答案 '+k,loc,z[k],fmt,extra,'string_match.'+k)
for ix in [4,5]:report('短答案 M'+str(ix+1),'a779',z['writer_pct'][ix],f"{z['writer_pct'][ix]:.1f}",extra,'string_match.writer_pct['+str(ix)+']')
for k,loc,title in [('common','m424','统一作者准确率'),('self','m424','自读准确率')]:
 z=100*a['posthoc']['policy']['b50']['scores'][k];report(title,loc,z,f'{z:.1f}',a0,'posthoc.policy.b50.scores.'+k+' × 100')
# Other checks quoted directly in appendix text, including original precision.
import gzip,hashlib
for k,loc,fmt,label in [
 ('R10.L529.3','a76','.0f','解析中止数'),('R10.L529.7','a77','.3f','剔除解析中止后 p'),
 ('R09.L469.3','a263','.0f','拒答题，无笔记'),('R09.L469.4','a263','.1f','拒答题，完整上下文'),
 ('R14.L719.2','a263','.1f','拒答题，有笔记'),('R18.L886.3','a478','.1f','固定字段日期比例'),('R18.L884.3','a478','.1f','默认日期比例'),
 ('R28.L1185.4','m214','.0f','受控笔记至少一项并列'),('R28.L1185.9','m215','.1f','受控笔记作者识别率'),
 ('R32.L1331.3','m324','.1f','标签干预后换答'),('R38.L1558.5','a1083','.1f','正式样本记法识别率'),
 ('R21.L987.1','a717','.0f','猜测错误或缺失的题数'),('R21.L986.1','a717','.0f','猜测正确的题数')]:
 z=raw(k);fmtval=format(z,fmt)
 if k=='R10.L529.7':fmtval=fmtval.lstrip('0')
 report(label,loc,z,fmtval,'results/measurements.tsv',k)
def triple(prefix,start):
 return [raw(prefix+'.'+str(j)) for j in range(start,start+3)]
for task,no in zip(['ALF','MSQ','LME'],range(525,528)):
 key='R10.L'+str(no)
 z=triple(key,1)
 report(task+' 交叉随机效应 OR','a411',z,'%.2f [%.2f, %.2f]'%tuple(z),'results/measurements.tsv',key+'.1–3')
for task,no in zip(['ALF','MSQ','LME'],range(693,696)):
 key='R14.L'+str(no);z=triple(key,3)
 report(task+' 与读者大小的交互','a538',z,'%.2f [%.2f, %.2f]'%tuple(z),'results/measurements.tsv',key+'.3–5')
for k,loc,label in [('R21.L987','a717','错误或缺失的猜测'),('R21.L986','a717','猜测正确'),('R21.L988','a718','M1 和其他读者之差')]:
 z=triple(k,2)
 if loc=='a718':
  report(label+'，点估计与区间',loc,z,f'{z[0]:.1f} points [{z[1]:.1f}, {z[2]:+.1f}]','results/measurements.tsv',k+'.2–4')
 else:
  report(label+'，点估计',loc,z,signed(z[0],1),'results/measurements.tsv',k+'.2–4')
z=triple('R38.L1569',1);report('保留原分组与统一分层','a1082',z,'%.1f points [%.1f, %.1f]'%tuple(z),'results/measurements.tsv','R38.L1569.1–3')
z=[100*w['estimate'] for w in a['order']['by_reader']]
for func,title in [(min,'最小'),(max,'最大')]:report('相邻相对打乱的'+title+'增益','m350',z,f'{func(z):.1f}',a0,'order.by_reader')
assert sum(a['notation']['retained'])==130
report('可提取记法数','a1080',a['notation']['retained'],str(sum(a['notation']['retained'])),a0,'notation.retained 求和')
report('没有并列的模型对数','a785',g['clear_votes']['pairs'],str(g['clear_votes']['pairs']),extra,'graph.clear_votes.pairs')
report('没有并列的模型对权重百分比','a785',g['clear_votes']['weight'],f"{100*g['clear_votes']['weight']:.0f}",extra,'graph.clear_votes.weight × 100')
for row in records(o/'cluster_tost.csv'):
 z=float(row['p_tost'])
 report(row['task']+' 簇稳健 TOST p','a96',z,f'{z:.3f}'[1:],'results/replication/cluster_tost.csv','cluster_tost.py / '+row['task'])

af='code/analysis/A1_graphs.csv';a1=records(r/af)
for func,arm,ctx in [(min,'b50','R'),(max,'b10','N')]:
 best=func(a1,key=lambda b:float(b['r_delta_pred_accuracy']))
 assert (arm,ctx)==(best['arm'],best['context'])
 z=float(best['r_delta_pred_accuracy'])
 report(arm+' / '+ctx+' 条件的相关系数','a1218',z,signed(z,3),af,'r_delta_pred_accuracy')
for cohort,ctx,loc in [('matched_clean','R','a1227'),('matched_clean','H1','a1227'),('full','N','a1229'),('full','R','a1229')]:
 e,=[v for v in a2 if (v['task'],v['cohort'],v['context'])==('pooled',cohort,ctx)]
 z=csvfield(e,'pred_sd')
 report('A2 '+cohort+' / '+ctx,loc,z,iv(z,3),'code/analysis/A2_contexts.csv','pooled / '+cohort+' / '+ctx+' / pred_sd')
 if cohort=='matched_clean':assert int(e['items'])==938
digest=hashlib.sha256((r/'docs/PLAN_v1_frozen.md').read_bytes()).hexdigest()
report('A2 冻结方案 SHA-256','a1228',digest,digest[:8],'docs/PLAN_v1_frozen.md','SHA-256 前八位')
agf='code/analysis/A3_agreement.csv'
ag={v['group']:v for v in records(r/agf)}
for group,loc in [('E4_type_single-session-preference','a1302'),('E3+E4','a1303')]:
 e=ag[group]
 for k,digits in [('n_answers',',d'),('agreement_pct','.2f'),('kappa','.3f')]:
  z=int(e[k]) if k=='n_answers' else float(e[k])
  report(group+' '+k,loc,z,format(z,digits),agf,group+' / '+k)
for k,loc in [('both_yes','a1311'),('both_no','a1311'),('only_J1','a1301')]:
 z=int(ag['E4'][k]);report('A3 '+k,loc,z,f'{z:,}',agf,'E4 / '+k)
jf='data/scores/A3_labels.jsonl.gz'
with gzip.open(r/jf) as f:labels=[json.loads(l) for l in f]
pairs={(u['instance_id'],u['answer_sha256']) for u in labels}
for name,z in [('总数',len(labels)),('主条件',int(ag['E4']['n_answers'])),('对照',len(labels)-int(ag['E4']['n_answers'])),('独立问答对',len(pairs))]:
 report('第二评审模型，'+name,'a1299',z,f'{z:,}',jf,'A3_labels + A3_agreement / '+name)
gate=data(r/'data/scores/A3_gate.json')
report('第二评审模型版本','a1298',gate['revision'],gate['revision'][:8],'data/scores/A3_gate.json','revision')
for k in ('gold_yes','swapped_no','repeat_matches'):
 z=gate[k];assert z>=gate['thresholds'][k]
 report('第二评审模型门槛 '+k,'a1300',z,'observed '+str(z),'data/scores/A3_gate.json',k)
e,=[e for e in records(s/'mixed_J2.csv') if e['task']=='longmemeval']
z=[float(e[k]) for k in ('odds_ratio','low','high')]
report('第二评审模型 OR','a1304',z,'%.3f [%.3f, %.3f]'%tuple(z),'code/analysis/mixed_J2.csv','longmemeval / odds_ratio, low, high')
report('第二评审模型 Holm p','a1304',e['holm'],f"{float(e['holm']):.3f}",'code/analysis/mixed_J2.csv','longmemeval / holm')
for field,k,loc in [('checks','total_weight','a1314'),('checks','strata','a1311'),('checks','questions','a1313'),('checks','question_clusters','a1326'),('initial_agreement','agree','a1318'),('adjudication','correct','a1319'),('adjudication','incorrect','a1319'),('checks','positive_rows','a1320'),('checks','negative_rows','a1320'),('bootstrap','repetitions','a1326')]:
 z=h[field][k];report('人工复核 '+k,loc,z,f'{z:,}',human,field+'.'+k)
for row in h['strata']:assert row['n']==(20 if row['stratum']=='disagree' else 15)
assert sum(row['n'] for row in h['strata'])==300 and len(h['strata'])==18
ia=h['initial_agreement']
z=[ia[k] for k in ('kappa','lo','hi')]
report('人工初始 κ','a1318',z,'%.4f [%.4f, %.4f]'%tuple(z),human,'initial_agreement.kappa, lo, hi')
report('人工初始一致率','a1318',ia['observed'],f"{100*ia['observed']:.2f}",human,'initial_agreement.observed × 100')
for j in [e for e in h['judge_metrics'] if e['writer']=='overall']:
 for k in ('fp_rows','fn_rows'):
  report(j['judge']+' '+k,'a1325',j[k],str(j[k]),human,'judge_metrics / overall / '+j['judge']+' / '+k)
 z=j['negative_effective_n'];report(j['judge']+' 负样本有效数','a1326',z,f'{z:.1f}',human,'judge_metrics / overall / negative_effective_n')
for j in [e for e in h['writer_success'] if e['writer'] in ('overall','M5','M6')]:
 z=j['success_pct'];report('人工校正成功率 '+j['writer'],'a1327' if j['writer']=='overall' else 'a1345',z,f'{z:.2f}',human,'writer_success / '+j['writer'])

assert len(checked)==137
def add(loc,title,fmt,x,source,key):report(title,loc,x,fmt,source,key)
def clean(s):return s.replace('$-$','-').replace('−','-')
book='results/measurements.tsv'
def reg(loc,name,k,fmt,absolute=False):
    x=raw(k)
    add(loc,name,format(abs(x) if absolute else x,fmt),x,book,k+('，文中取下降幅度' if absolute else ''))
def segment(prefix,a,b):
    return [raw(prefix+'.'+str(j)) for j in range(a,b+1)]
source='data/results/paper/analysis.json'
a=json.loads((release/source).read_text())
d=dict(np.load(release/'code/analysis/derived.npz',allow_pickle=False))
npz='code/analysis/derived.npz'
g=dict(np.load(release/'data/baseline/project/final_prep_2026-12-14/review_recompute/test-d.npz',allow_pickle=False))
baseline='data/baseline/project/final_prep_2026-12-14/review_recompute/test-d.npz'
iv_fmt=iv
iv=json.loads((out/'intervals.json').read_text())

for spec in expected[137:142]:
    field=spec['field_or_operation']
    z=iv
    for k in field.split('.'):z=z[k]
    file,line=spec['manuscript_line'].split(':')
    fmt=iv_fmt(z).replace(' [',' points [') if line=='1230' else iv_fmt(z)
    add(file[0]+line,spec['metric'],fmt,z,'results/replication/intervals.json',field)
def integer(loc,name,n,src,key):
    add(loc,name,format(int(n),','),int(n),src,key)
n=d['success'].shape[0]
integer('m189','交接评价总数',d['success'].size,npz,'success.size')
integer('m223','每个图任务条件的终点评价数',g['explicit'].size,baseline,'explicit.size')
integer('m247','作者一一分配',len(list(__import__('itertools').permutations(range(6)))),npz,'6!')
add('m240','六人面板机会基线',f'{100/6:.1f}%',100/6,npz,'100 / 6')
x=[raw(f'R16.L{i}.6') for i in (790,791,792)]
add('m329','控制事实保留后的三个 OR',', '.join(f'{y:.2f}' for y in x),x,book,'R16.L790–792，第 6 项')
z=segment('R21.L979',1,3)
add('m357','附加猜测的准确率下降',f'{-z[0]:.1f} points [{-z[2]:.1f}, {-z[1]:.1f}]',z,book,'R21.L979.1–3，反向报告下降幅度')
x=[a['graph']['arms'][k]['effect']['estimate']*100 for k in ('b30','b20','b10')]
add('m388','30 至 10 词效应范围',f'{min(x):.1f}--{max(x):.1f}',x,source,'graph.arms.b30/b20/b10.effect.estimate × 100')
z=a['notation']['scenarios']['native']['delta']
x=[100*i for i in [z['estimate'],*z['ci95'],*a['notation']['both_samples']['native']]]
add('m405','原生记法及双重重抽区间',f'{x[0]:.2f} points [{x[1]:.2f}, {x[2]:.2f}] ([{x[3]:.2f}, {x[4]:+.2f}]',x,source,'notation.scenarios.native.delta 与 notation.both_samples.native')
v=a['posthoc']['swaps']['b50']['pairs']['M2-M5']['second']['estimate']*100
add('m409','M5 自读损失',f'{-v:.1f}',v,source,'posthoc.swaps.b50.pairs.M2-M5.second.estimate × 100')
abort=collections.Counter()
total=collections.Counter()
with gzip.open(release/'data/results/E4/runs.jsonl.gz') as f:
    for s in f:
        row=json.loads(s)
        if row['task']!='alfworld':continue
        key=row['writer'],row['reader']
        total[key]+=1
        if row['error']=='parse':abort[key]+=1
assert len(total)==36 and set(total.values())=={300} and sum(abort.values())==66
plan=(release/'code/docs/experimental_plan.md').read_text().splitlines()
assert 'Parse failures < 2% per cell' in plan[276] and '5/36' in plan[853]
over=[k for k in total if 100*abort[k]>=2*total[k]]
strict=[k for k in total if 100*abort[k]>2*total[k]]
assert len(strict)==4 and set(over)-set(strict)=={('M4','M4')} and abort['M4','M4']==6

with (out/'parse_cells.tsv').open('w',encoding='utf-8-sig',newline='') as f:
    writer=csv.writer(f,delimiter='\t')
    writer.writerow(['作者','读者','中止次数','总次数','中止率','未达到原计划 <2%','严格超过 2%'])
    for w,r in sorted(total):
        q=(w,r)
        writer.writerow([w,r,abort[q],total[q],f'{100*abort[q]/total[q]:.4f}%',int(q in over),int(q in strict)])
assert {r for w,r in over}=={'M4'} and len(over)==raw('R10.L529.1')
add('a75','解析中止未达标格与最高比例',f'{len(over)} of {len(total)} cells, all with M4 as reader (at most {100*max(abort.values())/300:.1f}%)',
    [[w,r,abort[w,r]] for w,r in sorted(over)],'data/results/E4/runs.jsonl.gz','alfworld，各格 error 为 parse 的比例达到或超过 2%。计划 L277、854')
for task in ['alfworld','musique','longmemeval']:
    mask=d['tasks']==task
    integer('a93',task+' 聚类数',len(np.unique(d['groups'][mask])),npz,'groups，按 tasks 筛选')
x=[raw(f'R16.L{i}.4') for i in (790,791,792)]
assert x[:2]==[0.,0.]
add('a435','六篇笔记均完整的项目数',f'only {x[2]:.0f}',x,book,'R16.L790–792，第 4 项')
reg('a471','改写后的作者识别率','R04.L251.5','.1f')
reg('a471','原文作者识别率','R04.L247.4','.1f')
reg('a472','Granite 事实保留率损失','R17.L837.5','.1f',True)
for i in range(693,696):
    k=f'R14.L{i}.7'
    add('a539','分组联合检验 '+str(i),format(raw(k),'.3f')[1:],raw(k),book,k)
reg('a588','Qwen 新读者使用旧笔记时的损失','R19.L900.4','.2f',True)
k='R07.L395.1'
add('a625','风格距离与自读指示变量相关',f'{raw(k):.3f}'.replace('-0.','-.'),raw(k),book,k)
reg('a676','重新标注一致率','R15.L745.4','.1f')
for y,name,key in [(d['success'][:,0,0],'自读','success[:,0,0]'),(d['controls'][0,:,0],'无笔记','controls[0,:,0]')]:
    x=100*y[d['tasks']=='musique'].mean()
    add('a694','M1 '+name,f'{x:.1f}%',float(x),npz,key+'，MuSiQue')
reg('a714','猜测正确题数','R21.L986.1','.0f')
reg('a714','猜测题总数','R21.L988.1','.0f')
reg('a807','第二次试验的表格准确率','R24.L1052.4','.1f')
reg('a807','第三次试验的表格准确率','R25.L1086.3','.1f')
for i in (4,5):reg('a821','受控路径正确与中间错误后答对','R28.L1183.'+str(i),'.1f')
for loc,arm,no in [('a895','b50',1260),('a896','b30',1261)]:
    k=f'R30.L{no}'
    count=int((~g['clip_'+arm].any(1)).sum())
    assert count==raw(k+'.7')
    x=segment(k,8,10)
    fmt=f'{x[0]:+.2f}'+' points'+f' [{x[1]:.2f}, {x[2]:+.2f}]'
    if arm=='b50':fmt=fmt.replace(', +',', ')
    add(loc,arm+' 去除含截断笔记的图',fmt,[count,*x],book,k+'.7–10，另用 test-d.npz 核图数')
assert all(g['clip_'+arm].any(1).all() for arm in ('b20','b10','b5'))
for j,name in enumerate(['由错转对','由对转错','仍然错误但换答'],4):
    reg('a934',name,'R32.L1331.'+str(j),',.0f')
reg('a969','严格解析核实的 50 词笔记数','R30.L1270.6',',.0f')
for loc,filename,idx,col in [('a1063','tab-readers.tex',2,6),('a1063','tab-readers.tex',4,6),('a1121','tab-orderreader.tex',4,3)]:
    cell=clean((draft/'generated'/filename).read_text().splitlines()[idx].split('&')[col]).strip().rstrip(chr(92))
    add(loc,'读者效应 M'+str(idx+1),cell,cell,'results/generated/'+filename,f'第 {idx+1} 行第 {col+1} 列')
reg('a1180','统一连接符准确率','R40.L1656.1','.1f')
reg('a1180','逐读者选择连接符的准确率','R40.L1657.1','.1f')
integer('a1208','匹配样本中发生截断或重试的项目',np.sum(d['matched']&~d['clean']),npz,'matched 且非 clean')
integer('a1211','图评分数',d['graph'][...,0].size,npz,'graph，去掉末轴两项统计口径')
for v,key in [(n*6,'R 笔记'),(n*36,'R 评分'),(d['matched'].sum()*6,'H1/H2 各自笔记'),(d['matched'].sum()*36,'H1/H2 各自评分')]:
    integer('a1222',key,v,npz,'success 和 matched 乘作家数或作家读者组合数')
integer('a1223','A2 评分总数',d['pred'][1].size+d['history'].size,npz,'R、H1、H2 合计')
integer('a1225','匹配子集聚类数',sum(iv['shuffle_R']['groups'].values()),'results/replication/intervals.json','shuffle_R.groups 求和')
reg('a1519','去除共享子问题后的评价题数','R37.L1487.3','.0f')
x=segment('R37.L1517',1,5)
add('a1520','剔除重叠后的增益与重选区间',f'{x[0]:+.1f} points [{x[1]:.1f}, {x[2]:.1f}] over self-reading, or [{x[3]:+.1f}, {x[4]:+.1f}]',x,book,'R37.L1517.1–5')

z=triple('R21.L980',1)
add('m357','开放问题的准确率增益',f'{z[0]:.1f} points [{z[1]:.1f}, {z[2]:.1f}]',z,book,'R21.L980.1–3')
from intervals import PRIMARY_CLIP, WIDE_CLIP
for eps, label, key in [(PRIMARY_CLIP,'原截断范围','PRIMARY_CLIP'),(WIDE_CLIP,'敏感性截断范围','WIDE_CLIP')]:
    add('a769',label,f'[{eps:.3f}, {1-eps:.3f}]',[eps,1-eps],'replication/intervals.py',key+' and 1 - '+key)
for field,label in [('adjusted_logit','原截断下的 5 词 logit'),('sensitivity_eps001','宽截断下的 5 词 logit')]:
    z=iv['graph']['b5'][field]
    add('a769',label,iv_fmt(z),z,'results/replication/intervals.json','graph.b5.'+field)
assert all(iv['graph']['b'+str(n)]['adjusted_logit'][1]>0 for n in (30,20,10,5))
z=iv['graph']['b20']['sensitivity_eps001']
assert z[1]<0<z[2]
add('a769','宽截断下的 20 词区间','The 20-word interval then includes zero.',z,'results/replication/intervals.json','graph.b20.sensitivity_eps001')

assert len(checked)==len(expected)==200
print('Verified 200 displayed values, comparisons and references. The parse-abort rule is <2% per cell.')
