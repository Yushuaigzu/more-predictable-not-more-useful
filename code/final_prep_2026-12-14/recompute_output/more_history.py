"""结果记录扩展后新增的早期诊断、批次拆分、来源重叠和两版距离。"""
from auditlib import *
from dialects_v2 import audit
from idiolects.memory import validate_chunks
from idiolects.tasks.longmemeval import render_session
from idiolects import config
from authors import metrics
from idiolects.tasks.musique import MuSiQue,SearchEnv
from idiolects.schemas import Step
import types
def memory(z):
    out={};total=0
    for split in ['dev','test']:
        oracle=audit.cases(z,'longmemeval',split)
        leaks=0
        for r in oracle:
            x='\n\n'.join(render_session(s,index=i) for i,s in enumerate(r['history'],1))
            leaks+=int(any('[Session '+w in x for w in ('answer_','sharegpt_','ultrachat_')))
        src=LIB/f'data/instances/longmemeval/{split}.jsonl'
        old=set()
        for r in rows(src):
            v=r['meta']
            assert v['memory_chunking']['max_sessions']==6
            validate_chunks(r['history'],v['memory_chunks'],max_sessions=6)
            total+=len(v['memory_chunks'])
            old.add(r['instance_id'])
        ids={r['instance_id'] for r in oracle}
        out[split]=dict(raw_session_id_leaks=leaks,n_old=len(old),overlap=len(old&ids),
                        oracle_chunks=sum(len(v['meta']['memory_chunks']) for v in oracle))
    out.update(n_old_chunks=total,n_oracle=sum(q['oracle_chunks'] for q in out.values()))
    print('两套记忆输入',out,flush=True)
    return out
def dist(z):
    old=read(RES/'diagnostics/diagnostics.json')['section2']['e11_attribution']['modernbert_all_tasks']
    now=read(RES/'E11/modernbert_confusion.json')
    result={}
    for lab,data in [('archived',old),('current',now)]:
        a=metrics(data['confusion'])
        assert data['labels']==M
        for k in ['macro_f1','accuracy','recall']:assert not list(cmp_tree(data[k],a[k]))
        mat=np.array(data['confusion'],float)
        r=mat/mat.sum(axis=1,keepdims=True)
        m=1.-(r+r.T)/2
        np.fill_diagonal(m,0)
        result[lab]=dict(**a,dist={x:{y:m[i,j] for j,y in enumerate(M)} for i,x in enumerate(M)})
    changed=Counter();n=0
    it=csv.DictReader(io.TextIOWrapper(z.open(audit.RESULT+'E12/mediation_input.csv')))
    for row in it:
        w,r=row['writer'],row['reader']
        old=result['archived']['dist'][w][r]
        assert abs(float(row['dist'])-old)<1e-12
        if abs(old-result['current']['dist'][w][r])>1e-12:changed['-'.join(sorted([w,r]))]+=1
        n+=1
    result.update(n=n,changed_pairs=len(changed),changed_rows=sum(changed.values()),counts=changed)
    print('距离核对',n,changed,flush=True)
    return result
def compare_source(z):
    def get(f):return json.loads(z.read(audit.RESULT+'E1/'+f+'.json'))
    plan=get('musique_source_v2/plan')
    protos=[get('musique_dev_release')['source_protocol'],plan['protocol']]
    task=MuSiQue(config.task_cfg('musique'))
    abc=LIB/'data/raw/musique/musique_ans_v1.0_dev.jsonl'
    assert sha(abc)==plan['dataset_sha256']
    originals={r['id']:r for r in rows(abc)}
    data={(r['protocol_hash'],r['instance_id']):r for r in audit.rows(z,'E1/source_episodes_musique_S.jsonl')}
    states={p:{} for p in protos}
    for p in protos:
        for q in plan['ordered_ids']:
            x=originals[q]
            answers=[x['answer']]+x.get('answer_aliases',[])
            r=data[p,q]
            ep=types.SimpleNamespace(steps=[Step(**s) for s in r['steps']],won=r['won'],parse_failures=r['parse_failures'],answer=r['answer'])
            env=SearchEnv(x,task.cfg['top_k'],answers)
            for step in ep.steps:
                if step.action=='<parse-failure>':env.log.append([])
                else:env.step(step.action)
            assert env.won()==ep.won
            reason,inst=task.evaluate_episode(x,answers,'Question: '+x['question'],ep,env,source_split='dev')
            states[p][q]=dict(eligible=inst is not None,exact=env.won())
    ids=set(plan['ordered_ids'])
    ans=dict(official_dev_questions=len(ids))
    for k in ['eligible','exact']:
        old,new=[{q for q,r in states[p].items() if r[k]} for p in protos]
        ans['old_'+k]=len(old);ans['new_'+k]=len(new)
        ans['paired_'+k]=Counter(f'{int(q in old)}_to_{int(q in new)}' for q in ids)
    frozen={x['instance_id'] for x in audit.cases(z,'musique','dev')}
    v1=z.read('idiolects/data/instances/musique/dev_source_v1.jsonl')
    assert sha(v1)==get('musique_dev_release')['dev_sha256']
    frozen_first={r['instance_id'] for r in map(json.loads,io.BytesIO(v1))}
    ans['dev']=len(frozen_first)
    ans['dev_frozen']=len(frozen)
    ans['reserve_count']=ans['old_eligible']-len(frozen_first)
    ans['dev_reserved_eligible']=ans['new_eligible']-len(frozen)
    for p,split in zip(protos,[frozen_first,frozen]):
        eligible={q for q in ids if states[p][q]['eligible']}
        assert {i.removeprefix('msq-') for i in split}<=eligible
    print('MSQ 配对',ans,flush=True)
    return ans
def source16(z):
    out={}
    for t in TASKS:
        base=audit.cases(z,t,'test')[:150]
        ids={r['instance_id'] for r in base}
        rel=sorted(n for n in z.namelist() if n.startswith(audit.RESULT+'E16_R2/source/'+t+'/shard_') and n.endswith('.jsonl'))
        seen={};good=0
        for name in rel:
            with z.open(name) as file:
                d=[json.loads(l) for l in file]
            good+=sum(v['reason']=='eligible' for v in d)
            assert all(v['rank'] not in seen for v in d)
            seen.update({v['rank']:v['candidate'] for v in d})
        out[t]=dict(n=len(ids),processed=len(seen),eligible=good,shards=len(rel))
    r2=defaultdict(dict)
    for r in audit.rows(z,'E16_R2/runs.jsonl'):
        r2[r['task']][r['instance_id'],r['writer'],r['reader']]=r['success']
    lme={(r['instance_id'],r['writer'],r['reader']):r['success'] for r in audit.rows(z,'E4/runs.jsonl') if r['task']=='longmemeval'}
    for t in TASKS:
        prefix={r['instance_id'] for r in audit.cases(z,t,'test')[:150]}
        new={x[0] for x in r2[t]}
        out[t].update(overlap=len(prefix&new),n_items=len(new))
        if t=='longmemeval':
            assert all(lme[k]==v for k,v in r2[t].items())
            out[t].update(runs_seeded=len(r2[t]))
    print('换源',out,flush=True)
    return out
def other(z):
    e0={}
    for k,path,index in [('M5A','m5_m6_batch_benchmark_a6000_m5/M5',1),('M6A','m5_m6_batch_benchmark_a6000/M6',0),('M6L','m5_m6_batch_benchmark/M6',1)]:
        entry=read(RES/('E0/'+path+'.json'))['results'][index]
        nseq=int(entry['label'].split('_seq')[1].split('_')[0])
        assert nseq==entry['max_num_seqs']==entry['real_workers']
        e0[k]=dict(max_num_seqs=nseq,e0_determinism=entry['e0_identical']/entry['e0_total'])
    sets=defaultdict(set)
    for item in audit.cases(z,'alfworld','test'):
        g=item['instance_id'].rsplit('-c',1)[0]
        sets[g.split('__')[1]].add(g)
    control=read(RES/'E2/calibration/e2_c11_alf_msq/E2/c11_summary.json')
    records=list(rows(RES/'E2/calibration/e2_c11_alf_msq/E2/runs.jsonl'))
    raw=[x for x in records if x['task']=='alfworld']
    cal={}
    for key in ['default','none','full']:
        d=[r for r in raw if r['condition']==key]
        n=sum(r['steps'] for r in d)
        fails=sum(r['meta']['parse_failures'] for r in d)
        cal[key]=dict(steps=n,pf=fails,pf_pct=100*fails/n)
        # C11 的 steps 含中止时按步数上限计的惩罚，另记实际转录长度。
        assert all(len(r['transcript'])==r['steps'] or r['error']=='parse' for r in d)
        messages=sum(len(r['transcript']) for r in d)
        cal[key].update(observed=messages,by_turn_pct=100*fails/messages,aborts=sum(r['error']=='parse' for r in d))
    def rate(c):
        vals=[r['success'] for r in raw if r['reader']=='M1' and r['condition']==c and (c!='default' or r['budget']=='medium')]
        return sum(vals)/len(vals)
    cal['M1_hr']=(rate('default')-rate('none'))/(rate('full')-rate('none'))
    for k,base in [('early',RES/'E2'),('oracle',RES/'E2/calibration/lme_oracle_pilot/E2'),('lme10',RES/'E2/calibration/lme10_pilot/E2')]:
        run=[r for r in rows(base/'runs.jsonl') if r['task']=='longmemeval']
        clipped=[r for r in run if r['condition']=='full' and r['meta'].get('full_history_truncated')]
        default=[r for r in run if r['condition']=='default' and r['instance_id'].endswith('_abs')]
        cal[k]=dict(clip=len(clipped),primary_clip=sum(not r['instance_id'].endswith('_abs') for r in clipped),
                    primary=sum(not r['instance_id'].endswith('_abs') for r in run),
                    default_abs=len(default),correct_abs=int(sum(r['success'] for r in default)))
    plan=(ROOT/'docs/experimental_plan.md').read_text()
    nom=re.search(r'nom_candidates <- c\((300L, 400L, 440L)\)',(LIB/'analysis/power.R').read_text())[1]
    cal['largest']=max(int(x.removesuffix('L')) for x in nom.split(', '))
    cal['hr_target']=list(map(float,re.search(r'between (0\.4) and (0\.8) for the median reader',plan).groups()))
    cal['attention']=int(re.search(r'Full success is below (\d+)%',plan)[1])
    total=Counter();fail=Counter()
    for x in audit.rows(z,'E4/runs.jsonl'):
        if x['task']=='alfworld':
            pair=x['writer']+'-'+x['reader']
            total[pair]+=1;fail[pair]+=int(x['error']=='parse')
    flagged={k:v for k,v in fail.items() if v/total[k]>=.02}
    notes=[s for s in audit.rows(z,'E4/summaries.jsonl') if s['truncated']]
    content=[r for r in audit.rows(z,'E9/content.jsonl') if r['budget']=='medium']
    main=[r for r in content if not r['instance_id'].endswith('_abs') and r['condition']=='default|-|S|words|t0.0']
    min_gate=float(re.search(r'min_kfr >= ([0-9.]+)',(LIB/'idiolects/experiments/analyses.py').read_text())[1])
    details=dict(fact_hits=sum(len(r['fact_hits']) for r in main),n_claims=sum(r['n_claims'] for r in main),threshold=min_gate,
        LME_P2=sum(r['condition']=='default|P2|S|words|t0.0' and r['task']=='longmemeval' for r in content))
    corrupt=read(RES/'E7/archive_corrupt_runs_line_20261208/corrupt_lines.json')
    obs=dict(env=e0,origins={k:len(s) for k,s in sets.items()},cal=cal,flagged=len(flagged),counts=flagged,
        truncated=len(notes),primary_truncated=sum(not r['instance_id'].endswith('_abs') for r in notes),content=details,fragments=len(corrupt))
    print('补充逐题核对',obs,flush=True)
    return obs
def main():
    with zipfile.ZipFile(SV) as z:
        for task,run in [('historical',other),('source16',source16),('distance',dist),('memory',memory),('source41',compare_source)]:
            if len(sys.argv)==1 or task in sys.argv:save(task+'.json',run(z))
if __name__=='__main__':main()
