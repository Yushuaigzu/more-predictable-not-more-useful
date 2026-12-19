"""R02，按原协议重放已缓存的检索动作、核算测试切点和开发/测试划分。不接入推理。"""
from auditlib import *
import types, unicodedata
from dialects_v2 import audit
from idiolects import textutil,config
from idiolects.schemas import Instance,Step
from idiolects.tasks.musique import SearchEnv,MuSiQue
from scripts.compute_paper_diagnostics import ALF_SOURCE_PROTOCOL
def norm(s):
    return ' '.join(re.findall(r'\w+',unicodedata.normalize('NFKC',s).casefold()))
def samples(z):
    out={}
    for t in TASKS:
        D=[Instance.from_dict(a) for a in audit.cases(z,t,'dev')]
        T=[Instance.from_dict(a) for a in audit.cases(z,t,'test')]
        dcnt=sum(i.instance_id.endswith('_abs') for i in D)
        tcnt=sum(i.instance_id.endswith('_abs') for i in T)
        result=out[t]=dict(dev=len(D),test=len(T),dev_qa=len(D)-dcnt,dev_abs=dcnt,test_abs=tcnt,
            primary=len(T)-tcnt,cells=(len(T)-tcnt)*len(M)**2)
        if t=='longmemeval':
            w=[sum(len(turn['content'].split()) for s in x.history for turn in s['turns']) for x in T]
            raw=read(LIB/'data/raw/longmemeval/longmemeval_s.json')
            result['source_n']=len(raw)
            result['source_unique']=len(set(a['question_id'] for a in raw))
        else:
            w=[len(textutil.render_prefix(i.prefix).split()) for i in T]
            result.update(steps=np.mean([len(i.prefix) for i in T]),remain=np.mean([i.meta['remaining_gold_steps'] for i in T]))
        result.update(words=np.mean(w),sd=np.std(w))
        if t=='alfworld':
            eps={x['instance_id']:x['won'] for x in audit.rows(z,'E1/source_episodes_alfworld_S.jsonl') if x['protocol_hash']==ALF_SOURCE_PROTOCOL}
            logs={x['id']:x['won'] for x in audit.rows(z,'E1/source_log_alfworld.jsonl')}
            assert eps==logs,(len(eps),len(logs))
            cuts=Counter(i.instance_id.rsplit('-c',1)[0] for i in D+T)
            assert len(set(cuts.values()))==1
            result.update(source_n=len(eps),won=sum(eps.values()),success=sum(eps.values())/len(eps),cuts=min(cuts.values()))
        elif t=='musique':
            result.update(source_split=Counter(i.meta['source_split'] for i in T),hops=Counter(i.meta['hops'] for i in T))
    print('切点核对',out)
    return out
def eligibility(z):
    p=LIB/'data/raw/musique'
    def readplan(f):return json.loads(z.read(audit.RESULT+'E1/'+f+'.json'))
    sel=readplan('musique_dev_release')['source_protocol']
    dev=readplan('musique_source_v2/plan')
    train=readplan('musique_source_train/plan')
    task=MuSiQue(config.task_cfg('musique'))
    def replay(records,plan,protocol,raw,split):
        assert sha(raw)==plan['dataset_sha256']
        ids=plan['ordered_ids']
        interest=set(ids)
        gold={r['id']:r for r in map(json.loads,io.BytesIO(raw)) if r['id'] in interest}
        cache={r['instance_id']:r for r in records if r['protocol_hash']==protocol}
        assert len(ids)==len(gold)==len(cache)
        eligible=[]; won=0; dist=Counter()
        for qid in ids:
            ex=gold[qid]
            r=cache[qid]
            ep=types.SimpleNamespace(steps=[Step(**s) for s in r['steps']],won=r['won'],parse_failures=r['parse_failures'],answer=r['answer'])
            golds=[ex['answer']]+ex.get('answer_aliases',[])
            env=SearchEnv(ex,task.cfg['top_k'],golds)
            for step in ep.steps:
                if step.action=='<parse-failure>':env.log.append([])
                else:env.step(step.action)
            assert env.won()==r['won'],qid
            won+=int(env.won())
            reason,inst=task.evaluate_episode(ex,golds,'Question: '+ex['question'],ep,env,source_split=split)
            dist[reason]+=1
            if inst is not None:eligible.append(inst)
        ans=dict(completed=len(ids),exact_match=won,eligible=len(eligible),counts=dist)
        print(split,protocol[:8],ans,flush=True)
        return ans,eligible
    devraw=(p/'musique_ans_v1.0_dev.jsonl').read_bytes()
    rowsdev=list(audit.rows(z,'E1/source_episodes_musique_S.jsonl'))
    first,_=replay(rowsdev,dev,sel,devraw,'dev')
    second,okdev=replay(rowsdev,dev,dev['protocol'],devraw,'dev')
    with zipfile.ZipFile(p/'official_data.zip') as official:
        third,oktrain=replay(audit.rows(z,'E1/musique_source_train/source_episodes_train_S.jsonl'),train,train['protocol'],official.read('data/musique_ans_v1.0_train.jsonl'),'train')
    d=audit.cases(z,'musique','dev')
    ix={i['instance_id'] for i in d}
    assert ix.issubset({u.instance_id for u in okdev})
    second['dev_frozen']=len(ix)
    qs={norm(i['meta']['raw']['question']) for i in d}
    pool=[];c=Counter()
    for batch,subset in [('dev',okdev),('train',oktrain)]:
        for i in subset:
            q=norm(i.meta['raw']['question'])
            if i.instance_id in ix or q in qs:continue
            pool.append(i.instance_id);ix.add(i.instance_id);qs.add(q);c[batch]+=1
    assert pool==[x['instance_id'] for x in audit.rows(z,'E1/musique_source_train/test_reserve_pool.jsonl')]
    used=[x['instance_id'] for x in audit.cases(z,'musique','test')]
    rem=[x['instance_id'] for x in audit.rows(z,'E1/musique_source_train/test_unused_reserve_106.jsonl')]
    assert pool==used+rem
    third.update(train_eligible=third['eligible'],train_unique_added=c['train'],dev_reserved_eligible=c['dev'],reserve=len(rem))
    n=second['completed']+third['completed'];w=second['exact_match']+third['exact_match']
    return dict(first=first,dev2=second,train=third,source_n=n,won=w,success=w/n)
def main():
    with zipfile.ZipFile(SV) as z:
        out=samples(z)
        out['musique'].update(eligibility(z))
    save('sample.json',out)
if __name__=='__main__':main()

