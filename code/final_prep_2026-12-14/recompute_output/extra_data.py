"""从已保存的输入复核分母、逐题面板、E18 三组受控笔记和门槛。"""
from auditlib import *
import random,ast
from dialects_v2 import audit
from scripts import run_msq_reserve_intervention as e18
from idiolects import config
def check_pairs():
    out={}
    for fn in ['scripts/tier2_common.py','scripts/run_e15_prep.py','idiolects/experiments/checks.py']:
        src=(LIB/fn).read_text()
        one=next(node for node in ast.walk(ast.parse(src)) if isinstance(node,ast.Assign) and getattr(node.targets[0],'id','')=='prompts' and isinstance(node.value,ast.ListComp) and 'drawer' in ast.get_source_segment(src,node.value))
        expr=ast.unparse(one.value)
        assert expr=="""[f'Summarize in one sentence: the agent opened drawer {rng.randint(1, 9)} and found a key {i}.' for i in range(200)]"""
        rng=random.Random(13)
        prompts=[f'Summarize in one sentence: the agent opened drawer {rng.randint(1, 9)} and found a key {i}.' for i in range(200)]
        assert len(set(prompts))==len(prompts)
        out[Path(fn).stem]=dict(prompts=len(prompts),sha=sha(json.dumps(prompts).encode()))
    for m,r in read(RES/'E0/serial_adoption.json')['models'].items():
        info=read(RES/f'operations/idle_pool/E0_serial_{m}/status.json')
        assert info['state']=='done' and info['agreement']==r['matched']/r['compared']
        out[m]=dict(log_rate=info['agreement'],recovered_count=info['agreement']*r['compared'])
    return out
def controls(z):
    with tempfile.TemporaryDirectory(dir=CALC) as tmp:
        for name in ['dev','test']:
            (Path(tmp)/name).write_bytes(z.read(f'idiolects/data/instances/musique/{name}.jsonl'))
        insts,aux=e18.load_reserve_instances(dev_path=Path(tmp)/'dev',test_path=Path(tmp)/'test',require_splits=True)
    exp='E18_msq_intervention'
    lookup={(r['instance_id'],r['condition']):r for r in audit.rows(z,exp+'/summaries.jsonl')}
    pairs={r['instance_id']:r for r in audit.rows(z,exp+'/controlled_pairs.jsonl')}
    counts=Counter()
    assert len(insts)==len(pairs)
    budget=config.budget_words('musique','medium')
    assert {r['budget_words'] for r in lookup.values()}=={budget}
    present=diff=0
    for inst in insts:
        iid=inst.instance_id
        schema=lookup[iid,'schema_M1']
        rec=lookup[iid,'closedbook_guess_M1']
        first=e18.clean_guess_text(rec['meta']['attempt1_raw_text'])
        final=e18.clean_guess_text(rec['raw_text'])
        status='valid' if e18.validate_guess_text(first)[0] else ('retried_valid' if e18.validate_guess_text(final)[0] else 'abstained_or_invalid')
        assert status==rec['meta']['guess_status']
        counts[status]+=1
        new=e18.build_controlled_pair(inst,schema['text'],rec['text'],guess_status=status,budget_words=budget)
        present+=int(new['gold_alias_in_stem'])
        for k in ['ctrl_stem_only','ctrl_open','ctrl_conjecture']:
            assert new[k]==pairs[iid][k]==lookup[iid,k]['text']
        diff+=int(new['gold_alias_in_stem']!=pairs[iid]['gold_alias_in_stem'])
    assert diff==0
    return dict(n=len(pairs),checked_texts=3*len(pairs),guess_status_counts=counts,items_with_gold_alias_in_stem=present,
                budget_words=budget)
def paneldata(z):
    data={}
    for exp in ['E10','E15','E19_test']:
        cells=defaultdict(set);ids=defaultdict(set)
        for r in audit.rows(z,exp+'/runs.jsonl'):
            t,i=r['task'],r['instance_id']
            cells[t,i].add((r['writer'],r['reader']))
            ids[t].add(i)
        if exp=='E15':
            cfg=config.load('experiments')['E15']
            allpairs={(a,b) for a in cfg['writers'] for b in cfg['readers']}
            assert all(p==allpairs for p in cells.values())
        m={len(p) for p in cells.values()}
        assert len(m)==1
        assert len({len(x) for x in ids.values()})==1
        n=len(ids['alfworld'])
        for t,j in ids.items():assert j=={x['instance_id'] for x in audit.cases(z,t,'test')[:n]}
        data[exp]=dict(n_items=n,n_pairs=m.pop(),n_primary={t:sum(len(cells[t,i]) for i in ii if not i.endswith('_abs')) for t,ii in ids.items()})
    assert data['E15']['n_primary']==data['E19_test']['n_primary'] or data['E19_test']['n_pairs']==36
    data['E10']['kfr_gate']=dict(max_abs_diff_pp=float(re.search(r'KFR_MAX_DROP_PP = (\d+\.\d+)',(LIB/'scripts/run_e10_paraphrase.py').read_text())[1]))
    return data
def main():
    out=dict(E0=check_pairs())
    with zipfile.ZipFile(SV) as z:
        out['E18']=controls(z)
        out.update(paneldata(z))
    print(out)
    save('additional.json',out)
if __name__=='__main__':main()
