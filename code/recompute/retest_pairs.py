"""辅助模型重测只读核验。旧回执和空缓存仍由 nine.auxiliary 按原口径核查。"""
import ast
import hashlib
import json
import re
from pathlib import Path
import yaml

from catalog import RETEST_DIR, registry, sha256
from phase4 import RERUNS, received, sources


def text_hash(value):
    return hashlib.sha256(value.encode('utf8')).hexdigest()


def request(model, prompt):
    thinking = model=='X1'
    extra = {'chat_template_kwargs': {'enable_thinking':True}} if thinking else {}
    return dict(kind='chat',messages=[dict(role='user',content=prompt)],max_tokens=8192 if thinking else 64,
                temperature=0.0,top_p=1.0,stop=None,extra=extra,sample=0)


def compare(model, prompts, a, b, meta, start, finish, strip):
    assert a.keys()==b.keys() and len(a)==len(prompts)==len(set(prompts))==200
    assert max(v['t'] for v in a.values()) < min(v['t'] for v in b.values())
    ids=set()
    rows=[]
    for i,prompt in enumerate(prompts):
        payload = request(model,prompt)
        ident = dict(hf_id=meta['hf_id'],rev=meta['revision'],execution_id=meta['execution_id'],**payload)
        key = text_hash(json.dumps(ident, sort_keys=True))
        left,right = a[key],b[key]
        for v in (left,right):
            reply = v['response']
            assert v['model']==reply['model']==meta['hf_id']
            assert v['revision']==meta['revision'] and v['execution_id']==meta['execution_id']
            assert v['request']==payload and start<=v['t']<=finish
            assert len(reply['choices'])==1 and reply['id'] and reply['id'] not in ids
            message = reply['choices'][0]['message']
            assert message['role']=='assistant' and v['text'] and strip(message['content'] or '')==v['text']
            ids.add(reply['id'])
        same = left['text']==right['text']
        rows.append([model,i,text_hash(prompt),key,text_hash(left['text']),text_hash(right['text']),int(same)])
    assert len(ids)==400
    different = [r[1] for r in rows if not r[-1]]
    count = sum(r[-1] for r in rows)
    rate = count/len(rows)
    return dict(n_pairs=len(rows),identical=count,determinism=rate,passed=rate>=0.98,
                different_prompt_indices=different,response_ids=len(ids)), rows


def verify_lock(model,files,spec):
    folder = 'M1' if model=='X1' else model
    src = registry().server_path(f'models/{folder}/VERIFIED.json')
    original = json.loads(src.read_text())
    lock = json.loads(files[f'locks/{model}.json'].read_text())
    assert lock['model']==model and lock['weight_dir']==folder
    assert lock['sha256']==spec['lock_sha256']==sha256(src)
    assert lock['revision']==original['revision'] and lock['hf_id']==original['hf_id']
    expected = {q['name']:(q['size'],q['hash']) for q in original['files']}
    assert expected=={q['name']:(q['bytes'],q['digest']) for q in lock['files']}
    assert len(expected)==len(lock['files'])==len(original['files'])
    assert any(k.endswith('.safetensors') for k in expected)
    for q in lock['files']:
        assert q['algorithm']=={40:'git-blob',64:'sha256'}[len(q['digest'])]
    return lock


def audit_dispatch(model, files, attempts):
    """以控制台记录与服务访问日志独立核对每次调度、部署和正式生成的边界。"""
    seen = set()
    rows = []
    for name in sorted(k for k in files if k.startswith(f'dispatch_{model}_')):
        match = re.fullmatch(r'dispatch_[PX]\d_(\d+)_(\d+)_(\d+)\.log',name)
        assert match and files[name].stat().st_size < 65536
        port, gpu, ns = map(int, match.groups())
        first = files[name].read_text().splitlines()[0]
        event = dict(log=name, port=port, gpu=gpu, time_ns=ns, attempt='', requests=0)
        if first != 'No idle slot':
            status = ast.literal_eval(first)
            run, = [key for key, value in attempts.items() if value==status]
            assert run not in seen and status['model']==model and gpu==status['gpu']
            seen.add(run)
            prefix = f'jobs/{model}/{run}/deployment/'
            log, = [k for k in files if k.startswith(prefix) and k.endswith('.log')]
            text = files[log].read_text()
            codes = re.findall(r'"POST /v1/chat/completions HTTP/1\.[01]" (\d{3})\b',text)
            assert text.count('POST /v1/chat/completions ')==len(codes)
            assert codes==['200']*(400 if status['complete'] else 0), (model, run, len(codes))
            event.update(attempt=run,requests=len(codes),access_log=log)
        rows.append(event)
    assert seen==set(attempts)
    assert sum(r['requests'] for r in rows)==400
    return sorted(rows,key=lambda row:row['time_ns'])


def verify_model(model,job,files,prompts):
    from auditlib import RES, read
    from idiolects.llm import strip_thinking
    from nine import dbrows
    spec = read(files[f'specs/{model}.json'])
    old = spec['receipt']
    lock = verify_lock(model,files,spec)
    assert old==read(RES/f'E0/model_{model}_det.json')
    assert spec['job']['model']==old['model']==model and job==spec['job']['name']
    former = 'operations/idle_pool/'+job
    assert spec['status']==read(RES/former/'status.json')
    earlier = former+'/attempt_'+str(spec['status']['attempt'])
    for name in ('deployment','runtime'):
        assert spec[name]==read(registry().server_path(earlier+'/'+name+'.json'))
    path = f'jobs/{model}/'
    runs = sorted({n.split('/')[2] for n in files if n.startswith(path+'attempt_')})
    assert set(runs)=={f'attempt_{i+1}' for i in range(len(runs))}
    attempts = {r:read(files[path+r+'/status.json']) for r in runs}
    valid, = [r for r,s in attempts.items() if s['complete']]
    assert valid==f'attempt_{len(runs)}'
    for r,s in attempts.items():
        assert s['model']==model and s['started_at']<=s['finished_at']
        if r!=valid:
            assert 'error' in s and 'inference_started' not in s
            assert path+r+'/inference.json' not in files
            assert not any(k.startswith(path+r+'/answers/') for k in files)
    dispatch=audit_dispatch(model, files, attempts)
    status=attempts[valid]
    path+=valid+'/'
    def load(name):
        return read(files[path+name+'.json'])
    dep=load('deployment')
    cmd=dep['command']
    assert load('runtime')==spec['runtime']
    assert load('deployment/server_'+model+'_'+str(dep['port']))==dep
    service_log, = [e['access_log'] for e in dispatch if e['attempt']==valid]
    assert dep['log']=='/path/to/project/rerun_2026-12-15/'+service_log
    for field in ('revision','model','command','packages','port','effective_memory_utilization'):
        assert dep[field]==spec['deployment'][field],(model,field)
    assert dep['host']==status['host']
    assert load('launch')['slot']['is_idle'] and dep['shared_gpu'] is False
    card,=dep['hardware']
    assert int(card['index'])==status['gpu']
    assert int(card['memory_used'])<128 and int(card['utilization'])<5
    for field in ('name','memory_total'):
        assert card[field]==spec['deployment']['hardware'][0][field]
    assert str(spec['job']['max_num_seqs'])==cmd[cmd.index('--max-num-seqs')+1]
    assert cmd[cmd.index('--seed')+1]=='13' and cmd[cmd.index('--dtype')+1]=='bfloat16'
    assert cmd[cmd.index('--served-model-name')+1]==lock['hf_id']
    assert lock['hf_id'] in {x['id'] for x in load('ready')['data']}
    assert load('inference')['cmd'][1:]==spec['job']['cmd'][1:]
    assert load('inference')['started_at']==status['inference_started']>=status['started_at']
    recpath=path+f'model_{model}_det_rerun.json'
    assert files[recpath].read_bytes()==files[path+f'results/E0/model_{model}_det.json'].read_bytes()
    receipt=read(files[recpath])
    assert receipt['hf_id']==old['hf_id']==lock['hf_id']
    assert receipt['model']==model and receipt['revision']==dep['revision']==lock['revision']
    assert receipt['execution_id']==spec['runtime'][model]['execution_id']==old['execution_id']
    assert receipt.get('max_num_seqs')==old.get('max_num_seqs')
    assert status['inference_started']<=receipt['time']<=status['finished_at']
    dbs=[]
    for letter in 'ab':
        fp, = [n for n in files if n.startswith(path+'answers/') and n.endswith(f'/check_{model}_{letter}.sqlite')]
        assert all(not n.startswith(fp+'-') or not files[n].stat().st_size for n in files if n.endswith(('-wal','-journal')))
        dbs.append(fp)
    assert Path(dbs[0]).parent==Path(dbs[1]).parent
    values,rows=compare(model,prompts,*(dbrows(files[n]) for n in dbs),receipt,
                        status['inference_started'],receipt['time'],strip_thinking)
    for key in ('n_pairs','identical','determinism','passed'):
        assert values[key]==receipt[key],(model,key)
    assert status['identical']==values['identical'] and status['passed']==values['passed']
    assert status['returncode']==(0 if values['passed'] else 1)
    if not values['passed']:
        assert 'decoding determinism' in files[path+'run.log'].read_text()
    values.update(revision=receipt['revision'],execution_id=receipt['execution_id'],attempt=valid,dispatch=dispatch,
                  files=[RETEST_DIR+'/'+n for n in dbs],receipt=RETEST_DIR+'/'+recpath,job=job,
                  old=old['identical'],host=dep['host'],gpu=card['name'],weights_lock=lock['sha256'])
    return values,rows


def verify():
    from auditlib import LIB, CALC, REC, dump_table, save
    from nine import prompts0,JOBS
    files=received(RETEST_DIR)
    src=sources(files,'source.sha256')
    assert set(JOBS)==set(RERUNS.values())
    assert src['retest/one.py']==sha256(registry().path('project/retest/one.py'))
    assert all('idiolects/scripts/'+f+'.py' in src for f in
               ('launch_server','tier2_common','run_e10_paraphrase','run_e15_prep','run_e16_prep'))
    roster=yaml.safe_load((LIB/'configs/models.yaml').read_text())['models']
    prompts=prompts0()
    lines=REC.read_text().splitlines()
    summary={};pairs=[]
    for line,m in RERUNS.items():
        r,rows=verify_model(m,JOBS[m],files,prompts)
        assert roster[m]['revision']==r['revision']
        assert bool(roster[m].get('chat_kwargs',{}).get('enable_thinking'))==(m=='X1')
        mark=('通过' if r['passed'] else '未通过')+'[来源: '+r['receipt']+'::passed]'
        assert lines[line-1].endswith('| '+mark+' |')
        summary[m]=r
        pairs.extend(rows)
        print(m,r['identical'],'/',r['n_pairs'],'通过',r['passed'],flush=True)
    assert len(pairs)==1000
    dump_table(CALC/'九项/重测逐对.tsv',
               ['模型','提示序号_从0起','提示文本SHA256','请求键','A文本SHA256','B文本SHA256','相同'],pairs)
    save('九项/重测证据.json',summary)
