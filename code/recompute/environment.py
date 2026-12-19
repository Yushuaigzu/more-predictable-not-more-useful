"""E0 的确定性证据。回放现成 ALF 动作和 BM25 检索。仅本机符号环境和 SQLite 只读连接。"""
from auditlib import *
import sqlite3,inspect,shutil,subprocess,contextlib
from dialects_v2 import audit
from idiolects import config
from idiolects.experiments import checks
from idiolects.tasks.musique import SearchEnv
from scripts.compute_paper_diagnostics import ALF_SOURCE_PROTOCOL
ALF=ALFDIR
def games(z,td):
    from idiolects.tasks.alfworld import TWEnv
    files=list(dict.fromkeys(x['meta']['gamefile'] for x in audit.cases(z,'alfworld','test')))[:100]
    episodes={r['instance_id']:r for r in audit.rows(z,'E1/source_episodes_alfworld_S.jsonl') if r['protocol_hash']==ALF_SOURCE_PROTOCOL}
    assert set(files)<=set(episodes)
    vals=[]
    assert Path(td).is_relative_to(CALC)
    with contextlib.nullcontext(td) as td:
        os.environ.update(ALFWORLD_DATA=td,HOME=td,TEMP=td,TMPDIR=td)
        # WSL 的 Windows 挂载点会延后删除仍在动态加载的 .so 文件。
        # 保留每局独立的库副本直到 env.close()，游戏逻辑和输入都不改。
        import fast_downward.interface as core
        import types
        def library_dir():
            return contextlib.nullcontext(tempfile.mkdtemp(dir=td))
        core.tempfile=types.SimpleNamespace(TemporaryDirectory=library_dir)
        for i,f in enumerate(files):
            name='json_2.1.1/'+f.split('json_2.1.1/')[1]
            orig=registry().path('vendor/alfworld/'+name)
            assert orig.is_file() and orig.resolve().is_relative_to(ALF)
            work=Path(td)/name
            work.parent.mkdir(parents=True)
            shutil.copyfile(orig,work)
            actions=episodes[f]['steps']
            env=TWEnv(str(work),max_steps=len(actions)+5)
            try:obs=env.replay([p['action'] for p in actions])
            finally:env.close()
            ok=len(obs)==len(actions) and all(a.strip()==b['observation'].strip() for a,b in zip(obs,actions))
            vals.append(dict(path=name,sha256=sha(orig),n=len(actions),identical=ok))
            if i%10==0:print('本地符号回放',i+1,ok,flush=True)
    assert len(vals)==100 and all(v['identical'] for v in vals)
    save('games.json',dict(n=len(vals),matched=sum(v['identical'] for v in vals),episodes=vals))
def checks0(z):
    info={}
    root=RES/'E0'
    def connection(f):
        with sqlite3.connect(f.as_uri()+'?mode=ro&immutable=1',uri=True) as db:
            assert db.execute('pragma integrity_check').fetchone()==('ok',)
            return {k:json.loads(v)['text'] for k,v in db.execute('select k,v from cache')}
    models={}
    for m in checks.ALL_MODELS:
        receipt=read(root/f'model_{m}.json')
        assert receipt['revision']==config.models()[m]['revision']
        a,b=[connection(root/f'check_{m}_{d}.sqlite') for d in 'ab']
        if m in M:assert set(a)==set(b)
        cnt=sum(a[key]==b[key] for key in set(a)&set(b))
        item=models[m]=dict(smoke=receipt['smoke'],resolved=receipt['resolve'],replay=receipt.get('cache_replayed',0),
                    n=len(a),hits=cnt,rate=cnt/len(a) if a else None)
        if (root/f'model_{m}_det.json').exists():
            r=read(root/f'model_{m}_det.json')
            item['from_receipt']=r['identical']/r['n_pairs']
    serial=read(root/'serial_adoption.json')['models']
    for m,r in serial.items():
        assert models[m]['rate']==r['previous']
        models[m]['from_receipt']=r['matched']/r['compared']
    info.update(models=models,n_models=len(models),smoke=sum(r['smoke'] for r in models.values()),resolved=sum(r['resolved'] for r in models.values()),
           cached=sum(r['replay'] for r in models.values()),minimum=float(re.search(r'min\(rates\) >= (\.\d+)',inspect.getsource(checks.report_pre))[1]))
    mus=audit.cases(z,'musique','test')[:100]
    matches=0
    for it in mus:
        ex=it['meta']['raw']
        first,second=(SearchEnv(ex,2,[]).bm25.top(ex['question'],2) for _ in range(2))
        matches+=int(first==second and len(set(first))==2)
    info['retrieved']=matches
    overall=defaultdict(lambda:dict(turns=0,parsed=0))
    detail=defaultdict(lambda:dict(turns=0,parsed=0))
    def add(c,k,steps):
        c[k]['turns']+=len(steps)
        c[k]['parsed']+=sum(x['action']!='<parse-failure>' for x in steps)
    dev=json.loads(z.read(audit.RESULT+'E1/musique_source_v2/plan.json'))
    for t,h in [('alfworld',ALF_SOURCE_PROTOCOL),('musique',dev['protocol'])]:
        for row in audit.rows(z,f'E1/source_episodes_{t}_S.jsonl'):
            if row['protocol_hash']==h:add(overall,'S/'+t,row['steps'])
    for r in audit.rows(z,'E3/runs.jsonl'):
        if r['task'] not in TASKS[:2]:continue
        name=r['reader']+'/'+r['task']
        add(overall,name,r['transcript'] or [])
        add(detail,name+'/'+r['condition'],r['transcript'] or [])
    threshold=int(re.search(r'turns"\] >= (\d+)',inspect.getsource(checks.post))[1])
    info.update(coverage=overall,details=detail,threshold=threshold,groups=sum(v['turns']>=threshold for v in overall.values()),
       min_rate=min(v['parsed']/v['turns'] for v in overall.values()),cond_min=min(v['parsed']/v['turns'] for v in detail.values()))
    print('解析分组',list(cmp_tree(overall,read(root/'parser_coverage.json')))[:5],list(cmp_tree(detail,read(root/'parser_coverage_e3_by_condition.json')))[:5])
    print({k:v for k,v in info.items() if not isinstance(v,dict)})
    save('env.json',info)
if __name__=='__main__':
    with zipfile.ZipFile(SV) as z:
        if len(sys.argv)==1 or 'stats' in sys.argv:checks0(z)
        if 'worker' in sys.argv:
            games(z,sys.argv[-1])
        elif len(sys.argv)==1 or 'games' in sys.argv:
            # 子进程退出后动态库才被卸载。临时目录由父进程负责。
            os.chdir(CALC)
            with tempfile.TemporaryDirectory(dir=CALC,prefix='env-') as tmp:
                subprocess.run([sys.executable,'-I','-B','-u',str(CODE/'worker.py'),'environment','worker',tmp],cwd=CALC,check=True)

