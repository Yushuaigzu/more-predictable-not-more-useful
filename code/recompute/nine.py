"""复核 12 月 14 日报表的 9 处未复算项。无联网、无推理。保留来源原件只读。"""
from pathlib import Path
import os,sys,tempfile,random,sqlite3,json,hashlib,csv,re,contextlib,collections
from auditlib import CALC, ROOT, OLD, PACKAGE, CODE, AUDIT, registry, ts as readtsv, sha, dump_table as save
HERE=CALC/'九项'
TAB=OLD/'报表'
AUD=AUDIT/'核查'
PULL=PACKAGE/'server'
JOBS={'P1':'e10_det_P1_seq8','P2':'e10_det_P2_seq1','X1':'e16_r6_det_X1_seq1','X2':'e15_det_X2','X3':'e15_det_X3'}
def metadata():
    rows=readtsv(registry().path('recompute/缓存目录摘录.tsv'))
    assert len(rows)==144 and all(r['非空WAL字节数']=='0' for r in rows)
    return {r['路径']:int(r['字节数']) for r in rows}

E0=ROOT/'idiolects/results/E0'
FORMAL=ROOT/'idiolects/results/dialects_v2/test-d'
def obj(p):return json.loads(p.read_text(encoding='utf-8'))
def H(s):return hashlib.sha256(s.encode('utf8')).hexdigest()
def dbrows(p):
    with contextlib.closing(sqlite3.connect(p.as_uri()+'?mode=ro&immutable=1',uri=True)) as db:
        db.execute('PRAGMA query_only=ON')
        assert db.execute('pragma integrity_check').fetchone()==('ok',)
        return {k:json.loads(v) for k,v in db.execute('select k,v from cache')}
def setup():
    HERE.mkdir()
    assert tempfile.gettempdir()==str(CALC)

def prompts0():
    rng=random.Random(13)
    values=[f'Summarize in one sentence: the agent opened drawer {rng.randint(1, 9)} and found a key {i}.' for i in range(200)]
    proof=obj(CALC/'additional.json')['E0']
    for k in ['tier2_common','run_e15_prep','checks']:
        assert H(json.dumps(values))==proof[k]['sha'] and len(set(values))==proof[k]['prompts']==200
    return values
def serial():
    prompts=prompts0()
    data=obj(E0/'serial_adoption.json')['models']
    values={};rows=[]
    for m,r in data.items():
        d=PULL/r['evidence']
        meta=obj(registry().server_path((d/f'model_{m}.json').relative_to(PULL)))
        config=obj(d.parents[1]/'runtime.json')[m]
        deploy=obj(d.parents[1]/'deployment.json')
        status=obj(ROOT/f'idiolects/results/operations/idle_pool/E0_serial_{m}/status.json')
        assert status['attempt']==3 and status['state']=='done'
        assert config['execution_id']==meta['execution_id']==r['execution_id']
        assert meta['revision']==deploy['revision'] and m==deploy['model']==meta['model']
        cmd=deploy['command']
        for key,v in r['deployment'].items():assert cmd[cmd.index(key)+1]==v
        assert r['deployment']['--max-num-seqs']=='1'
        a,b=[dbrows(d/f'check_{m}_{x}.sqlite') for x in 'ab']
        assert a.keys()==b.keys() and len(a)==200
        ids=set();equal=0;disagree=[]
        for i,pr in enumerate(prompts):
            req=dict(kind='chat',messages=[dict(role='user',content=pr)],max_tokens=64,temperature=0.0,top_p=1.0,stop=None,extra={},sample=0)
            key=H(json.dumps(dict(hf_id=r['deployment']['--served-model-name'],rev=meta['revision'],execution_id=meta['execution_id'],**req),sort_keys=True))
            for row in (a[key],b[key]):
                resp=row['response']
                assert row['request']==req
                assert row['model']==resp['model']==r['deployment']['--served-model-name']
                assert row['revision']==meta['revision'] and row['execution_id']==meta['execution_id']
                assert status['started_at']<=row['t']<=status['finished_at']
                assert resp['choices'][0]['message']['content'].strip()==row['text'] and row['text']
                ids.add(resp['id'])
            same=(a[key]['text']==b[key]['text'])
            equal+=same
            if not same:disagree.append(i)
            rows.append([m,i,H(pr),key,H(a[key]['text']),H(b[key]['text']),int(same)])
        assert len(ids)==400 and max(t['t'] for t in a.values())<min(t['t'] for t in b.values())
        assert equal==r['matched'] and r['compared']==len(a)
        assert equal/len(a)==meta['determinism']==status['agreement']
        values[m]=dict(n=len(a),identical=equal,rate=equal/len(a),different_prompt_indices=disagree,response_ids=len(ids),path=r['evidence'],execution_id=meta['execution_id'],revision=meta['revision'])
    save(HERE/'串行逐对.tsv',['模型','提示序号_从0起','提示文本SHA256','请求键','A文本SHA256','B文本SHA256','相同'],rows)
    print('串行匹配',[(k,v['identical'],v['different_prompt_indices']) for k,v in values.items()],flush=True)
    return values
def auxiliary():
    known={}
    for p in [E0/'check_P1_a.sqlite',PULL/'operations/idle_pool/e10_det_P1_seq8/attempt_1/checks/E0/check_P1_a.sqlite']:
        known[sha(p)]=len(dbrows(p))
    meta=metadata()
    assert len(known)==2 and not any(known.values())
    rem={r['路径']:r['SHA256'] for r in readtsv(AUD/'两端比对_SHA256.tsv')}
    rem.update({r['路径']:r['SHA256'] for r in readtsv(AUD/'环境与状态_SHA256.tsv')})
    checks=[]
    for k,h in rem.items():
        if m:=re.search(r'check_(P[12]|X[123])_([ab])\.sqlite$',k):
            assert h in known and meta[k]==12288 and not meta.get(k+'-wal')
            checks.append([m[1],m[2],k,meta[k],h,known[h]])
    assert len(checks)==sum(bool(re.search(r'check_(P[12]|X[123])_[ab]\.sqlite$',k)) for k in meta)
    save(HERE/'辅助模型同名缓存.tsv',['模型','侧','服务器相对路径','字节','SHA256','同散列实物cache行数'],checks)
    values={}
    for m,job in JOBS.items():
        st=Path('operations/idle_pool')/job
        src=ROOT/'idiolects/results'/st/'status.json'
        assert sha(src)==rem[str(st/'status.json')]
        status=obj(src)
        rec=obj(E0/f'model_{m}_det.json')
        assert sha(E0/f'model_{m}_det.json')==rem[f'idiolects/results/E0/model_{m}_det.json']
        dep=st/('attempt_'+str(status['attempt']))
        deployment=obj(PULL/dep/'deployment.json')
        runtime=obj(PULL/dep/'runtime.json')
        assert status['started_at']<=rec['time']<=status['finished_at'] and rec['model']==m==deployment['model']
        assert rec['revision']==deployment['revision']
        assert rec['n_pairs']==len(prompts0()) and rec['identical']/rec['n_pairs']==rec['determinism']
        assert all(not dbrows(E0/f'check_{m}_{x}.sqlite') for x in 'ab')
        values[m]=dict(receipt_count=rec['identical'],n=rec['n_pairs'],candidate_count=sum(r[0]==m for r in checks),matched_job=str(dep),job_status=status['state'],runtime_execution_id=runtime[m].get('execution_id'),receipt_execution_id=rec['execution_id'],deployment_max_num_seqs=deployment['command'][deployment['command'].index('--max-num-seqs')+1],receipt_max_num_seqs=rec.get('max_num_seqs'),independent_count=None)
    print('辅助模型候选',len(checks),'两种实物均无逐对记录',flush=True)
    return values
def recovery_test():
    from dialects_v2 import recovery
    old=obj(FORMAL/'recovery.json')
    assert sha(recovery.__file__)==old['verifier']
    backups=PULL/'cache/dialects_v2/recovery-test-d-20261213'
    details=[]
    original=recovery.compare_cache
    def observed(rows,prefix,width,cache):
        result=original(rows,prefix,width,cache)
        seen=set()
        bad=checked=0
        for r in rows:
            k=r['prompt_sha256']
            if k in cache:
                checked+=1
                seen.add(k)
                bad+=int(r['raw']!=cache[k][0])
        assert set(cache)==seen and bad==result['disagreements']
        details.append(dict(prefix_rows=prefix,block_width=width,compared_including_repeats=checked,unique_checked=len(seen),conflicts=bad))
        return result
    # WSL 盘上 SQLite 事务退出不保证句柄关闭，临时副本的 WAL 也要先释放。
    # 沿用原 requests、SQL 和比较代码，仅补充显式 close，保留 mode=ro 的 WAL 读取。
    from types import SimpleNamespace
    @contextlib.contextmanager
    def temporary_connection(*args,**kw):
        with contextlib.closing(sqlite3.connect(*args,**kw)) as db:
            db.execute("pragma mmap_size=536870912")
            with db: yield db
    recovery.compare_cache=observed
    original_sqlite=recovery.cache_audit.sqlite3
    recovery.cache_audit.sqlite3=SimpleNamespace(connect=temporary_connection)
    try:result=recovery.verify(FORMAL,backups)
    finally:
        recovery.compare_cache=original
        recovery.cache_audit.sqlite3=original_sqlite
    assert result==old
    assert len(details)==len(result['attempts'])==2
    summary=dict(preserved=sum(x['preserved_prompts'] for x in result['attempts']),partial=sum(x['partial_prompts'] for x in result['attempts']),compared_with_repeats=sum(x['compared_including_repeats'] for x in details),disagreements=sum(x['conflicts'] for x in details))
    print('恢复校验',summary,flush=True)
    return dict(verified=result,comparisons=details,summary=summary)
def run():
    setup()
    original=[q for q in readtsv(TAB/'数字对账.tsv') if q['判定']=='未复算' and q['计数范围']!='旁证']
    assert len(original)==9
    for tag in ['复算9项','上游锁与回执','复测部署']:
        for r in readtsv(AUD/(tag+'_SHA256.tsv')):
            name=registry().server[r['路径']]
            v=registry().read_bytes(name) if '!' in name else registry().path(name)
            assert sha(v)==r['SHA256'],r['路径']
    s=serial();a=auxiliary();g=recovery_test()
    out=[]
    for q in original:
        uid=q['编号']
        if uid.startswith(('R28.','R44.')):
            k='恢复分歧';n=g['summary']['disagreements'];detail='test-d 两次故障的保留库逐提示回放，两处共用一项结论'
        elif uid.startswith('R01.L114.'):
            k='M5' if uid.endswith('.3') else 'M6'
            n=s[k]['identical'];detail=s[k]['path']+'，按同一请求键比对两次独立响应'
        else:
            k=q['含义'].split()[0]
            n=a[k]['independent_count'];detail='有 200 对的汇总回执。同名缓存均空，临时目录的两轮输出未找到'
            assert int(q['稿面显示'])==a[k]['receipt_count']
        ok=n is not None
        if ok:assert n==int(q['稿面显示'])
        out.append([uid,q['单元'],q['计数范围'],k,q['稿面显示'],n if ok else '', '独立复算一致' if ok else '缺两轮原文',q['原始结果文件::键'],detail])
    save(HERE/'九项结果.tsv',['原编号','单元','原表分层','核对项','原记录值','独立复算值','判定','原始定位','依据'],out)
    with (HERE/'复核证据.json').open('x',encoding='utf8') as f:f.write(json.dumps(dict(serial=s,auxiliary=a,recovery=g),ensure_ascii=False,indent=2)+'\n')
    for name in ['九项结果.tsv','复核证据.json','串行逐对.tsv','辅助模型同名缓存.tsv']:
        assert sha(HERE/name)==sha(AUDIT/'nine_item_recheck'/name),name
    assert all(v['independent_count'] is None for v in a.values())
    assert {m:v['identical'] for m,v in s.items()}=={'M5':199,'M6':200}
    assert g['summary']=={'preserved':263568,'partial':2844,'compared_with_repeats':300624,'disagreements':0}
    print('逐处' ,collections.Counter(x[6] for x in out),flush=True)
    from retest_pairs import verify
    verify()
if __name__=='__main__':run()
