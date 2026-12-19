"""为七个复测命中数和两次出现的恢复结论保存可核的证据边界。仅读取本地清单和记录计数。"""
from auditlib import *
import sqlite3
def inventory(db):
    available={}
    reg=registry()
    search=sorted(PACKAGE/k for k in reg.files if k=='project/idiolects/results/llm_cache.sqlite' or
        (k.endswith('.sqlite') and k.startswith(('project/idiolects/results/E0/','project/idiolects/results/dialects_v2/'))))
    assert len(search)==47
    for f in search:
        path=str(f.relative_to(ROOT))
        with sqlite3.connect(f.as_uri()+'?mode=ro&immutable=1',uri=True) as con:
            has=con.execute("select count(*) from sqlite_master where type='table' and name='cache'").fetchone()[0]
            if not has:n=None
            else:n=con.execute("select count(*) from cache").fetchone()[0]
        available[path]=dict(bytes=f.stat().st_size,cache_rows=n)
        if path not in db:db[path]=[f.stat().st_size,sha(f)]
    by_zip={}
    for f in sorted(PACKAGE/k for k in reg.members if k.startswith('project/archives/')):
        with zipfile.ZipFile(f) as z:
            xs=z.namelist()
            names=[v for v in xs if re.search(r'\.(sqlite|sqlite3|db|wal)([.-]|$)',v.lower())]
        by_zip[str(f.relative_to(ROOT))]=dict(files=len(xs),db_names=names)
    status=read(CALC/'env.json')['models']
    prefix='idiolects/results/E0/check_'
    no_obs={}
    for m in ['P1','P2','X1','X2','X3']:
        a,b=[available[prefix+m+'_'+u+'.sqlite']['cache_rows'] for u in 'ab']
        assert max(a,b)<200
        no_obs[m]=dict(initial_check_n=[a,b],receipt_n=read(RES/f'E0/model_{m}_det.json')['n_pairs'],
                       receipt_only=read(RES/f'E0/model_{m}_det.json')['identical'])
    nine=read(CALC/'九项/复核证据.json')
    assert set(no_obs)==set(nine['auxiliary'])
    assert all(no_obs[m]['initial_check_n']==[0,0] and v['independent_count'] is None
               and no_obs[m]['receipt_only']==v['receipt_count'] for m,v in nine['auxiliary'].items())
    serial={}
    for m in ('M5','M6'):
        new=read(RES/'E0/serial_adoption.json')['models'][m]
        assert new['matched']!=status[m]['hits']
        serial[m]=dict(initial_hits=status[m]['hits'],initial_n=status[m]['n'],serial_receipt=new['matched'],
                       serial_n=new['compared'],independent=nine['serial'][m]['identical'])
        assert serial[m]['independent']==new['matched'] and new['compared']==200
    rec=read(CALC/'more_graphs.json')['recovery']
    summary=dict(archives=len(by_zip),db_names=sum(len(x['db_names']) for x in by_zip.values()),database_files=len(search),
                 retained=sum(x['saved_blocks'] for x in rec['attempts']),partial=rec['partial'],lost_confirmation=len(no_obs))
    assert summary['retained']==101 and summary['partial']==2844 and all(not t['block_disagreements'] for t in rec['attempts'])
    assert summary['archives']==26 and summary['db_names']==0 and summary['lost_confirmation']==5
    assert len(read(CALC/'caches.json'))==48 and nine['recovery']['summary']['partial']==rec['partial']
    retested=read(CALC/'九项/重测证据.json')
    assert retested.keys()==no_obs.keys() and all(r['response_ids']==400 for r in retested.values())
    summary.update(retested_pairs=sum(x['n_pairs'] for x in retested.values()),current_missing=0)
    return dict(summary=summary,receipt_counts=no_obs,retested=retested,local=available,archives=by_zip,recovery=rec,
                verified_serial=serial,verified_snapshots=nine['recovery'],upstream_dbs=48,
                limit='lost_confirmation 及 receipt_counts 描述旧批次。现稿五项使用 retested 中的新批次原文，按提示键逐对核验。')
if __name__=='__main__':print(inventory({})['summary'])

