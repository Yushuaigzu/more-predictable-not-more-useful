"""为七个复测命中数和两次出现的恢复结论保存可核的证据边界。仅读取本地清单和记录计数。"""
from auditlib import *
import sqlite3
def inventory(db):
    available={}
    search=sorted([RES/'llm_cache.sqlite',*(RES/'E0').rglob('*.sqlite'),*V.rglob('*.sqlite')])
    for f in search:
        path=str(f.relative_to(ROOT))
        with sqlite3.connect(f.as_uri()+'?mode=ro&immutable=1',uri=True) as con:
            has=con.execute("select count(*) from sqlite_master where type='table' and name='cache'").fetchone()[0]
            if not has:n=None
            else:n=con.execute("select count(*) from cache").fetchone()[0]
        available[path]=dict(bytes=f.stat().st_size,cache_rows=n)
        if path not in db:db[path]=[f.stat().st_size,sha(f)]
    by_zip={}
    for f in sorted(ARC.rglob('*.zip')):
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
    for m in ('M5','M6'):
        new=read(RES/'E0/serial_adoption.json')['models'][m]
        assert new['matched']!=status[m]['hits']
        no_obs[m]=dict(initial_hits=status[m]['hits'],initial_n=status[m]['n'],serial_receipt_only=new['matched'],serial_n=new['compared'])
    rec=read(CALC/'more_graphs.json')['recovery']
    summary=dict(archives=len(by_zip),db_names=sum(len(x['db_names']) for x in by_zip.values()),database_files=len(search),
                 retained=sum(x['saved_blocks'] for x in rec['attempts']),partial=rec['partial'],lost_confirmation=len(no_obs))
    assert summary['retained']==101 and summary['partial']==2844 and all(not t['block_disagreements'] for t in rec['attempts'])
    return dict(summary=summary,receipt_counts=no_obs,local=available,archives=by_zip,recovery=rec,
                limit='检查了项目归档内的数据库文件名及工作区相关缓存的记录数。命中计数或路径回执不能代替双份原文。')
if __name__=='__main__':print(inventory({})['summary'])

