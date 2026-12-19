"""只读地按原 cache_audit.audit_stage 补核 R24/R45 所用四批数据库，逐单元与归档 JSON 全字段比较。"""
from auditlib import *
from catalog import ts as readtsv, dump_table
from nine import metadata
import contextlib,types,sqlite3,time
from dialects_v2 import cache_audit
WORK=PACKAGE
P=PACKAGE/'server/cache/dialects_v2'
AUD=AUDIT/'核查'
def obj(p):return json.loads(p.read_text())
@contextlib.contextmanager
def read_only(name,uri):
    assert name.endswith('?mode=ro') and uri
    with contextlib.closing(sqlite3.connect(name+'&immutable=1',uri=True)) as db:
        db.execute('pragma mmap_size=536870912')
        assert db.execute('pragma quick_check').fetchone()==('ok',)
        yield db
def main(splits):
    files=metadata()
    checks={r['路径']:r['SHA256'] for r in readtsv(AUD/'缓存审计_SHA256.tsv')}
    assert len(checks)==48
    used={}
    target=CALC/'上游'
    target.mkdir()
    cache_audit.sqlite3=types.SimpleNamespace(connect=read_only)
    for split in splits:
        folder=V/split
        doc=obj(folder/'cache_audit.json')
        assert doc['cohort']==split and doc['protocol']==obj(folder/'lock.json')['protocol'] and doc['score_sha256']==sha(folder/'score.json')
        res=[]
        for stage in ('read','write'):
            for mid in cache_audit.d.MODELS:
                start=time.monotonic()
                name=obj(folder/f'{stage}_{mid}.json')['job']
                key,=[s for s in checks if Path(s).name.startswith(name) and s.endswith('.sqlite')]
                db=registry().server_path(key)
                assert db.parent==P and key not in used
                assert files[key]==db.stat().st_size and not files.get(key+'-wal',0) and checks[key]==sha(db)
                record=cache_audit.audit_stage(folder,stage,mid,P)
                assert record==doc[stage][mid],(split,stage,mid)
                used[key]=record
                res.append([split,stage,mid,key,checks[key],record['unique_cache_keys'],record['main']['n'],record['main'].get('different_cached_text',0),record['final'].get('finish_length',0),str((folder/'cache_audit.json').relative_to(ROOT)),'逐字段一致'])
                print(split,stage,mid,'通过',round(time.monotonic()-start,1),flush=True)
        dump_table(target/f'缓存逐库_{split}.tsv',['批次','阶段','模型','服务器相对路径','SHA256','唯一请求数','主请求计数','原始文本差异','终次达到上限','原审计文件','判定'],res)
        assert sha(target/f'缓存逐库_{split}.tsv')==sha(AUD/f'缓存逐库_{split}.tsv')
    assert set(used)==set(checks)
    save('caches.json',used)
if __name__=='__main__':main(['pilot_b','pilot-c','pilot-d','test-d'])
