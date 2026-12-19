"""只读地按原 cache_audit.audit_stage 补核 R24/R45 所用四批数据库，逐单元与归档 JSON 全字段比较。"""
from local_check import *
from boundaries import confine
import contextlib,types,sqlite3,re,tempfile,time
for k in ['IDIOLECTS_RESULTS','IDIOLECTS_MODEL_RUNTIME','IDIOLECTS_DATA','IDIOLECTS_CACHE']:os.environ.pop(k,None)
os.environ.update(HF_HUB_OFFLINE='1',PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')
sys.path.insert(0,str(ROOT/'idiolects'))
from dialects_v2 import cache_audit
from 服务器只读 import metadata
P=WORK/'server_pull/cache/dialects_v2'
V=ROOT/'idiolects/results/dialects_v2'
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
    confine(AUD)
    tempfile.tempdir=str(AUD)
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
                db,=P.glob(name+'*.sqlite')
                key=str(db.relative_to(WORK/'server_pull'))
                assert files[key]==db.stat().st_size and not files.get(key+'-wal',0) and checks[key]==sha(db)
                record=cache_audit.audit_stage(folder,stage,mid,P)
                assert record==doc[stage][mid],(split,stage,mid)
                res.append([split,stage,mid,key,checks[key],record['unique_cache_keys'],record['main']['n'],record['main'].get('different_cached_text',0),record['final'].get('finish_length',0),str((folder/'cache_audit.json').relative_to(ROOT)),'逐字段一致'])
                print(split,stage,mid,'通过',round(time.monotonic()-start,1),flush=True)
        save(AUD/f'缓存逐库_{split}.tsv',['批次','阶段','模型','服务器相对路径','SHA256','唯一请求数','主请求计数','原始文本差异','终次达到上限','原审计文件','判定'],res)
if __name__=='__main__':main(sys.argv[1:] or ['pilot_b','pilot-c','pilot-d','test-d'])
