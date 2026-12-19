"""只读 git show，在内存里以 HEAD 逐一替换函数并与锁定补充包比较。"""
from local_check import *
from boundaries import confine
import contextlib,tempfile,types,io
for x in ['IDIOLECTS_RESULTS','IDIOLECTS_DATA','IDIOLECTS_MODEL_RUNTIME','IDIOLECTS_CACHE']:os.environ.pop(x,None)
os.environ.update(PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',HF_HUB_OFFLINE='1',CUDA_VISIBLE_DEVICES='',MPLCONFIGDIR=str(AUD/'版本缓存'))
tempfile.tempdir=str(AUD)
sys.path.insert(0,str(ROOT/'idiolects'))
confine(AUD)
def prevent(name,args):
    if name in {'socket.connect','socket.getaddrinfo','socket.sendto','socket.bind'}:raise PermissionError(name)
sys.addaudithook(prevent)
import numpy as np
from dialects_v2 import audit
from manuscript import analyze,validate,materials,collect,check,sources
LIB=ROOT/'idiolects/manuscript'
P=ROOT/'idiolects/results/paper'
def head(name):
    return git('show','HEAD:idiolects/manuscript/'+name+'.py')
def memory(key,src,pkg='manuscript'):
    mod=types.ModuleType(key);mod.__package__=pkg
    mod.__file__=str(LIB/(key+'.py'))
    sys.modules[key]=mod
    exec(compile(src,mod.__file__,'exec'),mod.__dict__)
    return mod
def checksum(blob):return hashlib.sha256(blob).hexdigest()
def main():
    z=zipfile.ZipFile(P/'Supplement.zip')
    with np.load(io.BytesIO(z.read('outcomes.npz')),allow_pickle=False) as npz:data=dict(npz)
    summary=sources.checked_summary()
    expected=json.loads((P/'analysis.json').read_bytes())
    proof=json.loads((P/'verification.json').read_bytes())
    mixed=json.loads(z.read('mixed.json'))
    notes=json.loads(z.read('synthetic_notes.json'))
    report={'head':git('rev-parse','HEAD').decode().strip(),'archive':sha(P/'Supplement.zip'),'archive_equal':{},'checksums':{}}
    for name in ['analyze','collect','materials','prepare','replay','report','validate','build','classify','pdfcheck','resources','tex']:
        p=LIB/(name+'.py')
        member=checksum(z.read(p.name)) if p.name in z.namelist() else ''
        report['checksums'][name]={'working':sha(p),'HEAD':checksum(head(name)) if name not in ('build','classify','pdfcheck','resources','tex') else '', 'member':member}
        if member:report['archive_equal'][name]=member==sha(p)
    report['archive_equal']['README']=(ROOT/'paper/SUPPLEMENT.md').read_bytes()==z.read('README.md')
    report['materials']={'now_matches_zip':materials.source().encode()==z.read('materials.py'),'HEAD_matches_zip':memory('materials_head',head('materials')).source().encode()==z.read('materials.py')}
    print('归档与生成',report['archive_equal'],report['materials'],flush=True)
    result=analyze.analyze(data)
    old=memory('analyze_head',head('analyze')).analyze(data)
    c=check.compare(result,expected)
    assert c==check.compare(result,json.loads(z.read('expected.json')))
    common={k:expected[k] for k in old}
    report['analyze']={'now_leaves':c,'HEAD_common_leaves':check.compare(old,common),'HEAD_missing_keys':sorted(set(expected)-old.keys())}
    try:check.compare(old,expected)
    except Exception as e:report['analyze']['HEAD_compare_error']=str(e)
    a=validate.crosscheck(data,result,mixed,summary)
    b=memory('validate_head',head('validate')).crosscheck(data,result,mixed,summary)
    assert a['compared']==proof['checks']['compared']
    report['validate']={'now':a,'HEAD':b}
    print('分析与校验',report['analyze'],a['compared'],b['compared'],flush=True)
    sys.modules['materials']=memory('materials_zip',z.read('materials.py'),'')
    for variant,src in [('HEAD',head('replay')),('zip',z.read('replay.py'))]:
        mod=memory('replay_'+variant,src,'')
        result={split:mod.replay(data,notes,split) for split in ('dev','test')}
        result['order_answers']=mod.order(data)
        if hasattr(mod,'notation'):result['notation_answers']=mod.notation(data)
        report['replay_'+variant]=dict(keys=sorted(result),same=result==proof['replay'],missing_keys=sorted(proof['replay'].keys()-result.keys()),notation=result.get('notation_answers'))
    assert report['replay_zip']['same']
    print('回放',report['replay_HEAD'],report['replay_zip'],flush=True)
    # 不运行生成器的写入分支。此处独立比较两个版本的数组集合。
    for variant,mod in [('HEAD',memory('collect_head',head('collect'))),('now',collect)]:
        with audit.snapshot() as old:
            arrays,changes,texts=mod.extract(old,summary)
        assert changes==proof['calibration_changes'] and texts==notes
        assert all(np.array_equal(arr,data[k]) for k,arr in arrays.items())
        report['collect_'+variant]={'array_count':len(arrays),'expected':len(data),'missing':sorted(set(data)-set(arrays))}
        print(variant,report['collect_'+variant],flush=True)
    assert report['collect_now']['missing']==[]
    assert report['materials']==dict(now_matches_zip=True,HEAD_matches_zip=False)
    (AUD/'Git版本实测.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
if __name__=='__main__':main()
