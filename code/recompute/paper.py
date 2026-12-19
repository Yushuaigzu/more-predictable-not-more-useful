"""从 V1 的逐题日志和 V2 答案分片重建数组，独立用补充包复算并对照。"""
from auditlib import *
from dialects_v2 import audit,design
from manuscript.sources import checked_summary
from manuscript.collect import extract
from manuscript.check import compare
from manuscript.analyze import analyze
from manuscript.validate import crosscheck
import subprocess
def run():
    proof=read(P/'verification.json')
    digest={p:sha(P/p) for p in proof['files']}
    assert len(digest)==7 and digest==proof['files']
    outer=(P/'Supplement.zip').relative_to(PACKAGE).as_posix()
    registry().physical(outer)
    assert registry().archive(outer)==17
    with zipfile.ZipFile(P/'Supplement.zip') as z,tempfile.TemporaryDirectory(dir=CALC) as temp:
        for name in z.namelist():
            assert name==Path(name).name and '/' not in name and '\\' not in name
            (Path(temp)/name).write_bytes(z.read(name))
        logs={}
        for code,args in [('check.py',[]),('classify.py',['--check']),('replay.py',[])]:
            proc=subprocess.run([sys.executable,'-I','-B',str(CODE/'worker.py'),'supplement',code]+args,cwd=temp,text=True,capture_output=True)
            print(proc.stdout,proc.stderr,flush=True)
            proc.check_returncode()
            logs[code]=proc.stdout.strip()
        assert json.loads(logs['replay.py'])==proof['replay'] and proof['replay']['notation_answers']==32640
        frozen=checked_summary()
        with audit.snapshot() as old:
            data,changes,notes=extract(old,frozen)
        with np.load(io.BytesIO(z.read('outcomes.npz')),allow_pickle=False) as files:
            assert set(files.files)==set(data)
            shape={}
            for k,a in data.items():
                assert np.array_equal(a,files[k]),k
                shape[k]=dict(n=a.size,shape=list(a.shape),sha256=sha(a.tobytes()))
        assert notes==json.loads(z.read('synthetic_notes.json'))
        assert changes==proof['calibration_changes']
        print('逐题重建',len(data),'组数组全部相同。E1 输入为冻结的混淆矩阵，文本交叉验证另算。',flush=True)
        result=analyze(data)
        leaves=compare(result,read(P/'analysis.json'))
        assert compare(result,json.loads(z.read('expected.json')))==leaves
        repro=CALC/'混合/mixed.json'
        if not repro.exists():repro=CALC/'mixed.json'
        if not repro.exists():
            from manuscript.check import mixed
            os.environ['PATH']=str(RSCRIPT.parent)+':'+os.environ['PATH']
            m=mixed(data)
        else:m=read(repro)
        checks=crosscheck(data,result,m,frozen)
        assert len(data)==107 and leaves==3462 and checks['compared']==proof['checks']['compared']==1306
        print('独立统计重放',leaves,checks,flush=True)
        save('analysis.json',result)
        save('paper_checks.json',dict(checks=checks,leaves=leaves,raw_arrays=shape,files=digest,replay=json.loads(logs['replay.py']),
               classification=json.loads(logs['classify.py']),logs=logs,synthetic_digest=design.digest(notes),summary=proof['summary_inventory'],history=audit.SERVER))
if __name__=='__main__':run()
