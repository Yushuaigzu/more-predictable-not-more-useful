"""R21、R22 按冻结实例和本地逐行回答重放评分分支，所有临时文件都在recompute_output内。"""
from auditlib import *
from dialects_v2 import audit
from scripts import run_msq_reserve_intervention as e18, run_e19_protocol as e19
import shutil
def run18(data):
    exp='E18_msq_intervention'
    out=data/exp
    out.mkdir()
    for f in ['controlled_pairs.jsonl','runs.jsonl','summaries.jsonl','build_controlled_manifest.json']:
        shutil.copyfile(RES/exp/f,out/f)
    old=e18.load_reserve_instances
    def checked(*args,**kwargs):
        return old(*args,**kwargs,dev_path=data/'instances/musique/dev.jsonl',test_path=data/'instances/musique/test.jsonl')
    e18.load_reserve_instances=checked
    info=e18.score_intervention(out_dir=out,require_splits=True)
    e18.load_reserve_instances=old
    diff=list(cmp_tree(info,read(RES/exp/'summary.json')))
    print('E18',len(diff),str(diff[:4])[:400],flush=True)
    save('interventions/E18.json',info)
def run19(data):
    # 本机 roster 缺 execution_id。仅补齐历史运行版本字符串，用于 manifest 和裁判指纹核对。
    original=e19.config.models()
    with zipfile.ZipFile(SV) as z:
        for m in M+['J']:
            old=json.loads(z.read(audit.RESULT+f'E0/model_{m}.json'))
            assert old['revision']==original[m]['revision']
            original[m]['execution_id']=old['execution_id']
    e19.config.models=lambda:original
    for exp in ['E19_dev','E19_dev_v2','E19_dev_v3','E19_test']:
        split='test' if exp.endswith('test') else 'dev'
        # 运行批次调整过 M4、M6 的并发设置。直接取各批及任务一致的版本，保留原 guard。
        metas=[read(RES/exp/('e19_protocol_'+t+'.json')) for t in TASKS]
        for m in M:
            versions={meta['models'][m]['execution_id'] for meta in metas}
            assert len(versions)==1
            original[m]['execution_id']=versions.pop()
        b=e19.Benchmark(exp_name=exp,split=split,results_dir=RES,data_dir=data)
        info=e19.stage_score(b,publish=False)
        diff=list(cmp_tree(info,read(RES/exp/'summary.json')))
        print(exp,len(diff),str(diff[:4])[:400],flush=True)
        save('interventions/'+exp+'.json',info)
def main():
    with zipfile.ZipFile(SV) as z,tempfile.TemporaryDirectory(dir=CALC) as td:
        root=Path(td)
        for t in TASKS:
            (root/'instances'/t).mkdir(parents=True)
            for s in ['dev','test']:
                (root/'instances'/t/(s+'.jsonl')).write_bytes(z.read(f'idiolects/data/instances/{t}/{s}.jsonl'))
        if len(sys.argv)==1 or '18' in sys.argv:run18(root)
        if len(sys.argv)==1 or '19' in sys.argv:run19(root)
if __name__=='__main__':main()

