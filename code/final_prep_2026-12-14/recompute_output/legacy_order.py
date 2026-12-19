"""用当时 E10 评分入口在临时副本内重放字符 LR，把统计报告连同混淆矩阵保存。"""
from auditlib import *
from scripts import run_e11_post_e10_safe as driver
from idiolects import config
def run():
    captured=[]
    original=driver.attribution.char_ngram_cv
    def tap(*args,**kwargs):
        report,pred=original(*args,**kwargs)
        d=json.loads(json.dumps(report,default=native))
        d.update(n=len(pred),hits=int(np.trace(d['confusion'])),folds=5)
        for k,v in d['extra'].items():
            d['extra'][k].update(n=int(np.sum(v['confusion'])),hits=int(np.trace(v['confusion'])))
        print('按写入次序完成',len(pred),d['hits'],flush=True)
        captured.append(d)
        return report,pred
    driver.attribution.char_ngram_cv=tap
    with tempfile.TemporaryDirectory(dir=CALC) as name,zipfile.ZipFile(SV) as z:
        config.RESULTS=Path(name)
        for exp,n in [('E4',6000),('E10',5400)]:
            src=config.RESULTS/exp/'summaries.jsonl'
            src.parent.mkdir()
            src.write_bytes(z.read('idiolects/results/'+exp+'/summaries.jsonl'))
            assert len(driver._versioned_summaries(exp))==n
        report=driver.run_e11_post_e10_safe(stage='ngram')
        out=dict(zip(config.TASKS+['all'],captured,strict=True))
        f='E11/attribution_by_condition.json'
        c=(config.RESULTS/'cells/T20.csv')
        new={r['row']+'::'+r['col']:r['value'] for r in table(c)}
        old={r['row']+'::'+r['col']:r['value'] for r in table(RES/'cells/T20.csv') if r['row'].startswith('Char n-gram LR')}
        assert set(old)==set(new)
        check=dict(rows=len(new),diff=list(cmp_tree(old,new)),archived_data=sha(RES/f),replayed_data=sha(config.RESULTS/f),
                   condition_matches=not list(cmp_tree(read(RES/f),report['attribution_by_condition'])))
        print(check,flush=True)
        out['checks']=check
        save('order_replay.json',out)
if __name__=='__main__':run()

