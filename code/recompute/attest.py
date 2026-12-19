"""验收工具专用运行边界。只读明确点名的已完成批次，工作副本与复算入口均不开放该通道。"""
from pathlib import Path
import os,sys,datetime,json
from contextlib import contextmanager
from catalog import REPO,CODE,RUNS,registry,put,directory,sha256,MANIFEST,regular
from guard import runpath,configure,restrict,observe,summarize,DEFAULT_R
from evidence import completed,read,check_report

@contextmanager
def session(label,names,output,selected=()):
    if not __debug__:raise RuntimeError('禁止关闭断言')
    assert Path.cwd().resolve()==REPO,'请先进入 code 根目录'
    assert len(names)==len(set(names)) and all(isinstance(n,str) for n in names)
    inputs=[directory(runpath(n)) for n in names]
    for p in inputs:regular(p/'批次.json')
    labelname=output or label+'_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    batch=runpath(labelname)
    batch.mkdir(exist_ok=False)
    for folder in ('访问','home'):(batch/folder).mkdir()
    r,v=configure(batch,DEFAULT_R)
    restrict(batch,r,v,receipts=inputs)
    observe(batch,label,receipts=inputs)
    print('只读检查',names,'写入',batch,flush=True)
    try:
        reg=registry()
        info=reg.verify(batch)
        statuses={}
        for p in inputs:
            assert info==read(p/'清单核验.json')
            assert not read(p/'隔离.json')['comparison_only']
            completed(p,reg.digest)
            labels={}
            for v in ('旧口径','现稿'):
                sel=tuple(q for q in selected if q!='B' or v=='旧口径')
                labels[v]=check_report(p,v,sel)
                assert labels[v]['status']==read(p/'报表/双口径验收.json')['versions'][v]['status']
                print(p.name,v,'文件与成员关联、输出和单元摘要通过',labels[v]['records'],labels[v]['status'],flush=True)
            statuses[p.name]=labels
        put(batch/'逐件复查.json',statuses)
        yield batch,inputs,statuses
    finally:
        log=summarize(batch)
    assert log['observers']==[label] and not log['exclusions']
    reg.controls()
    assert reg.digest==sha256(MANIFEST)
    put(batch/'核验完成.json',dict(operation=label,batches=names,frozen=reg.digest,
            audit=sha256(batch/'访问结论.json'),verification=sha256(batch/'逐件复查.json'),complete=True))
    print('复查通过，越界 0',flush=True)
