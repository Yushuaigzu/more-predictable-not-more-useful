"""独立核首轮压缩包全体成员，查同题号是否确实带着同一份 Oracle 材料。"""
from integrity import *
from statcheck import tasks
def run():
    man=js(v1.with_suffix('').with_name('server-manifest.json'))
    data=v1.read_bytes()
    assert sha(data)==v1.with_suffix('.zip.sha256').read_text().split()[0]
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        assert json.loads(z.read('ARCHIVE_MANIFEST.json'))==man
        assert len(z.namelist())==len(man['files'])+1 and set(z.namelist())==set(man['files'])|{'ARCHIVE_MANIFEST.json'}
        tagged=subprocess.check_output(['git','-C',str(base),'rev-parse','prereg-v1^{}']).decode().strip()
        assert tagged==man['prereg']
        bad=[]
        for p,(size,digest) in man['files'].items():
            with z.open(p) as f:
                if z.getinfo(p).file_size!=size or sha_stream(f)!=digest:bad.append(p)
        report=dict(zip_sha256=sha(data),head=man['head'],plan=man['prereg'],members=len(man['files']),errors=bad)
        split={}
        for t in ('dev','test'):
            p='idiolects/data/instances/longmemeval/'+t+'.jsonl'
            def describe(values):
                return dict(items=len(values),ids=sha(json.dumps([x['instance_id'] for x in values]).encode()),
                     history_blocks=sum(len(x['history']) for x in values),
                     chunks=sum(len(x['meta']['memory_chunks']) for x in values))
            local=[json.loads(row) for row in (base/p).read_bytes().splitlines()]
            fixed=[json.loads(row) for row in z.read(p).splitlines()]
            assert [x['instance_id'] for x in local]==[x['instance_id'] for x in fixed]
            split[t]=dict(local=describe(local),archived=describe(fixed),
                          unequal_history=sum(x['history']!=y['history'] for x,y in zip(local,fixed,strict=True)),
                          unequal_gold=sum(x['gold_answer']!=y['gold_answer'] for x,y in zip(local,fixed,strict=True)))
        report['lme']=split
    # 此处只从索引取得已有文件的相对路径。两端内容分别从实际文件及已验包内清单读取。
    paths=[p for _,p,_,_,_ in table(bundle/'文件指纹.tsv') if p in man['files']]
    assert len(paths)==len(set(paths))
    changed=[p for p in paths if sha_file(base/p)!=man['files'][p][1]]
    report.update(overlap=len(paths),unchanged=len(paths)-len(changed),different=changed)
    print(report,flush=True)
    save('首轮归档与同名材料.json',report)
if __name__=='__main__':run()
