"""逐行核对 48 项索引与公开给内部核查者的两个数字口径，不把共用位置重复计入总数。"""
from collections import Counter,defaultdict
from catalog import AUDIT,BASELINE,ts,nh,REFIT_DIR,RETEST_DIR

def check(reg):
    results=BASELINE/'results'
    table=ts(results/'总表.tsv')
    assert len(table)==48 and {v['单元'] for v in table}=={f'R{i:02}' for i in range(1,49)}
    assert Counter(x['现稿分层'] for x in table)=={'正文':18,'附录':30}
    labels=ts(AUDIT/'核查/分层与绑定诊断.tsv')
    names={q['单元']:(q['按D16及现稿标签'],q['题名']) for q in labels}
    assert len(names)==48
    old=ts(AUDIT/'数字索引/原数字关联.tsv')
    now=ts(AUDIT/'数字索引/现稿数字定位.tsv')
    pairs=[('原数字','原编号','含共同位置和故事原行',old),('现稿','现稿位置','现稿关联位置',now)]
    sources={k:{x[idx]:x for x in src} for k,idx,_,src in pairs}
    expected=defaultdict(lambda:defaultdict(set))
    for key,idx,_,src in pairs:
        assert len(sources[key])==len(src)
        for r in src:
            for u in r['R编号'].split(','):expected[key][u].add(r[idx])
    assert len(old)==5311 and sum(x['原范围']!='旁证' for x in old)==5287 and len(now)==5360
    assert sum(bool(x['增补对账表行']) for x in now)==124
    used=defaultdict(Counter)
    modes=Counter()
    def path_check(q):
        file=q['拟议位置'].removeprefix('release/')
        assert file==reg.source[q['原路径']],(q['原路径'],file)
        assert nh(q)==nh(reg.record(file)),file
        if '方式' in q:
            mode='阶段四补件' if file in reg.supplement else '别名引用' if q['原路径'] in reg.alias else '复制'
            assert q['方式']==mode
            modes[mode]+=1
    units={}
    for info in table:
        u=info['单元']
        assert names[u]==(info['现稿分层'],info['单元题名'])
        cur=units[u]={}
        for key,idx,column,_ in pairs:
            f=ts(results/u/(key+'.tsv'))
            shown={r[idx] for r in f}
            assert len(shown)==len(f)==int(info[column]) and shown==expected[key][u],(u,column)
            cur[key]=len(f)
            for r in f:
                assert all(sources[key][r[idx]][k]==v for k,v in r.items()),(u,r[idx])
                used[key][r[idx]]+=1
            if key=='现稿':
                cur['增补']=sum(bool(r['增补对账表行']) for r in f)
                assert cur['增补']==int(info['其中增补定位'])
        files=ts(results/u/'文件.tsv')
        cur['文件']=len(files)
        assert len(files)==int(info['文件及映射数'])
        for q in files:
            assert q['单元']==u
            path_check(q)
        assert int(info['仍缺原文'] or 0)==0
        addition={q['原路径'] for q in files if q['方式']=='阶段四补件'}
        if u=='R01' or u in {'R04','R05','R10','R13','R16'}:
            folder=RETEST_DIR if u=='R01' else REFIT_DIR
            assert addition=={k[8:] for k in reg.supplement if k.startswith('project/'+folder+'/')}
        else:
            assert not addition
    for key,idx,_,src in pairs:
        assert set(used[key])==set(sources[key])
    assert sum(used['原数字'].values())==5566 and sum(used['现稿'].values())==5598
    assert modes['阶段四补件']>0 and set(modes)=={'复制','别名引用','阶段四补件'}
    assert modes['复制']==18242 and modes['别名引用']==96
    shared=ts(results/'公共支持.tsv')
    for q in shared:path_check(q)
    return dict(units=units,file_links=dict(modes),shared=len(shared),original_records=len(old),
                current_records=len(now),original_references=sum(used['原数字'].values()),
                current_references=sum(used['现稿'].values()),additions=124)
