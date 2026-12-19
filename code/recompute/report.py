"""独立生成两个版本的数字对账、路径、旧差异去向、文件指纹及逐项回读证明。"""
from makebook import *
from materials_index import Catalog
from index_text import render_index,version_data
from reconcile_text import render_numbers,export_numbers
from readback import linkcheck
from certify import compare_batch,after,compare_basis
from availability import inventory
from stages import missing
from evidence import check_report,sealed

def seal(target):
    put_text('SHA256SUMS','\n'.join(f'{sha(p)}  {p.name}' for p in sorted(target.iterdir()) if p.is_file()),target)
    return sealed(target)

def differences(legacy,current):
    old={r['uid']:r for r in legacy}
    new={r['current_position']:r for r in current}
    records=ts(AUDIT_ROOT/'数字索引/原差异与未复算.tsv')
    headers=list(records[0])+['本次旧口径复算值','本次旧口径判定','本次旧口径依据','现稿判定','现稿复算值','现稿键','补充说明']
    assert len(records)==40 and len({r['原编号'] for r in records})==40
    historic=[];nine=[]
    for r in records:
        q=old[r['原编号']]
        assert q['prior_status']==r['旧判定'] and q['shown']==r['原显示'] and q['section']!='旁证'
        position=r['现稿位置']
        row=new.get(position)
        if position:
            assert row['old_uid']==q['uid']
        else:
            assert q['section']=='新故事' and q['uid'].startswith('B')
        result={**r,'本次旧口径复算值':q['calc'],'本次旧口径判定':q['status'],'本次旧口径依据':q['evidence'],
                '现稿判定':row['status'] if row else '故事另列','现稿复算值':row['calc'] if row else '',
                '现稿键':row['raw_file']+'::'+row['raw_key'] if row else '','补充说明':q['note']}
        if r['旧判定']=='不一致':
            assert q['status']=='不一致' and q['cause']==r['差异类型']
            assert (q['expected'],q['recomputed'])==(r['原直舍'],r['原复算显示']),(q['uid'],q['expected'],q['recomputed'],r)
            historic.append(result)
        else:
            assert r['旧判定']=='未复算'
            if q['status']=='未复算':
                assert q['calc']=='—' and q['note']=='仅有汇总回执，无法独立复算'
                assert row['status']=='一致' and row['relation']=='同位重测'
                assert row['evidence'].startswith('九项/重测证据.json::')
                result['补充说明']='旧回执缺原文。现稿用新批次逐对复测，详见九项/重测逐对.tsv。'
            else:
                assert q['status']=='一致' and q['evidence'].startswith('九项/')
                assert q['status']==row['status'] and q['calc']==row['calc']
            nine.append(result)
    assert len(historic)==31 and len(nine)==9
    assert sum(r['现稿判定']=='故事另列' for r in historic)==3
    assert {r['现稿位置'] for r in historic if r['现稿判定']=='不一致'}<=set(FITS)
    assert Counter(r['本次旧口径判定'] for r in nine)=={'未复算':5,'一致':4}
    for filename,data in [('旧差异逐条.tsv',historic),('九项复核.tsv',nine)]:
        dump_table(TARGET/filename,headers,data)
        assert ts(TARGET/filename)==data
    assert [r['uid'] for r in legacy if r['relation']=='原句已移除']==['R30.L1266.1']
    return dict(retained=31,carried_forward=sum(r['现稿判定']=='不一致' for r in historic),
                updated=sum(r['现稿判定'] in MATCHES for r in historic),separate_story=3,
                omissions=['R30.L1266.1'],new_evidence=4,historical_missing=5,retested=5,
                missing_text=sum(r['现稿判定']=='未复算' for r in nine),
                new_occurrence="L5·14 与 L275·5 引用同一复拟合结果")

def export(items,tokens,base,gaps,versions,repeated):
    label=items[0]['version']
    target=TARGET/label
    target.mkdir(exist_ok=False)
    assert not missing(items),missing(items)[:10]
    stats=pack(items)
    print('合计',label,stats['total'],flush=True)
    links,status=linkcheck(items,tokens,base)
    c=Catalog(items,links,base)
    versions_check=compare_basis(c)
    numbers=render_numbers(items,stats)
    index=render_index(c,stats,versions)
    c.export(target)
    export_numbers(items,target)
    keep('核对统计.json',stats,target)
    keep('缓存与恢复证据.json',gaps,target)
    put_text('数字对账表.md',numbers,target)
    put_text('代码数据索引.md',index,target)
    checks=after(c,items,stats,target)
    proof=check_report(CALC,label)
    assert proof['status']==checks['status']
    keep('完整性检查.json',dict(version=versions,availability=gaps['summary'],cross_run=repeated,compared_inputs=versions_check,
         source_checks=status,export=checks,proof=proof),target)
    files=seal(target)
    print('生成成功',target,checks['status'],flush=True)
    return dict(**proof,files=files,summary=stats['total'],sections=stats['sections'],seal=sha(target/'SHA256SUMS'))

def run():
    TARGET.mkdir(exist_ok=False)
    manifest=read(CALC/'清单核验.json')
    assert registry().digest==manifest['manifest']
    assert read(CALC/'review_run.json')['steps']==16
    assert get('bindings','count')==124
    legacy,orig=gather()
    current,now=gather_current(legacy)
    review=differences(legacy,current)
    base=sourcefiles()
    gaps=inventory(base)
    versions=version_data()
    repeated=compare_batch()
    output={}
    for items,tokens in [(legacy,orig),(current,now)]:
        output[items[0]['version']]=export(items,tokens,base,gaps,versions,repeated)
    keep('双口径验收.json',dict(versions=output,legacy_issues=review,manifest=registry().digest,
         frozen_baselines=repeated,units=read(CALC/'单元索引核验.json'),additions=124,unresolved_bindings=[]),TARGET)
    now_stats=output['现稿']['summary']
    put_text('README.md',f'''# 本批数字验收

| 口径 | 主计数 | 已复算 | 一致 | 不一致 | 缺原文 |
| --- | --- | --- | --- | --- | --- |
| [交付版](旧口径/数字对账表.md) | 5,287 | 5,282 | 5,251 | 31 | 5 |
| [D16 现稿](现稿/数字对账表.md) | 5,360 | {now_stats['computed']:,} | {now_stats['matched']:,} | {now_stats['different']} | {now_stats['unverified']} |

旧口径另列 24 处旁证。F3450 旧稿缺版，只按交付快照与旧上下文定位。现稿按稿面位置核对，后置两张合表共 40 处已计入。两套口径的分母有重叠，不能相加。

[历史定位差异](历史定位差异.tsv)列出独立复跑与交付验证两份旧定位快照的 17 行变化。两版各有 5,249 行，显示值都相同，稿件签名、部分来源键与邻文不同。交付版使用 F3450 的签名，旧全文缺版。

[旧差异逐条](旧差异逐条.tsv)保留原判定和去向。现稿按[两端拟合](../原环境逐项.tsv)核验 22 处，L5·14 与 L275·5 取自同一值。原环境按原件保存精度逐位核对，本机默认值另列。另有两处从整数计数重建精确分数后半入。

[九项历史证据](九项复核.tsv)中，M5、M6 和两处恢复核查已有逐条证据。P1、P2、X1、X2、X3 旧回执缺失回答原文，现稿使用[新批次的两轮原文核验](../九项/重测逐对.tsv)。一致表示核验与记录相符，各模型门槛结果见[逐模型证据](../九项/重测证据.json)。

[增补绑定](../增补逐项.tsv) · [旧口径路径](旧口径/代码数据索引.md) · [现稿路径](现稿/代码数据索引.md) · [逐件核验](../原F逐件核验.tsv) · [验收 JSON](双口径验收.json)
''',TARGET)
    seal(TARGET)
    print('双口径导出完毕',review,flush=True)
if __name__=='__main__':run()
