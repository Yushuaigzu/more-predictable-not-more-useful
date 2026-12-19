"""从当前统计批次生成两份文档和对应清单。默认不写发布目录。"""
from makebook import *
from materials_index import Catalog
from index_text import render_index,version_data
from reconcile_text import render_numbers,export_numbers
from readback import linkcheck
from certify import compare_batch,after,compare_basis
from availability import inventory
from stages import missing
def run():
    if TARGET.exists():raise FileExistsError(TARGET)
    items,x=gather()
    assert not missing(items),missing(items)[:10]
    pack0=pack(items)
    print('合计',pack0['total'],flush=True)
    base=sourcefiles()
    gaps=inventory(base)
    versions=version_data()
    links,status=linkcheck(items,x,base)
    c=Catalog(items,links,base)
    versions_check=compare_basis(c)
    repeated=compare_batch()
    numbers=render_numbers(items,pack0)
    index=render_index(c,pack0,versions)
    TARGET.mkdir()
    c.export()
    export_numbers(items)
    keep('核对统计.json',pack0)
    keep('缓存与恢复证据.json',gaps)
    put_text('数字对账表.md',numbers)
    put_text('代码数据索引.md',index)
    checks=after(c,items,pack0)
    keep('完整性检查.json',dict(version=versions,availability=gaps['summary'],cross_run=repeated,compared_inputs=versions_check,
              source_checks=status,export=checks))
    put_text('SHA256SUMS','\n'.join(f'{sha(p)}  {p.name}' for p in sorted(TARGET.iterdir()) if p.is_file()))
    print('生成成功',TARGET,checks['status'],flush=True)
if __name__=='__main__':run()

