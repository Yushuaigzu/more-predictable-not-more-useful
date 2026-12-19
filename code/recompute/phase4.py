"""把已验收的服务器独立拟合与冻结结果、本批本机复拟合逐项比较。"""
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
import os
import subprocess
import tempfile

from catalog import REFIT_DIR, RETEST_DIR, area_name, nh, project_file, registry, sha256, ts, valid

ORIGINAL = '一致（原环境精确复现）'
MATCHES = ('一致', ORIGINAL)
BATCH = 'data/acceptance/原机乙'
RERUNS = dict(enumerate(('P1', 'P2', 'X1', 'X2', 'X3'), 108))
MIDPOINTS = {'L1019·5': ('e19', 'pp', 1), 'L1642·10': ('order', 'share', 100)}
FITS = {
    'L260·1': 'all.recall.M1', 'L260·2': 'all.recall.M2', 'L260·4': 'all.recall.M4',
    'L5·14': 'variants.middle12.longmemeval.estimate',
    **{f'L{line}·{i}': f'variants.{variant}.{task}.{key}'
       for line, variant, task, first, keys in [
           (275, 'middle12', 'longmemeval', 5, ['estimate','ci95[0]','ci95[1]','macro_f1']),
           (279, 'first12', 'alfworld', 1, ['estimate','ci95[0]','ci95[1]']),
           (281, 'first12', 'longmemeval', 1, ['estimate','ci95[0]','ci95[1]']),
           (289, 'first12', 'alfworld', 3, ['macro_f1']),
           (291, 'first12', 'longmemeval', 3, ['macro_f1']),
           (291, 'middle12', 'longmemeval', 4, ['macro_f1'])]
       for i,key in enumerate(keys, first)},
    'L525·4': 'checks.crossed_effects_sensitivity.refit.alfworld.p_one_sided',
    'L538·2': 'side.lme300_base.self.p_one',
    'L668·10': 'E7.alfworld.budget.p_two',
    'L670·10': 'E7.longmemeval.budget.p_two',
    'L790·13': 'E9/kfr_hall_iw_sensitivity.alfworld.p_one_sided',
}


def midpoint(proof, name, stored):
    """比对层用整数计数重做精确换算。返回十进制前检查该分数能否精确表示。"""
    data = proof[name]
    assert str(data['stored']) == str(stored)
    if name == 'e19':
        a, b = data['integer_neighbors']
        x = Fraction(data['draws'] - 1, 40)
        assert x == Fraction(data['h']) and data['seed'] == 13
        value = (a + (b-a)*(x-int(x))) * Fraction(100, data['denom'])
    else:
        assert name == 'order' and data['net'] == data['compact'] - data['adjacent']
        value = Fraction(data['net'], data['n'])
    n = Decimal(value.numerator) / value.denominator
    assert value == Fraction(data['exact']) == Fraction(n)
    return n


def received(folder):
    """独立核对接收记录、分区路径和实际字节，拒绝跨目录别名。"""
    remote = {REFIT_DIR:'refit_2026-12-15', RETEST_DIR:'rerun_2026-12-15'}[folder]
    root = '/path/to/project/' + remote + '/'
    reg = registry()
    index = {}
    for row in ts(project_file(folder+'/接收记录.tsv')):
        name = row['子目录内路径']
        assert name not in index and valid(name) and row['服务器绝对路径'] == root+name
        path = index[name] = project_file(folder+'/'+name)
        assert area_name(path) == '03/'+folder+'/'+name
        assert nh(row) == nh(reg.record('project/'+folder+'/'+name)) == (path.stat().st_size,sha256(path))
    return index


def sources(files, manifest):
    """执行时的输入与当前登记逐件比较，包含适配前的脚本和独立基线。"""
    reg = registry()
    found = {}
    for line in files[manifest].read_text().splitlines():
        digest, name = line.split('  ',1)
        assert valid(name) and name not in found
        if name in files:
            path = files[name]
        elif name.startswith('data/'):
            path = reg.registered['03/'+name.split('/',1)[1]]
        else:
            key = '04/'+name.removeprefix('code/')
            path = reg.registered[key]
            if sha256(path) != digest and name.startswith('code/idiolects/'):
                # 重测之前打包的原版脚本，实验原件另行验签。
                path = reg.path('project/'+name.removeprefix('code/'))
        assert sha256(path) == digest, name
        found[name] = digest
    return found


def local_e1():
    """本机另用两个 BLAS 线程完整复拟合 E1，不改变旧报表和其他分析用的单线程环境。"""
    from dialects_v2 import audit, legacy
    import threading
    from threadpoolctl import ThreadpoolController

    class LoadedLibraries(ThreadpoolController):
        def _load_libraries(self):
            # Landlock 不允许子进程开 /proc/self/maps。使用锁定版的 Unix 枚举实现，
            # 只在本进程单 Python 线程、提高 BLAS 线程数之前调用一次。
            assert threading.active_count() == 1
            self._find_libraries_with_dl_iterate_phdr()

    controller = LoadedLibraries()
    assert {'numpy.libs', 'scipy.libs'} <= {
        Path(p['filepath']).parent.name for p in controller.info() if p['user_api']=='blas'}

    def pools():
        # 仅保留与浮点归约有关的确定性环境字段。
        return sorted(({k:p.get(k) for k in ('internal_api','version','architecture','num_threads','prefix')}
                       for p in controller.info() if p['user_api']=='blas'),key=lambda d:tuple(map(str,d.values())))
    old = os.environ['OPENBLAS_NUM_THREADS']
    assert old==os.environ['OMP_NUM_THREADS']=='1'
    before = pools()
    assert all(p['num_threads']==1 for p in before)
    try:
        os.environ['OPENBLAS_NUM_THREADS']='2'
        # NumPy 和 SciPy 已随入口加载，运行时也需通知这两个活动线程池。
        with controller.limit(limits=2,user_api='blas'), audit.snapshot() as z:
            active = pools()
            assert active and all(p['num_threads']==2 for p in active)
            e1 = legacy.attribution(z)
    finally:
        os.environ['OPENBLAS_NUM_THREADS']=old
    restored = pools()
    assert restored == before
    return dict(before=before,active=active,restored=restored,OMP_NUM_THREADS=1,OPENBLAS_NUM_THREADS=2,E1=e1)


def local_e7():
    """同一个 Rscript 在 C 排序下重新生成 T13。历史核验仍用原本机环境。"""
    from auditlib import CALC, LIB, RES, RSCRIPT, table
    with tempfile.TemporaryDirectory(dir=CALC) as work:
        path = Path(work)
        (path/'E7').mkdir()
        inp = RES/'E7/glmm_input.csv'
        (path/'E7/glmm_input.csv').write_bytes(inp.read_bytes())
        env = dict(os.environ, IDIOLECTS_RESULTS=work, TMPDIR=work, LC_COLLATE='C')
        env.pop('LC_ALL', None)
        run = subprocess.run([str(RSCRIPT),'--vanilla',str(LIB/'analysis/glmm.R'),'E7'],
                             env=env,cwd=work,check=True,capture_output=True,text=True)
        return dict(LC_COLLATE='C',source=sha256(inp),script=sha256(LIB/'analysis/glmm.R'),
                    log=[run.stdout.strip(),run.stderr.strip()],T13=table(path/'cells/T13.csv'))


def compare_value(reference, server, local, precision=None):
    """只使用原件实际保存的精度。禁止将拟合容差或稿面精度作为原值相等的依据。"""
    def stored(x):
        return Decimal(format(float(x), precision) if precision else str(x))
    expected = Decimal(str(reference))
    server_ok, local_ok = stored(server)==expected, stored(local)==expected
    status = '不一致' if not server_ok else '一致' if local_ok else ORIGINAL
    return dict(reference=str(reference), server=str(server), local=str(local),
                precision=precision or '原值', server_saved=str(stored(server)), local_saved=str(stored(local)),
                server_exact=server_ok, local_exact=local_ok, status=status)


def verify_refits():
    from auditlib import CALC, RES, REFIT, V, read, table, peek, dump_table, save
    files = received(REFIT_DIR)
    uploaded = sources(files,'INPUT_C.sha256')
    assert len(uploaded)==235 and all('code/recompute/'+s in uploaded for s in
                                      ('mixed.py','authors.py','legacy_order.py','sensitivity.R'))
    assert all('data/results/'+x+'/glmm_input.csv' in uploaded for x in ('E4','E7','E9'))
    def remote(name):
        return files[BATCH+'/'+name]
    assert sha256(remote('INPUT_C.sha256')) == sha256(files['INPUT_C.sha256'])
    assert remote('finish.log').read_text().startswith('exit=0\n')
    assert remote('input-check.log').read_text().splitlines()==[name+': OK' for name in uploaded]
    assert files['native/inputs.log'].read_text().splitlines()==[sha256(files['INPUT_C.sha256'])+'  INPUT_C.sha256']
    for group in ('authors','legacy_order','mixed'):
        log = remote(group+'.log').read_text()
        assert 'LC_COLLATE C\n' in log and 'end '+group+' ' in log and sha256(files['INPUT_C.sha256']) in log
    raw = read(REFIT)
    native = files['native/results/dialects_v2/refit.json']
    assert sha256(native)==sha256(REFIT)==sha256(V/'refit.json')
    refit = read(remote('混合/refit.json'))
    assert refit['inputs']==raw['inputs'] and refit['rows']==raw['rows']
    assert all(refit[k]==read(native)[k] for k in ('checks','cells','inputs','rows'))
    assert refit['rows']=={'E4':36000,'E7':108000}
    e9 = 'E9/kfr_hall_iw_sensitivity'
    archived_e9 = table(RES/(e9+'.csv'))
    native_e9 = table(files['native/results/'+e9+'.csv'])
    assert sha256(files['native/results/'+e9+'.csv']) == sha256(RES/(e9+'.csv'))
    # 同时核对原生脚本留在服务器上的签名记录，防止把独立重放与归档混为一件。
    server_root = '/path/to/project/refit_2026-12-15/'
    assert files['native/outputs.log'].read_text().splitlines()==[
        sha256(native)+'  '+server_root+'native/results/dialects_v2/refit.json',
        sha256(REFIT)+'  data/project/archives/acl02-v2-refit-20261212/server-refit.json',
        sha256(RES/(e9+'.csv'))+'  '+server_root+'native/results/'+e9+'.csv']
    assert 'Crossed random-effects sensitivity written.' in files['native/E4_E7.log'].read_text()
    assert 'E9 summary-clustered sensitivity written.' in files['native/E9.log'].read_text()
    assert archived_e9[0]['task']==native_e9[0]['task']=='alfworld'
    archived_538 = read(RES/'diagnostics/diagnostics.json')['section1']['glmm_r']['lme300_glmm'][0]
    assert archived_538['model']=='lme300_base'
    frozen = read(V/'E1.json')
    old_cells = table(RES/'cells/T20.csv')
    c_order = local_e7()
    two_threads = local_e1()
    save('本机环境复核.json',dict(E1=two_threads,E7=c_order))
    paths = ['order_replay.json','E1.json','混合/refit.json','混合/rfull.json']
    local = {p:read(CALC/p) for p in paths}
    server = {p:read(remote(p)) for p in paths}
    assert c_order['source']==refit['inputs']['idiolects/results/E7/glmm_input.csv']
    assert c_order['script']==refit['inputs']['idiolects/analysis/glmm.R']
    result = {}
    for pos,key in FITS.items():
        file = (paths[0] if key.startswith('all.') else paths[1] if key.startswith('variants.')
                else paths[2] if key.startswith('checks.') else paths[3])
        new = peek(server[file],key)
        machine = initial = peek(local[file],key)
        precision = None
        if file==paths[0]:
            j = int(key[-1])-1
            row = old_cells[29+j]
            assert row['col']=='Recall M'+str(j+1) and row['row']=='Char n-gram LR | All tasks original'
            target = Decimal(row['value'])/100
            for data in (server,local):
                matrix=data[file]['all']['confusion']
                assert sum(matrix[j])==1000 and matrix[j][j]/1000==peek(data[file],key)
        elif file==paths[1]:
            target=peek(frozen,key)
            branch='.'.join(key.split('.')[:3])
            for data in (server,local):
                d=peek(data[file],branch)
                assert sum(map(sum,d['confusion']))==d['n']
                assert sum(r[i] for i,r in enumerate(d['confusion']))==d['hits']
                assert d['hits']/d['n']==d['estimate']
            assert peek(server[file],branch)['confusion']==peek(frozen,branch)['confusion']
            machine=peek(two_threads['E1'],key)
            if pos=='L5·14':
                target,new,machine,initial=[Decimal(str(x))*100 for x in (target,new,machine,initial)]
        elif pos=='L525·4':
            target=peek(raw,key)
        elif pos=='L538·2':
            target=archived_538['p_one_sided']
            precision='.15g'  # 诊断 CSV 经 R fwrite 保存 15 位有效数字
            for field in ('beta','se'):
                assert Decimal(format(server[file]['side']['lme300_base']['self'][field],precision))==Decimal(str(archived_538[field+'_self']))
        elif pos in ('L668·10','L670·10'):
            j=1 if pos=='L668·10' else 5
            cell = raw['cells']['T13']['output'][j]
            target=cell['value']
            assert cell['col']=='p (interaction)'
            for rows in (refit['cells']['T13']['output'],c_order['T13']):
                assert (rows[j]['row'],rows[j]['col'])==(cell['row'],cell['col'])
            assert format(new,'.3f')==refit['cells']['T13']['output'][j]['value']
            # T13 原件只存三位。另存两端未压缩的重拟合结果，不能冒充原件有更多位。
            machine=c_order['T13'][j]['value']
            precision='.3f'
        else:
            assert pos=='L790·13' and new==native_e9[0]['p_one_sided']
            target=archived_e9[0]['p_one_sided']
        row=compare_value(target,new,machine,precision)
        condition='BLAS 双线程' if file==paths[1] else 'C 排序' if precision=='.3f' else '默认单线程'
        if file==paths[1] and row['local_exact']:
            assert peek(two_threads['E1'],branch)['confusion']==peek(frozen,branch)['confusion']
        row.update(position=pos,file=file,field=key,local_default=str(initial),condition=condition,
                   server_file=REFIT_DIR+'/'+BATCH+'/'+file)
        result[pos.replace('·','_')]=row
    assert len(result)==22
    save('原环境核验.json',dict(values=result,inputs=len(uploaded),LC_COLLATE='C',
         original_refit_sha256=sha256(REFIT),native_refit_sha256=sha256(native),
         native_e9_sha256=sha256(files['native/results/'+e9+'.csv']),local_e7=c_order))
    fields=['现稿位置','原件','原环境复算','本机默认','本机复核条件','本机复核','存储精度','原环境按原精度','本机按原精度','原环境相同','本机相同','判定','原环境输出','键']
    columns='position reference server local_default condition local precision server_saved local_saved server_exact local_exact status server_file field'.split()
    dump_table(CALC/'原环境逐项.tsv',fields,[[r[f] for f in columns] for r in result.values()])
    return result
