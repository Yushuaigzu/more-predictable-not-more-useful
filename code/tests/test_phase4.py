"""测试凭据核验与显示规则。请求用合成文本，任何用例都不调用模型服务。"""
from decimal import Decimal, ROUND_HALF_UP
import hashlib
import json
from pathlib import Path
import sys

import pytest

from idiolects.llm import strip_thinking

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'recompute'))
try:
    from phase4 import FITS, ORIGINAL, compare_value, midpoint
    from retest_pairs import audit_dispatch, compare, request
finally:
    sys.path.pop(0)


def synthetic_pair(model, different):
    meta = dict(hf_id='sample', revision='v1', execution_id='one')
    prompts = [f'test {i}' for i in range(200)]
    a, b = {}, {}
    for i, prompt in enumerate(prompts):
        want = request(model, prompt)
        body = dict(hf_id='sample', rev='v1', execution_id='one', **want)
        key = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
        for side, rows in enumerate((a, b)):
            text = 'B' if side and i < different else 'A'
            raw = f'<think>{side}</think> {text}' if model == 'X1' else text
            message = dict(role='assistant', content=raw)
            reply = dict(id=f'{side}-{i}', model='sample', choices=[dict(message=message)])
            rows[key] = dict(model='sample', revision='v1', execution_id='one',
                            request=want.copy(), text=text, t=1+side, response=reply)
    return model, prompts, a, b, meta, 0, 3, strip_thinking


@pytest.mark.parametrize('model,n,passed', [('P1', 4, True), ('X1', 5, False), ('X3', 0, True)])
def test_gate_recounts_all_pairs(model, n, passed):
    args = synthetic_pair(model, n)
    result, rows = compare(*args)
    assert result['identical'] == 200-n
    assert result['passed'] is passed
    assert result['different_prompt_indices'] == list(range(n))
    assert result['response_ids'] == 400 and len(rows) == 200


@pytest.mark.parametrize('damage', ['missing', 'time', 'response', 'key', 'args', 'revision', 'id', 'deployment'])
def test_rejects_inconsistent_evidence(damage):
    args = synthetic_pair('X1', 1)
    a, b = args[2:4]
    k = next(iter(b))
    if damage == 'missing':
        b.pop(k)
    elif damage == 'time':
        b[k]['t'] = a[k]['t']
    elif damage == 'response':
        b[k]['response']['choices'][0]['message']['content'] = 'tampered'
    elif damage == 'key':
        a['other'] = a.pop(k)
        b['other'] = b.pop(k)
    elif damage == 'args':
        a[k]['request']['max_tokens'] = 64
    elif damage == 'revision':
        b[k]['revision'] = 'v2'
    elif damage == 'id':
        b[k]['response']['id'] = a[k]['response']['id']
    elif damage == 'deployment':
        b[k]['execution_id'] = 'two'
    with pytest.raises((KeyError, AssertionError)):
        compare(*args)


@pytest.mark.parametrize('damage', [None, 'duplicate', 'request_before_start', 'extra', 'missing', 'status'])
def test_dispatch_log_is_independent_of_receipt(tmp_path, damage):
    logs = {}
    attempts = {
        'attempt_1': dict(model='P2', gpu=0, complete=False, error='startup'),
        'attempt_2': dict(model='P2', gpu=0, complete=True),
    }

    def add(key, text):
        path = tmp_path / key
        path.parent.mkdir(exist_ok=True, parents=True)
        with path.open('x') as out:
            out.write(text)
        logs[key] = path

    entry = 'INFO 127.0.0.1:31230 - "POST /v1/chat/completions HTTP/1.1" 200 OK\n'
    add('dispatch_P2_31000_0_1000000.log', 'No idle slot\n')
    add('dispatch_P2_31000_0_2000000.log', repr(attempts['attempt_1'])+'\nTraceback\n')
    add('dispatch_P2_31000_0_3000000.log', repr(attempts['attempt_2'])+'\n')
    if damage == 'duplicate':
        add('dispatch_P2_31000_0_4000000.log', repr(attempts['attempt_2'])+'\n')
    if damage == 'status':
        attempts['attempt_2']['gpu'] = 1
    add('jobs/P2/attempt_1/deployment/server.log', entry if damage == 'request_before_start' else 'failed')
    n = 400 + int(damage == 'extra') - int(damage == 'missing')
    add('jobs/P2/attempt_2/deployment/server.log', entry*n)
    if damage is None:
        result = audit_dispatch('P2',logs,attempts)
        assert [(r['attempt'], r['requests']) for r in result] == [('',0),('attempt_1',0),('attempt_2',400)]
    else:
        with pytest.raises((ValueError, AssertionError)):
            audit_dispatch('P2',logs,attempts)


def test_counted_precision_and_server_mismatch():
    assert len(FITS) == 22
    assert compare_value('0.392', '0.392226', '0.392', '.3f')['status'] == '一致'
    assert compare_value('0.392', '0.392226', '0.393', '.3f')['status'] == ORIGINAL
    # 同一稿面值也不能掩盖原件末位不一致。
    assert compare_value('0.392226', '0.392227', '0.392226')['status'] == '不一致'
    assert compare_value('0.223905789770963', '0.2239057897709627', '0.2239009', '.15g')['status'] == ORIGINAL


def test_blas_limits_without_child_proc_maps():
    """单线程子进程实际调节两个池。正常退出和拟合抛错都必须还原。"""
    import os
    import subprocess

    program = """
from contextlib import nullcontext
import os, sys, types
from unittest.mock import patch
import scipy.linalg
from threadpoolctl import ThreadpoolController
sys.path.insert(0, 'recompute')
from phase4 import local_e1

probe = ThreadpoolController()
def check(n):
    pools = [p for p in probe.info() if p['user_api'] == 'blas']
    assert len(pools) >= 2 and all(p['num_threads'] == n for p in pools)
    assert os.environ['OPENBLAS_NUM_THREADS'] == str(n) and os.environ['OMP_NUM_THREADS'] == '1'

def fit(data):
    check(2)
    if fail:
        raise ValueError('interrupted')
    return 'completed'

fake = types.SimpleNamespace(audit=types.SimpleNamespace(snapshot=nullcontext),
                             legacy=types.SimpleNamespace(attribution=fit))
sys.modules['dialects_v2'] = fake
with patch.object(ThreadpoolController, '_find_libraries_with_linux', side_effect=PermissionError):
    for fail in (False, True):
        check(1)
        try:
            result = local_e1()
            assert not fail and result['E1'] == 'completed'
            assert result['restored'] == result['before']
        except ValueError as exc:
            assert fail and str(exc) == 'interrupted'
        check(1)
"""
    subprocess.run([sys.executable, '-IB', '-c', program], cwd=Path(__file__).resolve().parents[1],
                   env=dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1'),
                   check=True, timeout=60)


def test_rational_rounding_and_frozen_float():
    proof = {
        'e19': dict(integer_neighbors=[-51, -49], seed=13, draws=2000, h='1999/40',
                    denom=1800, exact='-109/40', stored=-2.724999999999999),
        'order': dict(net=150, compact=867, adjacent=717, n=960, exact='5/32',
                      stored=0.15624999999999997),
    }
    for name, scale, expected in [('e19', 1, '-2.73'), ('order', 100, '15.63')]:
        original = proof[name]['stored']
        pp = midpoint(proof, name, original)*scale
        assert pp.quantize(Decimal('.01'), rounding=ROUND_HALF_UP) == Decimal(expected)
        with pytest.raises(AssertionError):
            midpoint(proof, name, original + 0.001)
    proof['e19']['integer_neighbors'][0] += 1
    with pytest.raises(AssertionError):
        midpoint(proof, 'e19', proof['e19']['stored'])


@pytest.mark.parametrize('model,different,keep', [
    ('P1',4,True), ('P2',5,True), ('X1',8,True), ('X2',0,True), ('X3',5,True),
    ('P1',4,False), ('X2',0,False),
])
def test_storage_preserves_original_gate(tmp_path, monkeypatch, model, different, keep):
    """用内存中的应答器和真正的 SQLite 缓存验证两个原始入口及其成败分支。"""
    from contextlib import closing, nullcontext
    import sqlite3

    from scripts import run_e15_prep, tier2_common
    mod = run_e15_prep if model in ('X2','X3') else tier2_common
    settings = {model: dict(hf_id='fixture', revision='revision', execution_id='test-only')}
    monkeypatch.setattr(mod.config, 'RESULTS', tmp_path)
    monkeypatch.setattr(mod.config, 'models', lambda: settings)
    monkeypatch.setattr(mod, 'default_server_runtime', nullcontext)
    monkeypatch.setattr(mod.tempfile, 'tempdir', str(tmp_path))
    archive = tmp_path / 'answer-archive'
    if keep:
        archive.mkdir()
        monkeypatch.setenv('IDIOLECTS_DET_ARCHIVE', str(archive))
    else:
        monkeypatch.delenv('IDIOLECTS_DET_ARCHIVE', raising=False)

    class OfflineFixture:
        def __init__(self, cache):
            self.cache = cache

        def chat(self, mid, messages, *, max_tokens):
            assert mid == model and max_tokens == 64
            prompt = messages[0]['content']
            index = int(prompt.rsplit(' ', 1)[1].rstrip('.'))
            flip = index < different and self.cache.path.endswith('_b.sqlite')
            word = 'different' if flip else 'same'
            self.cache.put(prompt, dict(text=word))
            return word

    monkeypatch.setattr(mod, 'LLM', OfflineFixture)
    def measure():
        if mod == run_e15_prep:
            return mod.run_e15_determinism(model, workers=1)
        n = 8 if model == 'P1' else 1
        return mod.run_model_determinism(model, allowed_models=(model,), workers=n, max_num_seqs=n)

    if different > 4:
        with pytest.raises(RuntimeError, match='decoding determinism'):
            measure()
    else:
        measure()
    receipt = json.loads((tmp_path/'E0'/f'model_{model}_det.json').read_text())
    assert receipt['identical'] == 200 - different and receipt['n_pairs'] == 200
    assert receipt['passed'] is (different <= 4)
    stores = sorted(tmp_path.rglob('*.sqlite'))
    if not keep:
        assert not stores
        return
    assert [p.name for p in stores] == [f'check_{model}_{t}.sqlite' for t in 'ab']
    assert stores[0].parent == stores[1].parent and stores[0].parent.parent == archive
    def texts(db):
        with closing(sqlite3.connect(db.as_uri()+'?mode=ro',uri=True)) as con:
            return {k:json.loads(v)['text'] for k,v in con.execute('select k,v from cache')}
    a,b = map(texts,stores)
    assert len(a)==200 and a.keys()==b.keys()
    assert sum(a[key]==b[key] for key in a)==receipt['identical']
