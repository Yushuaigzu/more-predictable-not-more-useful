"""在 02ACL 下一个独立的目录中重放一份已核对的 det 队列任务。只使用空闲卡。

运行目录应有 idiolects/ 源码、source.sha256、specs/<模型>.json 和 locks/<模型>.json。
specs 由旧作业、部署、运行时和锁组成，不能由模型名猜测执行参数。
"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import traceback
from urllib.request import build_opener, ProxyHandler

HERE = Path(__file__).resolve().parent.parent
PROJECT = HERE.parent
CLIENT = PROJECT / 'environments/client/bin/python'
RUNTIME = PROJECT / 'runtime/bin/python'
SCRIPT = HERE / 'idiolects/scripts/launch_server.py'


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    with path.open('x') as out:
        print(json.dumps(data, indent=2), file=out)


def signature(path):
    with path.open('rb') as src:
        return hashlib.file_digest(src, 'sha256').hexdigest()


def prepare(model):
    for line in (HERE / 'source.sha256').read_text().splitlines():
        digest, name = line.split('  ', 1)
        assert signature(HERE / name) == digest, name
    spec = read(HERE / f'specs/{model}.json')
    old, job, receipt = spec['deployment'], spec['job'], spec['receipt']
    lock = read(HERE / f'locks/{model}.json')
    assert model == old['model'] == receipt['model'] == job['model'] == lock['model']
    path = PROJECT / 'models' / ('M1' if model == 'X1' else model) / 'VERIFIED.json'
    assert signature(path) == lock['sha256'] == spec['lock_sha256']
    assert old['revision'] == receipt['revision'] == lock['revision'] == read(path)['revision']
    assert lock['hf_id'] == read(path)['hf_id'] == receipt['hf_id']
    assert spec['runtime'][model]['execution_id'] == receipt['execution_id']
    assert job['cmd'][0] == '$PYTHON' and job['cmd'][1] == '-u'
    assert job['cmd'][job['cmd'].index('--stage') + 1] == 'det'
    assert job['dtype'] == 'bfloat16' and job['max_num_batched_tokens'] == 1024
    return spec


def slot(pool, model, spec, port, index):
    job = spec['job']
    kind = spec['deployment']['hardware'][0]['name']
    # 不为新设备在历史区创建锁。只用登记过、锁文件仍在的设备。
    ids = subprocess.check_output(['nvidia-smi', '--query-gpu=uuid', '--format=csv,noheader'], text=True)
    if not all((PROJECT / 'operations' / (u.strip()+'.lock')).is_file() for u in ids.splitlines()):
        return None
    slots = pool.available_gpus(port, min_total_mb=job['min_gpu_mem_mb'], allow_shared=False)
    return next((s for s in slots if s.index == index and s.name == kind and s.is_idle), None)


def ready(pool, dep):
    client = build_opener(ProxyHandler({}))
    deadline = time.monotonic() + 1200
    while time.monotonic() < deadline:
        if not pool.owned(dep):
            raise RuntimeError('Deployment exited before readiness')
        try:
            url = f"http://127.0.0.1:{dep['port']}/v1/models"
            with client.open(url, timeout=3) as response:
                body = json.load(response)
            if dep['command'][dep['command'].index('--served-model-name') + 1] in {r['id'] for r in body['data']}:
                return body
        except OSError:
            pass
        time.sleep(5)
    raise RuntimeError('Timed out before readiness')


def shutdown(pool, dep):
    # 只停止本次由 launch_server 启动且仍可按完整参数与进程组核实的服务。
    if pool.owned(dep):
        actual = Path('/proc', str(dep['pid']), 'cmdline').read_bytes().decode().rstrip('\0').split('\0')
        assert actual == dep['command'] and Path(dep['log']).is_relative_to(HERE)
        os.kill(dep['pid'], signal.SIGTERM)
        for _ in range(120):
            if not pool.owned(dep):
                break
            time.sleep(1)
        if pool.owned(dep):
            raise RuntimeError('Check own deployment shutdown')


def run(pool, model, spec, gpu, folder, status):
    old, job = spec['deployment'], spec['job']
    port = old['port']
    tmp = HERE / ('t' + model + '_' + folder.name.split('_')[-1])
    tmp.mkdir()
    archive = folder / 'answers'
    archive.mkdir()
    runtime = folder / 'runtime.json'
    write(runtime, spec['runtime'])
    assert read(runtime)[model]['base_url'] == f'http://127.0.0.1:{port}/v1'
    env = dict(os.environ, IDIOLECTS_CACHE=str(folder / 'calls.sqlite'),
               IDIOLECTS_DET_ARCHIVE=str(archive), IDIOLECTS_RESULTS=str(folder / 'results'),
               IDIOLECTS_MODEL_RUNTIME=str(runtime), TMPDIR=str(tmp), TMP=str(tmp), TEMP=str(tmp),
               HOME=str(tmp), XDG_CACHE_HOME=str(tmp / 'cache'), HF_HOME=str(tmp / 'hf'),
               HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1',
               VLLM_NO_USAGE_STATS='1', VLLM_CACHE_ROOT=str(tmp / 'vllm'), DO_NOT_TRACK='1',
               TORCHINDUCTOR_CACHE_DIR=str(tmp / 'torch'), TRITON_CACHE_DIR=str(tmp / 'triton'),
               CUDA_CACHE_PATH=str(tmp / 'cuda'), NO_PROXY='localhost,127.0.0.1', no_proxy='localhost,127.0.0.1',
               PYTHONDONTWRITEBYTECODE='1')
    cmd = [str(RUNTIME), str(SCRIPT), model, '--project', str(PROJECT), '--record-dir', str(folder / 'deployment'),
           '--roster', str(HERE / 'idiolects/configs/models.yaml'), '--gpus', str(gpu.index), '--port', str(port),
           '--dtype', job['dtype'], '--memory', str(old['effective_memory_utilization']),
           '--max-num-seqs', str(job['max_num_seqs']), '--max-num-batched-tokens', str(job['max_num_batched_tokens'])]
    write(folder / 'launch.json', dict(cmd=cmd, slot=gpu._asdict(), started_at=status['started_at']))
    with (folder / 'launch.log').open('x') as lg:
        raw = subprocess.check_output(cmd, env=env, cwd=HERE / 'idiolects', stderr=lg)
    dep = json.loads(raw)
    try:
        write(folder / 'deployment.json', dep)
        for field in ('model', 'revision', 'packages', 'command', 'effective_memory_utilization'):
            assert old[field] == dep[field], field
        assert dep['hardware'][0]['name'] == old['hardware'][0]['name'] and not dep['shared_gpu']
        write(folder / 'ready.json', ready(pool, dep))
        status['inference_started'] = time.time()
        args = [str(CLIENT), *job['cmd'][1:]]
        write(folder / 'inference.json', dict(cmd=args, started_at=status['inference_started']))
        with (folder / 'run.log').open('x') as log:
            result = subprocess.run(args, env=env, cwd=HERE / 'idiolects', stdout=log, stderr=subprocess.STDOUT)
        status['returncode'] = result.returncode
        receipt = folder / f'results/E0/model_{model}_det.json'
        record = read(receipt)
        assert record['n_pairs'] == 200 and record['model'] == model
        assert record['passed'] == (record['identical'] / 200 >= .98)
        assert result.returncode == (0 if record['passed'] else 1)
        if not record['passed']:
            assert 'decoding determinism' in (folder / 'run.log').read_text()
        # 保留原脚本产物。新回执只另取文件名。
        with (folder / f'model_{model}_det_rerun.json').open('xb') as out:
            out.write(receipt.read_bytes())
        status.update(complete=True, passed=record['passed'], identical=record['identical'])
    finally:
        shutdown(pool, dep)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', choices=['P1', 'P2', 'X1', 'X2', 'X3'])
    parser.add_argument('port', type=int)
    parser.add_argument('gpu', type=int)
    args = parser.parse_args()
    if not __debug__ or sys.version_info < (3, 12):
        raise RuntimeError('Use Python 3.12+ with assertions')
    os.umask(0o077)
    os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
    sys.path.insert(0, str(PROJECT / 'idiolects'))
    from scripts import idle_pool as pool
    assert pool.PROJECT == PROJECT
    reg = read(PROJECT / 'operations/idle_pool' / f'worker-{socket.gethostname()}.json')
    assert reg['port'] == args.port and reg['host'] == pool.HOST
    model = args.model
    spec = prepare(model)
    assert signature(PROJECT / 'idiolects/scripts/idle_pool.py') == signature(HERE / 'idiolects/scripts/idle_pool.py')
    base = HERE / 'jobs' / model
    base.mkdir(parents=True, exist_ok=True)
    with (base / 'claim.lock').open('a') as claim:
        fcntl.flock(claim, fcntl.LOCK_EX | fcntl.LOCK_NB)
        attempts = list(base.glob('attempt_*'))
        for attempt in attempts:
            if (attempt / 'inference.json').exists() or not (attempt / 'status.json').exists():
                raise RuntimeError('Prior inference or unresolved attempt. Refusing duplicate')
        gpu = slot(pool, model, spec, args.port, args.gpu)
        if gpu is None:
            print('No idle slot')
            return
        folder = base / f'attempt_{len(attempts)+1}'
        folder.mkdir()
        status = dict(model=model, host=pool.HOST, gpu=gpu.index, started_at=time.time(), complete=False)
        try:
            run(pool, model, spec, gpu, folder, status)
        except Exception:
            status['error'] = traceback.format_exc()
            raise
        finally:
            status['finished_at'] = time.time()
            write(folder / 'status.json', status)
            print(status, flush=True)


if __name__ == '__main__':
    main()
