"""Scheduling checks: fresh inventory, source priority, simultaneous model shards."""
import json
from pathlib import Path
import sys
import time

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from gpu_monitor import for_pilot, inventory, write_json


def test_stale_or_failed_inventory_cannot_trigger_allocation(tmp_path):
    path = tmp_path / "inventory.json"
    result = dict(success=True, servers=[])
    write_json(path, dict(success=True, checked_at=time.time(), inventory=result))
    assert inventory(snapshot=path) == result
    write_json(path, dict(success=True, checked_at=time.time()-60, inventory=result))
    with pytest.raises(RuntimeError, match="stale"):
        inventory(snapshot=path)
    write_json(path, dict(success=False, checked_at=time.time()))
    with pytest.raises(RuntimeError, match="unavailable"):
        inventory(snapshot=path)


def test_source_load_does_not_block_other_idle_gpus():
    candidates = [(dict(port=1), dict(index="0")), (dict(port=2), dict(index="0"))]
    assert for_pilot(candidates, dict(migrated=False, phase="watching")) == candidates[1:]
    loading = dict(migrated=False, phase="deploying", claim=dict(port=1,index="0"))
    assert for_pilot(candidates, loading) == candidates[1:]
    # Once the loading GPU becomes occupied it disappears from idle inventory;
    # the next free GPU must be offered to a pilot job, not skipped again.
    assert for_pilot(candidates[1:], loading) == candidates[1:]
    assert for_pilot(candidates, dict(migrated=True)) == candidates
    assert for_pilot(candidates, dict(phase="maintenance")) == candidates


def test_worker_uses_live_driver_and_respects_uuid_claims(tmp_path, monkeypatch):
    import fcntl
    import idle_pool as pool

    monkeypatch.setattr(pool, "PROJECT", tmp_path)
    monkeypatch.setattr(pool, "DATA", tmp_path)
    (tmp_path / "operations").mkdir()
    snapshot = tmp_path / "gpu_inventory.json"
    node = dict(port=1, gpus=[dict(index=3, uuid="GPU-snapshot", memory_total=48000, memory_used=0, utilization_gpu=0)])
    pool.write(snapshot, dict(success=True, checked_at=time.time(), inventory=dict(servers=[node])))
    driver = "0, GPU-free, 48000, 1, 0\n1, GPU-claimed, 48000, 0, 0\n2, GPU-busy, 48000, 7000, 10"
    monkeypatch.setattr(pool, "command", lambda *args, **kwargs: driver)
    with (tmp_path / "operations/GPU-claimed.lock").open("a") as busy:
        fcntl.flock(busy, fcntl.LOCK_EX)
        assert pool.idle_on_node(1) == [0]
    def unavailable(*args, **kwargs):
        raise FileNotFoundError()
    monkeypatch.setattr(pool, "command", unavailable)
    assert pool.idle_on_node(1) == [3]
    pool.write(snapshot, dict(success=True, checked_at=time.time()-60, inventory=dict(servers=[node])))
    assert pool.idle_on_node(1) == []


def test_parallel_shards_adopt_one_unchanged_manifest(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from idiolects import config, protocol, run
    from idiolects.schemas import Instance
    monkeypatch.setattr(config, "RESULTS", tmp_path)
    cfg = run.exp_cfg("E2")
    insts = [Instance("musique", "q1", "dev", "Q?", [])]
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(lambda _: protocol.guard("E2", cfg, "musique", insts), range(12)))
    record = json.loads((tmp_path / "E2/protocol_musique.json").read_text())
    assert record["task"] == "musique"


def test_shared_final_judge_waits_for_every_task_and_reader(tmp_path, monkeypatch):
    import idle_pool as pool
    from idiolects import config
    for key in ("ROOT","DATA","OPS"):
        monkeypatch.setattr(pool, key, tmp_path)
    monkeypatch.setattr(config, "DATA", tmp_path / "data")
    done = [pool.Job("read", m, t).key for t in config.TASKS for m in config.model_group("pilot")]
    queue = tmp_path / "pilot_queue.json"
    pool.write(queue, dict(done=done[:-1], ready_tasks=config.TASKS))
    assert "E2_judge" not in [job.key for job in pool.planned()]
    pool.write(queue, dict(done=done, ready_tasks=config.TASKS))
    assert "E2_judge" in [job.key for job in pool.planned()]


def test_server_progress_recounts_new_rows_and_rejects_duplicates(tmp_path):
    from scripts.server_progress import tally
    from idiolects.schemas import RUN_KEY, io
    path = tmp_path / "runs.jsonl"
    row = dict(condition="full",task="alfworld",instance_id="dev-1",writer=None,reader="M3",budget=None,sample=0,success=1)
    cache = {}
    io.append(path,row)
    assert tally(path,RUN_KEY,("reader","condition"),cache)["counts"] == {"M3/full":1}
    io.append(path,dict(row,instance_id="dev-2",success=None))
    assert tally(path,RUN_KEY,("reader","condition"),cache)["unscored"] == 1
    io.append(path,row)
    with pytest.raises(ValueError,match="Duplicate"):
        tally(path,RUN_KEY,("reader","condition"),cache)


@pytest.mark.parametrize("fail_last", [False, True])
def test_warm_source_claims_only_available_shards(tmp_path, monkeypatch, fail_last):
    import fcntl
    import idle_pool as pool

    area = tmp_path / "results/E1/musique_source_v2"
    area.mkdir(parents=True)
    pool.write(area / "plan.json", {"protocol": "test", "shards": 5})
    (area / "shards").mkdir()
    ops = tmp_path / "workers"
    ops.mkdir()
    monkeypatch.setattr(pool, "ROOT", tmp_path)
    monkeypatch.setattr(pool, "OPS", ops)
    jobs = [pool.Job("source", "S", "musique", shard=i) for i in range(5)]
    for job in jobs:
        (ops / job.key).mkdir()
    pool.write(ops / jobs[0].key / "status.json", {"state": "running"})
    pool.write(area / "shards/02.json", {"protocol": "test", "done": True})
    pool.write(ops / jobs[3].key / "status.json", {"state": "needs_review"})
    calls = []
    def sample(job, env, log, locks):
        calls.append(job.shard)
        assert all(not lock.closed for lock in locks)
        if fail_last and job.shard == 4:
            raise RuntimeError("interrupted")
        pool.write(area / "shards" / f"{job.shard:02d}.json", {"protocol": "test", "done": True})
    monkeypatch.setattr(pool, "run_source_on_endpoint", sample)
    record = {"model": "S", "pid": 123}
    first, occupied, _, _, last = jobs
    with (ops / first.key / "claim.lock").open("a") as claim, (ops / occupied.key / "claim.lock").open("a") as busy:
        fcntl.flock(claim, fcntl.LOCK_EX)
        fcntl.flock(busy, fcntl.LOCK_EX)
        pool.use_warm_source(first, 0, record, {}, {}, None, claim)
    assert calls == [0, 4]
    assert pool.read(ops / first.key / "status.json")["state"] == "done"
    assert pool.read(ops / last.key / "status.json")["state"] == ("waiting" if fail_last else "done")
    assert pool.read(ops / last.key / "attempt_1/deployment.json") == record
