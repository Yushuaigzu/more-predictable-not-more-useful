"""Unit tests for the generic JSON job queue in scripts/idle_pool.py."""
from __future__ import annotations

import fcntl
import json
from pathlib import Path
import sys
import time

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import idle_pool as pool


def test_generic_queue_orders_by_priority_and_respects_done_markers(tmp_path, monkeypatch):
    ops = tmp_path / "ops"
    qdir = ops / "queue"
    qdir.mkdir(parents=True)
    monkeypatch.setattr(pool, "ROOT", tmp_path)
    monkeypatch.setattr(pool, "DATA", tmp_path)
    monkeypatch.setattr(pool, "OPS", ops)

    pool.write(qdir / "job_b.json", {
        "name": "job_b", "model": "M1", "priority": 50,
        "cmd": ["$PYTHON", "-c", "print('b')"],
    })
    pool.write(qdir / "job_a.json", {
        "name": "job_a", "model": "S", "priority": 10,
        "cmd": ["$PYTHON", "scripts/foo.py"],
        "done_file": "done_a.json", "done_key": "done", "done_protocol": "p1",
    })
    pool.write(qdir / "job_proto_only.json", {
        "name": "job_proto_only", "model": "S", "priority": 20,
        "cmd": ["$PYTHON", "scripts/bar.py"],
        "done_file": "done_proto.json", "done_protocol": "p2",
    })
    pool.write(qdir / "job_disabled.json", {
        "name": "job_disabled", "model": "M1", "enabled": False,
        "cmd": ["$PYTHON", "-c", "print('no')"],
    })
    # Reserved prefix and malformed priority must be safely skipped, not crash pollers
    pool.write(qdir / "E2_write_alfworld_M1.json", {
        "name": "E2_write_alfworld_M1", "model": "M1", "cmd": ["$PYTHON", "x.py"],
    })
    pool.write(qdir / "bad_priority.json", {
        "name": "bad_priority", "model": "M1", "priority": "not_an_int", "cmd": ["$PYTHON", "x.py"],
    })
    (qdir / "partial_json.json").write_text("{broken")

    keys = [j.key for j in pool.planned() if j.stage == "queued"]
    assert keys == ["job_a", "job_proto_only", "job_b"]

    # Partial/corrupt done_file does not crash and counts as not done
    (tmp_path / "done_a.json").write_text("{partial")
    assert [j.key for j in pool.planned() if j.stage == "queued"] == ["job_a", "job_proto_only", "job_b"]

    # done_protocol checked even when done_key is omitted
    pool.write(tmp_path / "done_proto.json", {"protocol": "wrong"})
    assert "job_proto_only" in [j.key for j in pool.planned() if j.stage == "queued"]
    pool.write(tmp_path / "done_proto.json", {"protocol": "p2"})
    assert "job_proto_only" not in [j.key for j in pool.planned() if j.stage == "queued"]

    # Wrong protocol does not mark job_a done; matching protocol does
    pool.write(tmp_path / "done_a.json", {"done": True, "protocol": "wrong"})
    assert [j.key for j in pool.planned() if j.stage == "queued"] == ["job_a", "job_b"]
    pool.write(tmp_path / "done_a.json", {"done": True, "protocol": "p1"})
    assert [j.key for j in pool.planned() if j.stage == "queued"] == ["job_b"]

    # Marking status.json done marks job_b done
    (ops / "job_b").mkdir()
    pool.write(ops / "job_b/status.json", {"state": "done"})
    assert [j.key for j in pool.planned() if j.stage == "queued"] == []


def test_done_protocol_change_or_deleted_done_file_is_not_stranded(tmp_path, monkeypatch):
    ops = tmp_path / "ops"
    qdir = ops / "queue"
    qdir.mkdir(parents=True)
    monkeypatch.setattr(pool, "ROOT", tmp_path)
    monkeypatch.setattr(pool, "OPS", ops)
    monkeypatch.setattr(pool, "enough_ram", lambda: True)

    pool.write(qdir / "rerun_job.json", {
        "name": "rerun_job", "model": "S", "cmd": ["$PYTHON", "x.py"],
        "done_file": "done.json", "done_key": "done", "done_protocol": "v2",
    })
    pool.write(tmp_path / "done.json", {"done": True, "protocol": "v1"})
    (ops / "rerun_job").mkdir()
    # Prior status.json says done (from v1), but done_file protocol is now stale
    pool.write(ops / "rerun_job/status.json", {"state": "done"})

    claimed = []
    monkeypatch.setattr(pool, "work", lambda job, idx, wd, lock, gpu_mem_mb=None: claimed.append(job.key) or {"state": "done"})
    job = pool.Job("queued", "S", queue_name="rerun_job")
    assert not pool.is_finished_state(job, {"state": "done"})
    pool.claim_one(0, [job], gpu_mem_mb=48000)
    assert claimed == ["rerun_job"]


def test_generic_queue_warm_reuse_enforces_mem_e0_retry_and_failed_hosts(tmp_path, monkeypatch):
    ops = tmp_path / "ops"
    qdir = ops / "queue"
    qdir.mkdir(parents=True)
    monkeypatch.setattr(pool, "ROOT", tmp_path)
    monkeypatch.setattr(pool, "OPS", ops)

    specs = [
        {"name": "shard_0", "model": "S", "dtype": "half", "reuse_group": "msq_train", "skip_e0_check": True, "cmd": ["$PYTHON", "a.py"]},
        {"name": "shard_ok", "model": "S", "dtype": "half", "reuse_group": "msq_train", "skip_e0_check": True, "min_gpu_mem_mb": 40000, "cmd": ["$PYTHON", "b.py"]},
        {"name": "shard_needs_e0", "model": "S", "dtype": "half", "reuse_group": "msq_train", "skip_e0_check": "false", "cmd": ["$PYTHON", "c.py"]},
        {"name": "shard_big_mem", "model": "S", "dtype": "half", "reuse_group": "msq_train", "skip_e0_check": True, "min_gpu_mem_mb": 80000, "cmd": ["$PYTHON", "d.py"]},
        {"name": "shard_retry_later", "model": "S", "dtype": "half", "reuse_group": "msq_train", "skip_e0_check": True, "cmd": ["$PYTHON", "e.py"]},
        {"name": "shard_failed_host", "model": "S", "dtype": "half", "reuse_group": "msq_train", "skip_e0_check": True, "cmd": ["$PYTHON", "f.py"]},
    ]
    for s in specs:
        pool.write(qdir / f"{s['name']}.json", s)
        (ops / s["name"]).mkdir()
    pool.write(ops / "shard_0/status.json", {"state": "running"})
    pool.write(ops / "shard_retry_later/status.json", {"state": "waiting", "retry_after": time.time() + 3600})
    pool.write(ops / "shard_failed_host/status.json", {"state": "waiting", "failed_hosts": [pool.HOST]})

    ran = []

    def fake_exec(job, env, log, locks, spec=None):
        ran.append((job.key, spec["name"] if spec else None))
        assert all(not lock.closed for lock in locks)

    monkeypatch.setattr(pool, "run_queued_on_endpoint", fake_exec)
    first = pool.Job("queued", "S", queue_name="shard_0")
    with (ops / "shard_0/claim.lock").open("a") as claim:
        fcntl.flock(claim, fcntl.LOCK_EX)
        pool.use_warm_queued(first, specs[0], 0, {"model": "S", "pid": 1}, {}, {}, None, claim,
                             gpu_mem_mb=46000, e0_verified=False)

    assert ran == [("shard_0", "shard_0"), ("shard_ok", "shard_ok")]
    assert pool.read(ops / "shard_0/status.json")["state"] == "done"
    assert pool.read(ops / "shard_ok/status.json")["state"] == "done"
    assert not (ops / "shard_needs_e0/status.json").exists()
    assert not (ops / "shard_big_mem/status.json").exists()


def test_claim_one_respects_min_gpu_mem_mb_and_unknown_mem_blocks_large_jobs(tmp_path, monkeypatch):
    ops = tmp_path / "ops"
    qdir = ops / "queue"
    qdir.mkdir(parents=True)
    monkeypatch.setattr(pool, "ROOT", tmp_path)
    monkeypatch.setattr(pool, "OPS", ops)
    monkeypatch.setattr(pool, "enough_ram", lambda: True)

    pool.write(qdir / "big_job.json", {
        "name": "big_job", "model": "M1", "min_gpu_mem_mb": 80000, "cmd": ["$PYTHON", "x.py"],
    })
    pool.write(qdir / "small_job.json", {
        "name": "small_job", "model": "M1", "min_gpu_mem_mb": 40000, "cmd": ["$PYTHON", "y.py"],
    })
    claimed = []
    monkeypatch.setattr(pool, "work", lambda job, idx, wd, lock, gpu_mem_mb=None: claimed.append(job.key) or {"state": "done"})
    jobs = [
        pool.Job("queued", "M1", queue_name="big_job"),
        pool.Job("queued", "M1", queue_name="small_job"),
    ]
    pool.claim_one(0, jobs, gpu_mem_mb=None)
    assert claimed == ["small_job"]
    claimed.clear()
    pool.claim_one(0, [jobs[0]], gpu_mem_mb=46000)
    assert claimed == []
    pool.claim_one(0, [jobs[0]], gpu_mem_mb=96000)
    assert claimed == ["big_job"]


def test_run_queued_literal_braces_and_runtime_protection(tmp_path, monkeypatch):
    monkeypatch.setattr(pool, "ROOT", tmp_path)
    monkeypatch.setattr(pool, "PROJECT", tmp_path / "proj")
    seen = {}

    def fake_run(cmd, cwd, env, stdout, stderr, check, pass_fds):
        seen["cmd"] = cmd
        seen["env"] = env

    monkeypatch.setattr(pool.subprocess, "run", fake_run)

    # Literal braces in python -c and JSON args must not crash
    spec_ok = {
        "name": "brace_job",
        "model": "M1",
        "cmd": ["$PYTHON", "-c", "d={'a': 1}; print('{PROJECT}', d)"],
        "env": {"CUSTOM_JSON": '{"k":"{ROOT}"}'},
    }
    job = pool.Job("queued", "M1", queue_name="brace_job")
    pool.run_queued_on_endpoint(job, {"IDIOLECTS_MODEL_RUNTIME": "/verified/runtime.json"}, None, [], spec=spec_ok)
    assert seen["cmd"][0] == pool.PYTHON
    assert str(tmp_path / "proj") in seen["cmd"][2]
    assert "{'a': 1}" in seen["cmd"][2]
    assert seen["env"]["CUSTOM_JSON"] == '{"k":"' + str(tmp_path) + '"}'
    assert seen["env"]["IDIOLECTS_MODEL_RUNTIME"] == "/verified/runtime.json"

    # Overriding IDIOLECTS_MODEL_RUNTIME must be rejected
    spec_bad = {
        "name": "bad_env",
        "model": "M1",
        "cmd": ["$PYTHON", "x.py"],
        "env": {"IDIOLECTS_MODEL_RUNTIME": "/evil.json"},
    }
    with pytest.raises(ValueError, match="IDIOLECTS_MODEL_RUNTIME"):
        pool.run_queued_on_endpoint(job, {"IDIOLECTS_MODEL_RUNTIME": "/verified/runtime.json"}, None, [], spec=spec_bad)


def test_raw_gpu_mode_locks_uuid_and_skips_vllm(tmp_path, monkeypatch):
    ops = tmp_path / "operations"
    qdir = ops / "idle_pool" / "queue"
    qdir.mkdir(parents=True)
    workdir = ops / "idle_pool" / "bench_m5" / "attempt_1"
    workdir.mkdir(parents=True)
    monkeypatch.setattr(pool, "PROJECT", tmp_path)
    monkeypatch.setattr(pool, "ROOT", tmp_path)
    monkeypatch.setattr(pool, "OPS", ops / "idle_pool")

    spec = {"name": "bench_m5", "model": "M5", "raw_gpu": True, "cmd": ["$PYTHON", "scripts/bench.py"]}
    pool.write(qdir / "bench_m5.json", spec)

    def fake_cmd(args, **kwargs):
        if "--query-compute-apps=pid" in args:
            return ""
        return "0, GPU-raw-1, 0, 0"

    seen = {}

    def fake_exec(job, env, log, locks, spec=None):
        seen["cuda"] = env["CUDA_VISIBLE_DEVICES"]
        seen["uuid"] = env["IDLE_POOL_GPU_UUID"]
        seen["locks"] = len(locks)

    monkeypatch.setattr(pool, "command", fake_cmd)
    monkeypatch.setattr(pool, "run_queued_on_endpoint", fake_exec)
    job = pool.Job("queued", "M5", queue_name="bench_m5")
    with (workdir / "claim.lock").open("a") as claim:
        res = pool.work(job, 0, workdir, claim, gpu_mem_mb=48000)
    assert res["state"] == "done"
    assert seen == {"cuda": "0", "uuid": "GPU-raw-1", "locks": 2}

    # Transient missing spec must return state="waiting", NOT "done"
    missing_job = pool.Job("queued", "M5", queue_name="gone_spec")
    assert pool.completed(missing_job) is False
    with (workdir / "claim.lock").open("a") as claim:
        res2 = pool.work(missing_job, 0, workdir, claim, gpu_mem_mb=48000)
    assert res2["state"] == "waiting"


def test_available_gpus_prefers_idle_then_shared_and_respects_thresholds(tmp_path, monkeypatch):
    ops = tmp_path / "operations"
    ops.mkdir(parents=True)
    monkeypatch.setattr(pool, "PROJECT", tmp_path)
    monkeypatch.setattr(pool, "OPS", ops / "idle_pool")

    # 4 GPUs:
    # 0: shared, 28 GB free, 15% util -> claimable
    # 1: fully idle, 45 GB free, 0% util -> claimable (MUST come first!)
    # 2: shared, 34 GB free, 80% util -> rejected (util >= 60%)
    # 3: shared, 35 GB free, 10% util -> claimable (comes before GPU 0 because more free VRAM)
    # 4: shared, 18 GB free, 0% util -> rejected (< 24000 free)
    # 5: 11 GB 2080 Ti idle -> rejected (< 40000 total)
    nvidia_out = "\n".join([
        "0, GPU-shared-28, 49140, 21140, 15",
        "1, GPU-idle-45,   46068,     3,  0",
        "2, GPU-busy-80,   49140, 15140, 80",
        "3, GPU-shared-35, 49140, 14140, 10",
        "4, GPU-small-18,  49140, 31140,  0",
        "5, GPU-2080ti,    11264,     2,  0",
    ])
    monkeypatch.setattr(pool, "command", lambda args, **kw: nvidia_out)

    slots = pool.available_gpus(32210, min_total_mb=40000, min_free_mb=24000, allow_shared=True)
    assert [(s.index, s.is_idle, s.free_mb) for s in slots] == [
        (1, True, 46065),
        (3, False, 35000),
        (0, False, 28000),
    ]
    # Lock GPU 3 as if another worker owns it -> excluded
    with (ops / "GPU-shared-35.lock").open("a") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX | fcntl.LOCK_NB)
        slots_locked = pool.available_gpus(32210, min_total_mb=40000, min_free_mb=24000, allow_shared=True)
        assert [s.index for s in slots_locked] == [1, 0]
    # Idle-only mode excludes shared GPUs
    assert pool.idle_on_node(32210, min_mem_mb=40000) == [1]


def test_shared_gpu_claim_skips_raw_and_large_models_and_backs_off_on_oom(tmp_path, monkeypatch):
    ops = tmp_path / "ops"
    qdir = ops / "queue"
    qdir.mkdir(parents=True)
    monkeypatch.setattr(pool, "ROOT", tmp_path)
    monkeypatch.setattr(pool, "OPS", ops)
    monkeypatch.setattr(pool, "enough_ram", lambda: True)

    pool.write(qdir / "raw_bench.json", {
        "name": "raw_bench", "model": "M5", "raw_gpu": True, "cmd": ["$PYTHON", "b.py"],
    })
    pool.write(qdir / "big_m2.json", {
        "name": "big_m2", "model": "M2", "cmd": ["$PYTHON", "m2.py"],
    })
    pool.write(qdir / "fit_m1.json", {
        "name": "fit_m1", "model": "M1", "cmd": ["$PYTHON", "m1.py"],
    })

    # Shared GPU with 26 GB free, 5% util: fits M1 (24.0 GiB), NOT M2 (36.5 GiB), NOT raw_gpu
    shared_slot = pool.GpuSlot(index=0, total_mb=49140, free_mb=26624, util=5, is_idle=False)
    # Check headroom math: (26624 - 2048) / 49140 = 0.5001 -> floored to 0.500 -> leaves >= 2048 MiB!
    eff = pool.shared_memory_utilization(shared_slot.free_mb, shared_slot.total_mb, requested=0.85)
    assert eff == 0.500
    assert shared_slot.free_mb - eff * shared_slot.total_mb >= pool.SHARED_HEADROOM_MB

    jobs = [
        pool.Job("queued", "M5", queue_name="raw_bench"),
        pool.Job("queued", "M2", queue_name="big_m2"),
        pool.Job("queued", "M1", queue_name="fit_m1"),
    ]
    claimed = []

    def fake_work_oom(job, idx, wd, lock, gpu_mem_mb=None, gpu_slot=None, cache_lock=None):
        claimed.append((job.key, gpu_slot.is_idle if gpu_slot else None))
        raise RuntimeError("GPU OOM or occupied during model startup; retrying")

    monkeypatch.setattr(pool, "work", fake_work_oom)
    pool.claim_one(0, jobs, gpu_mem_mb=shared_slot.total_mb, gpu_slot=shared_slot)
    assert claimed == [("fit_m1", False)]

    st = pool.read(ops / "fit_m1/status.json")
    assert st["state"] == "waiting"
    assert st["failed_hosts"] == []  # transient OOM must NOT blacklist host
    assert st["host_retry_after"][pool.HOST] > time.time() + 100
    assert st["shared_gpu"] is True

    # This host respects its per-host cooldown and will not immediately re-claim fit_m1
    claimed.clear()
    pool.claim_one(0, jobs, gpu_mem_mb=shared_slot.total_mb, gpu_slot=shared_slot)
    assert claimed == []


def test_r1_cache_lock_blocks_concurrent_writers_in_claim_and_follow_on(tmp_path, monkeypatch):
    ops = tmp_path / "ops"
    qdir = ops / "queue"
    qdir.mkdir(parents=True)
    monkeypatch.setattr(pool, "ROOT", tmp_path)
    monkeypatch.setattr(pool, "PROJECT", tmp_path)
    monkeypatch.setattr(pool, "OPS", ops)
    monkeypatch.setattr(pool, "enough_ram", lambda: True)

    shared_cache = str(tmp_path / "cache/shared.sqlite")
    other_cache = str(tmp_path / "cache/other.sqlite")
    pool.write(qdir / "job_a.json", {
        "name": "job_a", "model": "M1", "reuse_group": "g1",
        "cmd": ["$PYTHON", "a.py"], "env": {"IDIOLECTS_CACHE": shared_cache},
    })
    pool.write(qdir / "job_b.json", {
        "name": "job_b", "model": "M1", "reuse_group": "g1",
        "cmd": ["$PYTHON", "b.py"], "env": {"IDIOLECTS_CACHE": shared_cache},
    })
    pool.write(qdir / "job_c.json", {
        "name": "job_c", "model": "M1", "reuse_group": "g1",
        "cmd": ["$PYTHON", "c.py"], "env": {"IDIOLECTS_CACHE": other_cache},
    })

    # Hold R1 lock on shared_cache (simulating another node running job_a)
    held = pool.acquire_cache_lock(Path(shared_cache))
    try:
        claimed = []
        monkeypatch.setattr(
            pool, "work",
            lambda job, idx, wd, lock, gpu_mem_mb=None, gpu_slot=None, cache_lock=None: claimed.append(job.key) or {"state": "done"},
        )
        jobs = [
            pool.Job("queued", "M1", queue_name="job_b"),
            pool.Job("queued", "M1", queue_name="job_c"),
        ]
        slot = pool.GpuSlot(0, 49140, 49137, 0, True)
        pool.claim_one(0, jobs, gpu_mem_mb=49140, gpu_slot=slot)
        # job_b was skipped (no failed_hosts, no status created) and job_c ran cleanly
        assert claimed == ["job_c"]
        assert not (ops / "job_b/status.json").exists()

        # Also verify warm follow_on skips locked cache job_b without breaking warm reuse
        ran_follow = []
        monkeypatch.setattr(pool, "run_queued_on_endpoint", lambda j, e, l, locks, spec=None: ran_follow.append(j.key))
        (ops / "job_c").mkdir(exist_ok=True)
        pool.write(ops / "job_c/status.json", {"state": "running"})
        with (ops / "job_c/claim.lock").open("a") as claim:
            fcntl.flock(claim, fcntl.LOCK_EX)
            pool.use_warm_queued(
                pool.Job("queued", "M1", queue_name="job_c"),
                pool.read_queue_spec("job_c"), 0, {"model": "M1", "pid": 1}, {}, {}, None, claim,
                gpu_mem_mb=49140, e0_verified=True, gpu_slot=slot,
            )
        assert ran_follow == ["job_c"]  # job_a and job_b both skipped because shared_cache is locked
    finally:
        held.close()

    # Once released, job_b claims cleanly
    claimed2 = []
    monkeypatch.setattr(
        pool, "work",
        lambda job, idx, wd, lock, gpu_mem_mb=None, gpu_slot=None, cache_lock=None: claimed2.append((job.key, cache_lock is not None)) or {"state": "done"},
    )
    pool.claim_one(0, [pool.Job("queued", "M1", queue_name="job_b")], gpu_mem_mb=49140, gpu_slot=pool.GpuSlot(0, 49140, 49137, 0, True))
    assert claimed2 == [("job_b", True)]


def test_launch_server_shared_gpu_caps_memory_utilization_and_leaves_headroom(tmp_path, monkeypatch):
    import launch_server

    proj = tmp_path / "proj"
    (proj / "models/M1").mkdir(parents=True)
    (proj / "operations").mkdir(parents=True)
    roster = tmp_path / "models.yaml"
    roster.write_text(
        "models:\n"
        "  M1:\n"
        "    hf_id: Qwen/Qwen3-8B\n"
        "    revision: rev1\n"
        "    max_context: 32768\n"
    )
    (proj / "models/M1/VERIFIED.json").write_text(json.dumps({"hf_id": "Qwen/Qwen3-8B", "revision": "rev1"}))

    # Partially free GPU: total 49140, used 21140, driver-reserved 400 -> memory.free = 27600 MiB, util 12%
    calls = []

    def fake_check_output(cmd, text=True):
        calls.append(list(cmd))
        if "--query-compute-apps=pid" in cmd:
            return "999\n"
        if "--query-gpu=index,uuid" in cmd:
            return "0, GPU-test-shared\n"
        return "0, GPU-test-shared, NVIDIA RTX A6000, 21140, 49140, 27600, 12\n"

    launched = {}

    class FakeProc:
        pid = 4242

    def fake_popen(cmd, **kwargs):
        launched["cmd"] = cmd
        return FakeProc()

    monkeypatch.setattr(launch_server.subprocess, "check_output", fake_check_output)
    monkeypatch.setattr(launch_server.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(launch_server.importlib.metadata, "version", lambda p: "0.0.0")

    base_argv = [
        "launch_server.py", "M1", "--project", str(proj), "--roster", str(roster),
        "--gpus", "0", "--port", "19991", "--memory", "0.85",
    ]
    # Without --allow-shared, occupied GPU is strictly rejected
    monkeypatch.setattr(sys, "argv", base_argv)
    with pytest.raises(RuntimeError, match="occupied"):
        launch_server.main()

    # With --allow-shared and sufficient memory.free (27600 >= 24576), launches with capped memory util
    calls.clear()
    monkeypatch.setattr(sys, "argv", base_argv + [
        "--allow-shared", "--min-free-mb", "24576", "--max-shared-util", "60", "--shared-headroom-mb", "2048",
    ])
    launch_server.main()
    # Must query UUID first to lock, THEN re-query memory.free inside lock
    assert any("--query-gpu=index,uuid" in c for c in calls[0])
    assert any("memory.free" in c for c in calls[1])
    idx = launched["cmd"].index("--gpu-memory-utilization")
    eff_mem = float(launched["cmd"][idx + 1])
    # Uses nvidia-smi memory.free (27600), NOT total-used (28000): (27600 - 2048) / 49140 = 0.51998... -> 0.519
    assert eff_mem == 0.519
    assert 27600 - eff_mem * 49140 >= 2048
    rec = json.loads((proj / "operations/server_M1_19991.json").read_text())
    assert rec["shared_gpu"] is True
    assert rec["effective_memory_utilization"] == 0.519
    assert rec["hardware"][0]["memory_free"] == "27600"

    # With --min-free-mb 27800 (above memory.free=27600, even though total-used=28000), rejects as occupied
    monkeypatch.setattr(sys, "argv", base_argv + [
        "--allow-shared", "--min-free-mb", "27800", "--max-shared-util", "60", "--shared-headroom-mb", "2048",
    ])
    with pytest.raises(RuntimeError, match="occupied"):
        launch_server.main()


def test_verifier_110_hardenings_raw_gpu_effective_slot_and_oom_tokens(tmp_path, monkeypatch):
    # 1. raw_gpu=True always forces allow_shared_gpu=False even if spec sets allow_shared_gpu=True
    j_raw = pool.Job("queued", "M5", queue_name="raw_override")
    assert pool.job_allows_shared(j_raw, spec={"name": "raw_override", "model": "M5", "raw_gpu": True, "allow_shared_gpu": True}) is False

    # 2. _effective_slot_from_record uses launch_server.py's post-lock hardware measurement
    polled_idle = pool.GpuSlot(0, 49140, 49100, 0, True)
    rec_shared = {
        "shared_gpu": True,
        "hardware": [{"index": "0", "memory_total": "49140", "memory_used": "24000", "memory_free": "24800", "utilization": "15"}],
    }
    eff = pool._effective_slot_from_record(rec_shared, 0, polled_idle)
    assert eff == pool.GpuSlot(0, 49140, 24800, 15, False)
    # An idle-only follow-on and a higher-VRAM follow-on (M4 needs 32768) are both rejected on eff
    assert pool._slot_satisfies_job(eff, pool.Job("queued", "M1", queue_name="idle_only"),
                                    spec={"name": "idle_only", "model": "M1", "allow_shared_gpu": False}) is False
    assert pool._slot_satisfies_job(eff, pool.Job("queued", "M1", queue_name="need_30g"),
                                    spec={"name": "need_30g", "model": "M1", "min_free_mem_mb": 30000}) is False
    assert pool._slot_satisfies_job(eff, pool.Job("queued", "M1", queue_name="fit_m1"),
                                    spec={"name": "fit_m1", "model": "M1"}) is True

    # 3. OOM / KV-cache log classification covers all vLLM failure messages
    for msg in (
        "ValueError: No available memory for the cache blocks.",
        "ValueError: The model's max seq len (32768) is larger than the available KV cache memory.",
        "ValueError: Free memory on device (18.2/48.0 GiB) on startup is less than desired GPU memory utilization",
        "torch.OutOfMemoryError: CUDA out of memory.",
    ):
        assert pool._is_oom_or_occupied_log(msg) is True
    assert pool._is_oom_or_occupied_log("SyntaxError: invalid syntax") is False

    # 3b. gpu_name_contains restricts a job to matching GPU models (e.g. A6000 confirmation)
    a6000_slot = pool.GpuSlot(0, 49140, 49137, 0, True, "NVIDIA RTX A6000")
    l20_slot = pool.GpuSlot(0, 46068, 46065, 0, True, "NVIDIA L20")
    a6000_spec = {"name": "a6000_only", "model": "M5", "raw_gpu": True, "gpu_name_contains": "A6000"}
    a6000_job = pool.Job("queued", "M5", queue_name="a6000_only")
    assert pool._slot_satisfies_job(a6000_slot, a6000_job, spec=a6000_spec) is True
    assert pool._slot_satisfies_job(l20_slot, a6000_job, spec=a6000_spec) is False

    # 4. claim_one passes its exact spec snapshot into work so cache lock & run match
    ops = tmp_path / "ops"
    qdir = ops / "queue"
    qdir.mkdir(parents=True)
    monkeypatch.setattr(pool, "ROOT", tmp_path)
    monkeypatch.setattr(pool, "PROJECT", tmp_path)
    monkeypatch.setattr(pool, "OPS", ops)
    monkeypatch.setattr(pool, "enough_ram", lambda: True)
    spec_v1 = {"name": "snap_job", "model": "M1", "cmd": ["$PYTHON", "a.py"], "env": {"IDIOLECTS_CACHE": str(tmp_path / "c1.sqlite")}}
    pool.write(qdir / "snap_job.json", spec_v1)
    seen_spec = {}

    def fake_work(job, idx, wd, lock, gpu_mem_mb=None, gpu_slot=None, cache_lock=None, spec=None):
        seen_spec["spec"] = spec
        return {"state": "done"}

    monkeypatch.setattr(pool, "work", fake_work)
    pool.claim_one(0, [pool.Job("queued", "M1", queue_name="snap_job")], gpu_mem_mb=49140, gpu_slot=polled_idle)
    assert seen_spec["spec"] == spec_v1



