"""Resume E0 and the unfrozen E2 pilot on genuinely idle large-memory GPUs.

This controller stops at the pilot/calibration boundary. It does not infer human
labels, launch closed API models, or bypass pre-registration for the main study.
Each job has an isolated deployment override; scientific precision is fixed.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import fcntl
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time
import traceback

import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from idiolects import config, run
from idiolects.schemas import io
from remote import connect
from watch_source_gpu import remote, stop_server
from gpu_monitor import DEFAULT_MONITOR, direct_get, inventory, for_pilot, write_json

PROJECT = "/path/to/project"
OPS = config.RESULTS / "operations"
MODELS = ["M1", "M3", "M5", "M2", "M4", "M6", "J", "P1", "P2", "X1", "X2", "X3"]
EXECUTION = "vllm-0.10.2_torch-2.8.0_bf16_single_seed13"


def execution_id_for(model: str) -> str:
    """Derive deterministic execution_id from models.yaml (C15/C18/C20b)."""
    cfg = config.models().get(model, {})
    max_seqs = cfg.get("max_num_seqs")
    eid = EXECUTION
    if max_seqs is not None and int(max_seqs) < 8:
        eid = f"{eid}_maxseq{int(max_seqs)}"
    vllm_args = str(cfg.get("vllm_args") or "")
    if "--no-enable-prefix-caching" in vllm_args:
        eid = f"{eid}_nopc"
    if "--generation-config" in vllm_args:
        eid = f"{eid}_vllmcfg"
    return eid


def max_num_seqs_for(model: str) -> int:
    return int(config.models().get(model, {}).get("max_num_seqs", 8))


@lru_cache(maxsize=32)
def _dataset_ready(path, mtime_ns, size, task, required):
    rows = list(io.read(path))
    return len(rows) == required and (task != "longmemeval" or all(r["meta"].get("memory_chunks") for r in rows))


def ready_tasks():
    result = []
    for task in config.TASKS:
        path = config.instances_path(task, "dev")
        if not path.exists():
            continue
        stat = path.stat()
        if _dataset_ready(path, stat.st_mtime_ns, stat.st_size, task, config.task_cfg(task)["n_dev"]):
            result.append(task)
    return result


def planned_jobs(ready):
    jobs = [dict(key=f"E0_{m}", model=m, exp="E0", stage="pre") for m in MODELS]
    for task in ready:
        for m in config.model_group("pilot"):
            jobs.append(dict(key=f"E2_write_{task}_{m}", model=m, exp="E2", stage="write", task=task))
    for task in ready:
        writes = [f"E2_write_{task}_{m}" for m in config.model_group("pilot")]
        for m in config.model_group("pilot"):
            jobs.append(dict(key=f"E2_read_{task}_{m}", model=m, exp="E2", stage="read", task=task, needs=writes))
    if set(ready) == set(config.TASKS):
        jobs.append(dict(key="E2_judge", model="J", exp="E2", stage="judge",
                         needs=[f"E2_read_{task}_{m}" for task in ready for m in config.model_group("pilot")]))
    return jobs


def runnable(job, done, active):
    if job["key"] in done or job["key"] in active:
        return False
    if job["exp"] != "E0" and f"E0_{job['model']}" not in done:
        return False
    # A read shard must have every writer's summaries. Stage completion is
    # separate from scoring, which additionally checks all expected records.
    if any(k not in done for k in job.get("needs", [])):
        return False
    # Writer/reader shards have disjoint record keys and locked JSONL appends.
    # Only judging replaces the run file; its dependencies require all readers.
    return True


def execute(job, server, gpu, slot, args):
    port = 18200 + slot
    work = OPS / "pilot_jobs" / job["key"]
    work.mkdir(parents=True, exist_ok=True)
    started = time.time()
    c, record, tunnel = None, None, None
    try:
        c = connect(args.info_file, int(server["port"]))
        check = "from pathlib import Path; p=Path('/sys/fs/cgroup'); m=(p/'memory.max').read_text().strip(); c=int((p/'memory.current').read_text()); s=dict(x.split() for x in (p/'memory.stat').read_text().splitlines()); free=int(m)-c+int(s.get('inactive_file',0)) if m!='max' else 999*1024**3; assert free>12*1024**3, 'Less than 12 GiB available container RAM'"
        remote(c, "/usr/bin/python3 -c " + shlex.quote(check))
        with c.open_sftp() as s:
            s.put(str(ROOT / "scripts/launch_server.py"), PROJECT + "/operations/launch_server.py")
            s.put(str(ROOT / "configs/models.yaml"), PROJECT + "/operations/models.yaml")
        cmd = [PROJECT + "/runtime/bin/python", PROJECT + "/operations/launch_server.py", job["model"],
               "--project", PROJECT, "--roster", PROJECT + "/operations/models.yaml", "--gpus", str(gpu["index"]),
               "--port", str(port), "--dtype", "bfloat16", "--memory", "0.85",
               "--max-num-seqs", str(max_num_seqs_for(job["model"])),
               "--max-num-batched-tokens", "1024"]
        record = json.loads(remote(c, shlex.join(cmd)))
        (work / "deployment.json").write_text(json.dumps(dict(ssh_port=server["port"], **record), indent=2))
        with (work / "tunnel.log").open("a") as log:
            tunnel = subprocess.Popen([sys.executable, "scripts/tunnel.py", "--info-file", args.info_file,
                                       "--port", str(server["port"]), "--local", str(port), "--remote", str(port)],
                                      cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        deadline = time.monotonic() + 1200
        while time.monotonic() < deadline:
            try:
                if direct_get(f"http://127.0.0.1:{port}/health", timeout=5).status_code == 200:
                    break
            except requests.RequestException:
                pass
            # Detect process death without waiting 20 minutes after a load failure.
            alive = remote(c, f"test -d /proc/{int(record['pid'])} && echo alive || true").strip()
            if not alive:
                raise RuntimeError("Model server exited during startup; inspect deployment log")
            time.sleep(10)
        else:
            raise RuntimeError("Model endpoint did not become healthy in 20 minutes")
        runtime = json.loads(Path(os.environ["IDIOLECTS_MODEL_RUNTIME"]).read_text())
        runtime.setdefault(job["model"], {}).update(
            base_url=f"http://127.0.0.1:{port}/v1",
            execution_id=execution_id_for(job["model"]),
        )
        override = work / "model_runtime.json"
        override.write_text(json.dumps(runtime, indent=2))
        env = dict(os.environ, IDIOLECTS_MODEL_RUNTIME=str(override))
        with (work / "run.log").open("a") as log:
            # Every deployment receives fresh real smoke requests; only the
            # two independent determinism caches are intentionally reusable.
            pre = [sys.executable, "-u", "-m", "idiolects.run", "--exp", "E0", "--stage", "pre", "--model", job["model"]]
            subprocess.run(pre, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
            if job["exp"] != "E0":
                cmd = [sys.executable, "-u", "-m", "idiolects.run", "--exp", job["exp"], "--stage", job["stage"],
                       "--workers", "8", "--defer-judge"]
                if job.get("task"):
                    cmd += ["--task", job["task"]]
                if job["stage"] != "judge":
                    cmd += ["--model", job["model"]]
                subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        return dict(success=True, seconds=time.time() - started, **job)
    except Exception:
        error = traceback.format_exc()
        (work / "error.log").write_text(error)
        return dict(success=False, deployment_started=record is not None, seconds=time.time() - started, error=error[-2000:], **job)
    finally:
        if c is not None:
            try:
                if record:
                    try:
                        with c.open_sftp() as s:
                            s.get(record["log"], str(work / "server.log"))
                    finally:
                        stop_server(c, record)
            except Exception as exc:
                (work / "cleanup_error.txt").write_text(repr(exc))
            c.close()
        if tunnel is not None:
            tunnel.terminate()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--info-file", required=True)
    ap.add_argument("--slots", type=int, default=12)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--monitor", default=DEFAULT_MONITOR)
    ap.add_argument("--snapshot", type=Path)
    ap.add_argument("--poll-seconds", type=float, default=5)
    args = ap.parse_args()
    OPS.mkdir(parents=True, exist_ok=True)
    if args.dry_run:
        print(json.dumps(planned_jobs(ready_tasks()), indent=2))
        return
    lock = (OPS / "pilot_queue.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    # Declare all planned execution backends before any pilot manifest exists.
    base = Path(os.environ["IDIOLECTS_MODEL_RUNTIME"])
    runtime = json.loads(base.read_text())
    for m in MODELS:
        runtime.setdefault(m, {})["execution_id"] = execution_id_for(m)
    tmp = base.with_suffix(".queue.tmp")
    tmp.write_text(json.dumps(runtime, indent=2)); tmp.replace(base)
    statepath = OPS / "pilot_queue.json"
    previous = json.loads(statepath.read_text()) if statepath.exists() else {}
    done = set(previous.get("done", []))
    active, cooldown, attempts, free_slots = {}, {}, previous.get("attempts", {}), list(range(args.slots))
    with ThreadPoolExecutor(args.slots) as pool:
        while True:
            for key, (future, slot, job) in list(active.items()):
                if future.done():
                    result = future.result()
                    io.append(OPS / "pilot_queue_history.jsonl", result)
                    if result["success"]:
                        done.add(key)
                    else:
                        cooldown[key] = time.time() + 900
                        if result.get("deployment_started"):
                            attempts[key] = attempts.get(key, 0) + 1
                    del active[key]
                    free_slots.append(slot)
                    print(key, "completed" if result["success"] else "failed; retained logs", flush=True)
            ready = ready_tasks()
            if "E2_judge" in done and not active:
                # Exact completeness and versioned labels are checked by this
                # command before any pilot table or GLMM input is generated.
                subprocess.run([sys.executable, "-m", "idiolects.run", "--exp", "E2", "--stage", "score"], cwd=ROOT, check=True)
                statepath.write_text(json.dumps(dict(done=sorted(done), needs_calibration=True, pid=os.getpid()), indent=2))
                print("Pilot generated and scored. Budget, power and reader-bound calibration now required.", flush=True)
                return
            waiting = [j for j in planned_jobs(ready) if runnable(j, done, active)
                       and cooldown.get(j["key"], 0) <= time.time() and attempts.get(j["key"], 0) < 3]
            try:
                snapshot = inventory(args.monitor, args.snapshot)
                candidates = [(s, g) for s in snapshot["servers"] for g in s.get("gpus", [])
                              if int(g["memory_total"]) >= 40000 and int(g["memory_used"]) < 128 and int(g["utilization_gpu"]) < 5]
                assigned = {(j["assigned_port"], j["assigned_gpu"]) for _, _, j in active.values()}
                candidates = [(s, g) for s, g in candidates if (int(s["port"]), str(g["index"])) not in assigned]
                # Let source migration take the first newly freed GPU. The
                # launcher's independent UUID lock also resolves races safely.
                source_state = OPS / "source_gpu_watch.json"
                if source_state.exists():
                    candidates = for_pilot(candidates, json.loads(source_state.read_text()))
                for server, gpu in candidates:
                    if not free_slots or not waiting:
                        break
                    job = waiting.pop(0)
                    if not runnable(job, done, active):
                        continue
                    job = dict(job, assigned_port=int(server["port"]), assigned_gpu=str(gpu["index"]))
                    slot = free_slots.pop(0)
                    active[job["key"]] = (pool.submit(execute, job, server, gpu, slot, args), slot, job)
                    print("Started", job["key"], "on", server["name"], "GPU", gpu["index"], flush=True)
                state = dict(pid=os.getpid(), checked_at=time.time(), done=sorted(done), active=list(active),
                             ready_tasks=ready, waiting=[j["key"] for j in waiting], attempts=attempts,
                             requires_attention=[k for k, n in attempts.items() if n >= 3], poll_seconds=args.poll_seconds)
                write_json(statepath, state)
            except Exception:
                print(traceback.format_exc(), flush=True)
            time.sleep(args.poll_seconds)


if __name__ == "__main__":
    main()
