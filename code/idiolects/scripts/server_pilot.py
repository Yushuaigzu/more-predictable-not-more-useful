"""Run pilot jobs and the inventory monitor on the GPU server using its own endpoints."""
import fcntl
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

from gpu_monitor import direct_get, inventory, write_json
from idle_pool import Job as PoolJob, OPS as POOL, completed
from run_pilot_queue import OPS, ROOT, planned_jobs, ready_tasks, runnable
from idiolects import config

PROJECT = ROOT.parent
HOST = socket.gethostname()
RUNTIME = Path(os.environ["IDIOLECTS_MODEL_RUNTIME"])
STATUS = OPS / "pilot_queue.json"
OWNED = PROJECT / "operations" / "pilot_deployments"
OWNED.mkdir(exist_ok=True)


def read(path):
    return json.loads(path.read_text())


def owns(record):
    if not record or record["host"] != HOST:
        return False
    args_path = Path("/proc") / str(record["pid"]) / "cmdline"
    try:
        args = args_path.read_bytes().decode().split("\0")
        return ("vllm.entrypoints.openai.api_server" in args and
                Path(args[args.index("--model") + 1]).resolve() == (PROJECT / "models" / record["model"]).resolve() and
                args[args.index("--port") + 1] == str(record["port"]) and
                os.getpgid(record["pid"]) == record["pid"])
    except (OSError, ValueError, IndexError):
        return False


def stop(record):
    if owns(record):
        os.killpg(record["pid"], signal.SIGTERM)


def adopt():
    records = {}
    for f in [*OPS.glob("pilot_jobs/E2_write_longmemeval_*/deployment.json"), *OWNED.glob("*.json")]:
        r = read(f)
        if owns(r):
            records[r["model"]] = r
    return records


def idle_devices():
    command = ["nvidia-smi", "--query-gpu=index,memory.total,memory.used,utilization.gpu", "--format=csv,noheader,nounits"]
    output = subprocess.check_output(command, text=True, timeout=15)
    rows = [[int(v.strip()) for v in s.split(",")] for s in output.splitlines()]
    return [index for index, total, used, utilization in rows if total >= 40000 and used < 128 and utilization < 5]


def deploy(model, gpu):
    port = 18300 + gpu
    args = [str(PROJECT / "runtime/bin/python"), "scripts/launch_server.py", model, "--project", str(PROJECT),
            "--roster", str(ROOT / "configs/models.yaml"), "--gpus", str(gpu), "--port", str(port),
            "--dtype", "bfloat16", "--memory", "0.85", "--max-num-seqs", "8", "--max-num-batched-tokens", "1024"]
    record = json.loads(subprocess.check_output(args, cwd=ROOT, text=True))
    write_json(OWNED / (model + ".json"), record)
    return record


def start(job, record):
    work = OPS / "pilot_jobs" / job["key"]
    work.mkdir(parents=True, exist_ok=True)
    runtime = read(RUNTIME)
    runtime[job["model"]]["base_url"] = f"http://127.0.0.1:{record['port']}/v1"
    override = work / "server_runtime.json"
    write_json(override, runtime)
    args = [sys.executable, "-u", "-m", "idiolects.run", "--exp", job["exp"], "--stage", job["stage"]]
    if job.get("task"):
        args += ["--task", job["task"]]
    if job["stage"] != "judge":
        args += ["--model", job["model"]]
    if job["exp"] != "E0":
        args += ["--workers", "8", "--defer-judge"]
    command = args
    # Existing endpoints already passed their deployment check. Verify each new
    # deployment against the same E0 checks before sending pilot traffic.
    if job["exp"] != "E0" and (OWNED / (job["model"] + ".json")).exists():
        pre = [sys.executable, "-u", "-m", "idiolects.run", "--exp", "E0", "--stage", "pre", "--model", job["model"]]
        command = [sys.executable, "-c",
                   "import json,subprocess,sys; "
                   "subprocess.run(json.loads(sys.argv[1]),check=True); "
                   "sys.exit(subprocess.call(json.loads(sys.argv[2])))",
                   json.dumps(pre), json.dumps(args)]
    with (work / "server_run.log").open("a") as log:
        return subprocess.Popen(command, cwd=ROOT, env=dict(os.environ, IDIOLECTS_MODEL_RUNTIME=str(override)),
                                stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)


def prior_workers_alive(previous):
    if previous.get("host") != HOST:
        return False
    for pid in previous.get("workers", {}).values():
        proc = Path("/proc") / str(pid)
        try:
            if proc.joinpath("cwd").resolve() == ROOT and b"idiolects.run" in proc.joinpath("cmdline").read_bytes():
                return True
        except OSError:
            continue
    return False


def reconcile(jobs, done, blocked, active):
    """Recover finished jobs from independently verified model or shard records."""
    roster = config.models()
    matrix = set(config.model_group("matrix"))
    for job in jobs:
        key, model = job["key"], job["model"]
        if key in active:
            continue
        if job["exp"] == "E0":
            path = ROOT / "results/E0" / f"model_{model}.json"
            if not path.exists():
                done.discard(key)
                continue
            evidence = read(path)
            if not (evidence.get("resolve") and evidence.get("smoke")
                    and evidence.get("revision") == roster[model]["revision"]
                    and evidence.get("execution_id") == roster[model].get("execution_id")):
                done.discard(key)
                continue
            if model in matrix and evidence.get("determinism", 0) < .98:
                done.discard(key)
                blocked[key] = f"Decoding determinism {evidence.get('determinism', 0):.1%}, required 98%"
                continue
        elif job["stage"] in ("write", "read"):
            if key in done and key not in blocked:
                continue
            stages = ("write",) if job["stage"] == "write" else ("bounds", "read")
            shards = [PoolJob(stage, model, job["task"]) for stage in stages]
            if not all((POOL / shard.key / "status.json").exists()
                       and read(POOL / shard.key / "status.json").get("state") == "done"
                       for shard in shards):
                continue
            if not all(completed(shard) for shard in shards):
                continue
        elif job["stage"] == "judge":
            shard = PoolJob("judge", "J", "longmemeval")
            path = POOL / shard.key / "status.json"
            if not path.exists() or read(path).get("state") != "done" or not completed(shard):
                continue
        else:
            continue
        done.add(key)
        blocked.pop(key, None)


def run():
    lock = (OPS / "pilot_queue.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    previous = read(STATUS)
    while prior_workers_alive(previous):
        time.sleep(5)
    done = set(previous.get("done", []))
    blocked = dict(previous.get("blocked", {}))
    for model in config.model_group("matrix"):
        f = config.RESULTS / "E0" / f"model_{model}.json"
        if f.exists() and (rate := read(f).get("determinism", 1)) < .98:
            blocked["E0_" + model] = f"Decoding determinism {rate:.1%}, required 98%"
    active, records, pending_since = {}, adopt(), {}
    next_inventory = 0
    while True:
        now = time.time()
        if now >= next_inventory:
            try:
                write_json(OPS / "gpu_inventory.json", dict(success=True, checked_at=now, inventory=inventory()))
            except Exception as exc:
                write_json(OPS / "gpu_inventory.json", dict(success=False, checked_at=now, error=str(exc)))
            next_inventory = now + 5
        for key, (child, job) in list(active.items()):
            code = child.poll()
            if code is None:
                continue
            if code == 0:
                done.add(key)
            else:
                blocked[key] = f"Exit {code}. See pilot_jobs/{key}/server_run.log"
            print(key, "exit", code, flush=True)
            del active[key]
        ready = ready_tasks()
        jobs = planned_jobs(ready)
        reconcile(jobs, done, blocked, active)
        waiting = [j for j in jobs if j["key"] not in blocked and runnable(j, done, active)]
        busy = {j["model"] for _, j in active.values()}
        wanted = {j["model"] for j in waiting} | busy
        for model, rec in list(records.items()):
            if model not in wanted:
                stop(rec)
                del records[model]
        for job in waiting:
            model = job["model"]
            if model in busy:
                continue
            rec = records.get(model)
            if rec is None:
                free = idle_devices()
                if not free:
                    continue
                try:
                    rec = records[model] = deploy(model, free[0])
                    pending_since[model] = now
                except Exception as exc:
                    print("Deployment deferred", model, str(exc), flush=True)
                    continue
            if not owns(rec):
                blocked[job["key"]] = "Model server exited. Inspect the deployment log"
                del records[model]
                continue
            try:
                models = direct_get(f"http://127.0.0.1:{rec['port']}/v1/models", timeout=2).json()["data"]
                if config.models()[model]["hf_id"] not in {m["id"] for m in models}:
                    raise ValueError("unexpected served model")
            except Exception as exc:
                started = pending_since.setdefault(model, now)
                if now-started > 1200:
                    blocked[job["key"]] = f"Endpoint unavailable: {exc}"
                continue
            active[job["key"]] = (start(job, rec), job)
            busy.add(model)
            print("Started", job["key"], "on", HOST, flush=True)
        state = dict(pid=os.getpid(), host=HOST, checked_at=time.time(), done=sorted(done), blocked=blocked,
                     active=list(active), workers={k:p.pid for k,(p,_) in active.items()}, ready_tasks=ready)
        if "E2_judge" in done and not active:
            subprocess.run([sys.executable, "-m", "idiolects.run", "--exp", "E2", "--stage", "score"], check=True)
            write_json(STATUS, dict(state, needs_calibration=True))
            break
        write_json(STATUS, state)
        write_json(OPS / "monitor_service.json", dict(host=HOST, pid=os.getpid(), checked_at=time.time(),
                   pilot_queue_pid=os.getpid(), requires_attention=sorted(blocked), execution="server"))
        time.sleep(5)


if __name__ == "__main__":
    run()
