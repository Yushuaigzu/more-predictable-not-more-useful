"""Continuously dispatch ready E2 pilot shards and independent E0 checks on idle lab GPUs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
from typing import NamedTuple
import time
from urllib.request import build_opener, ProxyHandler

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parent
OPS = PROJECT / "operations/idle_pool"
DATA = ROOT / "results/operations"
HOST = socket.gethostname()
PYTHON = str(PROJECT / "environments/client/bin/python")
sys.path.insert(0, str(ROOT))
from idiolects import config
from idiolects.conditions import Condition
from idiolects.schemas import io


class Job(NamedTuple):
    stage: str
    model: str
    task: str = ""
    writer: str = ""
    shard: int | None = None
    queue_name: str = ""

    @property
    def key(self):
        if self.stage == "queued":
            return self.queue_name
        if self.stage == "judge":
            return "E2_judge"
        if self.stage == "serial":
            return f"E0_serial_{self.model}"
        if self.stage == "source":
            return f"E1_musique_source_v2_{self.shard:02d}"
        if self.writer:
            return f"E2_read_{self.task}_{self.model}_from_{self.writer}"
        return f"E2_{self.stage}_{self.task}_{self.model}"


class GpuSlot(NamedTuple):
    index: int
    total_mb: int
    free_mb: int
    util: int
    is_idle: bool
    name: str = ""


class CacheBusyError(RuntimeError):
    """Raised when a job's IDIOLECTS_CACHE path is currently locked by another running job (Rule R1)."""


SHARED_HEADROOM_MB = 2048
SHARED_MAX_UTIL = 60

# Empirically calibrated from E2 vLLM startup logs (operations/server_*.log):
# weights_GiB + ~1.0 GiB PyTorch/activation overhead + ~1.15x 1-seq max_context KV + 2.0 GiB co-tenant headroom.
MODEL_MIN_FREE_MB: dict[str, int] = {
    "J": 18432,   # 13.72G weights + 0.78G/32k KV + overhead + 2G headroom (18.0 GiB)
    "X2": 19968,  # 14.25G weights + 1.75G/32k KV + overhead + 2G headroom (19.5 GiB)
    "X3": 22016,  # 13.51G weights + 4.00G/32k KV + overhead + 2G headroom (21.5 GiB)
    "P1": 22528,  # 17.55G weights + 1.25G/32k KV + overhead + 2G headroom (22.0 GiB)
    "M5": 23552,  # 14.99G weights + 4.00G/32k KV + overhead + 2G headroom (23.0 GiB)
    "M3": 24064,  # 14.97G weights + 4.50G/32k KV + overhead + 2G headroom (23.5 GiB)
    "M1": 24576,  # 15.27G weights + 4.50G/32k KV + overhead + 2G headroom (24.0 GiB)
    "X1": 24576,  # shares M1 weights + 4.50G/32k KV (24.0 GiB)
    "P2": 25088,  # 15.25G weights + 5.00G/32k KV + overhead + 2G headroom (24.5 GiB)
    "M6": 30208,  # 23.31G weights + 2.63G/32k sliding-window KV + overhead + 2G headroom (29.5 GiB)
    "M4": 32768,  # 22.84G weights + 5.00G/32k KV + overhead + 2G headroom (32.0 GiB)
    "S": 35328,   # 27.39G weights + 3.12G/16k KV + overhead + 2G headroom (34.5 GiB)
    "M2": 37376,  # 27.52G weights + 5.00G/32k KV + overhead + 2G headroom (36.5 GiB)
}


def model_min_free_mb(model: str) -> int:
    if model in MODEL_MIN_FREE_MB:
        return MODEL_MIN_FREE_MB[model]
    try:
        info = config.models().get(model) or {}
    except Exception:
        info = {}
    size = info.get("size")
    if size == "large":
        return 36864
    if size == "small":
        return 26624
    return 40000


def shared_memory_utilization(
    free_mb: int,
    total_mb: int,
    requested: float = 0.85,
    headroom_mb: int = SHARED_HEADROOM_MB,
) -> float | None:
    usable_mb = free_mb - headroom_mb
    if usable_mb <= 0 or total_mb <= 0:
        return None
    safe = math.floor((usable_mb / total_mb) * 1000) / 1000.0
    eff = min(requested, safe)
    return eff if eff >= 0.15 else None


QUEUE_NAME_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
RESERVED_QUEUE_PREFIXES = (
    "E0_serial_",
    "E1_musique_source_v2_",
    "E2_write_",
    "E2_bounds_",
    "E2_read_",
    "E2_judge",
    "E2_cap50_",
    "E2_larger_reader_",
    "E2_reader_prompt_",
)


def queue_dir() -> Path:
    return OPS / "queue"


def safe_read(path: Path, default=None):
    try:
        return json.loads(path.read_text()) if path.exists() else default
    except (OSError, ValueError):
        return default


def read_queue_spec(name: str) -> dict | None:
    if not name or not QUEUE_NAME_RE.match(name) or name.startswith(RESERVED_QUEUE_PREFIXES):
        return None
    spec = safe_read(queue_dir() / f"{name}.json", None)
    if not isinstance(spec, dict) or spec.get("enabled", True) is False:
        return None
    if spec.get("name") != name or not spec.get("model") or not isinstance(spec.get("cmd"), list) or not spec["cmd"]:
        return None
    try:
        int(spec.get("priority", 50))
        int(spec.get("min_gpu_mem_mb", 40000))
        if spec.get("min_free_mem_mb") is not None and int(spec["min_free_mem_mb"]) <= 0:
            return None
        if spec.get("max_shared_util") is not None:
            msu = int(spec["max_shared_util"])
            if msu < 5 or msu > 100:
                return None
        if spec.get("allow_shared_gpu") is not None and not isinstance(spec["allow_shared_gpu"], bool):
            return None
        if spec.get("gpu_name_contains") is not None and not isinstance(spec["gpu_name_contains"], str):
            return None
        int(spec.get("max_num_seqs", 8))
        int(spec.get("max_num_batched_tokens", 1024))
        mem_u = float(spec.get("memory_utilization", 0.85))
        if not math.isfinite(mem_u):
            return None
    except (ValueError, TypeError, OverflowError):
        return None
    done_file = spec.get("done_file")
    if done_file is not None and not isinstance(done_file, str):
        return None
    env_map = spec.get("env")
    if env_map is not None and not isinstance(env_map, dict):
        return None
    return spec


def load_queue_specs() -> list[dict]:
    qdir = queue_dir()
    if not qdir.is_dir():
        return []
    specs = []
    for path in sorted(qdir.glob("*.json")):
        if path.name.startswith("."):
            continue
        spec = read_queue_spec(path.stem)
        if spec is not None:
            specs.append(spec)
    specs.sort(key=lambda s: (int(s.get("priority", 50)), s["name"]))
    return specs


def queue_spec_done(spec: dict) -> bool:
    done_file = spec.get("done_file")
    if isinstance(done_file, str) and done_file:
        path = Path(done_file)
        if not path.is_absolute():
            path = ROOT / path
        if not path.is_file():
            return False
        done_key = spec.get("done_key")
        expected_proto = spec.get("done_protocol")
        if done_key or expected_proto is not None:
            data = safe_read(path, None)
            if not isinstance(data, dict):
                return False
            if done_key and not data.get(done_key):
                return False
            if expected_proto is not None and data.get("protocol") != expected_proto:
                return False
        return True
    status = safe_read(OPS / spec["name"] / "status.json", {})
    return isinstance(status, dict) and status.get("state") == "done"


def queue_launch_signature(spec: dict) -> tuple:
    model = spec["model"]
    dtype = spec.get("dtype") or ("half" if model == "S" else "bfloat16")
    return (
        spec.get("reuse_group") or "",
        model,
        dtype,
        int(spec.get("max_num_seqs", 8)),
        int(spec.get("max_num_batched_tokens", 1024)),
        float(spec.get("memory_utilization", 0.85)),
    )


def planned():
    queue = read(DATA / "pilot_queue.json", {})
    done, active = set(queue.get("done", ())), set(queue.get("active", ()))
    models = config.model_group("pilot")
    roster = config.models()
    passed = set()
    for model in models:
        evidence = read(ROOT / "results/E0" / f"model_{model}.json", {})
        if (evidence.get("resolve") and evidence.get("smoke") and evidence.get("determinism", 0) >= .98
                and evidence.get("revision") == roster[model]["revision"]
                and evidence.get("execution_id") == roster[model].get("execution_id")):
            passed.add(model)
    jobs = [Job("serial", m) for m in ("M5", "M6")]
    if (ROOT / "results/E2/alfworld_cap50_plan.json").is_file():
        jobs.append(Job("cap50", "M3", "alfworld"))
    cap = read(ROOT / "results/E2/calibration/alfworld_cap50/measurement.json", {})
    if cap and cap["rate"] < cap["acceptance"][0]:
        jobs.append(Job("larger_reader", "M4", "alfworld"))
    comparison = ROOT / "results/E2/calibration/pilot_alfworld_reader_prompt"
    if (comparison / "plan.json").is_file() and not (comparison / "final.json").is_file():
        jobs.extend(Job("reader_prompt", m, "alfworld") for m in ("M3", "M4", "M1", "M2", "M5", "M6"))
    if all(read(OPS / f"E2_bounds_longmemeval_{m}" / "status.json", {}).get("state") == "done" for m in ("M1", "M3")):
        jobs.append(Job("judge_bounds", "J", "longmemeval"))
    partial_reads = []
    for task in queue.get("ready_tasks", ()):
        if not config.instances_path(task, "dev").is_file():
            continue
        writers = [Job("write", m, task) for m in models]
        available = [j.model for j in writers if j.key in done or read(OPS / j.key / "status.json", {}).get("state") == "done"]
        writers_done = len(available) == len(writers)
        if not writers_done:
            for model in models:
                if model in passed and Job("read", model, task).key not in active | done:
                    partial_reads.extend(Job("read", model, task, w) for w in available)
        for stage in ("write", "bounds", "read"):
            if stage == "read" and not writers_done:
                continue
            for model in models:
                job = Job(stage, model, task)
                if model in passed and job.key not in done and job.key not in active:
                    jobs.append(job)
    pilot = jobs + partial_reads
    if set(queue.get("ready_tasks", ())) == set(config.TASKS) and "E2_judge" not in active | done:
        def all_reads_done(task, model):
            if Job("read", model, task).key in done:
                return True
            return all(read(OPS / Job(stage, model, task).key / "status.json", {}).get("state") == "done"
                       for stage in ("read", "bounds"))
        if all(all_reads_done(task, model) for task in config.TASKS for model in models):
            pilot.insert(0, Job("judge", "J", "longmemeval"))
    queued_jobs = [
        Job("queued", spec["model"], spec.get("task", ""), queue_name=spec["name"])
        for spec in load_queue_specs()
        if not queue_spec_done(spec)
    ]
    area = ROOT / "results/E1/musique_source_v2"
    plan = read(area / "plan.json", {})
    if not plan or (area / "final.json").exists():
        return queued_jobs + pilot
    source = [Job("source","S","musique",shard=i) for i in range(plan["shards"])
              if not read(area / "shards" / f"{i:02d}.json", {}).get("done")]
    running_source = sum(read(OPS / j.key / "status.json", {}).get("state") == "running" for j in source)
    running_pilot = len(active) + sum(read(OPS / j.key / "status.json", {}).get("state") == "running" for j in pilot)
    if not running_source and len(source) < plan["shards"]:
        # On a single available GPU the paired floor check gets a turn after the first source shard.
        floor_check = [j for j in pilot if j.stage == "larger_reader"]
        pilot = [j for j in pilot if j.stage != "larger_reader"]
        return queued_jobs + floor_check + source + pilot
    return queued_jobs + (source + pilot if running_source <= running_pilot else pilot + source)


def read(path, default=None):
    return json.loads(path.read_text()) if path.exists() else default


def write(path, obj):
    temp = path.with_name(f".{path.name}.{os.getpid()}")
    temp.write_text(json.dumps(obj,indent=2) + "\n")
    temp.replace(path)


def command(args, **kwargs):
    return subprocess.check_output(args, cwd=ROOT, text=True, **kwargs)


def available_gpus(
    port,
    min_total_mb: int = 40000,
    min_free_mb: int | None = None,
    allow_shared: bool = True,
    max_shared_util: int = SHARED_MAX_UTIL,
) -> list[GpuSlot]:
    """Return unlocked claimable GPUs, sorted with fully idle GPUs first, then shared GPUs by free VRAM desc."""
    fields = ("index", "uuid", "memory.total", "memory.used", "memory.free", "utilization.gpu", "name")
    try:
        output = command(["nvidia-smi", "--query-gpu=" + ",".join(fields),
                          "--format=csv,noheader,nounits"], timeout=5)
        rows = [line.split(",") for line in output.splitlines()]
    except (OSError, subprocess.SubprocessError):
        snapshot = read(DATA / "gpu_inventory.json", {})
        if not snapshot.get("success") or time.time() - snapshot["checked_at"] >= 30:
            return []
        node = next((s for s in snapshot["inventory"]["servers"] if int(s["port"]) == port), {})
        rows = [
            (
                g["index"],
                g["uuid"],
                g["memory_total"],
                g["memory_used"],
                g.get("memory_free", max(0, int(g["memory_total"]) - int(g["memory_used"]))),
                g["utilization_gpu"],
                g.get("name", ""),
            )
            for g in (node.get("gpus") or ()) if not node.get("error")
        ]
    need_free = min_total_mb if min_free_mb is None else min_free_mb
    slots: list[GpuSlot] = []
    for row in rows:
        try:
            if len(row) >= 7:
                index, uuid, total, used, free_raw, util = row[:6]
                gpu_name = ",".join(row[6:]).strip()
                idx, total_mb, used_mb, free_mb, util_pct = int(index), int(total), int(used), int(free_raw), int(util)
            elif len(row) == 6:
                index, uuid, total, used, free_raw, util = row
                gpu_name = ""
                idx, total_mb, used_mb, free_mb, util_pct = int(index), int(total), int(used), int(free_raw), int(util)
            elif len(row) == 5:
                index, uuid, total, used, util = row
                gpu_name = ""
                idx, total_mb, used_mb, util_pct = int(index), int(total), int(used), int(util)
                free_mb = max(0, total_mb - used_mb)
            else:
                continue
        except (ValueError, TypeError):
            continue
        if total_mb < min_total_mb:
            continue
        is_idle = used_mb < 128 and util_pct < 5
        if not is_idle:
            if not allow_shared or free_mb < need_free or util_pct >= max_shared_util:
                continue
        uuid = uuid.strip()
        with (PROJECT / "operations" / (uuid + ".lock")).open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            slots.append(GpuSlot(idx, total_mb, free_mb, util_pct, is_idle, gpu_name))
    slots.sort(key=lambda s: (0 if s.is_idle else 1, -s.free_mb, s.util, s.index))
    return slots


def idle_gpus_with_mem(port, min_mem_mb: int = 40000) -> list[tuple[int, int]]:
    return [
        (slot.index, slot.total_mb)
        for slot in available_gpus(port, min_total_mb=min_mem_mb, allow_shared=False)
    ]


def idle_on_node(port, min_mem_mb: int = 40000):
    return [idx for idx, _ in idle_gpus_with_mem(port, min_mem_mb=min_mem_mb)]


def enough_ram():
    cgroup=Path("/sys/fs/cgroup")
    limit=(cgroup/"memory.max").read_text().strip()
    if limit=="max":
        return True
    stats=dict(s.split() for s in (cgroup/"memory.stat").read_text().splitlines())
    return int(limit)-int((cgroup/"memory.current").read_text())+int(stats.get("inactive_file",0))>12*1024**3


def owned(rec):
    try:
        args=Path("/proc",str(rec["pid"]),"cmdline").read_bytes().decode().split("\0")
        weight_dir = "M1" if rec["model"] == "X1" else rec["model"]
        return (rec["host"]==HOST and "vllm.entrypoints.openai.api_server" in args
                and Path(args[args.index("--model")+1]).resolve()==PROJECT/"models"/weight_dir
                and args[args.index("--port")+1]==str(rec["port"]) and os.getpgid(rec["pid"])==rec["pid"])
    except (OSError, ValueError, IndexError):
        return False


def completed(job):
    if job.stage == "queued":
        spec = read_queue_spec(job.queue_name)
        return False if spec is None else queue_spec_done(spec)
    if job.stage == "judge":
        from idiolects.protocol import validate_complete
        try:
            return validate_complete("E2") > 0
        except RuntimeError as error:
            if "unscored runs" in str(error) or "outdated or unversioned LME labels" in str(error):
                return False
            raise
    if job.stage == "serial":
        return False
    if job.stage == "source":
        area = ROOT / "results/E1/musique_source_v2"
        cp = read(area / "shards" / f"{job.shard:02d}.json", {})
        return cp.get("done", False) and cp["protocol"] == read(area / "plan.json")["protocol"]
    if job.stage == "cap50":
        return (ROOT / "results/E2/calibration/alfworld_cap50/measurement.json").is_file()
    if job.stage == "reader_prompt":
        from scripts.check_alfworld_prompt import measurement
        area = ROOT / "results/E2/calibration/pilot_alfworld_reader_prompt"
        evidence = read(area / "by_model" / (job.model + ".json"), {})
        return bool(evidence) and evidence == measurement(
            list(io.read(area / "runs.jsonl")), job.model, read(area / "plan.json"))
    dev = config.instances_path(job.task, "dev")
    ids = {r["instance_id"] for r in io.read(dev)}
    if len(ids) != config.task_cfg(job.task)["n_dev"]:
        raise ValueError(f"Incomplete dev split for {job.task}")
    cfg = config.load("experiments")["E2"]
    condition = Condition.make("default", cfg["conditions"]["default"])
    result = ROOT / "results/E2"
    if job.stage == "larger_reader":
        path = result / "calibration/pilot_alfworld_m4_full/runs.jsonl"
        scores = [r for r in io.read(path) if r["task"]=="alfworld" and r["reader"]=="M4"
                  and r["condition"]=="full" and r["writer"] is None and r["success"] in (0,1)]
        return len(scores)==len(ids) and {r["instance_id"] for r in scores}==ids
    if job.stage == "judge_bounds":
        from idiolects.judge import lme_fingerprint
        fingerprint = lme_fingerprint()
        expected = {(i, m, c) for i in ids for m in ("M1", "M3") for c in ("none", "full")}
        scored = [(r["instance_id"], r["reader"], r["condition"]) for r in io.read(result / "runs.jsonl")
                  if r["task"] == job.task and r["writer"] is None and r["reader"] in ("M1", "M3")
                  and r["success"] in (0, 1) and r.get("meta", {}).get("judge") == fingerprint]
        return set(scored) == expected and len(scored) == len(expected)
    if job.stage == "write":
        expected = {(i, b, n) for i in ids for b in cfg["budgets"] for n in range(condition.n_samples)}
        actual = [(r["instance_id"], r["budget"], r["sample"]) for r in io.read(result / "summaries.jsonl")
                  if r["exp"] == "E2" and r["task"] == job.task and r["writer"] == job.model
                  and r["condition"] == condition.summary_condition]
    else:
        if job.stage == "bounds":
            conditions = ("none", "full")
            expected = {(c, i, None, None, 0) for c in conditions for i in ids}
        else:
            conditions = ("default",)
            writers = [job.writer] if job.writer else config.model_group(cfg["writers"])
            expected = {("default", i, m, b, n) for i in ids for m in writers
                        for b in cfg["budgets"] for n in range(condition.n_samples)}
        actual = [(r["condition"], r["instance_id"], r["writer"], r["budget"], r["sample"])
                  for r in io.read(result / "runs.jsonl") if r["exp"] == "E2" and r["task"] == job.task
                  and r["reader"] == job.model and r["condition"] in conditions
                  and (not job.writer or r["writer"] == job.writer)]
    if len(set(actual)) != len(actual) or set(actual) - expected:
        raise ValueError(f"Duplicate or unexpected output in {job.key}")
    return len(actual) == len(expected)


def _sub_paths(text: str) -> str:
    return text.replace("{PROJECT}", str(PROJECT)).replace("{ROOT}", str(ROOT))


def job_cache_path(job: Job, spec: dict | None = None) -> Path | None:
    """Resolve the explicit SQLite cache path used by a job, or None if it uses a per-attempt cache."""
    if job.stage == "queued":
        active_spec = spec if spec is not None else read_queue_spec(job.queue_name)
        if not active_spec:
            return None
        raw = (active_spec.get("env") or {}).get("IDIOLECTS_CACHE")
        if not isinstance(raw, str) or not raw.strip():
            return None
        path = Path(_sub_paths(raw.strip()))
        return (path if path.is_absolute() else (ROOT / path)).resolve()
    if job.stage == "source" and job.shard is not None:
        return (PROJECT / "cache/musique_source_v2" / f"{job.shard:02d}.sqlite").resolve()
    if job.stage == "reader_prompt":
        return (PROJECT / "cache/calibration" / f"alfworld_reader_prompt_{job.model}.sqlite").resolve()
    if job.stage == "cap50":
        return (PROJECT / "cache/calibration/alfworld_cap50.sqlite").resolve()
    return None


def acquire_cache_lock(cache_path: Path | None):
    """Acquire a non-blocking exclusive CephFS lock for an IDIOLECTS_CACHE file (Rule R1)."""
    if cache_path is None:
        return None
    lock_dir = OPS / "cache_locks"
    lock_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(str(cache_path.resolve()).encode("utf-8")).hexdigest()[:24]
    lock = (lock_dir / f"{digest}.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close()
        raise CacheBusyError(f"IDIOLECTS_CACHE in use by another running job: {cache_path}") from None
    return lock


def _host_retry_blocked(state: dict, now: float | None = None) -> bool:
    t = time.time() if now is None else now
    if state.get("retry_after", 0) > t:
        return True
    per_host = state.get("host_retry_after")
    if isinstance(per_host, dict) and float(per_host.get(HOST, 0) or 0) > t:
        return True
    return False


def verify_after_run(job, spec: dict | None = None) -> bool:
    if job.stage == "queued":
        active_spec = spec if spec is not None else read_queue_spec(job.queue_name)
        if active_spec is None or not active_spec.get("done_file"):
            return True
        return queue_spec_done(active_spec)
    return completed(job)


def run_queued_on_endpoint(job, env, log, inherited_locks, spec: dict | None = None):
    active_spec = spec if spec is not None else read_queue_spec(job.queue_name)
    if active_spec is None:
        return
    cmd = []
    for i, part in enumerate(active_spec["cmd"]):
        s = str(part)
        if i == 0 and s == "$PYTHON":
            cmd.append(PYTHON)
        else:
            cmd.append(_sub_paths(s))
    run_env = dict(env)
    for k, v in (active_spec.get("env") or {}).items():
        key = str(k)
        if key == "IDIOLECTS_MODEL_RUNTIME":
            raise ValueError("Queued job env cannot override IDIOLECTS_MODEL_RUNTIME")
        if active_spec.get("raw_gpu") is True and key == "CUDA_VISIBLE_DEVICES":
            raise ValueError("raw_gpu job env cannot override CUDA_VISIBLE_DEVICES")
        run_env[key] = _sub_paths(str(v))
    if "IDIOLECTS_MODEL_RUNTIME" in env:
        run_env["IDIOLECTS_MODEL_RUNTIME"] = env["IDIOLECTS_MODEL_RUNTIME"]
    if active_spec.get("raw_gpu") is True and "CUDA_VISIBLE_DEVICES" in env:
        run_env["CUDA_VISIBLE_DEVICES"] = env["CUDA_VISIBLE_DEVICES"]
    subprocess.run(cmd, cwd=ROOT, env=run_env, stdout=log, stderr=subprocess.STDOUT,
                   check=True, pass_fds=tuple(lock.fileno() for lock in inherited_locks))
    if not verify_after_run(job, spec=active_spec):
        raise RuntimeError(f"Incomplete output for queued job {job.key}")


def _gpu_satisfies(gpu_mem_mb: int | None, need_mb: int) -> bool:
    if gpu_mem_mb is None:
        return need_mb <= 40000
    return gpu_mem_mb >= need_mb


def job_allows_shared(job: Job, spec: dict | None = None) -> bool:
    if job.stage == "queued":
        active_spec = spec if spec is not None else read_queue_spec(job.queue_name)
        if active_spec is None:
            return False
        if active_spec.get("raw_gpu") is True:
            return False
        if active_spec.get("allow_shared_gpu") is not None:
            return bool(active_spec["allow_shared_gpu"])
        return True
    return job.stage != "serial"


def job_min_free_mem_mb(job: Job, spec: dict | None = None) -> int:
    base = model_min_free_mb(job.model)
    if job.stage == "queued":
        active_spec = spec if spec is not None else read_queue_spec(job.queue_name)
        if active_spec is not None:
            if active_spec.get("min_free_mem_mb") is not None:
                return int(active_spec["min_free_mem_mb"])
            min_total = int(active_spec.get("min_gpu_mem_mb", 40000))
            if min_total > 40000:
                return max(base, int(min_total * 0.85))
            if min_total < base:
                return min_total
    return base


def _slot_satisfies_job(
    slot: GpuSlot | None,
    job: Job,
    spec: dict | None = None,
    gpu_mem_mb: int | None = None,
) -> bool:
    need_total = job_min_gpu_mem_mb(job, spec=spec)
    if slot is None:
        return _gpu_satisfies(gpu_mem_mb, need_total)
    if slot.total_mb < need_total:
        return False
    req_name = (spec.get("gpu_name_contains") or "").strip().lower() if spec else ""
    if req_name and req_name not in (slot.name or "").lower():
        return False
    if slot.is_idle:
        return True
    if not job_allows_shared(job, spec=spec):
        return False
    max_util = int(spec["max_shared_util"]) if (spec and spec.get("max_shared_util") is not None) else SHARED_MAX_UTIL
    if slot.util >= max_util:
        return False
    need_free = job_min_free_mem_mb(job, spec=spec)
    if slot.free_mb < need_free:
        return False
    req_mem = float(spec.get("memory_utilization", 0.85)) if spec else 0.85
    return shared_memory_utilization(slot.free_mb, slot.total_mb, requested=req_mem) is not None


def use_warm_queued(first, spec, index, record, runtime, env, first_log, first_claim,
                    gpu_mem_mb: int | None = None, e0_verified: bool = True,
                    gpu_slot: GpuSlot | None = None, cache_lock=None):
    first_locks = [first_claim] + ([cache_lock] if cache_lock is not None else [])
    run_queued_on_endpoint(first, env, first_log, first_locks, spec=spec)
    if cache_lock is not None:
        cache_lock.close()
    first_state = OPS / first.key / "status.json"
    write(first_state, dict(read(first_state), state="done", finished_at=time.time()))
    if not spec.get("reuse_group"):
        return
    sig = queue_launch_signature(spec)
    for other in load_queue_specs():
        if other["name"] == first.queue_name or other.get("raw_gpu") is True or queue_launch_signature(other) != sig:
            continue
        job = Job("queued", other["model"], other.get("task", ""), queue_name=other["name"])
        if not _slot_satisfies_job(gpu_slot, job, spec=other, gpu_mem_mb=gpu_mem_mb):
            continue
        if not e0_verified and other.get("skip_e0_check") is not True:
            continue
        runner = lambda j, e, l, locks, s=other: run_queued_on_endpoint(j, e, l, locks, spec=s)
        if not follow_on(job, first, index, record, runtime, env, first_claim, runner, spec=other):
            break


def run_source_on_endpoint(job, env, log, inherited_locks):
    args = [PYTHON, "-u", "scripts/run_musique_resample.py", "--shard", str(job.shard)]
    cache = PROJECT / "cache/musique_source_v2" / f"{job.shard:02d}.sqlite"
    subprocess.run(args, cwd=ROOT, env=dict(env, IDIOLECTS_CACHE=str(cache)), stdout=log,
                   stderr=subprocess.STDOUT, check=True, pass_fds=tuple(lock.fileno() for lock in inherited_locks))
    if not completed(job):
        raise RuntimeError(f"Incomplete source shard {job.shard}")


def run_writer_on_endpoint(job, env, log, inherited_locks):
    args = [PYTHON, "-u", "-m", "idiolects.run", "--exp", "E2", "--stage", "write",
            "--model", job.model, "--task", job.task, "--condition", "default", "--workers", "8"]
    subprocess.run(args, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                   check=True, pass_fds=tuple(lock.fileno() for lock in inherited_locks))


def follow_on(job, first, index, record, runtime, env, first_claim, execute, spec: dict | None = None):
    """Claim one remaining job for the same verified endpoint. A failed follow-on can retry independently."""
    if completed(job):
        return True
    folder = OPS / job.key
    folder.mkdir(exist_ok=True)
    with (folder / "claim.lock").open("a") as claim:
        try:
            fcntl.flock(claim, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        status = folder / "status.json"
        state = read(status, {})
        if (completed(job) or state.get("state") in ("running", "gate_failed", "needs_review")
                or _host_retry_blocked(state) or HOST in state.get("failed_hosts", [])):
            return True
        try:
            cache_lock = acquire_cache_lock(job_cache_path(job, spec))
        except CacheBusyError:
            return True
        try:
            attempt = state.get("attempt", 0) + 1
            workdir = folder / f"attempt_{attempt}"
            workdir.mkdir(exist_ok=True)
            write(workdir / "deployment.json", record)
            write(workdir / "runtime.json", runtime)
            state.pop("error", None)
            state.update(state="running", stage=job.stage, model=job.model, task=job.task, host=HOST, gpu=index,
                         pid=os.getpid(), attempt=attempt, started_at=time.time(), reused_endpoint_from=first.key)
            write(status, state)
            try:
                locks = [first_claim, claim] + ([cache_lock] if cache_lock is not None else [])
                with (workdir / "run.log").open("a") as log:
                    execute(job, env, log, locks)
                if not verify_after_run(job, spec=spec):
                    raise RuntimeError(f"Incomplete output for {job.key}")
            except Exception as error:
                write(status, dict(state, state="waiting", error=str(error), retry_after=time.time()+45,
                                   finished_at=time.time()))
                return False
            state.pop("host_retry_after", None)
            write(status, dict(state, state="done", finished_at=time.time()))
            return True
        finally:
            if cache_lock is not None:
                cache_lock.close()


def use_warm_source(first, index, record, runtime, env, first_log, first_claim):
    """Keep a verified Phi-4 endpoint busy while other nodes can claim different shards."""
    run_source_on_endpoint(first, env, first_log, [first_claim])
    first_state = OPS / first.key / "status.json"
    write(first_state, dict(read(first_state), state="done", finished_at=time.time()))
    plan = read(ROOT / "results/E1/musique_source_v2/plan.json")
    for i in range(plan["shards"]):
        job = Job("source", "S", "musique", shard=i)
        if i != first.shard and not follow_on(job, first, index, record, runtime, env, first_claim, run_source_on_endpoint):
            break


def work_raw_gpu(job, spec, index, workdir, claim, cache_lock=None):
    """Run a queued command directly on a locked idle GPU without launching vLLM."""
    row_text = command([
        "nvidia-smi", "-i", str(index),
        "--query-gpu=index,uuid,memory.used,utilization.gpu",
        "--format=csv,noheader,nounits",
    ], timeout=5).strip()
    parts = [p.strip() for p in row_text.split(",")]
    uuid, used, util = parts[1], int(parts[2]), int(parts[3])
    with (PROJECT / "operations" / (uuid + ".lock")).open("a") as gpu_lock:
        fcntl.flock(gpu_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        procs = command(["nvidia-smi", "-i", str(index), "--query-compute-apps=pid", "--format=csv,noheader,nounits"], timeout=5).strip()
        if used >= 128 or util >= 5 or procs:
            raise RuntimeError(f"GPU {index} is occupied; refusing to launch raw_gpu job")
        env = dict(
            os.environ,
            CUDA_VISIBLE_DEVICES=str(index),
            IDLE_POOL_GPU_INDEX=str(index),
            IDLE_POOL_GPU_UUID=uuid,
            TOKENIZERS_PARALLELISM="false",
        )
        locks = [claim, gpu_lock] + ([cache_lock] if cache_lock is not None else [])
        with (workdir / "run.log").open("a") as log:
            run_queued_on_endpoint(job, env, log, locks, spec=spec)
    return {"state": "done", "agreement": None}


OOM_OR_OCCUPIED_TOKENS = (
    "less than desired gpu memory utilization",
    "free memory on device",
    "cuda out of memory",
    "outofmemoryerror",
    "no available memory for the cache blocks",
    "larger than the available kv cache memory",
    "not enough memory",
    "cuda error",
    "occupied",
)


def _is_oom_or_occupied_log(text: str) -> bool:
    low = text.lower()
    return any(tok in low for tok in OOM_OR_OCCUPIED_TOKENS)


def _effective_slot_from_record(rec: dict, index: int, fallback: GpuSlot | None) -> GpuSlot | None:
    """Build the post-launch GpuSlot from launch_server.py's locked nvidia-smi measurement."""
    hw_list = rec.get("hardware") or []
    hw = hw_list[0] if isinstance(hw_list, list) and hw_list and isinstance(hw_list[0], dict) else {}
    try:
        total_mb = int(hw["memory_total"])
        used_mb = int(hw.get("memory_used", 0))
        free_mb = int(hw["memory_free"]) if "memory_free" in hw else max(0, total_mb - used_mb)
        util = int(hw.get("utilization", 0))
    except (KeyError, ValueError, TypeError):
        if rec.get("shared_gpu") is True and fallback is not None and fallback.is_idle:
            return GpuSlot(fallback.index, fallback.total_mb, fallback.free_mb, fallback.util, False)
        return fallback
    is_idle = not bool(rec.get("shared_gpu")) and used_mb < 128 and util < 5
    gname = str(hw.get("name") or (fallback.name if fallback else ""))
    return GpuSlot(index, total_mb, free_mb, util, is_idle, gname)


def work(job, index, workdir, claim, gpu_mem_mb: int | None = None,
         gpu_slot: GpuSlot | None = None, cache_lock=None, spec: dict | None = None):
    model = job.model
    if job.stage == "queued" and spec is None:
        spec = read_queue_spec(job.queue_name)
    if job.stage == "queued" and spec is None:
        return {"state": "waiting", "retry_after": time.time() + 15, "detail": "Queue spec transiently unavailable or disabled"}
    if completed(job):
        return {"state": "done", "detail": "Verified complete in outputs"}
    if spec and spec.get("raw_gpu") is True:
        return work_raw_gpu(job, spec, index, workdir, claim, cache_lock=cache_lock)
    weight_dir = "M1" if model == "X1" else model
    manifest = PROJECT/f"models/{weight_dir}/VERIFIED.json"
    model_id=read(manifest)["hf_id"]
    registered = sorted(p.stem for p in OPS.glob("worker-*.json"))
    port = 18820 + 8 * registered.index(f"worker-{HOST}") + index
    dtype = (spec.get("dtype") if spec else None) or ("half" if (job.stage == "source" or model == "S") else "bfloat16")
    mem_util = str(spec.get("memory_utilization", 0.85)) if spec else "0.85"
    max_seqs = str(spec.get("max_num_seqs", 8)) if spec else ("1" if job.stage == "serial" else "8")
    max_batched = str(spec.get("max_num_batched_tokens", 1024)) if spec else "1024"
    allow_shared = job_allows_shared(job, spec=spec)
    launch=[str(PROJECT/"runtime/bin/python"),"scripts/launch_server.py",model,"--project",str(PROJECT),
            "--roster",str(ROOT/"configs/models.yaml"),"--gpus",str(index),"--port",str(port),
            "--dtype",dtype,"--memory",mem_util,
            "--max-num-seqs",max_seqs,"--max-num-batched-tokens",max_batched]
    if allow_shared:
        max_util = int(spec["max_shared_util"]) if (spec and spec.get("max_shared_util") is not None) else SHARED_MAX_UTIL
        launch += [
            "--allow-shared",
            "--min-free-mb", str(job_min_free_mem_mb(job, spec=spec)),
            "--max-shared-util", str(max_util),
            "--shared-headroom-mb", str(SHARED_HEADROOM_MB),
        ]
    rec=json.loads(command(launch,stderr=subprocess.STDOUT))
    write(workdir/"deployment.json",rec)
    effective_slot = _effective_slot_from_record(rec, index, gpu_slot)
    try:
        client=build_opener(ProxyHandler({}))
        deadline=time.monotonic()+1200
        while time.monotonic()<deadline:
            if not owned(rec):
                log = Path(rec["log"])
                with log.open("rb") as stream:
                    stream.seek(max(0, log.stat().st_size-12000))
                    tail = stream.read().decode(errors="replace")
                if _is_oom_or_occupied_log(tail):
                    raise RuntimeError("GPU OOM or occupied during model startup; retrying")
                raise RuntimeError("Model server exited during startup; see " + str(log))
            try:
                with client.open(f"http://127.0.0.1:{port}/v1/models",timeout=3) as resp:
                    if model_id in {m["id"] for m in json.load(resp)["data"]}:
                        break
            except OSError:
                pass
            time.sleep(5)
        else:
            raise RuntimeError("Model startup timed out")
        runtime=read(PROJECT/"operations/server-runtime.json")
        runtime[model]["base_url"]=f"http://127.0.0.1:{port}/v1"
        if job.stage == "serial" and not runtime[model]["execution_id"].endswith("_maxseq1"):
            runtime[model]["execution_id"] += "_maxseq1"
        override=workdir/"runtime.json"
        write(override,runtime)
        testdir=workdir/"checks"
        env=dict(os.environ,IDIOLECTS_MODEL_RUNTIME=str(override),IDIOLECTS_CACHE=str(workdir/"calls.sqlite"))
        base_locks = [claim] + ([cache_lock] if cache_lock is not None else [])
        base_fds = tuple(lk.fileno() for lk in base_locks)
        with (workdir/"run.log").open("a") as log:
            base=[PYTHON,"-u","-m","idiolects.run"]
            rate = None
            skip_e0 = bool(spec and spec.get("skip_e0_check") is True)
            if not skip_e0:
                test=subprocess.run(base+["--exp","E0","--stage","pre","--model",model],cwd=ROOT,
                                    env=dict(env,IDIOLECTS_RESULTS=str(testdir)),stdout=log,stderr=subprocess.STDOUT,
                                    pass_fds=base_fds)
                evidence=read(testdir/f"E0/model_{model}.json",{})
                rate=evidence.get("determinism")
                if test.returncode:
                    if rate is not None and rate<.98:
                        return {"state":"gate_failed","agreement":rate}
                    slog = Path(rec["log"])
                    rlog = workdir / "run.log"
                    combined_tail = ""
                    if slog.exists():
                        combined_tail += slog.read_text(errors="replace")[-8000:]
                    if rlog.exists():
                        combined_tail += "\n" + rlog.read_text(errors="replace")[-4000:]
                    if _is_oom_or_occupied_log(combined_tail):
                        raise RuntimeError("GPU OOM or occupied during deployment check; retrying")
                    raise RuntimeError("Deployment check failed; see run.log")
                if model in config.model_group("matrix") and (rate is None or rate < .98):
                    raise RuntimeError("Determinism check missing")
            if job.stage == "queued":
                use_warm_queued(job, spec, index, rec, runtime, env, log, claim,
                                gpu_mem_mb=gpu_mem_mb, e0_verified=not skip_e0,
                                gpu_slot=effective_slot, cache_lock=cache_lock)
            elif job.stage == "source":
                use_warm_source(job, index, rec, runtime, env, log, claim)
            elif job.stage == "reader_prompt":
                args = [PYTHON, "-u", "scripts/check_alfworld_prompt.py", "--model", model]
                cache = PROJECT / "cache/calibration" / f"alfworld_reader_prompt_{model}.sqlite"
                subprocess.run(args, cwd=ROOT, env=dict(env, IDIOLECTS_CACHE=str(cache)),
                               stdout=log, stderr=subprocess.STDOUT, check=True, pass_fds=base_fds)
                pilot_queue = read(DATA / "pilot_queue.json", {})
                writer = Job("write", model, "musique")
                if (model in config.model_group("pilot") and "musique" in pilot_queue.get("ready_tasks", ())
                        and writer.key not in set(pilot_queue.get("active", ())) | set(pilot_queue.get("done", ()))):
                    follow_on(writer, job, index, rec, runtime, env, claim, run_writer_on_endpoint)
            elif job.stage == "larger_reader":
                args = base + ["--exp","pilot_alfworld_m4_full","--stage","read","--workers","4"]
                subprocess.run(args, cwd=ROOT, env=dict(env, IDIOLECTS_RESULTS=str(ROOT/"results/E2/calibration")),
                               stdout=log, stderr=subprocess.STDOUT, check=True, pass_fds=base_fds)
            elif job.stage == "cap50":
                calibration = ROOT / "results/E2/calibration/alfworld_cap50"
                cmd = [PYTHON, "-u", "scripts/check_alfworld_cap.py"]
                subprocess.run(cmd, cwd=ROOT, env=dict(env, IDIOLECTS_RESULTS=str(calibration),
                               IDIOLECTS_CACHE=str(PROJECT / "cache/calibration/alfworld_cap50.sqlite")),
                               stdout=log, stderr=subprocess.STDOUT, check=True, pass_fds=base_fds)
            elif job.stage in ("judge_bounds", "judge"):
                subprocess.run(base + ["--exp","E2","--stage","judge","--workers","8"], cwd=ROOT, env=env,
                               stdout=log, stderr=subprocess.STDOUT, check=True, pass_fds=base_fds)
            elif job.stage == "write":
                run_writer_on_endpoint(job, env, log, base_locks)
            elif job.stage != "serial":
                conditions = ("none", "full") if job.stage == "bounds" else ("default",)
                for condition in conditions:
                    args = base + ["--exp", "E2", "--stage", "read", "--model", model, "--task", job.task,
                                   "--condition", condition, "--defer-judge", "--workers", "8"]
                    if job.writer:
                        args.extend(["--writer", job.writer])
                    subprocess.run(args, cwd=ROOT, env=env, check=True, stdout=log, stderr=subprocess.STDOUT,
                                   pass_fds=base_fds)
            if job.stage != "serial" and not verify_after_run(job, spec=spec):
                raise RuntimeError(f"Incomplete output for {job.key}")
            return {"state": "done", "agreement": rate}
    finally:
        if owned(rec):
            os.killpg(rec["pid"],signal.SIGTERM)


def recover(job, state):
    folder = OPS / job.key
    # A surviving E0 or E2 subprocess holds this same lock until it exits.
    with (folder / "claim.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        latest = read(folder / "status.json", {})
        if latest != state or latest.get("host") != HOST:
            return
        attempt = folder / f"attempt_{latest.get('attempt', 0)}"
        rec = read(attempt / "deployment.json", {})
        if rec and owned(rec):
            os.killpg(rec["pid"], signal.SIGTERM)
        latest.update(state="waiting", detail="Prior worker exited; resuming saved output", retry_after=0)
        write(folder / "status.json", latest)


def job_min_gpu_mem_mb(job: Job, spec: dict | None = None) -> int:
    if job.stage == "queued":
        active_spec = spec if spec is not None else read_queue_spec(job.queue_name)
        if active_spec:
            return int(active_spec.get("min_gpu_mem_mb", 40000))
    return 40000


def is_finished_state(job: Job, state: dict) -> bool:
    if state.get("state") != "done":
        return False
    if job.stage == "queued":
        return completed(job)
    return True


def claim_one(index, jobs, gpu_mem_mb: int | None = None, gpu_slot: GpuSlot | None = None):
    if not enough_ram():
        return
    for job in jobs:
        spec = read_queue_spec(job.queue_name) if job.stage == "queued" else None
        if not _slot_satisfies_job(gpu_slot, job, spec=spec, gpu_mem_mb=gpu_mem_mb):
            continue
        key = job.key
        folder = OPS / key
        folder.mkdir(exist_ok=True)
        with (folder / "claim.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            state = read(folder / "status.json", {})
            if is_finished_state(job, state) or state.get("state") in ("gate_failed", "needs_review", "running"):
                continue
            if _host_retry_blocked(state) or HOST in state.get("failed_hosts", []):
                continue
            try:
                cache_lock = acquire_cache_lock(job_cache_path(job, spec=spec))
            except CacheBusyError:
                continue
            try:
                attempt = state.get("attempt", 0) + 1
                workdir = folder / f"attempt_{attempt}"
                workdir.mkdir(exist_ok=True)
                state.update(
                    state="running", host=HOST, gpu=index, pid=os.getpid(), model=job.model, task=job.task,
                    stage=job.stage, attempt=attempt, started_at=time.time(),
                    shared_gpu=bool(gpu_slot is not None and not gpu_slot.is_idle),
                )
                write(folder / "status.json", state)
                try:
                    if gpu_slot is None and cache_lock is None:
                        result = work(job, index, workdir, lock, gpu_mem_mb=gpu_mem_mb)
                    else:
                        try:
                            result = work(
                                job, index, workdir, lock, gpu_mem_mb=gpu_mem_mb,
                                gpu_slot=gpu_slot, cache_lock=cache_lock, spec=spec,
                            )
                        except TypeError as te:
                            if "unexpected keyword argument" in str(te) and "spec" in str(te):
                                result = work(
                                    job, index, workdir, lock, gpu_mem_mb=gpu_mem_mb,
                                    gpu_slot=gpu_slot, cache_lock=cache_lock,
                                )
                            else:
                                raise
                except Exception as exc:
                    message = str(getattr(exc, "output", None) or exc)[-1200:]
                    msg_low = message.lower()
                    transient = any(
                        tok in msg_low
                        for tok in (
                            "occupied",
                            "oom",
                            "out of memory",
                            "less than desired gpu memory",
                            "no available memory for the cache blocks",
                            "free memory on device",
                            "resource temporarily unavailable",
                            "address already in use",
                        )
                    )
                    failures = list(state.get("failed_hosts", []))
                    host_retry = dict(state.get("host_retry_after") or {})
                    if not transient:
                        failures = failures + [HOST]
                        retry_at = time.time() + 45
                    else:
                        host_retry[HOST] = time.time() + 180
                        retry_at = time.time() + 15
                    result = dict(
                        state="needs_review" if len(failures) >= 3 else "waiting",
                        failed_hosts=failures,
                        host_retry_after=host_retry,
                        retry_after=retry_at,
                        error=message,
                    )
                if result.get("state") == "done":
                    state.pop("host_retry_after", None)
                state.update(result, finished_at=time.time())
                write(folder / "status.json", state)
                return
            finally:
                if cache_lock is not None:
                    cache_lock.close()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--node-port",type=int,required=True)
    args=parser.parse_args()
    OPS.mkdir(exist_ok=True)
    lock=(OPS/f"worker-{HOST}.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
    started = time.time()
    loaded_revision = Path(__file__).stat().st_mtime_ns
    heartbeat = OPS / f"worker-{HOST}.json"
    last_report = 0
    pending = {}
    queued = []
    next_plan = 0
    with ThreadPoolExecutor(8) as pool:
        while True:
            for idx, future in list(pending.items()):
                if future.done():
                    future.result()
                    del pending[idx]
            if Path(__file__).stat().st_mtime_ns != loaded_revision:
                if not pending:
                    return
                time.sleep(5)
                continue
            if time.monotonic() >= next_plan:
                queued = []
                for job in planned():
                    state = read(OPS / job.key / "status.json", {})
                    if state.get("state") == "running" and state.get("host") == HOST:
                        recover(job, state)
                    elif (not is_finished_state(job, state)
                          and state.get("state") not in ("gate_failed", "needs_review", "running")
                          and not _host_retry_blocked(state) and HOST not in state.get("failed_hosts", [])):
                        queued.append(job)
                next_plan = time.monotonic() + 5
            # A shared inventory can lag a release by several seconds. Check this host's
            # driver between queue refreshes; the launcher checks occupancy again.
            if queued:
                min_total = min(job_min_gpu_mem_mb(j) for j in queued)
                shared_jobs = [j for j in queued if job_allows_shared(j)]
                min_free = min((job_min_free_mem_mb(j) for j in shared_jobs), default=min_total)
                max_util = max(
                    (
                        int(s["max_shared_util"])
                        for j in shared_jobs
                        if j.stage == "queued"
                        for s in (read_queue_spec(j.queue_name),)
                        if s and s.get("max_shared_util") is not None
                    ),
                    default=SHARED_MAX_UTIL,
                )
                slots = available_gpus(
                    args.node_port,
                    min_total_mb=min_total,
                    min_free_mb=min_free,
                    allow_shared=bool(shared_jobs),
                    max_shared_util=max_util,
                )
            else:
                slots = []
            idle = [s.index for s in slots if s.is_idle]
            shared = [{"index": s.index, "free_mb": s.free_mb, "total_mb": s.total_mb, "util": s.util}
                      for s in slots if not s.is_idle]
            unclaimed_idle = [s for s in slots if s.is_idle and s.index not in pending]
            unclaimed_shared = [s for s in slots if not s.is_idle and s.index not in pending]
            # Submit fully idle GPUs first; only defer shared GPUs by one tick if an idle GPU
            # can actually satisfy at least one queued job (prevents idle-blocked starvation).
            idle_has_match = any(
                _slot_satisfies_job(s, j)
                for s in unclaimed_idle
                for j in queued
            )
            to_submit = unclaimed_idle if (unclaimed_idle and idle_has_match) else (unclaimed_idle + unclaimed_shared)
            for slot in to_submit:
                pending[slot.index] = pool.submit(claim_one, slot.index, queued, slot.total_mb, slot)
            if time.time() - last_report >= 30:
                last_report = time.time()
                write(heartbeat, dict(host=HOST, port=args.node_port, pid=os.getpid(), started_at=started,
                      checked_at=last_report, idle_gpus=idle, shared_gpus=shared,
                      pending_jobs=[j.key for j in queued],
                      claimed_gpus=sorted(pending), poll_seconds=1 if queued else 5))
            time.sleep(1 if queued else 5)


if __name__=="__main__":
    main()
