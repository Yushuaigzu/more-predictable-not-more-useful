"""Server-only preflight. Never writes A1_scores_* or the frozen E12 files."""
import argparse
import datetime as dt
import json
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import time
import unittest
import urllib.error
import urllib.request

from idiolects import config
from scoring_log import server_log
from scoring_common import check_stage0
from .checks import e12_samples, samples, compare_e12, compare_questions
from .scorer import MODELS, ROOT, CODE, PLAN_HASH, WORKERS, checked_snapshot, jobs, live, require, run


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def save(path, obj):
    with path.open("x") as out:
        json.dump(obj, out, allow_nan=False)
        out.write("\n")


def wait_ready(child, deployment, port):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    deadline = time.monotonic() + 1200
    while time.monotonic() < deadline:
        require(child.poll() is None, "Owned server exited during startup, see server.log")
        if deployment.is_file():
            try:
                with opener.open(f"http://localhost:{port}/health", timeout=3) as response:
                    if response.status == 200 and child.poll() is None:
                        return
            except (urllib.error.URLError, TimeoutError, ConnectionError):
                pass
        time.sleep(2)
    raise TimeoutError("vLLM readiness timeout")


def check_model(args, reader, work, folder):
    refs = e12_samples(config.RESULTS, reader)
    checks, timing = samples(work)
    checked_snapshot(reader)
    port = config.models()[reader]["port"]
    records = folder / "deployment"
    cmd = [os.path.relpath(args.serving_python, CODE), "-B", "scripts/launch_server.py", reader,
           "--project", "../..", "--record-dir", os.path.relpath(records, CODE),
           "--roster", "configs/models.yaml", "--foreground", "--gpus", str(args.gpu),
           "--port", str(port), "--dtype", "bfloat16", "--max-num-seqs", str(WORKERS[reader])]
    info = dict(start=now(), reader=reader, plan_sha256=PLAN_HASH, passed=False,
                repeat_check="No generated answers used")
    child = logger = None
    try:
        child = subprocess.Popen(cmd, cwd=CODE, start_new_session=True,
                                 stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        logger = server_log(child, folder / "server.log")
        deploy_file = records / "deployment.json"
        info.update(job=os.environ.get("SCORING_JOB"), server_pid=child.pid)
        if reader == args.start_at:
            # Stage 0 already passed. Repeat the same CPU checks while the locked
            # server initializes. No request goes out until both have succeeded.
            require_offline_pass()
        wait_ready(child, deploy_file, port)
        info["deployment"] = json.loads(deploy_file.read_bytes())
        client, tok = live(reader)
        # Gate 1: mean absolute difference across five E12 NLLs strictly below
        # 0.01 nats/token. Gate 2: matching token IDs for all 20 R notes and
        # mean absolute change in per-note mean logprob below 0.01 nats/token.
        e12 = compare_e12(client, tok, reader, refs)
        info["e12_mae"] = e12["mean_absolute_difference"]
        save(folder / "e12.json", e12)
        require(e12["passed"], "E12 MAE >= 0.01, stopping before further checks")
        changed = compare_questions(client, tok, reader, checks)
        info.update(matching_ids=changed["matching_ids"], identical=changed["exact"],
                    question_mae=changed["mean_absolute_difference"],
                    largest_token_difference=changed["max_abs_logprob_difference"])
        save(folder / "questions.json", changed)
        require(changed["passed"], "R question invariance failed, stopping before timing")
        start = time.monotonic()
        added = run(client, tok, reader, timing, folder / "timing.jsonl")
        elapsed = time.monotonic() - start
        require(added == 500 and child.poll() is None, "Incomplete timing")
        info.update(passed=True, timed=added, seconds=elapsed, full_reader_seconds=elapsed*len(work)/500)
        return info
    finally:
        # Only the process group created above, never a process found by name or port.
        if child is not None and child.poll() is None:
            os.killpg(child.pid, signal.SIGTERM)
            try:
                child.wait(timeout=120)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait(timeout=30)
        if logger is not None:
            logger.join(timeout=10)
        info["server_stopped"] = child is None or child.poll() is not None
        info["end"] = now()
        save(folder / "run_info.json", info)


def require_offline_pass():
    from . import test_offline
    suite = unittest.defaultTestLoader.loadTestsFromModule(test_offline)
    expected = {f"test_pinned_library_{mid}" for mid in MODELS}
    present = {test.id().split(".")[-1] for group in suite for test in group}
    require(expected <= present, "Incomplete pinned tokenizer suite")
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    require(result.wasSuccessful() and not result.skipped,
            "All offline tests including six pinned tokenizers must pass without skips")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--serving-python", type=Path, default=os.environ.get("SERVING_PYTHON"))
    parser.add_argument("--gpu", required=True, type=int)
    parser.add_argument("--through", choices=MODELS, default="M1")
    parser.add_argument("--start-at", choices=MODELS, default=os.environ.get("START_AT", "M1"))
    args = parser.parse_args()
    require((ROOT / "code" / "idiolects").is_dir() and (ROOT / "data").is_dir(),
            "Use only the repository workspace")
    require(args.serving_python.is_absolute() and args.serving_python.is_file() and args.gpu >= 0,
            "Use a verified vLLM interpreter and one idle GPU index")
    require((ROOT / "smoke").resolve().parent == ROOT, "Unsafe smoke destination")
    for var in ("TMPDIR", "HF_HOME", "XDG_CACHE_HOME", "VLLM_CACHE_ROOT", "VLLM_CONFIG_ROOT",
                "TRITON_CACHE_DIR", "TORCH_HOME", "CUDA_CACHE_PATH"):
        require(Path(os.environ[var]).resolve().is_relative_to(ROOT), f"Unsafe {var}")
    signal.signal(signal.SIGTERM, lambda *_: raise_exit())
    check_stage0()
    work = jobs(config.RESULTS)
    area = ROOT / "smoke"
    area.mkdir(exist_ok=True)
    dest = Path(tempfile.mkdtemp(prefix="checks-", dir=area))
    print(dest.relative_to(ROOT), flush=True)
    results = []
    require(args.start_at in MODELS and MODELS.index(args.start_at) <= MODELS.index(args.through),
            "Invalid smoke range")
    for reader in MODELS[MODELS.index(args.start_at):MODELS.index(args.through) + 1]:
        folder = dest / reader
        folder.mkdir()
        info = check_model(args, reader, work, folder)
        results.append(info)
        print(json.dumps(info), flush=True)
    if len(results) == 6:
        save(dest / "estimate.json", dict(scorings=103680, excludes_startup=True,
             sequential_seconds=sum(info["full_reader_seconds"] for info in results)))


def raise_exit():
    raise SystemExit(143)


if __name__ == "__main__":
    main()
