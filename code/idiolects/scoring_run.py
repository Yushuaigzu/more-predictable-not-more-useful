"""One detached GPU job under the project launcher with shutdown on all exits."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess as sp
import time

from idiolects import config
from graph_notes.scorer import MODELS, ROOT, WORKERS, require
from graph_notes.smoke import wait_ready
from scoring_common import REPORTS, OUT, passed_smoke, dump, utc, server_only, locked
from scoring_log import server_log


def terminate(proc):
    if proc is None or proc.poll() is not None:
        return
    # Each child is a session leader, never selected by a port or process name.
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=120)
    except ProcessLookupError:
        proc.wait(timeout=30)
    except sp.TimeoutExpired:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGKILL)
        proc.wait(timeout=30)


def quit_job(*_):
    raise SystemExit(143)


def command(args):
    mid, phase = args.model, args.phase
    if phase == "A3":
        require(mid == "J2", "Only J2 is allowed for A3")
        return (["python", "-B", "-m", "second_judge.judge_run", "--workers", str(args.seqs)]
                + (["--recheck-gate"] if args.recheck_gate else []))
    require(mid in passed_smoke(), "No passing smoke test for this model")
    if phase == "A1":
        return ["python", "-B", "-m", "graph_notes.scorer", "--reader", mid]
    check = json.loads((REPORTS / "a2_preflight.json").read_bytes())
    require(check["passed"], "A2 prompt and boundary checks required")
    if phase == "H2-rest":
        gate = json.loads((REPORTS / "H2_gate.json").read_bytes())
        require(gate["passed"] and mid in gate["readers"], "No passing H2 control")
    return ["python", "-B", "-m", "handoff_scores.scorer", "--reader", mid,
            "--phase", phase, "--workers", str(args.seqs)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=("A1", "A3", "R-H1", "A2-control", "H2-control", "H2-rest"))
    p.add_argument("model", choices=(*MODELS, "J2"))
    p.add_argument("--seqs", type=int)
    p.add_argument("--recheck-gate", action="store_true")
    p.add_argument("--batched", type=int, default=2048, choices=(1024, 2048))
    args = p.parse_args()
    server_only()
    mid, devices, number = args.model, os.environ["GPU_INDEX"], os.environ["SCORING_JOB"]
    limit = 8 if mid == "J2" else WORKERS[mid]
    if args.seqs is None:
        args.seqs = limit
    require(1 <= args.seqs <= limit and number.isdecimal(), "Invalid worker count or job number")
    require(all(index.isdecimal() for index in devices.split(",")) and
            len(devices.split(",")) in ((1, 2) if mid == "J2" else (1,)), "Invalid GPU assignment")
    action = command(args)
    port = config.models()[mid]["port"]
    rec = REPORTS / "jobs" / number
    deploy = rec / "deployment"
    launcher = [os.environ["SERVING_PYTHON"], "-B", "scripts/launch_server.py", mid,
                "--project", "../..", "--record-dir", os.path.relpath(deploy),
                "--roster", "configs/models.yaml", "--foreground", "--gpus", devices,
                "--port", str(port), "--dtype", "bfloat16", "--max-num-seqs", str(args.seqs),
                "--max-num-batched-tokens", str(args.batched)]
    signal.signal(signal.SIGTERM, quit_job)
    signal.signal(signal.SIGINT, quit_job)
    meta = dict(job=number, phase=args.phase, model=mid, gpu_indices=devices, start=utc(),
                ok=False, client_command=action)
    with locked(ROOT / "runtime" / ("run-" + mid + ".lock")):
        child = client = logger = None
        try:
            child = sp.Popen(launcher, stdin=sp.DEVNULL, stdout=sp.PIPE,
                             stderr=sp.STDOUT, start_new_session=True)
            logger = server_log(child, ROOT / "logs" / (number + "_vllm.log"))
            meta["launcher_pid"] = child.pid
            dump(rec / "process.json", meta)
            wait_ready(child, deploy / "deployment.json", port)
            meta["ready"] = utc()
            print("Ready", mid, args.phase, meta["ready"], flush=True)
            client = sp.Popen(action, stdin=sp.DEVNULL, start_new_session=True)
            meta["client_pid"] = client.pid
            dump(rec / "process.json", meta)
            while client.poll() is None:
                require(child.poll() is None, "Owned server terminated during job")
                time.sleep(1)
            meta["client_status"] = client.returncode
            require(client.returncode == 0, "Client exited with status " + str(client.returncode))
            meta["ok"] = True
        finally:
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
            terminate(client)
            terminate(child)
            if logger:
                logger.join(timeout=15)
            meta.update(end=utc(), server_stopped=child is None or child.poll() is not None,
                        client_stopped=client is None or client.poll() is not None)
            dump(rec / "process.json", meta)
            print("Stopped", mid, meta["end"], flush=True)


if __name__ == "__main__":
    main()
