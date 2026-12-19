"""Persistent five-second inventory refresh and supervision of idle-GPU queues."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from gpu_monitor import DEFAULT_MONITOR, inventory, write_json

ROOT = Path(__file__).resolve().parents[1]
OPS = ROOT / "results/operations"


def state(name):
    path = OPS / (name + ".json")
    return json.loads(path.read_text()) if path.exists() else {}


def already_running(pid, script):
    if not pid:
        return False
    p = Path('/proc') / str(pid)
    try:
        return p.joinpath('cwd').resolve() == ROOT and script.encode() in p.joinpath('cmdline').read_bytes().split(b'\0')
    except (FileNotFoundError, PermissionError, ProcessLookupError):
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--info-file", required=True)
    ap.add_argument("--interval", type=float, default=5)
    ap.add_argument("--slots", type=int, default=12)
    ap.add_argument("--monitor", default=DEFAULT_MONITOR)
    args = ap.parse_args()
    OPS.mkdir(parents=True, exist_ok=True)
    lock = (OPS / "monitor_service.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    snapshot = OPS / "gpu_inventory.json"
    children, last_success, last_error = {}, None, None
    commands = {
        "source_gpu_watch": ["scripts/watch_source_gpu.py"],
        "pilot_queue": ["scripts/run_pilot_queue.py", "--slots", str(args.slots)],
    }
    while True:
        start = time.monotonic()
        attention, adopted = [], {}
        try:
            result = inventory(args.monitor)
            last_success, last_error = time.time(), None
            write_json(snapshot, dict(success=True, checked_at=last_success, inventory=result))
        except Exception as error:
            last_error = repr(error)
            write_json(snapshot, dict(success=False, checked_at=time.time(), error=last_error))
        for name, command in commands.items():
            prior = state(name)
            finished = (prior.get("migrated") or prior.get("source_complete")) if name == "source_gpu_watch" else prior.get("needs_calibration")
            if finished:
                continue
            child = children.get(name)
            if child is not None and child.poll() is None:
                continue
            if already_running(prior.get("pid"), command[0]):
                adopted[name] = dict(pid=prior['pid'], alive=True, adopted=True)
                continue
            # Do not duplicate a surviving deployment if a controller died
            # during a model load or a shard. Preserve evidence for recovery.
            if prior.get("active") or prior.get("phase") == "deploying":
                attention.append(name + ": previous deployment requires recovery")
                continue
            if last_error:
                continue
            with (OPS / (name + ".log")).open("a") as log:
                cmd = [sys.executable, "-u", *command, "--info-file", args.info_file,
                       "--snapshot", str(snapshot), "--poll-seconds", "1"]
                children[name] = subprocess.Popen(cmd, cwd=ROOT, stdin=subprocess.DEVNULL,
                                                  stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            print("Started", name, "PID", children[name].pid, flush=True)
        write_json(OPS / "monitor_service.json", dict(pid=os.getpid(), checked_at=time.time(),
            interval_seconds=args.interval, last_success=last_success, last_error=last_error,
            children={**{k: dict(pid=v.pid, alive=v.poll() is None) for k,v in children.items()}, **adopted},
            requires_attention=attention))
        time.sleep(max(.1, args.interval - (time.monotonic() - start)))


if __name__ == "__main__":
    main()
