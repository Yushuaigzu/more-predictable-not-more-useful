"""Run the real source phase after the local-model endpoint becomes healthy.

Uses only open weights on the authorized GPU server. Human/API experiments are
not part of this phase. Complete requests and episodes are persisted on failure.
"""
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import sys
import time
import traceback

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from idiolects import config, run
from idiolects.experiments import cells, checks


def main():
    from gpu_monitor import write_json
    started = time.time()
    statepath = config.RESULTS / "operations" / "source_phase_status.json"
    state = dict(pid=os.getpid(), started_at=started, completed=False, phase="waiting_for_endpoint", errors=[],
                 tasks={t: "pending" for t in ["alfworld", "musique"]})
    write_json(config.RESULTS / "operations" / "source_controller.json", dict(pid=os.getpid(), started_at=started))
    write_json(statepath, state)
    endpoint = config.models()["S"]["base_url"].removesuffix("/v1")
    deadline = time.monotonic() + 1800
    while time.monotonic() < deadline:
        try:
            if requests.get(endpoint + "/health", timeout=5).status_code == 200:
                break
        except requests.RequestException:
            pass
        time.sleep(10)
    else:
        raise RuntimeError("Source server was not ready within 30 minutes")
    checks.pre("S")
    print("Source chat-template check passed; starting ALFWorld and MuSiQue.", flush=True)
    state.update(phase="sampling", tasks={t: "running" for t in state["tasks"]})
    write_json(statepath, state)
    errors = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = {pool.submit(run.build_instances, task): task for task in ["alfworld", "musique"]}
        for future in as_completed(jobs):
            task = jobs[future]
            try:
                future.result()
                cells.E1(only_task=task)
                state["tasks"][task] = "done"
            except Exception as error:
                traceback.print_exc()
                print(f"SOURCE PHASE FAILED: {task}: {error!r}", flush=True)
                errors.append((task, repr(error)))
                state["tasks"][task] = "failed"
            state["errors"] = errors
            write_json(statepath, state)
    state.update(completed=not errors, phase="failed" if errors else "complete", finished_at=time.time())
    write_json(statepath, state)
    if errors:
        raise RuntimeError("Source phase incomplete; inspect saved logs and resume")


if __name__ == "__main__":
    main()
