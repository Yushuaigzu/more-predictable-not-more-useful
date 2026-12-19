"""Resume the ALFWorld source shard and retain the measured MuSiQue sample shortfall."""
import fcntl
import json
import os
from pathlib import Path
import signal
import socket
import time
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gpu_monitor import direct_get, write_json
from idiolects import config, run, tasks
from idiolects.experiments import cells

OPS = config.RESULTS / "operations"


def main():
    if (config.RESULTS / "E1/musique_source_v2/plan.json").is_file():
        from run_musique_resample import watch
        return watch()
    lock = (OPS / "server_source.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    previous = json.loads((ROOT.parent / "operations/migration/source_before_relocation.json").read_text())
    record = json.loads((OPS / "server_S_large.json").read_text())
    host = socket.gethostname()
    assert host == record["host"]
    base = config.models()["S"]["base_url"]
    assert config.models()["S"]["hf_id"] in [r["id"] for r in direct_get(base + "/models",timeout=10).json()["data"]]
    state = dict(host=host, pid=os.getpid(), started_at=time.time(), completed=False, phase="sampling",
                 tasks=dict(alfworld="running",musique="failed"), errors=previous["errors"])
    write_json(OPS / "source_controller.json", {k:state[k] for k in ("pid","host","started_at")})
    write_json(OPS / "source_phase_status.json", state)
    try:
        task = tasks.get("alfworld")
        cache = task.source_cache("S")
        print("Restored ALFWorld source trajectories", len(cache), flush=True)
        assert all(Path(k).is_file() for k in cache), "ALFWorld checkpoint references unavailable game files"
        os.environ.setdefault("IDIOLECTS_ALF_GOLD_WORKERS", "4")
        run.build_instances("alfworld")
        cells.E1(only_task="alfworld")
        state["tasks"]["alfworld"] = "done"
        state["phase"] = "blocked"
    except Exception as exc:
        state["tasks"]["alfworld"] = "failed"
        state["phase"] = "failed"
        state["errors"] = [*state["errors"], ["alfworld", repr(exc)]]
        traceback.print_exc()
        raise
    finally:
        state["finished_at"] = time.time()
        write_json(OPS / "source_phase_status.json",state)
    pid=record["pid"]
    cmdpath=Path(f"/proc/{pid}/cmdline")
    if cmdpath.exists():
        cmd=cmdpath.read_bytes().decode().split("\0")
        if ("vllm.entrypoints.openai.api_server" in cmd and "--model" in cmd and
                Path(cmd[cmd.index("--model")+1]).resolve()==ROOT.parent/"models/S" and
                cmd[cmd.index("--port")+1]==str(record["port"]) and os.getpgid(pid)==pid):
            os.killpg(pid,signal.SIGTERM)


if __name__ == "__main__":
    main()
