"""Submit only uniquely named ACL02 jobs. Advance only after validating all dependencies."""
import argparse
import subprocess
import time
from . import design as d
from .audit import SERVER, require
from .score import analysis_version
from .worker import OUT, save, load, verified, verify_rows, read_jobs
from .phase_b import PILOT, TEST, protocol, get_writers
from idiolects import config

OPS = d.ROOT.parent / "operations/idle_pool"


def lock_analysis(folder, proto):
    path = folder/"analysis_lock.json"
    version = analysis_version()
    if not path.exists():
        require(not any(folder.glob("read_*.json")), "A scoring lock must precede reading")
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        save(path, dict(git=head, protocol=proto, sha256=version, locked_at=time.time()), exclusive=True)
    lock = load(path)
    require(lock["protocol"] == proto and lock["sha256"] == version, "Scoring code changed")


def specs(stage, split, proto):
    for mid in d.MODELS:
        n = config.models()[mid].get("max_num_seqs", 8)
        name = f"mi2_{split}_{proto[:10]}_{stage}_{mid}"
        # V2-D1. Preserve priority, use a fresh cache and a serial vLLM endpoint for M3.
        revision = "_serial" if mid=="M3" else ""
        yield dict(name=name, task="dialects_v2", model=mid,
                   cmd=["$PYTHON", "-u", "-m", "dialects_v2.phase_b", split, stage, mid, proto],
                   priority=60+n, dtype="bfloat16", max_num_seqs=1 if revision else n, max_num_batched_tokens=1024,
                   memory_utilization=.85, min_gpu_mem_mb=40000, reuse_group="mi2b_"+mid+revision,
                   env={"IDIOLECTS_CACHE": "{PROJECT}/cache/dialects_v2/"+name+revision+".sqlite",
                        "DIALECT_JOB": name, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"})


def init(split, submit):
    require(split in (PILOT,TEST), "A is blocked")
    if split == PILOT:
        n = d.PILOT
    else:
        gate = load(OUT / PILOT / "score.json")
        require(gate["proceed"] and gate["power"]["n"] <= 800, "Pilot did not pass")
        n = gate["power"]["n"]
    cases = d.worlds(split, n)
    frozen = protocol(split, cases)
    folder = OUT / split
    if submit:
        audit = load(OUT / "audit.json")
        require(audit["source_sha256"] == SERVER and audit["status"] == "verified", "Archive audit")
        require(audit["pilot"] == d.audit(d.worlds()), "Pilot changed")
        require((OPS / "queue").is_dir(), "ACL02 idle pool required")
        if split == TEST:
            require(gate["protocol"] == protocol(PILOT, d.worlds(PILOT))["protocol"], "Pilot protocol changed")
            require(gate["analysis"] == analysis_version(), "Different pilot analysis")
        older = d.worlds() + (d.worlds(PILOT) if split == TEST else [])
        graphs = {d.digest(c["stages"][0]) for c in cases}
        require(len(graphs)==n and not graphs & {d.digest(c["stages"][0]) for c in older}, "Overlap")
        save(folder/"cases.json", cases, exclusive=True)
        save(folder/"protocol.json", frozen, exclusive=True)
        lock_analysis(folder, frozen["protocol"])
        if not (folder/"lock.json").exists():
            head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
            save(folder/"lock.json", dict(git=head, protocol=frozen["protocol"], n=n,
                                          pilot_gate=None if split==PILOT else gate,
                                          locked_at=time.time()), exclusive=True)
    return folder, frozen["protocol"], cases


def advance(split=PILOT, submit=False, watch=False):
    folder, proto, cases = init(split, submit)
    print("Cohort", split, len(cases), proto, "submit" if submit else "dry run", flush=True)
    if not submit:
        for stage in ("write", "read"):
            print([s["name"] for s in specs(stage, split, proto)])
        return
    while True:
        attempts = {}
        for stage in ("write", "read"):
            pending = []
            for spec in specs(stage, split, proto):
                name = spec["name"]
                queue = OPS / "queue" / (name+".json")
                if not queue.is_file():
                    save(queue, spec, exclusive=True)
                require(load(queue) == spec, f"Queue conflict {name}")
                status = OPS/name/"status.json"
                record = load(status) if status.exists() else {}
                state = record.get("state", "queued")
                attempts[stage+"_"+spec["model"]] = {k:record.get(k) for k in
                                                     ("attempt", "agreement", "state")}
                if state != "done":
                    pending.append([name, state])
            save(folder/"queue_status.json", dict(protocol=proto, stage=stage, pending=pending, attempts=attempts,
                                                  checked_at=time.time()))
            if pending:
                print(stage, pending, flush=True)
                if any(k[1] in ("gate_failed", "needs_review") for k in pending):
                    raise RuntimeError("Deployment or shard must be reviewed")
                break
            if stage == "write":
                writers = get_writers(folder, cases, proto)
            else:
                jobs = list(read_jobs(cases, writers))
                for mid in d.MODELS:
                    verify_rows(verified(folder, stage, mid, proto), jobs)
        else:
            save(folder/"verified.json", dict(protocol=proto, n=len(cases), verified=True), exclusive=True)
            return
        if not watch:
            return
        time.sleep(20)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=[PILOT,TEST], default=PILOT)
    parser.add_argument("--submit", action="store_true")
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    advance(args.split, args.submit, args.watch)
