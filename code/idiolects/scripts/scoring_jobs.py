"""Compile the UTC job ledger from detached process markers and actual deployments."""
import fcntl
import json
from pathlib import Path
import re


def ledger_rows():
    for path in sorted(Path("results/scoring_reports/jobs").glob("*/start")):
        job, stage, mid, gpu, start, mode, _pid = path.read_text().rstrip().split("\t")
        status, end = "running", ""
        stop = path.with_name("end")
        if stop.exists() and stop.stat().st_size:
            end, rc = stop.read_text().rstrip().split("\t")
            status = "OK" if rc == "0" else "exit " + rc
        elif path.with_name("interrupted.json").is_file():
            interruption = json.loads(path.with_name("interrupted.json").read_bytes())
            status = "interrupted, observed " + interruption["observed_utc"]
            end = "unknown"
        dep = path.parent / "deployment/deployment.json"
        hardware = ""
        if dep.is_file():
            hardware = json.loads(dep.read_bytes())["gpu"]
        log = Path("logs") / (job + ".log")
        source = log.read_text(errors="replace") if mode=="smoke" and log.is_file() else ""
        smoke = re.search(r"^smoke/checks-[A-Za-z0-9_-]+$",source,re.M)
        models = sorted(Path(smoke[0]).glob("M?")) if smoke else []
        if models:
            mid = ", ".join(m.name for m in models)
        yield (job,stage,mid,gpu,hardware,start,end,status,mode)
        for reader in models:
            info = reader / "run_info.json"
            if not info.exists():
                continue
            r = json.loads(info.read_bytes())
            d = reader / "deployment/deployment.json"
            gpu_name = json.loads(d.read_bytes())["gpu"] if d.exists() else ""
            verdict = "pass" if r["passed"] else "incomplete"
            if not r["passed"]:
                for key in ["e12","questions"]:
                    item = reader / (key+".json")
                    if item.is_file() and not json.loads(item.read_bytes())["passed"]:
                        verdict = key + " gate failed"
            yield (job+"."+reader.name,stage,reader.name,gpu,gpu_name,r["start"],r["end"],verdict,
                   str(reader))


def regenerate():
    with Path("runtime/jobs.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        lines = ["# Scoring jobs (UTC)\n",
                 "Job numbers with a model suffix refer to a deployment inside its parent smoke job. "
                 "Times for those entries overlap the parent job.\n",
                 "| Job | Stage | Model | GPU index | Hardware | Start | End | Status | Process or record |",
                 "|---|---|---|---|---|---|---|---|---|"]
        for row in ledger_rows():
            lines.append("| " + " | ".join(row) + " |")
        part = Path("results/scoring_reports/jobs.md.part")
        part.write_text("\n".join(lines) + "\n")
        part.replace("results/scoring_reports/jobs.md")


if __name__ == "__main__":
    regenerate()
