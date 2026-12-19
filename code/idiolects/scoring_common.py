"""Verified scoring inputs and durable output primitives. No inference on import."""
from __future__ import annotations

import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import tempfile
from contextlib import contextmanager

from idiolects import config
from graph_notes.scorer import ROOT, CODE, MODELS, PLAN_HASH, check_plan, require

OUT = ROOT / "data" / "scores"
REPORTS = ROOT / "results" / "scoring_reports"
SEED = 20261216
INPUTS = {
    # The release uses relative game paths, matching analysis/sources.py.
    "alfworld": "c60c77171eeda1b0e24c59d2d6d1e985a240f16c62b36a5eeb07bbeaeb0514a1",
    "musique": "b406e574d2e4b11ecef80ac5fc39ba1845c2b6018a4b13faed74dfa878674ff7",
    "longmemeval": "36c814a1b52191e3d1aee29768f76d6b393f97132a2f7efccfcabb87d13f6088",
}


def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def file_sha(path):
    obj = hashlib.sha256()
    with path.open("rb") as stream:
        for buf in iter(lambda: stream.read(1024 * 1024), b""):
            obj.update(buf)
    return obj.hexdigest()


def rows(path):
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def inputs(task):
    check_plan()
    path = ROOT / "data" / "inputs" / task / "test.jsonl"
    require(file_sha(path) == INPUTS[task], "Input hash mismatch " + task)
    data = list(rows(path))
    require(len(data) == len({r["instance_id"] for r in data}) == config.task_cfg(task)["n_test"],
            "Missing or duplicate instance")
    require(all(r["task"] == task and r["split"] == "test" for r in data), "Unexpected split")
    return data


def checked_source(relpath):
    path = config.RESULTS / relpath
    manifest = {name: digest for digest, name in (line.split(None, 1) for line in
                (REPORTS / "source_sha256.txt").read_text().splitlines())}
    require(file_sha(path) == manifest[relpath], "Source hash mismatch " + relpath)
    return path


def atom(path, content):
    """Atomic replacement of one complete derived report in its own directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", prefix="." + path.name + "-", encoding="utf-8",
                                     dir=path.parent, delete=False) as stream:
        stream.write(content)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(stream.name, path)


def dump(path, obj):
    atom(path, json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def line(obj):
    return (json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n").encode()


@contextmanager
def locked(path):
    with path.open("a+b") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield stream


def check_stage0():
    check_plan()
    report = (ROOT / "logs/001.log").read_text()
    require(report.rstrip().endswith("\nOK") and "skipped" not in report.lower()
            and all(any(r.startswith("test_pinned_library_" + m + " ") and r.endswith("... ok")
                        for r in report.splitlines()) for m in MODELS), "Incomplete offline tests")


def smoke_records():
    """Return all recorded smoke attempts, with independent checks on positive decisions."""
    check_stage0()
    records = []
    for path in sorted((ROOT / "smoke").glob("checks-*/M?/run_info.json")):
        info = json.loads(path.read_bytes())
        mid = path.parent.name
        require(info["reader"] == mid and mid in MODELS and info["plan_sha256"] == PLAN_HASH,
                "Unknown smoke result")
        if info["passed"]:
            d = info["deployment"]
            e = json.loads(path.with_name("e12.json").read_bytes())
            q = json.loads(path.with_name("questions.json").read_bytes())
            require(d["model"] == mid and d["revision"] == config.models()[mid]["revision"]
                    and d["vllm"] == "0.10.2" and d["dtype"] == "bfloat16" and d["seed"] == 13,
                    "Deployment mismatch")
            require(len(e["records"]) == 5 and e["mean_absolute_difference"] == info["e12_mae"] < 0.01
                    and q["matching_ids"] == info["matching_ids"] == 20
                    and q["mean_absolute_difference"] == info["question_mae"] < 0.01
                    and info["timed"] == 500 == sum(1 for _ in rows(path.with_name("timing.jsonl"))),
                    "Smoke metadata disagree")
        records.append(dict(info, folder=str(path.parent.relative_to(ROOT))))
    return sorted(records, key=lambda info: info["start"])


def passed_smoke():
    # Startup faults are distinct from completed gate failures.
    latest = {}
    for r in smoke_records():
        if r["passed"] or r.get("e12_mae", 0) >= .01 or (
                "matching_ids" in r and (r["matching_ids"] != 20 or r["question_mae"] >= .01)):
            latest[r["reader"]] = r
    return {m: latest[m] for m in MODELS if m in latest and latest[m]["passed"]}


def server_only():
    require(Path.cwd() == CODE and ROOT == CODE.parents[1], "Start in the code/idiolects directory")
    for folder in (OUT, REPORTS, ROOT / "logs", ROOT / "runtime", ROOT / "work"):
        require(folder.is_dir() and folder.resolve() == folder, "Unsafe job destination")
    require(not os.environ.get("IDIOLECTS_MODEL_RUNTIME"), "Unexpected endpoint override")
    check_stage0()
