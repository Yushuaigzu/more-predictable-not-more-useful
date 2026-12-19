"""Read the two locked releases without consulting live tracker or queue state."""
from pathlib import Path
import hashlib
import json
from zipfile import ZipFile

from dialects_v2 import audit, design, worker
from idiolects import config
from dialects_v2.audit import require

ROOT = Path(__file__).resolve().parents[2]
PAPER = ROOT / "paper"
OUTPUT = config.RESULTS / "paper"
SUMMARY = audit.BASE.parent / "acl02-v2-summary"
PREFIX = "idiolects/results/dialects_v2/"
INVENTORY = "90bdeb1d6e7e0da2483f9368569dc4e918ed46e2e0ac91c6de63b16b30ddd495"


def checked_summary():
    """Anchor even the metadata hashes. Only the original V2 summary is a valid input."""
    path = SUMMARY / "inventory.json"
    require(worker.file_hash(path) == INVENTORY, "Wrong V2 inventory")
    inventory = worker.load(path)
    require(inventory["formal_worlds"] == 240 and inventory["raw_archives"][
        f"archives/{audit.NAME}/server.zip"] == audit.SERVER, "Unexpected source")
    values = {}
    with ZipFile(SUMMARY / "summary.zip") as bundle:
        for name, sha in inventory["in_summary"].items():
            data = bundle.read(name)
            require(hashlib.sha256(data).hexdigest() == sha, "Changed summary member " + name)
            if name.startswith(PREFIX) and name.endswith(".json"):
                values[name.removeprefix(PREFIX).removesuffix(".json")] = json.loads(data)
        require(bundle.read("inventory.json") == path.read_bytes(), "Release manifest mismatch")
        values["tracker"] = bundle.read(PREFIX + "Tracker.xlsx")
    require(all(values[f"E{k}"]["source"] == audit.SERVER for k in [1, 2, 3, 9, 10]),
            "Mismatched legacy archive")
    return values


def checked_graphs(values, cohort):
    """Each file reference follows inventory → verification → completion marker → shard."""
    require(cohort in ("pilot-d", "test-d"), "Only D has these measures")
    folder = worker.OUT / cohort
    proof = values[cohort + "/evidence"]
    verified = values[cohort + "/verified"]
    score = values[cohort + "/score"]
    n = 24 if cohort == "pilot-d" else 240
    require(proof["verified"] and verified["verified"] and proof["cohort"] == cohort
            and proof["worlds"] == verified["n"] == score["n"] == n
            and proof["protocol"] == verified["protocol"] == score["protocol"]
            and score["method"] == "two_one" and all(score["gates"].values()),
            "Incorrect or incomplete cohort")
    require(worker.file_hash(folder / "cases.json") == proof["sha256"]["cases"], "Cases differ")
    cases = worker.load(folder / "cases.json")
    require(len(cases) == n, "Missing worlds")
    design.audit(cases)
    for stage in ("write", "read"):
        for m in design.MODELS:
            p = f"{stage}_{m}.done.json"
            require(worker.file_hash(folder / p) == verified["shards"][p], "Untrusted marker " + p)
    return folder, cases, score
