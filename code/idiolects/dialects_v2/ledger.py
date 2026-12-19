"""Reconcile archived V2 cohorts and their dependencies without touching the GPU pool."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile

from . import audit, design, freeze, worker
from .audit import require

BATCHES = ("pilot-a", "pilot-b", "pilot-c", "notation", "bridge", "order", "pilot-d", "test-d")
SPLIT = {"pilot-a": "pilot", "pilot-b": "pilot_b"}
N = {"notation": 160, "order": 160}
CELLS = {"pilot-a": 0, "pilot-b": 444, "pilot-c": 444,
         "notation": 204, "bridge": 1344, "order": 156}


def graph_key(case):
    """The same labelled graph in different statement orders counts only once."""
    return design.digest([sorted(layer) for layer in case["stages"][0]])


def check_graphs(name, cases, seen):
    keys = [graph_key(case) for case in cases]
    require(len(set(keys)) == len(keys), "Duplicate graph within " + name)
    keys = set(keys)
    if name == "bridge":
        require(keys == seen["pilot-c"], "Diagnostic must reuse exactly C")
        return 0
    for other, prior in seen.items():
        require(not keys.intersection(prior), f"Repeated graph in {other} and {name}")
    seen[name] = keys
    return len(keys)


def early_archive(folder, archive):
    """A and B predate freeze.py. Verify their native manifests and locked code."""
    sums = dict(line.split("  ", 1)[::-1] for line in (folder/"SHA256SUMS").read_text().splitlines())
    require(set(sums) == {p.name for p in folder.iterdir() if p.name != "SHA256SUMS"}
            and all(worker.file_hash(folder/k) == h for k, h in sums.items()), "Early archive inventory")
    with ZipFile(archive) as z:
        manifest = json.loads(z.read("SHA256.json"))
        require(sorted(z.namelist()) == sorted([*manifest, "SHA256.json"]), "Early records inventory")
        for key, sha in manifest.items():
            require(freeze.hash_inside(z, key) == sha, "Early record changed " + key)
        code = json.loads(z.read("protocol.json"))["inputs"]
        if "analysis_lock.json" in manifest:
            code.update(json.loads(z.read("analysis_lock.json"))["sha256"])
    with ZipFile(folder/"frozen-code.zip") as z:
        for filename, sha in code.items():
            found = [k for k in z.namelist() if k.endswith("/"+filename)]
            require(len(found) == 1 and freeze.hash_inside(z, found[0]) == sha, "Early source mismatch")
    return sums[archive.name]


def sample_gate(lock, pilot):
    power = pilot["power"]
    require(pilot["proceed"] and len(pilot["gates"]) == 7 and all(pilot["gates"].values())
            and power["passed"] and power["n"] == lock["n"] == power["trials"][-1]["n"]
            and power["trials"][-1]["power"] >= .90 and 160 <= lock["n"] <= 800
            and lock["n"] % 8 == 0, "Formal sample must equal the eligible pilot decision")


def dependencies(name, spec, lock, files, read, previous):
    if name == "notation":
        profile = read("profile")
        source = previous["pilot-b"]
        require(profile["source"] == source["protocol"] and
                all(profile["inputs"][m] == source["writer_hashes"][m] for m in design.MODELS),
                "Wrong notation calibration source")
    elif name == "bridge":
        c = previous["pilot-c"]
        require(spec["source"] == c["receipt"] and files["cases.json"] == c["cases_sha256"],
                "Wrong diagnostic source")
    elif name == "order":
        require(spec["policy"]["training_sha256"] == previous["notation"]["score_sha256"],
                "Order policy did not use frozen notation results")
    elif name in ("pilot-d", "test-d"):
        bridge = previous["bridge"]
        require(lock["bridge"] == spec["bridge"] == dict(receipt=bridge["receipt"], selected=bridge["method"])
                and spec["method"] == bridge["method"], "Changed decomposition")
        if name == "test-d":
            pilot = previous["pilot-d"]
            sample_gate(lock, pilot)
            require(lock["pilot_gate"] == {k: pilot[k] for k in ("receipt", "power", "gates")},
                    "Changed pilot gate receipt")


def verify_preflights(read, files, stages, n):
    """Account for every four-world block, even after a rejected deployment."""
    proof = read("preflights")
    counts = {(k, m): 0 for k in stages for m in design.MODELS}
    seen = set()
    rejected = 0
    for row in proof["attempts"]:
        source = "checks/"+row["source"]
        key = (row["stage"], row["model"])
        require(source not in seen and files[source] == row["sha256"] and key in counts,
                "Unexpected or duplicate preflight")
        seen.add(source)
        require(row["accepted"] == (row["matches"] >= 49)
                and isinstance(row["blocks"], int) and row["blocks"] >= 0, "Incomplete short check")
        if not row["accepted"]:
            require(row["blocks"] == 0, "Rejected deployment supplied data")
            rejected += 1
        counts[key] += row["blocks"]
    require(seen == {k for k in files if k.startswith("checks/")} and rejected == proof["rejected"]
            and all(v*4 == n for v in counts.values()), "Preflight coverage")
    return dict(checks=len(seen), rejected=rejected, blocks=sum(counts.values()))


def check_one(name, root, seen, previous):
    folder = root / ("acl02-v2-" + name)
    if name in SPLIT:
        archive = folder/(name+".zip")
        checksum = early_archive(folder, archive)
    else:
        archive = folder/"records.zip"
        checksum = freeze.verify(folder)["data_sha256"]
    with ZipFile(archive) as z:
        def read(key):
            return json.loads(z.read(key+".json"))

        files = read("SHA256")
        lock, spec, cases = read("lock"), read("protocol"), read("cases")
        sig = spec.pop("protocol")
        require(sig == lock["protocol"] == design.digest(spec)
                and spec["split"] == SPLIT.get(name, name)
                and spec["design"] == design.audit(cases) and len(cases) == lock["n"],
                "Protocol or case content mismatch in " + name)
        if name != "test-d":
            require(len(cases) == N.get(name, 24), "Wrong cohort size")
        new = check_graphs(name, cases, seen)
        dependencies(name, spec, lock, files, read, previous)
        row = dict(name=name, protocol=sig, cases_sha256=files["cases.json"],
                   archive_sha256=checksum, worlds=len(cases), new_graphs=new, records=0)
        if name == "pilot-a":
            require(not read("blocked")["proceed"] and not any(k.startswith("read_") for k in files),
                    "A must not enter the reading stage")
            return row
        score, certified = read("score"), read("verified")
        require(certified["verified"] and certified["protocol"] == score["protocol"] == sig
                and score["n"] == len(cases), "Wrong score or missing verification")
        if name in CELLS:
            unit = CELLS[name]
        else:
            unit = {"two_one": 4416, "one_one_one": 6624}[spec["method"]]
            require(unit == spec["lookups_per_reader_world"] * len(design.MODELS), "Wrong lookup count")
            row["endpoints"] = 1776 * len(cases)
            require(row["endpoints"] == score["endpoint_count"], "Wrong endpoint count")
        row["records"] = score.get("records", score.get("read_count"))
        require(row["records"] == len(cases)*unit == sum(read("read_"+m+".done")["n"] for m in design.MODELS),
                "Inconsistent reading denominators in " + name)
        for shard, sha in certified.get("shards", {}).items():
            path = "read_"+shard+".done.json" if shard in design.MODELS else shard
            require(files[path] == sha, "Unbound shard")
        row["score_sha256"] = files["score.json"]
        if name == "pilot-b":
            row["writer_hashes"] = {m: files["write_"+m+".json"] for m in design.MODELS}
        else:
            row["receipt"] = read("receipt")
        if name in ("pilot-b", "pilot-c"):
            require(not score["proceed"] and not all(score["gates"].values()), "Unexpected early gate")
        if name == "bridge":
            row["method"] = score["selected"]
        if name in ("pilot-d", "test-d", "order"):
            proof = read("evidence")
            require(proof["cohort"] == name and proof["worlds"] == len(cases)
                    and proof["records"] == row["records"] and proof["sha256"]["score"] == files["score.json"],
                    "Wrong evidence manifest")
            stages = ("read",) if name == "order" else ("write", "read")
            row.update(verify_preflights(read, files, stages, len(cases)))
            require(row["rejected"] == proof["rejected"], "Rejected preflight count")
            with ZipFile(folder/"review-code.zip") as review:
                require(freeze.hash_inside(review, "idiolects/dialects_v2/postscore.py") == proof["verifier"],
                        "Changed postscore verifier")
        if name == "pilot-d":
            row.update({key: score[key] for key in ("power", "gates", "proceed")})
        return row


def reconcile(root, through, against_worktree=False):
    seen, previous = {}, {}
    for name in BATCHES[:BATCHES.index(through)+1]:
        previous[name] = check_one(name, root, seen, previous)
        if against_worktree and name in ("order","pilot-d","test-d"):
            with ZipFile(root/("acl02-v2-"+name)/"records.zip") as archive:
                files = json.loads(archive.read("SHA256.json"))
                for key, sha in files.items():
                    require(worker.file_hash(worker.OUT/name/key) == sha, f"Live mismatch {name}/{key}")
                previous[name]["worktree_files_matched"] = len(files)
    return dict(through=through, verified=True, cohorts=previous,
                distinct_initial_graphs=sum(len(keys) for keys in seen.values()),
                formal_worlds=previous.get("test-d", {}).get("worlds", 0),
                reading_cells=sum(x["records"] for x in previous.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--through", choices=BATCHES, required=True)
    parser.add_argument("--root", type=Path, default=audit.BASE.parent)
    parser.add_argument("--against-worktree", action="store_true", help="Also match pooled files for order and D")
    args = parser.parse_args()
    result = reconcile(args.root, args.through, args.against_worktree)
    worker.save(worker.OUT / ("ledger-"+args.through+".json"), result)
    print({key: value for key, value in result.items() if key != "cohorts"})
