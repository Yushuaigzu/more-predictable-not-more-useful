"""Refit archived V1 mixed models and compare their outputs outside the old worktree."""
import argparse
import csv
import hashlib
import io
import os
from pathlib import Path
import subprocess
import tempfile

from idiolects import config
from . import audit, design, worker
from .audit import require

TABLES = ("T09", "T12", "T13", "T14", "T15")
CHECKS = ("equivalence", "episode_sensitivity", "crossed_effects_sensitivity")
SRC = "idiolects/analysis/glmm.R"
N = 36000


def records(data):
    return list(csv.DictReader(io.StringIO(data.decode("utf-8"))))


def stage(z, temp):
    """Check every row of each frozen design against E4 and E7 outcomes."""
    target = temp/"analysis/glmm.R"
    target.parent.mkdir()
    target.write_bytes(z.read(SRC))
    materials = {SRC: worker.file_hash(target)}
    expected = {}
    families = {m: config.models()[m]["family"] for m in design.MODELS}
    metadata = {}
    for exp in ["E4", "E7"]:
        for row in audit.rows(z, exp+"/runs.jsonl"):
            key = (*audit.key(row),row["budget"])
            require(key not in expected and row["condition"] == "default", "Nonunique raw outcome")
            expected[key] = row["success"]
        source = audit.RESULT+exp+"/glmm_input.csv"
        contents = z.read(source)
        materials[source] = hashlib.sha256(contents).hexdigest()
        path = temp/"results"/exp/"glmm_input.csv"
        path.parent.mkdir(parents=True)
        path.write_bytes(contents)
        seen = set()
        for row in records(contents):
            key = (*audit.key(row), row["budget"])
            a, b = row["writer"], row["reader"]
            require(key not in seen and row["condition"] == "default" and row["sample"] == "0"
                    and int(row["self"]) == (a == b)
                    and int(row["same_family"]) == (a != b and families[a] == families[b])
                    and float(row["success"]) == expected[key], "GLMM outcome mismatch")
            seen.add(key)
        require(len(seen) == (N if exp == "E4" else 3*N) and seen == expected.keys(), "Incomplete GLMM input")
        metadata[exp] = len(seen)
    return materials, metadata


def cells(data, archived=False):
    pairs = records(data)
    mapping, repeated = {}, []
    require(pairs, "Empty table")
    for r in pairs:
        key = (r["row"], r["col"])
        if key in mapping:
            require(archived and mapping[key] == r["value"], "Conflicting or newly duplicated table key")
            repeated.append(list(key))
        mapping[key] = r["value"]
    return mapping, repeated


def inventory(z):
    """Check all native V1 table fragments, including fragments not used in the fits."""
    tables = {}
    for member in sorted(z.namelist()):
        if member.startswith(audit.RESULT+"cells/") and member.endswith(".csv"):
            raw = z.read(member)
            data, repeats = cells(raw, archived=True)
            tables[Path(member).stem] = dict(rows=len(data)+len(repeats), distinct=len(data),
                                           identical_repeats=repeats, sha256=hashlib.sha256(raw).hexdigest())
    return dict(source=audit.SERVER, tables=tables, rows=sum(x["rows"] for x in tables.values()),
                unique_keys=sum(x["distinct"] for x in tables.values()),
                absent=sorted({f"T{i:02}" for i in range(30)} - tables.keys()))


def difference(reference, actual):
    """Check all keyed columns, reporting rather than erasing any numerical differences."""
    before, after = records(reference), records(actual)
    old = {r["task"]: r for r in before}
    new = {r["task"]: r for r in after}
    require(old.keys() == new.keys() and old and len(old) == len(before) == len(after), "Task mismatch")
    delta, changed = {}, []
    for task, row in old.items():
        require(row.keys() == new[task].keys(), "Re-fit column mismatch")
        for field, value in row.items():
            observed = new[task][field]
            try:
                gap = abs(float(observed)-float(value))
                delta[field] = max(delta.get(field,0),gap)
            except ValueError:
                if value != observed:
                    changed.append([task,field,value,observed])
    return dict(max_abs_change=delta, other_changes=changed, refit=new)


def compare(z, base):
    table_comparisons = {}
    for table in TABLES:
        path = "cells/"+table+".csv"
        old, repeated = cells(z.read(audit.RESULT+path), archived=True)
        new, _ = cells((base/path).read_bytes())
        require(new.keys() <= old.keys(), "Unexpected output cell")
        changes = [[*k,old[k],v] for k,v in new.items() if old[k]!=v]
        table_comparisons[table] = dict(generated=len(new),different=changes,archived_repeats=repeated,
                                        output=records((base/path).read_bytes()))
    details = {}
    for name in CHECKS:
        path = "E4/"+name+".csv"
        details[name] = difference(z.read(audit.RESULT+path),(base/path).read_bytes())
    row = details["equivalence"]["refit"]
    require(set(row)==set(audit.TASKS), "Missing primary fit")
    return dict(cells=table_comparisons,checks=details,
                holm_passes=sum(float(x["primary_holm_p"])<.05 for x in row.values()),
                equivalent=[t for t,x in row.items() if x["equivalent"].upper()=="TRUE"])


def run(rscript="Rscript"):
    env = {**os.environ,"OMP_NUM_THREADS":"1","OPENBLAS_NUM_THREADS":"1","MKL_NUM_THREADS":"1"}
    version = 'cat(R.version.string,"\\n");for (p in c("lme4","data.table","glmmTMB")) if(requireNamespace(p,quietly=TRUE))cat(p,as.character(packageVersion(p)),"\\n")'
    info = subprocess.check_output([rscript,"--vanilla","-e",version],env=env,text=True)
    with audit.snapshot() as z, tempfile.TemporaryDirectory(prefix="acl02-refit-") as t:
        worker.save(worker.OUT/"table_inventory.json", inventory(z))
        root = Path(t)
        env["IDIOLECTS_RESULTS"] = str(root/"results")
        sources, counts = stage(z, root)
        print("Verified GLMM input rows", counts, flush=True)
        logs = {}
        for stage_name in ("E4","E7"):
            proc = subprocess.run([rscript,"--vanilla","analysis/glmm.R",stage_name], cwd=root, env=env,
                                  capture_output=True, text=True)
            logs[stage_name] = [proc.stdout.strip(),proc.stderr.strip()]
            print(stage_name, proc.returncode, *logs[stage_name], flush=True)
            proc.check_returncode()
        result = compare(z,root/"results")
    result.update(source=audit.SERVER, inputs=sources, rows=counts, runtime=info.splitlines(), logs=logs)
    worker.save(worker.OUT/"refit.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rscript", default="Rscript")
    parser.add_argument("--tables-only", action="store_true")
    args = parser.parse_args()
    if args.tables_only:
        with audit.snapshot() as source:
            summary = inventory(source)
            worker.save(worker.OUT/"table_inventory.json", summary)
        print({k:v for k,v in summary.items() if k!="tables"})
        raise SystemExit(0)
    report = run(args.rscript)
    print("Fitted cells", {k:(v["generated"],len(v["different"])) for k,v in report["cells"].items()})
    print("Holm", report["holm_passes"], "TOST", report["equivalent"])
