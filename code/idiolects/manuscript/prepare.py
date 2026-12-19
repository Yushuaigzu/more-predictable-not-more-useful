"""Rebuild an internal review copy and a self-contained statistical replication package."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

import numpy as np

from dialects_v2 import audit, design, worker
from idiolects import config
from . import check, materials, scorecard, workbook
from .analyze import analyze, require
from .collect import extract
from .sources import INVENTORY, OUTPUT, PAPER, ROOT, checked_summary
from .validate import crosscheck

HERE = Path(__file__).resolve().parent
FILES = {"README.md", "SHA256SUMS", "analyze.py", "check.py", "classify.py", "classification.json",
         "expected.json", "materials.py",
         "mixed.R", "mixed.json", "models.json", "outcomes.npz", "replay.json", "replay.py",
         "requirements.txt", "synthetic_notes.json", "task_prompts.json"}


def pack(path, sources):
    """Flat, deterministic zip with explicit membership and no local metadata."""
    with ZipFile(path, "w") as archive:
        for name, source in sorted(sources.items()):
            require(name == Path(name).name and source.is_file(), "Invalid archive path")
            entry = ZipInfo(name)
            entry.external_attr = 0o100644 << 16
            archive.writestr(entry, source.read_bytes(), compress_type=ZIP_DEFLATED, compresslevel=9)
    with ZipFile(path) as archive:
        require(set(archive.namelist()) == set(sources) and archive.testzip() is None, "Incomplete archive")


def save(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n",
                    encoding="utf8")


def models(summary):
    require(worker.file_hash(ROOT/"idiolects/configs/models.yaml") ==
            summary["test-d/protocol"]["inputs"]["models.yaml"], "Different model roster")
    roster = config.models()
    return {m: {k: roster[m][k] for k in ("hf_id", "revision", "family")} for m in (*design.MODELS, "S", "J")}


def prompts(archive):
    allowed = ("agent_alfworld.txt", "agent_musique.txt", "source/agent_musique.txt",
               "writer_default_agent.txt", "writer_default_memory.txt", "reader_notes_default.txt",
               "reader_lme_default.txt", "reader_full.txt", "reader_lme_full.txt")
    records = [json.loads(archive.read(audit.RESULT+"E4/protocol_"+t+".json")) for t in audit.TASKS]
    result = {}
    for name in allowed:
        raw = archive.read("idiolects/idiolects/prompts/"+name)
        require(all(row["prompts"][name] == hashlib.sha256(raw).hexdigest() for row in records),
                "Prompt mismatch " + name)
        result[name] = raw.decode("utf8")
    return result


def supplement(folder, target, summary, data, notes, result, mixed, templates):
    require(design.digest(notes) == materials.NOTES_DIGEST, "Synthetic text differs from the inspected set")
    folder.mkdir()
    for name in ("analyze.py", "check.py", "mixed.R", "replay.py", "classify.py"):
        shutil.copyfile(HERE/name, folder/name)
    shutil.copyfile(PAPER/"SUPPLEMENT.md", folder/"README.md")
    (folder/"requirements.txt").write_text("numpy==2.3.5\nscipy==1.18.1\n")
    (folder/"materials.py").write_text(materials.source(), encoding="utf8")
    save(folder/"models.json", models(summary))
    save(folder/"task_prompts.json", templates)
    save(folder/"synthetic_notes.json", notes)
    save(folder/"expected.json", result)
    save(folder/"mixed.json", mixed)
    np.savez_compressed(folder/"outcomes.npz", **data)
    job = subprocess.run([sys.executable, "-B", "replay.py"], cwd=folder, check=True, text=True,
                         stdout=subprocess.PIPE)
    replay = json.loads(job.stdout)
    for split, group in [("dev", "pilot-d"), ("test", "test-d")]:
        row = replay[split]
        score = summary[group+"/score"]
        ref = summary[group+"/diagnostics"]["labels"]["own_label__other_label"]
        require(row["worlds"] == score["n"] and row["answers"] == score["read_count"]
                and row["ballots"] == score["n"]*144 and row["frame_switches"] == ref["changed"]
                and row["paired_frame_endpoints"] == ref["n"], "Replayed counts differ")
    require(replay["order_answers"] == summary["order/score"]["records"], "Wrong order replay")
    require(replay["notation_answers"] == summary["notation/score"]["records"], "Wrong notation replay")
    save(folder/"replay.json", replay)
    controls = summary["test-d/score"]["writer_check"]
    free = summary["test-d/diagnostics"]["writing"]
    save(folder/"classification.json", dict(code=round(1440*controls["accuracy"]),
         position=round(1440*controls["position_accuracy"]), masked_free50=free["b50"]["masked"]["hits"],
         phrase_matches=sum(free[f"b{k}"]["menu_hits"] for k in design.BUDGETS)))
    sums = "".join(f"{worker.file_hash(folder/name)}  {name}\n" for name in sorted(FILES-{"SHA256SUMS"}))
    (folder/"SHA256SUMS").write_text(sums)
    require({f.name for f in folder.iterdir()} == FILES, "Unexpected supplement files")
    pack(target, {k: folder/k for k in FILES})
    # Verify the actual deliverable, outside the repository, with only its own files.
    with TemporaryDirectory() as scratch:
        with ZipFile(target) as archive:
            archive.extractall(scratch)
        subprocess.run([sys.executable, "-B", "check.py", "--mixed"], cwd=scratch, check=True)
        subprocess.run([sys.executable, "-B", "classify.py", "--check"], cwd=scratch, check=True)
    return replay


def build(out=OUTPUT):
    from .report import write_report

    out.mkdir(exist_ok=True, parents=True)
    frozen = checked_summary()
    with TemporaryDirectory() as tmp, TemporaryDirectory(dir=out) as local:
        stage = Path(local)
        with audit.snapshot() as archive:
            templates = prompts(archive)
            review = scorecard.reconcile(archive, frozen)
            data, runtime, texts = extract(archive, frozen)
        print("Verified numeric inputs and reconstructed workbook.", flush=True)
        workbook.record_markdown(review, stage/"SCORECARD.md")
        workbook.record_workbook(review, stage/"Experiment_Tracker_review.xlsx")
        save(stage/"reconciliation.json", review)
        result, mixed = analyze(data), check.mixed(data)
        checked = crosscheck(data, result, mixed, frozen)
        print("Cross-checks", checked, flush=True)
        save(stage/"analysis.json", result)
        save(stage/"mixed.json", mixed)
        replay = supplement(Path(tmp)/"package", stage/"Supplement.zip", frozen, data, texts, result, mixed, templates)
        write_report(stage/"RESULTS.md", result, mixed, checked, replay)
        proof = dict(summary_inventory=INVENTORY, historical_archive=audit.SERVER,
                     checks=checked, replay=replay, calibration_changes=runtime,
                     files={p.name: worker.file_hash(p) for p in sorted(stage.iterdir())})
        save(stage/"verification.json", proof)
        for name in [*proof["files"], "verification.json"]:
            os.replace(stage/name, out/name)
        print("Verified", out/"Supplement.zip", proof["files"]["Supplement.zip"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT, help="Separate directory for generated artifacts")
    build(parser.parse_args().output.resolve())
