"""Verify one already-scored cohort. Never submit jobs or advance to another sample."""
import argparse
from pathlib import Path

from . import design as d, worker as w, deployments, cache_audit,preflight
from . import notation, notation_verify, order_verify,route_check, report, verify_d
from .audit import require

COHORTS=("pilot-c","notation","bridge","pilot-d","order","test-d")


def status(split):
    folder=w.OUT/split
    require(split in COHORTS and (folder/"lock.json").exists(),"No locked sample")
    if (folder/"evidence.json").is_file():
        receipt=w.load(folder/"evidence.json")
        require(receipt["sha256"]["deployments"]==w.file_hash(folder/"deployments.json"),
                "Changed deployment record")
        return w.load(folder/"deployments.json")
    meta=order_verify.snapshot() if split=="order" else deployments.snapshot(split)
    if not (folder/"receipt.json").is_file():
        preflight.run(split)
    return meta


def validate(split):
    folder=w.OUT/split
    receipt,score=route_check.receipt(folder)
    require(split in COHORTS and w.load(folder/"verified.json")["verified"],"Score before validation")
    meta=status(split)
    require(meta["protocol"]==receipt["protocol"] and not meta["pending"] and
            len(meta["attempts"])==(6 if split in ("bridge","notation","order") else 12)
            and all(row["platform_pass"] and row["short_pairs"]>=49 for row in meta["attempts"].values()),
            "Platform or short checks failed")
    pre=preflight.run(split)
    if split=="pilot-c":
        from . import verify_results,diagnostics
        res=verify_results.run(folder)
        diagnostics.run(split)
        w.save(folder/"notation_holdout.json",notation.stability(notation.calibrate(),split))
    elif split=="bridge":res=route_check.bridge(folder)
    elif split=="order":res=order_verify.verify()
    elif split=="notation":res=notation_verify.verify_all(folder)
    else:res=verify_d.run(folder)
    require(res["verified"] and res["records"]==score.get("records",score.get("read_count")) and
            res["score_sha256"]==receipt["score"],"Independent records inconsistent")
    audit=cache_audit.audit(split)
    require(audit["score_sha256"]==receipt["score"] and audit["protocol"]==receipt["protocol"],
            "Wrong cache version")
    stages=("read",) if "write" not in audit else ("write","read")
    for stage in stages:
        for m in d.MODELS:
            row=audit[stage][m]
            require(row["main"]["max_requested"]<=row["context"],"Prompt too long")
            if stage=="read" and split!="pilot-c":
                require(row["main"]["different_cached_text"]==0,"Answer or cache did not match")
            if stage=="read" and "requests" in score:
                require(row["unique_cache_keys"]==score["requests"][m]["unique"],"Cache cardinality mismatch")
    checks=("protocol","lock","verified","score","receipt","deployments","independent","cache_audit",
            "preflights","diagnostics","notation_holdout","analysis_lock","cases")
    digest={k:w.file_hash(folder/(k+".json")) for k in checks if (folder/(k+".json")).is_file()}
    result=dict(cohort=split,protocol=receipt["protocol"],records=res["records"],worlds=res["n"],
                deployments=len(meta["attempts"]),rejected=pre["rejected"],verified=True,
                sha256=digest,verifier=w.file_hash(Path(__file__)))
    w.save(folder/"evidence.json",result)
    print("Evidence verified",split,res["records"],"records",result["rejected"],"rejected preflights",flush=True)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("split",choices=COHORTS)
    p.add_argument("--status",action="store_true",help="Only check deployments and refresh tables")
    args=p.parse_args()
    if args.status:status(args.split)
    else:validate(args.split)
    report.render()
