"""After independent scoring, reconcile D checkpoints and caches preserved at host loss."""
from pathlib import Path
import shutil
import tempfile

from . import cache_audit, design, worker as w
from .audit import require


def saved_entries(backups, record, mid):
    """Open only a disposable copy. A WAL reader can change the shared-memory file."""
    name = record["job"]+".sqlite"
    attempt = record["old_status"]["attempt"]
    root = backups/(record["job"]+"_attempt_"+str(attempt))
    require(name in record["cache"] and set(record["cache"]) <= {name, name+"-wal", name+"-shm"},
            "Unexpected preserved cache inventory")
    with tempfile.TemporaryDirectory() as folder:
        for key, expected in record["cache"].items():
            target = Path(folder)/key
            shutil.copyfile(root/key, target)
            require(w.file_hash(target)==expected, "Changed preserved cache")
        # SQLite reconstructs the WAL index in the disposable directory.
        (Path(folder)/(name+"-shm")).unlink(missing_ok=True)
        return cache_audit.requests(Path(folder)/name, mid)


def compare_cache(rows, prefix, width, cache):
    """An interrupted four-world block can have committed cache entries but no checkpoint."""
    require(0 < prefix < len(rows) and prefix % width == 0, "Bad checkpoint boundary")
    past = {r["prompt_sha256"] for r in rows[:prefix]}
    partial = {r["prompt_sha256"] for r in rows[prefix:prefix+width]}
    require(past <= cache.keys() <= past | partial, "Unaccounted preserved prompts")
    for row in rows:
        key = row["prompt_sha256"]
        if key in cache:
            require(cache[key][0] == row["raw"], "Preserved response disagrees with final shard")
    return dict(complete_prompts=len(past), partial_prompts=len(cache)-len(past),
                preserved_prompts=len(cache), disagreements=0)


def verify(folder, backups):
    proof = w.load(folder/"evidence.json")
    require(folder.name=="test-d" and proof["cohort"]=="test-d" and proof["verified"],
            "Wait until the formal sample is verified")
    for key in ("score", "preflights", "deployments", "verified", "protocol"):
        require(w.file_hash(folder/(key+".json"))==proof["sha256"][key], "Changed evidence " + key)
    done = w.load(folder/"verified.json")["shards"]
    width = 4*w.load(folder/"protocol.json")["lookups_per_reader_world"]
    platforms = w.load(folder/"deployments.json")["attempts"]
    tests = w.load(folder/"preflights.json")["attempts"]
    results = []
    for path in sorted((folder/"attempts").glob("read_M*_recovery_*.json")):
        rec = w.load(path)
        old = rec["old_progress"]
        state = rec["old_status"]
        mid = old["model"]
        label = "read_"+mid
        require(mid in design.MODELS and old["stage"]=="read" and mid==state["model"]
                and state["host"]==old["host"] and rec["job"]==old["job"]
                and rec["job"]=="mi2_test-d_"+proof["protocol"][:10]+"_"+label
                and old["protocol"]==rec["protocol"]==proof["protocol"]
                and rec["claim_free"] and rec["cache_lock_free"]
                and rec["recovered_at"]-max(rec["last_heartbeat"],rec["last_server_log"])>300,
                "Recovery is not bound to a stale formal reader")
        log = platforms[label]
        prior = next(a for a in log["attempts"] if a["number"]==state["attempt"])
        platform = prior["platform"]
        require(platform["resolve"] and platform["smoke"] and platform["determinism"]>=.98
                and platform["cache_gpu_calls"]==0 and platform["cache_replayed"]==(84 if mid in ("M1","M2") else 83)
                and old["revision"]==platform["revision"]==prior["revision"]
                and old["execution_id"]==platform["execution_id"]
                and prior["dtype"]=="bfloat16" and str(old["workers"])==prior["max_num_seqs"]
                and prior["seed"]=="13" and log["attempt"]>prior["number"] and log["platform_pass"],
                "Incomplete deployment provenance")
        checks = [t for t in tests if t["stage"]=="read" and t["model"]==mid and t["accepted"]]
        early = [t for t in checks if t["started_ns"]<rec["recovered_at"]*1e9]
        late = [t for t in checks if t["started_ns"]>=rec["recovered_at"]*1e9]
        require(early and late and sum(t["blocks"] for t in early)==len(rec["blocks"])
                and sum(t["blocks"] for t in checks)*4==proof["worlds"], "Missing recovery preflights")
        require(w.file_hash(folder/(label+".done.json"))==done[label+".done.json"], "Changed completion record")
        shard = folder/(label+".json")
        require(w.file_hash(shard)==w.load(folder/(label+".done.json"))["sha256"], "Changed final shard")
        final = w.load(shard)
        prefix = old["n"]
        require(prefix==len(rec["blocks"])*width and len(final["rows"])==old["expected"]
                and final["execution_id"]==old["execution_id"] and final["revision"]==old["revision"]
                and sorted(rec["blocks"])==sorted(final["blocks"])[:len(rec["blocks"])],
                "Checkpoint set or cache key changed")
        for key, sha in rec["blocks"].items():
            require(sha==final["blocks"][key]==w.file_hash(folder/"blocks"/label/key),
                    "Saved block changed after recovery")
        counts = compare_cache(final["rows"], prefix, width, saved_entries(backups, rec, mid))
        results.append(dict(model=mid, old_attempt=state["attempt"], final_attempt=log["attempt"],
                            saved_blocks=len(rec["blocks"]), remaining_blocks=len(final["blocks"])-len(rec["blocks"]),
                            original_platform=platform["determinism"], final_platform=log["agreement"],
                            short_checks=[t["matches"] for t in checks], snapshot=path.name,
                            snapshot_sha256=w.file_hash(path), **counts))
    require(results, "No preserved D reader snapshots")
    return dict(cohort="test-d", protocol=proof["protocol"], verified=True, attempts=results,
                score_sha256=proof["sha256"]["score"], evidence_sha256=w.file_hash(folder/"evidence.json"),
                verifier=w.file_hash(Path(__file__)))


if __name__ == "__main__":
    root = w.OUT/"test-d"
    report = verify(root, design.ROOT.parent/"cache/dialects_v2/recovery-test-d-20261213")
    w.save(root/"recovery.json", report, exclusive=True)
    for row in report["attempts"]:
        print(row["model"], row["saved_blocks"], row["remaining_blocks"], row["preserved_prompts"],
              row["partial_prompts"], row["disagreements"], row["short_checks"])
