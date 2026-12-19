"""Check the first E4 call only, using read-only in-memory SQLite snapshots."""
from collections import defaultdict
from contextlib import closing, contextmanager
import json
from pathlib import Path
import sqlite3

from idiolects import config
from scoring_common import ROOT, REPORTS, dump, require, server_only, sha, utc
from .materials import inventory, jobs, comparison_sample, manifest


def payload(job, mid):
    """Exactly the fields in idiolects.llm.LLM.chat before its cache lookup."""
    model = manifest(job.task)["models"][mid]
    extra = dict(model.get("extra_body") or {})
    if model.get("chat_kwargs"):
        extra["chat_template_kwargs"] = model["chat_kwargs"]
    if job.context == "H2":
        factor = config.load("tasks")["writer"]["max_tokens_factor"]
        max_tokens = max(256, int(factor*config.budget_words(job.task, "medium")))
    else:
        require(job.context == "R", "No original H1 call")
        key = "max_tokens_answer" if job.task == "longmemeval" else "max_tokens_step"
        max_tokens = config.load("tasks")["decoding"][key]
    return dict(kind="chat", messages=job.messages(), max_tokens=max_tokens, temperature=0.0,
                top_p=1.0, stop=None, extra=extra, sample=0)


def compute_key(model, req):
    ident = dict(hf_id=model["hf_id"], rev=model["revision"], execution_id=model["execution_id"], **req)
    return sha(json.dumps(ident, sort_keys=True))


@contextmanager
def copy_readonly(path):
    """Committed immutable source. Never change WAL mode on an archived project cache."""
    require(path.is_file(), "Missing SQLite file " + path.name)
    wal = path.with_name(path.name+"-wal")
    require(not wal.exists() or not wal.stat().st_size, "Uncheckpointed source " + path.name)
    before = (path.stat().st_size, path.stat().st_mtime_ns)
    with closing(sqlite3.connect(":memory:")) as copy:
        with closing(sqlite3.connect(path.resolve().as_uri()+"?mode=ro&immutable=1",uri=True)) as src:
            src.backup(copy)
        require(before == (path.stat().st_size, path.stat().st_mtime_ns), "Cache changed")
        copy.execute("PRAGMA query_only=ON")
        yield copy


def shard(path, job, mid):
    if job.context == "H2":
        return path / f"e4_write_{job.task}_{mid}.sqlite"
    split = path / f"e4_read_{job.task}_{mid}_w{job.writer}.sqlite"
    return split if split.is_file() else path / f"e4_read_{job.task}_{mid}.sqlite"


def compare(db, job, mid):
    model = manifest(job.task)["models"][mid]
    request = payload(job, mid)
    key = compute_key(model, request)
    hit = db.execute("SELECT v FROM cache WHERE k=?", (key,)).fetchone()
    record = dict(task=job.task, instance_id=job.instance_id, writer=job.writer, model=mid,
                  context=job.context, key=key, prompt_sha256=sha(job.prompt()), exact_key=False,
                  matched=False)
    if hit is not None:
        value = json.loads(hit[0])
        record["exact_key"] = True
        record["matched"] = (value["request"] == request and value["model"] == model["hf_id"]
                             and value["revision"] == model["revision"]
                             and value.get("execution_id") == model["execution_id"])
    elif job.context=="R" and job.task=="alfworld":
        # The runbook permits a check through the note, even when the observation differs.
        prefix = job.before+job.note
        for stored_key, text in db.execute("SELECT k,v FROM cache"):
            v = json.loads(text)
            req = v["request"]
            messages = req.get("messages", [])
            if len(messages)!=1 or messages[0]["role"]!="user":
                continue
            content = messages[0]["content"]
            if (content.startswith(prefix) and compute_key(model, req)==stored_key and
                {**req, "messages":job.messages()} == request and
                v["model"]==model["hf_id"] and v["revision"]==model["revision"]):
                record.update(matched=True, stored_key=stored_key, prefix_sha256=sha(prefix),
                              through_note=True)
                break
    return record


def main():
    server_only()
    schedule = jobs()
    require(json.loads((REPORTS / "A2_schedule.json").read_bytes()) == inventory(schedule),
            "Control selection or materials changed")
    result = dict(start=utc(), checks={}, snapshots="read-only SQLite backups in memory")
    with copy_readonly(config.RESULTS / "llm_cache.sqlite") as db:
        result["main_cache_entries"] = db.execute("SELECT count(*) FROM cache").fetchone()[0]
    cache = ROOT / "cache/E4"
    for ctx, selected in comparison_sample(schedule).items():
        by_file = defaultdict(list)
        for job, mid in selected:
            by_file[shard(cache,job,mid)].append((job,mid))
        checks = []
        for path, calls in sorted(by_file.items()):
            with copy_readonly(path) as db:
                for job,mid in calls:
                    checks.append(dict(shard=path.name, **compare(db,job,mid)))
        report = dict(total=len(checks), matched=sum(x["matched"] for x in checks),
                      exact_keys=sum(x["exact_key"] for x in checks), records=checks)
        result["checks"][ctx] = report
        print(ctx, "exact keys",report["exact_keys"],"matched", report["matched"],"of",len(checks))
    result.update(end=utc(), passed=all(r["matched"]==r["total"]==50 for r in result["checks"].values()))
    dump(REPORTS / "A2_cache_checks.json", result)
    require(result["passed"], "Review failed E4 cache checks")


if __name__ == "__main__":
    main()
