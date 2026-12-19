import json
import sqlite3

import pytest

from dialects_v2 import cache_audit, recovery as r, tables, worker as w


def test_preserved_cache_is_bounded_by_first_unfinished_block():
    rows = [dict(prompt_sha256=k, raw="A") for k in "aaacde"]
    cache = {"a":("A",), "c":("A",)}
    counts = r.compare_cache(rows, 2, 2, cache)
    assert counts == dict(complete_prompts=1, partial_prompts=1, preserved_prompts=2, disagreements=0)
    with pytest.raises(ValueError, match="Unaccounted"):
        r.compare_cache(rows, 2, 2, {"c":("A",)})
    with pytest.raises(ValueError, match="Unaccounted"):
        r.compare_cache(rows, 2, 2, {**cache,"d":("A",)})
    with pytest.raises(ValueError, match="disagrees"):
        r.compare_cache(rows, 2, 2, {**cache,"c":("B",)})


def test_closed_cache_is_read_from_disposable_copy_with_wal(tmp_path):
    root = tmp_path/"j_attempt_2"
    root.mkdir()
    name = "j.sqlite"
    source = root/name
    entry = dict(request=dict(temperature=0, messages=[dict(content="Which?")], sample=0, max_tokens=1,
                              kind="v2c_read_one", extra=dict(allowed_token_ids=cache_audit.b.TOKENS["M6"][:4])),
                 letter="B", response=dict(model=cache_audit.config.models()["M6"]["hf_id"],
                                          usage=dict(prompt_tokens=12,completion_tokens=1),
                                          choices=[dict(finish_reason="length")]))
    db = sqlite3.connect(source)
    try:
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("CREATE TABLE cache (k TEXT PRIMARY KEY, v TEXT)")
        db.execute("INSERT INTO cache VALUES (?, ?)", ("abc",json.dumps(entry)))
        db.commit()
        files = {p.name:w.file_hash(p) for p in root.iterdir()}
        assert name+"-wal" in files
        record = dict(job="j",old_status=dict(attempt=2),cache=files)
        data = r.saved_entries(tmp_path,record,"M6")
        assert data == {r.design.digest("Which?"):("B",12,1,1,"length")}
        assert files == {p.name:w.file_hash(p) for p in root.iterdir()}
        record["cache"][name] = "wrong"
        with pytest.raises(ValueError, match="Changed preserved cache"):
            r.saved_entries(tmp_path,record,"M6")
    finally:
        db.close()


def test_resume_audit_includes_both_platforms_and_preserves_hashes(tmp_path,monkeypatch):
    root = tmp_path/"test-d"
    p = "0123456789"
    job = "mi2_test-d_"+p+"_read_M5"
    model = dict(model="M5",revision="r",execution_id="e")
    old = dict(**model,protocol=p,stage="read",host="x",job=job,workers=1,n=4,expected=8)
    proof = dict(cohort="test-d",verified=True,protocol=p,worlds=8)
    summary = dict(protocol=p)
    platform = dict(revision="r",execution_id="e",resolve=True,smoke=True,cache_gpu_calls=0,
                    cache_replayed=83,determinism=.995)
    launch = dict(number=1,platform=platform,revision="r",max_num_seqs="1",seed="13",dtype="bfloat16")
    attempts = {"read_M5":dict(attempt=3,agreement=.99,attempts=[launch],platform_pass=True)}
    tests = [dict(stage="read",model="M5",accepted=True,started_ns=k*10**9,matches=49,blocks=1)
             for k in (5,600)]
    rows = [dict(prompt_sha256=k,raw="A") for k in "abcdefgh"]
    piece = root/"blocks/read_M5/0000.json"
    w.save(piece, rows[:4])
    prefix = {"0000.json":w.file_hash(piece)}
    both = {**prefix,"0004.json":"new"}
    w.save(root/"read_M5.json",dict(**model,rows=rows,blocks=both))
    w.save(root/"read_M5.done.json",dict(sha256=w.file_hash(root/"read_M5.json")))
    for name, record in {
        "verified":dict(shards={"read_M5.done.json":w.file_hash(root/"read_M5.done.json")}),
        "preflights":dict(attempts=tests), "deployments":dict(attempts=attempts),
        "score":summary, "protocol":dict(lookups_per_reader_world=1),
    }.items():
        target=root/(name+".json")
        w.save(target,record)
        proof.setdefault("sha256",{})[name] = w.file_hash(target)
    w.save(root/"evidence.json",proof)
    source = root/"attempts/read_M5_recovery_1.json"
    w.save(source,dict(old_progress=old,old_status=dict(model="M5",host="x",attempt=1),job=job,
                       claim_free=True,cache_lock_free=True,protocol=p,recovered_at=501,
                       last_heartbeat=10,last_server_log=9,blocks=prefix))
    monkeypatch.setattr(r,"saved_entries",lambda *a:{k:("A",) for k in "abcde"})
    verified = r.verify(root,tmp_path)
    w.save(root/"recovery.json",verified)
    table = tables.recovery_checks(root)[0][1]
    assert table[1] == ["M5",1,3,1,1,5,1,0,"99.5%","99.0%","49/50、49/50"]
    w.save(piece,[])
    with pytest.raises(ValueError, match="Saved block changed"):
        r.verify(root,tmp_path)
    w.save(source,{})
    with pytest.raises(ValueError, match="Changed recovery snapshot"):
        tables.recovery_checks(root)
