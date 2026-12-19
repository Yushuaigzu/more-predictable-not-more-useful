import subprocess
import pytest

from dialects_v2 import freeze,worker as w,design as d


def test_archive_retains_lock_and_detects_corruption(tmp_path):
    folder=tmp_path/"notation"
    head=subprocess.check_output(["git","rev-parse","HEAD"],cwd=freeze.ROOT,text=True).strip()
    proto="test-only"
    w.save(folder/"lock.json",dict(n=8,protocol=proto,git=head))
    w.save(folder/"protocol.json",dict(protocol=proto,split="notation",design=dict(n=8),
                                      inputs={"design.py":w.file_hash(freeze.Path(d.__file__))}))
    w.save(folder/"score.json",dict(n=8,protocol=proto))
    w.save(folder/"verified.json",dict(n=8,protocol=proto,verified=True))
    sha=w.file_hash(folder/"score.json")
    w.save(folder/"receipt.json",dict(score=sha,verified=w.file_hash(folder/"verified.json"),protocol=proto))
    w.save(folder/"independent.json",dict(score_sha256=sha,n=8,records=48,verified=True))
    w.save(folder/"cache_audit.json",dict(score_sha256=sha))
    w.save(folder/"deployments.json",dict(pending=[],attempts={m:dict(state="done",platform_pass=True,
                                                                     short_pairs=50) for m in d.MODELS}))
    for m in d.MODELS:
        name="read_"+m
        w.save(folder/(name+".json"),dict(model=m))
        w.save(folder/("check_"+name+".json"),dict(model=m,matches=50))
        w.save(folder/(name+".done.json"),dict(sha256=w.file_hash(folder/(name+".json")),
                                            check=w.file_hash(folder/("check_"+name+".json"))))
    dest=tmp_path/"snapshot"
    dest.mkdir()
    freeze.pack(folder,dest)
    assert freeze.verify(dest)["records"]==48
    with (dest/"records.zip").open("ab") as archive:
        archive.write(b"changed")
    with pytest.raises(ValueError,match="Changed artifact"):
        freeze.verify(dest)
