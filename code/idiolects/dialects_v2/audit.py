"""Read V1 only through its immutable archive. No live inputs or model calls."""
import io
import json
import hashlib
from pathlib import Path
import zipfile

from idiolects import config
from . import design as d
from .worker import OUT, save, file_hash

NAME = "acl02-v1-20261212-8bc86f2"
SERVER = "2ac2bf9d6a2a7dfbb85c6d12e207a54c0513ce3ebd888f864d3af4aa909c3b1d"
LOCAL = "68c42de981147e422fb6b4989606f4ee11c7d333a23c1724ac46e8c9555658a2"
TASKS = ["alfworld", "musique", "longmemeval"]
BASE = d.ROOT.parent / "archives" / NAME
if not (BASE / "server.zip").exists():
    BASE = d.ROOT.parent / "data" / "archives" / NAME
RESULT = "idiolects/results/"


def require(condition, msg):
    if not condition:
        raise ValueError(msg)


def snapshot():
    p = BASE / "server.zip"
    with p.open("rb", buffering=2**22) as f:
        b = f.read()
    require(hashlib.sha256(b).hexdigest() == SERVER, "V1 checksum mismatch")
    return zipfile.ZipFile(io.BytesIO(b))


def rows(z, name):
    with z.open(RESULT + name) as stream:
        for line in stream:
            yield json.loads(line)


def cases(z, t, split):
    with z.open(f"idiolects/data/instances/{t}/{split}.jsonl") as f:
        return [json.loads(x) for x in f]


def primary(t, i):
    return t != "longmemeval" or not i.endswith("_abs")


def key(r):
    return r["task"], r["instance_id"], r["writer"], r["reader"]


def audit():
    local = BASE / "local.zip"
    if local.is_file():
        require(file_hash(local) == LOCAL, "Local snapshot changed")
    with snapshot() as z:
        manifest = json.loads(z.read("ARCHIVE_MANIFEST.json"))
        prereg = z.read("docs/prereg_v1.md").decode()
        expected = set()
        info = {}
        for t, n in zip(TASKS, [300, 400, 300]):
            groups = []
            for split, count in (("dev", 60), ("test", n)):
                p = f"idiolects/data/instances/{t}/{split}.jsonl"
                h = hashlib.sha256(z.read(p)).hexdigest()
                require(h in prereg, p)
                ids = [x["instance_id"] for x in cases(z, t, split)]
                require(len(set(ids)) == len(ids) == count, p)
                g = {i.rsplit("-c", 1)[0] if t == "alfworld" else i for i in ids}
                if t == "alfworld":
                    require(all({v+"-c1", v+"-c2"} <= set(ids) for v in g), "ALF pair")
                groups.append(g)
                info[t+"/"+split] = dict(n=len(ids), groups=len(g), sha256=h)
                if split == "test":
                    expected.update((t, i, w, r) for i in ids for w in d.MODELS for r in d.MODELS)
            require(not groups[0] & groups[1], "Split overlap " + t)
        for name in ["E4/runs.jsonl", "E12/xsur.jsonl"]:
            keys = [key(x) for x in rows(z, name)]
            require(len(keys) == len(expected) and set(keys) == expected, name)
        keys = [(r["task"], r["instance_id"], r["writer"]) for r in rows(z, "E4/summaries.jsonl")]
        require(len(keys) == 6000 and set(keys) == {k[:3] for k in expected}, "Summary keys")
        for m in d.MODELS:
            old = json.loads(z.read(RESULT + f"E0/model_{m}.json"))
            require(old["revision"] == config.models()[m]["revision"] and old["determinism"] >= .98, m)
        primary_n = sum(primary(*k[:2]) for k in expected)
        require(primary_n == 35352, "Primary split")
        pilot = d.worlds()
        report = dict(status="verified", source_sha256=SERVER, git_head=manifest["head"],
                      prereg=manifest["prereg"], splits=info, raw=len(expected),
                      primary=primary_n, summaries=len(keys), pilot=d.audit(pilot))
        save(OUT / "audit.json", report, exclusive=True)
        return report


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
