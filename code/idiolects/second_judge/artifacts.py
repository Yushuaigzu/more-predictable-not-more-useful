"""Verify a resumable transfer of the pinned J2 files into WORK. No credentials."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

import yaml

from scoring_common import (ROOT, CODE, MODELS, REPORTS, atom, dump, file_sha, locked, require,
                         server_only, utc)
from . import HF_ID, REVISION

MODEL = ROOT / "scoring_work" / "models" / "J2"
MANIFEST = REPORTS / "J2_manifest.json"
ORIGINAL = "43ee9ed7db1684f49275a0bd55de79fe358ecf1ae859515d276c382b32aa2bf5"
ROSTER = CODE / "configs/models.yaml"
MANIFEST_HASH = "de82ee320a9759d13185db35ea2c50341c6552d865a8094e381e6bc744ac1f75"


def files():
    require(file_sha(MANIFEST) == MANIFEST_HASH, "Pinned J2 manifest changed")
    data = json.loads(MANIFEST.read_bytes())
    require((data["model"],data["revision"],data["license"]) == (HF_ID,REVISION,"mit"),
            "Invalid model, revision or license")
    by_name = {f["rfilename"]:f for f in data["files"]}
    require(all(Path(name).name == name and name not in (".","..") for name in by_name), "Unsafe filename")
    require(sum(name.endswith(".safetensors") for name in by_name)==14, "Missing weight files")
    require(sum(f["size"] for f in by_name.values())==65152306459, "Unexpected total file size")
    return by_name


def hash_one(path, f):
    require(path.is_file() and not path.is_symlink() and path.stat().st_size == f["size"],
            "Bad artifact size " + f["rfilename"])
    h = hashlib.sha256() if "lfs" in f else hashlib.sha1(("blob %d\0" % f["size"]).encode())
    with path.open("rb") as src:
        for buf in iter(lambda:src.read(8*1024*1024),b""):
            h.update(buf)
    expected = f["lfs"]["sha256"] if "lfs" in f else f["blobId"]
    require(h.hexdigest()==expected, "Artifact hash mismatch " + f["rfilename"])
    return expected


def prepare():
    files()
    require(not MODEL.parent.is_symlink() and not MODEL.is_symlink(), "Invalid directory")
    require(MODEL.resolve().is_relative_to(ROOT), "Model outside WORK")
    free = shutil.disk_usage(ROOT).free
    require(free >= 100_000_000_000, "Less than 100 GB of free space")
    MODEL.mkdir(mode=0o700,parents=True,exist_ok=True)
    (ROOT/"runtime"/"j2").mkdir(exist_ok=True)
    dest = REPORTS/"J2_disk.json"
    if not dest.exists():
        dump(dest,dict(checked_utc=utc(),free_bytes=free,required_bytes=100_000_000_000,
                       manifest_sha256=file_sha(MANIFEST)))
    print("Free bytes",free,"OK",flush=True)


def receive(name):
    f = files()[name]
    require(MODEL.is_dir() and not MODEL.is_symlink() and (REPORTS/"J2_disk.json").is_file(),
            "First check disk space at the start of Stage 3")
    final = MODEL/name
    part = ROOT/"runtime"/"j2"/(name+".partial")
    mark = part.with_suffix(".verified")
    require(not final.is_symlink() and not part.is_symlink(), "Unsafe destination")
    with locked(part.with_suffix(".lock")):
        if final.is_file():
            if not (mark.is_file() and json.loads(mark.read_bytes())["mtime_ns"]==final.stat().st_mtime_ns
                    and final.stat().st_size==f["size"]):
                hash_one(final, f)
            print("verified",flush=True)
            return
        with part.open("ab") as stream:
            offset=stream.tell()
            require(offset <= f["size"], "Unexpected partial file size")
            print(offset,flush=True)
            while offset < f["size"]:
                b = sys.stdin.buffer.read(min(2**20,f["size"]-offset))
                if not b:
                    break
                stream.write(b)
                offset += len(b)
            stream.flush()
            os.fsync(stream.fileno())
        if offset<f["size"]:
            print("partial",offset,flush=True)
            raise SystemExit(2)
        try:
            digest = hash_one(part,f)
        except ValueError:
            part.rename(part.with_name(part.name+".bad-"+str(time.time_ns())))
            raise
        part.rename(final)
        dump(mark,dict(mtime_ns=final.stat().st_mtime_ns,size=f["size"],digest=digest,utc=utc()))
        print("verified",flush=True)


def add_roster():
    """Only append J2 to the already copied model mapping, preserve every old byte."""
    body = ROSTER.read_text()
    key = "  J2: "
    insert = (key + "{name: GLM-4-32B-0414, hf_id: " + HF_ID + ", revision: " + REVISION +
              ", family: glm, size: null, port: 8014, max_context: 32768}\n")
    # Remove exactly the inserted YAML and its blank separator on a recheck.
    original = body.replace(insert + "\n", "", 1)
    require(hashlib.sha256(original.encode()).hexdigest()==ORIGINAL, "Copied roster changed")
    before = yaml.safe_load(original)
    require(original.count("\nhost: localhost")==1, "Unexpected roster layout")
    revised = original.replace("\nhost: localhost","\n"+insert+"\nhost: localhost")
    require(body in (original,revised),"Unexpected J2 entry")
    after = yaml.safe_load(revised)
    judge = after["models"].pop("J2")
    require(before==after and judge["revision"]==REVISION, "Old entries changed")
    if body==original:
        atom(ROSTER,revised)
    saved = yaml.safe_load(ROSTER.read_text())
    require(saved["models"].pop("J2")==judge and saved==before, "Saved roster failed comparison")
    dump(REPORTS/"J2_roster.json",dict(original_sha256=ORIGINAL, new_sha256=file_sha(ROSTER),
         unchanged={m:before["models"][m]==saved["models"][m] for m in MODELS},
         all_old_fields_unchanged=saved==before, judge=judge,checked=utc()))


def finalize():
    items = files()
    verified=[]
    for name,f in items.items():
        dig=hash_one(MODEL/name,f)
        verified.append(dict(name=name,size=f["size"],hash=dig,
                             algorithm="sha256" if "lfs" in f else "git-blob-sha1"))
        print(utc(),name,"verified",flush=True)
    require("MIT" in (MODEL/"LICENSE").read_text(), "License check failed")
    cfg=json.loads((MODEL/"config.json").read_bytes())
    require(cfg["architectures"]==["Glm4ForCausalLM"],"Unexpected architecture")
    weights=json.loads((MODEL/"model.safetensors.index.json").read_bytes())
    require(set(weights["weight_map"].values())=={n for n in items if n.endswith(".safetensors")},
            "Weight index mismatch")
    result = dict(hf_id=HF_ID, revision=REVISION, files=verified, verified_at=utc(), license="mit",
                  architecture=cfg["architectures"][0],manifest_sha256=file_sha(MANIFEST))
    dump(MODEL/"VERIFIED.json",result)
    dump(REPORTS/"J2_verified.json",result)
    add_roster()


def lengths():
    from transformers import AutoTokenizer
    from .materials import questions, targets, distinct, control, render
    q=questions()
    pairs=distinct(targets(q))
    groups,_=control(q,pairs)
    extra=groups["gold"]+groups["swapped"]
    tok=AutoTokenizer.from_pretrained(str(MODEL),local_files_only=True,trust_remote_code=False)
    maxlen=0
    for p in pairs+extra:
        messages=[dict(role="user",content=render(q,p))]
        ids=tok.apply_chat_template(messages,tokenize=True,add_generation_prompt=True)
        maxlen=max(maxlen,len(ids))
    result=dict(unique_real=len(pairs),added_controls=len(extra),longest_prompt=maxlen,
                new_tokens=16,required_context=maxlen+16,max_context=32768,passed=maxlen+16<=32768)
    dump(REPORTS/"A3_prompt_lengths.json",result)
    print(result,flush=True)
    require(result["passed"],"J2 prompt exceeds maximum length")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("op",choices=("prepare","receive","finalize","lengths"))
    parser.add_argument("file",nargs="?")
    args=parser.parse_args()
    server_only()
    if args.op=="prepare":
        prepare()
    elif args.op=="receive":
        receive(args.file)
    elif args.op=="finalize":
        finalize()
        lengths()
    elif args.op=="lengths":
        lengths()
