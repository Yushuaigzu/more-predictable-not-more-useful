"""Freeze a complete, verified V2 cohort. No cache databases or endpoint credentials."""
import argparse
from pathlib import Path
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from zipfile import ZIP_DEFLATED,ZipFile

from . import design as d,worker as w
from .audit import require


ROOT=d.ROOT.parent


def hash_inside(z,name):
    with z.open(name) as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def verify(folder):
    archive=folder/"records.zip"
    sums=(folder/"SHA256SUMS").read_text().splitlines()
    listed={}
    for item in sums:
        sha,name=item.split("  ",1)
        require(Path(name).name==name and name not in listed,"Bad manifest")
        listed[name]=sha
    require(sorted(listed)==sorted(p.name for p in folder.iterdir() if p.name!="SHA256SUMS"),"Archive inventory")
    for name,sha in listed.items():
        require(w.file_hash(folder/name)==sha,"Changed artifact "+name)
    with ZipFile(archive) as z:
        manifest=json.loads(z.read("SHA256.json"))
        require(sorted(z.namelist())==sorted([*manifest,"SHA256.json"]),"Unexpected archive contents")
        for name,sha in manifest.items():
            require(not Path(name).is_absolute() and ".." not in Path(name).parts and
                    hash_inside(z,name)==sha,"Corrupt record "+name)
        read=lambda k:json.loads(z.read(k+".json"))
        lock=read("lock")
        spec=read("protocol")
        score=read("score")
        receipt=read("receipt")
        independent=read("independent")
        if "evidence.json" in manifest:
            audit=read("evidence")
            require(audit["verified"] and audit["protocol"]==lock["protocol"] and
                    all(manifest[k+".json"]==sha for k,sha in audit["sha256"].items()),
                    "Detached verification manifest")
        require(receipt["score"]==manifest["score.json"]==independent["score_sha256"] and
                receipt["verified"]==manifest["verified.json"] and independent["verified"] and
                read("verified")["verified"] and read("cache_audit")["score_sha256"]==receipt["score"],
                "Verification not bound to the same scores")
        require(spec["protocol"]==lock["protocol"]==receipt["protocol"]==score["protocol"]
                and spec["design"]["n"]==lock["n"]==score["n"]==independent["n"],"Lock mismatch")
        require(len(read("deployments")["attempts"])==(6 if spec["split"] in ("notation","bridge","order") else 12) and
                read("deployments")["pending"]==[] and
                all(r["state"]=="done" and r["platform_pass"] and r["short_pairs"]>=49
                    for r in read("deployments")["attempts"].values()),"Incomplete deployment checks")
        hashes={**spec["inputs"],**score.get("analysis",{})}
        if "analysis_lock.json" in manifest:
            require(read("analysis_lock")["sha256"]==score["analysis"],"Wrong analysis version")
        for stage in (["read"] if spec["split"] in ("notation","bridge","order") else ["write","read"]):
            for mid in d.MODELS:
                name=stage+"_"+mid
                require(read(name+".done")["sha256"]==manifest[name+".json"] and
                        read(name+".done")["check"]==manifest["check_"+name+".json"],"Bad shard "+name)
    with ZipFile(folder/"frozen-code.zip") as z:
        require(z.comment.decode().strip()==lock["git"],"Mismatched source commit")
        for f,sha in hashes.items():
            paths=[k for k in z.namelist() if k.endswith("/"+f)]
            require(len(paths)==1 and hash_inside(z,paths[0])==sha,"Code archive mismatch "+f)
    return dict(files=len(manifest),split=spec["split"],n=lock["n"],records=independent["records"],
                data_sha256=listed["records.zip"],protocol=lock["protocol"])


def pack(source,destination):
    lock=w.load(source/"lock.json")
    proto=lock["protocol"]
    evidence=w.load(source/"independent.json")
    require(evidence["verified"] and (source/"receipt.json").is_file(),"Verify first")
    if source.name not in ("notation","bridge","order"):
        require(w.load(source/"diagnostics.json")["score_sha256"]==evidence["score_sha256"] and
                w.load(source/"notation_holdout.json")["score_sha256"]==evidence["score_sha256"],
                "Missing diagnostics")
    paths=sorted(source.rglob("*.json"))
    require(all(p.is_file() and not p.is_symlink() and p.resolve().is_relative_to(source.resolve())
                for p in paths),"Unexpected source")
    names={p.relative_to(source).as_posix():w.file_hash(p) for p in paths}
    with ZipFile(destination/"records.zip","x",compression=ZIP_DEFLATED,compresslevel=6) as z:
        for name in names:
            z.write(source/name,name)
        z.writestr("SHA256.json",json.dumps(names,indent=1,sort_keys=True)+"\n")
    head=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
    for path,ref in [("frozen-code.zip",lock["git"]),("review-code.zip",head)]:
        subprocess.run(["git","archive","--format=zip","--output="+str(destination/path),ref,
                        "docs/dialects_v2","idiolects/dialects_v2","idiolects/configs/models.yaml",
                        "idiolects/idiolects/llm.py","idiolects/idiolects/config.py","idiolects/idiolects/attribution.py",
                        "idiolects/tests/test_dialects_v2*.py"],cwd=ROOT,check=True)
    meta=dict(split=source.name,protocol=proto,git=lock["git"],review_git=head,
              worlds=lock["n"],records=evidence["records"],files=len(names))
    w.save(destination/"inventory.json",meta,exclusive=True)
    desc=("独立记法补充样本，仅作探索。" if source.name=="notation" else
          "同一事实的等长顺序对照，仅作探索。" if source.name=="order" else
          "重用 C 试验批材料做可解性诊断，原始作者笔记见 pilot-c 归档。" if source.name=="bridge" else
          "试验批只作校准，不并入正式估计。" if source.name.startswith("pilot") else
          "独立正式批，试验批数据另存。")
    (destination/"README.md").write_text(f"""# ACL02 · {source.name} 归档

共 {lock['n']} 个世界，{evidence['records']:,} 条阅读记录。{desc}

- records.zip 保存批次 JSON、原始答案、提示哈希、分块、必要的复测与执行信息、评分和核验结果。内部 SHA256.json 逐一校验。
- frozen-code.zip 保存调用前锁定的代码与计划。review-code.zip 另存复核时的分析与测试脚本。两者的提交号均见 inventory.json。
- 在本目录执行 `sha256sum -c SHA256SUMS` 可核对外层文件。另用项目命令 `python -m dialects_v2.freeze --verify 归档目录` 检查内部记录、代码与评分回执。
- 此包不包含模型权重、服务端缓存、凭据或运行环境。部署信息和缓存审计结果在记录中。原始运行目录另保留。
""")
    (destination/"SHA256SUMS").write_text("".join(w.file_hash(p)+"  "+p.name+"\n" for p in sorted(destination.iterdir())))


def freeze(split,pool=False):
    require(split.startswith(("pilot-","test-")) or split in ("notation","bridge","order"),"Unsupported cohort")
    require(Path(split).name==split,"Unexpected path")
    base=(ROOT/"data" if pool else ROOT)/"archives"
    base.mkdir(exist_ok=True,parents=True)
    final=base/("acl02-v2-"+split)
    if final.exists():
        result=verify(final)
        require(result["protocol"]==w.load(w.OUT/split/"lock.json")["protocol"],"Different archive")
        return result
    temp=Path(tempfile.mkdtemp(prefix=".freeze-",dir=base))
    try:
        pack(w.OUT/split,temp)
        result=verify(temp)
        os.rename(temp,final)
        return result
    finally:
        if temp.exists():
            shutil.rmtree(temp)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("target")
    p.add_argument("--pool",action="store_true")
    p.add_argument("--verify",action="store_true")
    a=p.parse_args()
    print(verify(Path(a.target)) if a.verify else freeze(a.target,a.pool),flush=True)
