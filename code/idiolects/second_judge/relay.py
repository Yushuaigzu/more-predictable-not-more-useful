"""Local relay for public pinned J2 files. Stdout is a credential-free progress stream.

Run locally in code/idiolects with an existing SSH alias. No weight
file is staged locally. The receiver checks available space and every digest.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
import re
import shlex
import subprocess as sp
import time
import urllib.error
import urllib.parse
import urllib.request

from scoring_common import ROOT, REPORTS, dump, require, utc
from . import HF_ID, REVISION
from .artifacts import files

SSH = ["ssh", "-T", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes", "-o",
       "UpdateHostKeys=no", "-o", "UserKnownHostsFile=~/.ssh/known_hosts", "-o", "ForwardAgent=no",
       "-o", "ClearAllForwardings=yes", "-o", "ConnectTimeout=25", "-o", "ServerAliveInterval=25",
       "-o","ServerAliveCountMax=6", "-o", "Compression=no"]
CMD = ('set -eu; umask 077; cd "$HOME/project/code/idiolects"; '
       'export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1; '
       'exec "$HOME/project/environments/client/bin/python" -B -u -m second_judge.artifacts ')


def source(name, offset, size, index):
    base="https://huggingface.co/"+HF_ID+"/resolve/"+REVISION+"/"+urllib.parse.quote(name)
    if index:
        base+="?download=true&attempt="+str(index)
    headers={"Accept-Encoding":"identity"}
    if offset:
        headers["Range"]=f"bytes={offset}-"
    req=urllib.request.Request(base,headers=headers)
    stream=urllib.request.urlopen(req,timeout=180)
    try:
        require(stream.geturl().startswith("https://"),"Only TLS downloads")
        if offset:
            require(stream.status==206 and stream.headers.get("Content-Range","").startswith(f"bytes {offset}-"),
                    "Range rejected")
        else:
            require(stream.status in (200,206),"Unexpected transfer status")
        if stream.headers.get("Content-Length"):
            require(int(stream.headers["Content-Length"]) == size-offset, "Wrong response size")
        return stream
    except Exception:
        stream.close()
        raise


def send(alias, name, meta, attempts):
    start=time.monotonic()
    moved=0
    size=meta["size"]
    attempt=0
    stalled=0
    best=-1
    # Large public responses sometimes close before EOF. Count consecutive
    # stalls separately from retries that advanced a verified server offset.
    while stalled < attempts and attempt < 128:
        # Both output streams stay inside the process. Only whitelisted status lines are reported.
        proc=sp.Popen([*SSH,alias,CMD+"receive "+shlex.quote(name)],stdin=sp.PIPE,
                      stdout=sp.PIPE,stderr=sp.DEVNULL,bufsize=1024*1024)
        try:
            status=proc.stdout.readline().strip()
            if status==b"verified" and proc.wait(timeout=60)==0:
                print(utc(),name,"previously verified",flush=True)
                return size
            require(status.isdigit(),"No receiver acknowledgement")
            offset=int(status)
            require(0<=offset<=size,"Bad remote offset")
            if best<0 or offset>=best+8*1024**2:
                best=offset
                stalled=0
            print(utc(),name,"attempt",attempt+1,"resume byte",offset,"of",size,flush=True)
            if offset<size:
                with source(name,offset,size,attempt) as src:
                    next_report=offset+256*1024**2
                    while offset<size:
                        buf=src.read(min(1024**2,size-offset))
                        if not buf:
                            break
                        proc.stdin.write(buf)
                        offset+=len(buf)
                        moved+=len(buf)
                        if offset>=next_report:
                            rate=moved/max(.001,time.monotonic()-start)/1e6
                            print(utc(),name,"byte",offset,"of",size,"MB/s",round(rate,2),flush=True)
                            next_report+=256*1024**2
            proc.stdin.close()
            end=proc.stdout.readline().strip()
            require(proc.wait(timeout=900)==0 and end==b"verified", "Incomplete transfer or hash mismatch")
            print(utc(),name,"verified",size,"bytes",round(time.monotonic()-start,2),"seconds",flush=True)
            return size
        except Exception as exc:
            print(utc(),name,"transfer interrupted",type(exc).__name__,getattr(exc,"code",""),flush=True)
        finally:
            if not proc.stdin.closed:
                try:
                    proc.stdin.close()
                except OSError:
                    pass
            if proc.poll() is None:
                try:
                    proc.wait(timeout=120)
                except sp.TimeoutExpired:
                    proc.terminate()
                    proc.wait(timeout=30)
            proc.stdout.close()
        attempt+=1
        stalled+=1
        if stalled<attempts:
            time.sleep(min(120,3*2**(stalled-1)))
    raise RuntimeError("Transfer incomplete: "+name)


def main():
    args=argparse.ArgumentParser()
    args.add_argument("--alias",required=True)
    args.add_argument("--workers",type=int,default=4)
    args.add_argument("--attempts",type=int,default=8)
    args.add_argument("--shards",nargs="+",type=int,choices=range(1,15),
                      help="Transfer only these pinned shards. A full run still verifies the whole manifest.")
    args.add_argument("--job",required=True)
    a=args.parse_args()
    require(re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]+",a.alias) and a.job.isdecimal(),"Use a configured alias and numeric job")
    require(1<=a.workers<=8 and 1<=a.attempts<=10,"Invalid worker or retry count")
    require((ROOT / "code" / "idiolects").is_dir(), "Run the relay locally")
    manifest=files()
    result=dict(job=a.job,start=utc(),pid=os.getpid(),verified_bytes=0,verified=[],errors={},complete=False)
    if a.shards:
        require(len(a.shards)==len(set(a.shards)), "Repeated shard")
        result["shards"]=a.shards
        names=[f"model-{index:05d}-of-00014.safetensors" for index in a.shards]
        manifest={name:manifest[name] for name in names}
    record=REPORTS/f"J2_transfer_{a.job}.json"
    require(not record.exists(),"Use a fresh job number")
    dump(record,result)
    test=sp.run([*SSH,a.alias,CMD+"prepare"],stdin=sp.DEVNULL,capture_output=True,timeout=120)
    require(test.returncode==0 and test.stdout.startswith(b"Free bytes"),"Server space or identity check failed")
    print(utc(),"remote disk and manifest checked",flush=True)
    order=sorted(manifest,key=lambda n:(n.endswith(".safetensors"),n))
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        tasks={pool.submit(send,a.alias,n,manifest[n],a.attempts):n for n in order}
        for task in as_completed(tasks):
            n=tasks[task]
            try:
                result["verified_bytes"]+=task.result()
                result["verified"].append(n)
            except Exception as exc:
                result["errors"][n]=type(exc).__name__
            dump(record,result)
    result.update(end=utc(),complete=set(result["verified"])==set(manifest))
    dump(record,result)
    require(result["complete"],"Some transfers were interrupted. Resume from server file offsets.")
    print(utc(),"all requested files received and verified",flush=True)


if __name__=="__main__":
    main()
