"""Materialize pinned models, reusing cached files only after exact upstream hash checks."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import requests


CACHED_NAMES = {"S": "Phi-4", "M1": "Qwen3-8B", "M2": "Qwen3-14B", "M5": "Meta-Llama-3.1-8B-Instruct",
                "M6": "Gemma-3-12B", "J": "gpt-oss-20b"}


def checksum(path, artifact):
    lfs = artifact.get("lfs")
    expected = lfs["sha256"] if lfs else artifact["blobId"]
    size = path.stat().st_size
    if size != artifact["size"]:
        return False
    h = hashlib.sha256() if lfs else hashlib.sha1()
    if not lfs:
        h.update(f"blob {size}\0".encode())
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest() == expected


def download(repo, revision, artifact, path):
    tmp = path.with_name(path.name + ".part")
    error = None
    for endpoint in ["https://huggingface.co", "https://hf-mirror.com"]:
        url = f"{endpoint}/{repo}/resolve/{revision}/{artifact['rfilename']}"
        try:
            with requests.get(url, stream=True, timeout=(30, 180)) as response:
                response.raise_for_status()
                with tmp.open("wb") as f:
                    for block in response.iter_content(8 * 1024 * 1024):
                        f.write(block)
            if not checksum(tmp, artifact):
                raise ValueError(f"Hash mismatch: {artifact['rfilename']}")
            tmp.replace(path)
            return
        except Exception as exc:
            error = exc
    raise RuntimeError(f"Cannot download verified artifact {repo}/{artifact['rfilename']}: {error}")


def relevant(name, mid):
    if "/" in name:
        return False
    if name.endswith(".safetensors"):
        return name == "consolidated.safetensors" if mid == "M3" else name != "consolidated.safetensors"
    return name.startswith("tokenizer") or name.endswith((".json", ".model", ".jinja", ".py")) or name in ["merges.txt", "vocab.json", "LICENSE"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--dest", type=Path, required=True)
    ap.add_argument("--cached", type=Path)
    ap.add_argument("--models", default="S,M1,M5,M3,M2,M4,M6,J,P1,P2,X2,X3")
    args = ap.parse_args()
    manifests = json.loads(args.manifest.read_text())
    args.dest.mkdir(parents=True, exist_ok=True)
    failures = []
    for mid in args.models.split(","):
        m = manifests[mid]
        dest = args.dest / mid
        dest.mkdir(exist_ok=True)
        ready = dest / "VERIFIED.json"
        expected = {a["rfilename"] for a in m["siblings"] if relevant(a["rfilename"], mid)}
        prior = json.loads(ready.read_text()) if ready.exists() else {}
        if prior.get("revision") == m["revision"] and expected == {a["name"] for a in prior.get("files", [])}:
            print(mid, "already verified", flush=True)
            continue
        cached = args.cached / CACHED_NAMES[mid] if args.cached and mid in CACHED_NAMES else None
        report = dict(hf_id=m["hf_id"], revision=m["revision"], files=[], verified_at=time.time())
        try:
            for artifact in m["siblings"]:
                name = artifact["rfilename"]
                if not relevant(name, mid):
                    continue
                target = dest / name
                source = cached / name if cached else None
                if target.exists() and checksum(target, artifact):
                    origin = "existing verified file"
                elif source and source.is_file() and checksum(source, artifact):
                    if target.is_symlink() or target.exists():
                        target.unlink()
                    target.symlink_to(source.resolve())
                    origin = "verified cache"
                else:
                    if target.is_symlink():
                        target.unlink()
                    download(m["hf_id"], m["revision"], artifact, target)
                    origin = "verified download"
                report["files"].append(dict(name=name, size=artifact["size"],
                                             hash=artifact.get("lfs", {}).get("sha256", artifact.get("blobId")), origin=origin))
                print(mid, name, origin, flush=True)
            if not any(f["name"].endswith(".safetensors") for f in report["files"]):
                raise ValueError("No weights verified")
            ready.write_text(json.dumps(report, indent=2) + "\n")
            print(mid, "READY", flush=True)
        except Exception as exc:
            failures.append({"model": mid, "error": str(exc)})
            print(mid, "FAILED", str(exc), flush=True)
    (args.dest / "preparation_failures.json").write_text(json.dumps(failures, indent=2))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
