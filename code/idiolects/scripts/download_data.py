"""Download public benchmark artifacts and record their exact SHA-256 hashes."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import zipfile

import requests

ROOT = Path(__file__).resolve().parents[1]


def fetch(url: str, dest: Path) -> None:
    if dest.exists():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, stream=True, timeout=(30, 180)) as response:
        response.raise_for_status()
        with tmp.open("wb") as out:
            for block in response.iter_content(4 * 1024 * 1024):
                out.write(block)
    tmp.replace(dest)


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def extract(path: Path, dest: Path) -> None:
    with zipfile.ZipFile(path) as archive:
        for member in archive.infolist():
            target = (dest / member.filename).resolve()
            if not target.is_relative_to(dest.resolve()):
                raise ValueError("Unsafe archive path")
        archive.extractall(dest)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=["alfworld", "musique", "longmemeval"])
    ap.add_argument("--root", type=Path, default=ROOT / "data" / "raw")
    args = ap.parse_args()
    out = args.root / args.task
    out.mkdir(parents=True, exist_ok=True)
    provenance = []
    if args.task == "longmemeval":
        repo = "xiaowu0162/longmemeval-cleaned"
        r = requests.get(f"https://huggingface.co/api/datasets/{repo}", timeout=30)
        r.raise_for_status()
        revision = r.json()["sha"]
        url = f"https://huggingface.co/datasets/{repo}/resolve/{revision}/longmemeval_s_cleaned.json"
        target = out / "longmemeval_s.json"
        fetch(url, target)
        rows = json.loads(target.read_text())
        assert len(rows) == len({r["question_id"] for r in rows})
        provenance.append(dict(url=url, revision=revision, path=target.name,
                               sha256=digest(target), records=len(rows)))
    elif args.task == "musique":
        import gdown
        target = out / "official_data.zip"
        url = "https://drive.google.com/uc?id=1tGdADlNjWFaHLeZZGShh2IRcpO6Lv24h"
        if not target.exists():
            result = gdown.download(url, str(target) + ".part", quiet=False)
            if not result:
                raise RuntimeError("Official MuSiQue download failed")
            Path(result).replace(target)
        with zipfile.ZipFile(target) as archive:
            name = next(n for n in archive.namelist() if n.endswith("musique_ans_v1.0_dev.jsonl"))
            (out / "musique_ans_v1.0_dev.jsonl").write_bytes(archive.read(name))
        provenance.append(dict(url=url, path=target.name, sha256=digest(target)))
    else:
        for name, version in [("json_2.1.1_json.zip", "0.2.2"),
                              ("json_2.1.1_pddl.zip", "0.2.2"),
                              ("json_2.1.3_tw-pddl.zip", "0.4.2")]:
            url = f"https://github.com/alfworld/alfworld/releases/download/{version}/{name}"
            target = out / name
            fetch(url, target)
            extract(target, out)
            provenance.append(dict(url=url, path=name, sha256=digest(target)))
    (out / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps({"task": args.task, "artifacts": provenance}, indent=2), flush=True)


if __name__ == "__main__":
    main()
