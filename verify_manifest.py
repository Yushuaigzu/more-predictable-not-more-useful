#!/usr/bin/env python3
"""Check this release against MANIFEST.sha256. Standard library only."""
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "MANIFEST.sha256"


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    missing = mismatched = 0
    listed = set()
    for lineno, line in enumerate(MANIFEST.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            expected, rel = line.split("  ", 1)
        except ValueError:
            print(f"bad manifest line {lineno}: {line!r}")
            return 2
        listed.add(rel)
        p = ROOT / rel
        if not p.is_file():
            print("MISSING", rel)
            missing += 1
        elif digest(p) != expected:
            print("MISMATCH", rel)
            mismatched += 1
    extra = []
    for p in ROOT.rglob("*"):
        if not p.is_file():
            continue
        rel = p.relative_to(ROOT).as_posix()
        if rel in listed or p.name == MANIFEST.name:
            continue
        if ".git" in p.parts or "__pycache__" in p.parts:
            continue
        if p.suffix == ".pyc" or p.name == ".DS_Store":
            continue
        extra.append(rel)
    for rel in sorted(extra):
        print("EXTRA", rel)
    print(f"manifest: {len(listed)} files; missing {missing}, mismatched {mismatched}, extra {len(extra)}")
    return 1 if (missing or mismatched or extra) else 0


if __name__ == "__main__":
    sys.exit(main())
