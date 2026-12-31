#!/usr/bin/env python3
"""Verify the content and file list of this release. Standard library only."""
import hashlib
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT/'MANIFEST.sha256'


def main():
    listed = set()
    failed = 0
    for number, line in enumerate(MANIFEST.read_text(encoding='utf-8').splitlines(),1):
        entry = re.fullmatch(r'([0-9a-f]{64})  (.+)',line)
        if not entry:
            raise ValueError(f'Malformed manifest entry at line {number}')
        expected, name = entry.groups()
        path = ROOT/name
        if (name in listed or name == MANIFEST.name or Path(name).is_absolute() or
            '..' in Path(name).parts or Path(name).as_posix() != name or
            path.resolve() != path or not path.is_relative_to(ROOT)):
            raise ValueError(f'Invalid or duplicate path at line {number}')
        listed.add(name)
        if not path.is_file():
            print('MISSING',name)
            failed += 1
        else:
            with path.open('rb') as f:
                if hashlib.file_digest(f,'sha256').hexdigest() != expected:
                    print('MISMATCH',name)
                    failed += 1
    for p in ROOT.rglob('*'):
        rel = p.relative_to(ROOT)
        if rel.parts[0]=='.git' or '__pycache__' in rel.parts or p.suffix=='.pyc' or p.name=='.DS_Store':
            continue
        if p != MANIFEST and (p.is_file() or p.is_symlink()) and rel.as_posix() not in listed:
            print('EXTRA',rel)
            failed += 1
    print(f'Manifest checked {len(listed)} files, {failed} problems.')
    return int(bool(failed) or not listed)


if __name__ == '__main__':
    sys.exit(main())
