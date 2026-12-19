"""只读校验 data 的交付清单。仅依赖 Python 3.11+ 标准库。"""
import argparse
import csv
import hashlib
import io
import os
import re
import stat
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath

MANIFEST = "MANIFEST.tsv"
DEFAULT = Path(__file__).resolve().parents[1] / "data"


def fail(message):
    raise ValueError(message)


def independent(info, path):
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        fail(f"发现链接或非常规文件 {path}")


def contents(root):
    def scan(parent):
        with os.scandir(parent) as members:
            for item in members:
                path = Path(item.path)
                if item.is_dir(follow_symlinks=False):
                    yield from scan(path)
                    continue
                independent(item.stat(follow_symlinks=False), path)
                yield path.relative_to(root).as_posix()

    return set(scan(root))


def parse(data):
    rows = csv.reader(io.StringIO(data.decode("utf-8-sig"), newline=""), delimiter="\t")
    if next(rows, []) != ["相对路径", "字节数", "SHA-256"]:
        fail("清单列名应为 相对路径、字节数、SHA-256")
    inventory = {}
    for key, count, digest in rows:
        path = PurePosixPath(key)
        if (not path.parts or path.is_absolute() or str(path) != key or ".." in path.parts
                or key == MANIFEST or any(c in key for c in "\\\t\r\n\0:") or key in inventory):
            fail(f"路径重复或无效 {key!r}")
        if not re.fullmatch(r"0|[1-9][0-9]*", count) or not re.fullmatch("[0-9a-f]{64}", digest):
            fail(f"长度或摘要无效 {key}")
        inventory[key] = int(count), digest
    if not inventory:
        fail("清单没有文件")
    return inventory


def check(root, jobs, allow_runs=False, pin=None):
    if root.resolve() != root or not root.is_dir():
        fail("请指定真实的数据目录，路径中不能含符号链接")
    manifest = root / MANIFEST
    independent(manifest.lstat(), manifest)
    data = manifest.read_bytes()
    seal = hashlib.sha256(data).hexdigest()
    if pin and pin != seal:
        fail("清单本身的 SHA-256 与指定值不符")
    expected = parse(data)
    known = {name.split("/")[1] for name in expected if name.startswith("acceptance/")}
    actual = contents(root) - {MANIFEST}
    absent = sorted(expected.keys() - actual)
    if absent:
        fail(f"缺少 {len(absent)} 件，首项为 {absent[0]}")
    extra = sorted(actual - expected.keys())
    for key in extra:
        path = key.split("/")
        if not (allow_runs and len(path) >= 3 and path[0] == "acceptance" and path[1] not in known):
            fail(f"发现清单外文件 {key}")

    def verify(name):
        path = root / name
        with path.open("rb") as stream:
            start = os.fstat(stream.fileno())
            independent(start, path)
            value = hashlib.file_digest(stream, "sha256").hexdigest()
            end = os.fstat(stream.fileno())
            if (start.st_size, start.st_mtime_ns) != (end.st_size, end.st_mtime_ns):
                fail(f"读取期间文件变化 {name}")
            if (end.st_size, value) != expected[name] or stream.tell() != end.st_size:
                fail(f"字节数或 SHA-256 不符 {name}")
            return end.st_size

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        total = sum(pool.map(verify, expected))
    if manifest.read_bytes() != data or contents(root) != actual | {MANIFEST}:
        fail("校验期间清单或文件集合发生变化")
    print(f"{MANIFEST}  SHA-256  {seal}")
    print(f"通过 {len(expected):,} 件，共 {total:,} 字节，不含清单自身。")
    if extra:
        names = sorted({key.split("/")[1] for key in extra})
        print(f"清单生成后新增的批次有 {'、'.join(names)}。其中 {len(extra)} 件未计入校验。")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=os.environ.get("IDIOLECTS_DATA_ROOT", DEFAULT),
                        help="数据目录，默认为与代码并列的 data")
    parser.add_argument("--jobs", type=int, choices=range(1, 9), default=4, help="并发读取的文件数")
    parser.add_argument("--sha256", help="给定可信的清单摘要时一并核对")
    parser.add_argument("--允许新批次", action="store_true", help="仅允许在acceptance中新建批次，不允许修改既有批次")
    args = parser.parse_args()
    try:
        check(args.root.absolute(), args.jobs, args.允许新批次, args.sha256)
    except (OSError, ValueError, csv.Error) as error:
        parser.exit(1, f"校验失败。{error}\n")


if __name__ == "__main__":
    main()
