"""Collect verified V2 reports and a source snapshot without copying the raw archives."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from zipfile import ZipFile, ZIP_DEFLATED

from . import audit, design, ledger, tables, worker as w
from .audit import require

ROOT = design.ROOT.parent
DEST = ROOT / "archives/acl02-v2-summary"
SOURCE = [
    "docs/dialects_v2", "idiolects/dialects_v2", "idiolects/analysis", "idiolects/configs",
    "idiolects/idiolects", "idiolects/tests/test_dialects_v2*.py", "idiolects/requirements.txt",
    *["idiolects/scripts/" + name + ".py" for name in (
        "compute_paper_diagnostics", "run_e19_protocol", "run_msq_reserve_intervention",
        "tier1_common", "tier2_common", "enqueue_e3", "enqueue_e4", "gpu_monitor")],
]
SUMMARY = ("STATUS.md", "Tracker.xlsx", "audit.json", "transfer.json", "normalizations.json",
           "review.json", "table_inventory.json", "refit.json", "ledger-test-d.json",
           "E1.json", "E2.json", "E3.json", "E9.json", "E10.json",
           "pairing/transfer.json", "pairing/predictor.json", "sensitivity.json")
META = ("protocol", "lock", "verified", "analysis_lock", "score", "receipt", "independent",
           "evidence", "preflights", "diagnostics", "notation_holdout", "cache_audit", "materials", "blocked",
           "recovery")
FIGURES = ("historical-evidence", "notation-transfer", "order-controls", "matched-handoff", "pair-transfer",
           "budget-sensitivity", "pilot-d/matched-handoff", "pilot-d/budget-sensitivity")
README = """# ACL02 第二轮结果汇总

先看 summary.zip 中的 docs/dialects_v2/FINDINGS.md。压缩包包含实验计划、结果、工作簿、论文图和计分与核验摘要。source.zip 另含分析代码、配置、测试及依赖脚本。可将两份压缩包解压到同一个新目录。它们含项目运行信息，仅供内部核验。

各批的原始分片、实验时锁定的代码和第一轮快照保存在各自归档。旧数据以第一轮 server.zip 为准。外部数据的链接需要完整工作区。模型权重、服务缓存、环境与凭据均不随附。

在当前目录运行 `sha256sum -c SHA256SUMS` 可检查外层文件。inventory.json 中 raw_archives 按项目根目录记录各批外部归档的相对路径和 SHA-256，in_summary 列出汇总包中各原件的哈希。完整校验步骤见 docs/dialects_v2/README.md。
"""


def inventory():
    data = w.OUT
    archives = DEST.parent
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    subprocess.run(["git", "diff", "--quiet", "HEAD", "--", *SOURCE], cwd=ROOT, check=True)
    proof = w.load(data/"test-d/evidence.json")
    check = w.load(data/"ledger-test-d.json")
    require(proof["verified"] and proof["worlds"] == check["formal_worlds"]
            and check["verified"] and check["through"] == "test-d"
            and check["cohorts"]["test-d"]["protocol"] == proof["protocol"]
            and check["cohorts"]["test-d"]["score_sha256"] == proof["sha256"]["score"]
            and all(check["cohorts"][s].get("worktree_files_matched", 0) > 0
                    for s in ("order", "pilot-d", "test-d")), "Incomplete formal ledger")
    require(tables.pairing_transfer(data) and "## 跨家族配对预测" in (data/"STATUS.md").read_text(),
            "Missing transfer report")
    supplement = w.load(data/"sensitivity.json")
    require(tables.posthoc(data) and "## 事后配对比较" in (data/"STATUS.md").read_text()
            and supplement["code_sha256"] == w.file_hash(Path(__file__).with_name("sensitivity.py"))
            and supplement["plan_sha256"] == w.file_hash(design.PLAN.with_name("SENSITIVITY.md")),
            "Wrong post-hoc report version")
    if any((data/"test-d/attempts").glob("*_recovery_*.json")):
        require(tables.recovery_checks(data/"test-d") and "## 断点续跑复核" in (data/"STATUS.md").read_text(),
                "Missing recovery report")
    sources = [archives/audit.NAME, archives/"acl02-v2-refit-20261212",
               archives/"acl02-v2-replication-20261212"]
    sources.extend(archives/("acl02-v2-"+s) for s in ledger.BATCHES)
    raw = {}
    items = set((ROOT/"docs/dialects_v2").glob("*.md"))
    for folder in sources:
        require(folder.is_dir(), "Missing archive " + folder.name)
        for p in sorted(folder.iterdir()):
            if p.is_file():
                raw[p.relative_to(ROOT).as_posix()] = w.file_hash(p)
                if p.name == "README.md":
                    items.add(p)
    for name, expected in (("server", audit.SERVER), ("local", audit.LOCAL)):
        require(raw[f"archives/{audit.NAME}/{name}.zip"] == expected, "V1 archive changed")
    for cohort in ledger.BATCHES:
        split = ledger.SPLIT.get(cohort, cohort)
        name = cohort+".zip" if cohort in ledger.SPLIT else "records.zip"
        observed = raw[f"archives/acl02-v2-{cohort}/{name}"]
        require(check["cohorts"][cohort]["archive_sha256"] == observed, "Archive changed " + cohort)
        for key in META:
            path = data/split/(key+".json")
            if path.is_file():
                items.add(path)
    items.update(data/file for file in SUMMARY)
    items.update(data/"figures"/(key+".pdf") for key in FIGURES)
    require(ROOT/"docs/dialects_v2/FINDINGS.md" in items, "Missing findings")
    for name in ("matched-handoff.pdf", "budget-sensitivity.pdf"):
        require(w.file_hash(data/"figures"/name) != w.file_hash(data/"figures/pilot-d"/name),
                "Pilot figure was not updated")
    included = {p.relative_to(ROOT).as_posix(): w.file_hash(p) for p in sorted(items)}
    return dict(git=head, formal_protocol=proof["protocol"], formal_worlds=proof["worlds"],
                raw_archives=raw, in_summary=included)


def verify(dest, worktree=None):
    listing = (dest/"SHA256SUMS").read_text().splitlines()
    sums = dict(line.split("  ", 1)[::-1] for line in listing)
    require(len(listing) == 4 and set(sums) == {"README.md", "inventory.json", "source.zip", "summary.zip"}
            and all(w.file_hash(dest/name) == sha for name, sha in sums.items()), "Release checksum mismatch")
    index = w.load(dest/"inventory.json")
    included = index["in_summary"]
    with ZipFile(dest/"summary.zip") as z:
        require(sorted(z.namelist()) == sorted([*included, "inventory.json"])
                and z.read("inventory.json") == (dest/"inventory.json").read_bytes(),
                "Release inventory mismatch")
        for key, sha in included.items():
            require(hashlib.sha256(z.read(key)).hexdigest() == sha, "Summary file changed " + key)
    with ZipFile(dest/"source.zip") as z:
        require(z.testzip() is None and z.comment.decode().strip() == index["git"]
                and "idiolects/dialects_v2/release.py" in z.namelist(), "Source mismatch")
    for group in (included, index["raw_archives"]):
        for key, sha in group.items():
            require(not Path(key).is_absolute() and ".." not in Path(key).parts, "Unexpected release path")
            if worktree is not None:
                require(w.file_hash(worktree/key) == sha, "Worktree mismatch " + key)
    return dict(git=index["git"], worlds=index["formal_worlds"], included=len(included),
                external=len(index["raw_archives"]), worktree_checked=worktree is not None)


def create():
    require(not DEST.exists(), "Release already exists. Use verify to inspect it.")
    index = inventory()
    temp = Path(tempfile.mkdtemp(dir=DEST.parent, prefix=".release-"))
    try:
        w.save(temp/"inventory.json", index)
        with ZipFile(temp/"summary.zip", "x", ZIP_DEFLATED, compresslevel=8) as z:
            for name in index["in_summary"]:
                z.write(ROOT/name, name)
            z.write(temp/"inventory.json", "inventory.json")
        subprocess.run(["git", "archive", "--format=zip", "--output="+str(temp/"source.zip"),
                        index["git"], *SOURCE], cwd=ROOT, check=True)
        (temp/"README.md").write_text(README)
        (temp/"SHA256SUMS").write_text("".join(w.file_hash(p)+"  "+p.name+"\n"
                                              for p in sorted(temp.iterdir())))
        result = verify(temp, ROOT)
        os.rename(temp, DEST)
        return result
    finally:
        if temp.exists():
            shutil.rmtree(temp)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("create", "verify"))
    parser.add_argument("--against-worktree", action="store_true", help="Also verify all indexed local files")
    args = parser.parse_args()
    print(create() if args.action == "create" else verify(DEST, ROOT if args.against_worktree else None))
