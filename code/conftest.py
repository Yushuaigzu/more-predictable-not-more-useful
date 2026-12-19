"""为旧测试提供分区后的真实输入、离线依赖和本机 R 路径。"""
from hashlib import sha256
import os
from pathlib import Path
import shutil
from zipfile import ZipFile

import pytest

# 系统已配置时尊重 PATH，否则使用与复算入口相同的本机 R 安装位置。
_r = Path.home() / ".local/share/machine-idiolects/r-env/bin"
if not shutil.which("Rscript") and (_r / "Rscript").is_file():
    os.environ["PATH"] = str(_r) + os.pathsep + os.environ.get("PATH", "")
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1",
                  HF_HUB_DISABLE_TELEMETRY="1")


@pytest.fixture(scope="session")
def _project_view(tmp_path_factory):
    """在 pytest 私有目录提供旧式相对路径。只从冻结归档取出缺少的两个分割。"""
    from idiolects import config

    root = tmp_path_factory.mktemp("project")
    for name in ("scripts", "idiolects", "configs"):
        (root / name).symlink_to(config.ROOT / name, target_is_directory=True)
    (root / "results").symlink_to(config.RESULTS.absolute(), target_is_directory=True)
    data = root / "data"
    splits = Path("instances/musique")
    if "IDIOLECTS_DATA" in os.environ or all(
        (config.DATA / splits / name).is_file() for name in ("dev.jsonl", "test.jsonl")
    ):
        data.symlink_to(config.DATA.absolute(), target_is_directory=True)
        return root

    # 以 03 中实际存在的输入为准。补件只写到测试临时区，不向冻结目录 mkdir。
    (data / splits).mkdir(parents=True)
    for relative, exclude in ((".", "instances"), ("instances", "musique")):
        folder = config.DATA / relative
        if folder.is_dir():
            for src in folder.iterdir():
                if src.name != exclude:
                    (data / relative / src.name).symlink_to(src.absolute(), target_is_directory=src.is_dir())
    archive = config.ARCHIVES / "acl02-v1-20261212-8bc86f2/server.zip"
    expected = {
        "dev.jsonl": (963294, "34cca8dd75a143e103ef364520f23bb3bb908297c876b01b48cd2434ba47479a"),
        "test.jsonl": (6335254, "b406e574d2e4b11ecef80ac5fc39ba1845c2b6018a4b13faed74dfa878674ff7"),
    }
    with ZipFile(archive) as zf:
        for name, (size, digest) in expected.items():
            member = f"idiolects/data/{splits}/{name}"
            if zf.getinfo(member).file_size != size:
                raise ValueError(f"冻结输入大小不符 {member}")
            payload = zf.read(member)
            if sha256(payload).hexdigest() != digest:
                raise ValueError(f"冻结输入摘要不符 {member}")
            with (data / splits / name).open("xb") as dest:
                dest.write(payload)
    return root


@pytest.fixture(scope="module", autouse=True)
def _project_paths(request):
    """仅替换旧目录常量。测试、脚本、断言和用例选择保持原样。"""
    from idiolects import config

    if getattr(request.module, "ROOT", None) != config.ROOT:
        yield
        return
    view = request.getfixturevalue("_project_view")
    with pytest.MonkeyPatch.context() as paths:
        paths.setattr(request.module, "ROOT", view)
        paths.setattr(config, "DATA", view / "data")
        paths.setenv("IDIOLECTS_DATA", str(config.DATA))
        yield
