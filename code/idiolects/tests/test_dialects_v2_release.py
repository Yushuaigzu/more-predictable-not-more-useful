from zipfile import ZipFile

import pytest

from dialects_v2 import release as r


def make_package(root, monkeypatch):
    summary = root/"reports/report.md"
    summary.parent.mkdir()
    summary.write_text("report")
    external = root/"data.json"
    external.write_text("[]")
    dest = root/"archives/summary"
    dest.parent.mkdir()
    fake = dict(git="abc", formal_worlds=240, in_summary={"reports/report.md":r.w.file_hash(summary)},
                raw_archives={"data.json":r.w.file_hash(external)})

    def git_archive(args, cwd, check):
        assert cwd == root and check and args[4] == "abc"
        with ZipFile(args[3].removeprefix("--output="), "x") as z:
            z.comment = b"abc"
            z.writestr("idiolects/dialects_v2/release.py", "source")

    monkeypatch.setattr(r, "ROOT", root)
    monkeypatch.setattr(r, "DEST", dest)
    monkeypatch.setattr(r, "inventory", lambda: fake)
    monkeypatch.setattr(r.subprocess, "run", git_archive)
    assert r.create() == dict(git="abc", worlds=240, included=1, external=1, worktree_checked=True)
    return dest


def test_release_separates_original_attachments_and_verifies_them(tmp_path, monkeypatch):
    dest = make_package(tmp_path, monkeypatch)
    with ZipFile(dest/"summary.zip") as z:
        assert set(z.namelist()) == {"reports/report.md", "inventory.json"}
    with pytest.raises(ValueError, match="already exists"):
        r.create()
    (tmp_path/"data.json").write_text("[1]")
    assert not r.verify(dest)["worktree_checked"]
    with pytest.raises(ValueError, match="Worktree mismatch data.json"):
        r.verify(dest, tmp_path)


def test_release_refuses_modified_summary_even_when_outer_sum_is_updated(tmp_path, monkeypatch):
    dest = make_package(tmp_path, monkeypatch)
    with ZipFile(dest/"summary.zip", "a") as z:
        z.writestr("unlisted.txt", "extra")
    with pytest.raises(ValueError, match="checksum mismatch"):
        r.verify(dest)
    (dest/"SHA256SUMS").write_text("".join(r.w.file_hash(p)+"  "+p.name+"\n"
                                          for p in dest.iterdir() if p.name!="SHA256SUMS"))
    with pytest.raises(ValueError, match="inventory mismatch"):
        r.verify(dest)
