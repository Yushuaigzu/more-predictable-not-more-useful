"""Exercise the actual porcelain output, including the first unstaged status column."""
import subprocess

from scripts.push_code import _tracked_changes


def test_only_the_root_tracker_may_be_dirty(tmp_path):
    def git(*args):
        subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True)

    git("init")
    tracker = tmp_path / "Experiment_Tracker.xlsx"
    other = tmp_path / "xExperiment_Tracker.xlsx"
    for path in [tracker, other]:
        path.write_bytes(b"initial")
    git("add", ".")
    git("-c", "user.email=test@localhost", "-c", "user.name=Test", "commit", "-m", "baseline")
    tracker.write_bytes(b"local edits")
    assert _tracked_changes(False, tmp_path) == [" M Experiment_Tracker.xlsx"]
    assert _tracked_changes(True, tmp_path) == []
    other.write_bytes(b"keep")
    assert _tracked_changes(True, tmp_path) == [" M xExperiment_Tracker.xlsx"]
    git("add", ".")
    assert _tracked_changes(True, tmp_path) == ["M  xExperiment_Tracker.xlsx"]
    git("restore", "--staged", "Experiment_Tracker.xlsx")
    git("restore", "Experiment_Tracker.xlsx")
    assert _tracked_changes(True, tmp_path) == ["M  xExperiment_Tracker.xlsx"]
    git("restore", "--staged", other.name)
    assert _tracked_changes(True, tmp_path) == [" M xExperiment_Tracker.xlsx"]
