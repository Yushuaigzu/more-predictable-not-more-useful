"""Push committed local git changes to the authoritative server repo via a git bundle.

Single code workflow: edit locally -> run tests -> commit -> run this script.
Credentials stay in the external SSH info file parsed by scripts/remote.py.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
WORKSPACE_META = REPO_ROOT / "idiolects" / "results" / "operations" / "server_workspace.json"
DEFAULT_INFO_FILE = "/path/to/server_info.txt"
DEFAULT_REMOTE_ROOT = "/path/to/project"
DEFAULT_PORT = 22

sys.path.insert(0, str(SCRIPT_DIR))
import remote  # noqa: E402


def _workspace_defaults() -> tuple[str, int]:
    if WORKSPACE_META.is_file():
        try:
            meta = json.loads(WORKSPACE_META.read_text(encoding="utf-8"))
            return (
                str(meta.get("server_root") or DEFAULT_REMOTE_ROOT),
                int(meta.get("source_ssh_port") or DEFAULT_PORT),
            )
        except (OSError, ValueError):
            pass
    return DEFAULT_REMOTE_ROOT, DEFAULT_PORT


def _git(*args: str, cwd: Path = REPO_ROOT) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        check=True,
    )
    # The first space in " M path" is Git's index-status column.
    return proc.stdout.rstrip("\n")


def _tracked_changes(allow_dirty_tracker: bool, cwd: Path = REPO_ROOT) -> list[str]:
    status = _git("status", "--porcelain=v1", "--untracked-files=no", cwd=cwd)
    return [line for line in status.splitlines()
            if not (allow_dirty_tracker and line[3:] == "Experiment_Tracker.xlsx")]


def _exec_remote(client, script: str) -> tuple[int, str, str]:
    stdin, stdout, stderr = client.exec_command("bash -s", timeout=300)
    stdin.write(script)
    stdin.channel.shutdown_write()
    out = stdout.read().decode("utf-8", errors="replace")
    err = stderr.read().decode("utf-8", errors="replace")
    rc = stdout.channel.recv_exit_status()
    return rc, out, err


def main() -> None:
    default_root, default_port = _workspace_defaults()
    ap = argparse.ArgumentParser(description="Push local committed git branch to the server via git bundle.")
    ap.add_argument("--info-file", default=os.environ.get("IDIOLECTS_SSH_INFO", DEFAULT_INFO_FILE),
                    help="Path to external SSH connection info file (never committed)")
    ap.add_argument("--port", type=int, default=default_port,
                    help=f"SSH port on cluster node (default: {default_port})")
    ap.add_argument("--remote-root", default=default_root,
                    help=f"Remote git repo root (default: {default_root})")
    ap.add_argument("--branch", default=None,
                    help="Branch to push (default: current local branch)")
    ap.add_argument("--allow-dirty-tracker", action="store_true",
                    help="Allow Experiment_Tracker.xlsx to be dirty locally (other tracked files must be clean)")
    ap.add_argument("--allow-dirty", action="store_true",
                    help="Allow uncommitted local working-tree edits (only committed branch history is bundled/pushed)")
    ap.add_argument("--dry-run", action="store_true",
                    help="Check local/remote state without pushing or fast-forwarding")
    args = ap.parse_args()

    branch = args.branch or _git("rev-parse", "--abbrev-ref", "HEAD")
    if branch == "HEAD":
        raise SystemExit("Refusing to push from detached HEAD; checkout a branch or pass --branch.")

    # Check local cleanliness for tracked files (ignore untracked ignored files)
    dirty_lines = _tracked_changes(args.allow_dirty_tracker)
    if dirty_lines and not args.allow_dirty:
        raise SystemExit("Local tracked files have uncommitted changes; commit first (or pass --allow-dirty):\n" + "\n".join(dirty_lines))
    if dirty_lines and args.allow_dirty:
        print("Note: pushing committed history only; uncommitted local files excluded from bundle:")
        for ln in dirty_lines:
            print(" ", ln)

    local_head = _git("rev-parse", branch)
    local_tree = _git("rev-parse", f"{branch}^{{tree}}")
    print(f"Local {branch}: {local_head} (tree {local_tree})")

    with remote.connect(args.info_file, args.port) as client:
        q_root = shlex.quote(args.remote_root)
        q_branch = shlex.quote(branch)

        rc, out, err = _exec_remote(
            client,
            f"set -eu\ncd {q_root}\n"
            f"echo BRANCH=$(git rev-parse --abbrev-ref HEAD)\n"
            f"echo HEAD=$(git rev-parse HEAD)\n"
            f"echo TREE=$(git rev-parse 'HEAD^{{tree}}')\n"
            f"git status --porcelain --untracked-files=no\n",
        )
        if rc != 0:
            raise SystemExit(f"Remote pre-check failed (rc={rc}):\n{err or out}")

        remote_meta = {}
        remote_dirty = []
        for ln in out.splitlines():
            if ln.startswith(("BRANCH=", "HEAD=", "TREE=")):
                k, v = ln.split("=", 1)
                remote_meta[k] = v.strip()
            elif ln.strip():
                remote_dirty.append(ln)

        remote_branch = remote_meta.get("BRANCH", "")
        remote_head = remote_meta.get("HEAD", "")
        remote_tree = remote_meta.get("TREE", "")
        print(f"Remote {remote_branch}: {remote_head} (tree {remote_tree})")
        if remote_dirty:
            print("Remote dirty tracked files (non-conflicting files such as Experiment_Tracker.xlsx are tolerated by ff-merge):")
            for ln in remote_dirty:
                print(" ", ln)

        if remote_branch != branch:
            raise SystemExit(f"Remote is on branch '{remote_branch}', expected '{branch}'.")
        if remote_head == local_head:
            print("Already up to date.")
            return

        # Verify remote_head is an ancestor of local_head locally before creating bundle
        check = subprocess.run(
            ["git", "merge-base", "--is-ancestor", remote_head, local_head],
            cwd=str(REPO_ROOT),
        )
        if check.returncode != 0:
            raise SystemExit(
                f"Refusing non-fast-forward push: remote HEAD {remote_head} is not an ancestor of local {branch} ({local_head}). "
                "Pull/sync from server first."
            )

        if args.dry_run:
            commits = _git("log", "--oneline", f"{remote_head}..{local_head}")
            print("Dry-run OK. Commits ready to fast-forward on server:\n" + commits)
            return

        with tempfile.TemporaryDirectory(prefix="acl02_push_") as td:
            local_bundle = Path(td) / "push.bundle"
            remote_bundle = f"/tmp/acl02_push_{os.getpid()}_{local_head[:10]}.bundle"
            _git("bundle", "create", str(local_bundle), f"{remote_head}..{branch}")

            with client.open_sftp() as sftp:
                sftp.put(str(local_bundle), remote_bundle)

            q_bundle = shlex.quote(remote_bundle)
            push_script = f"""set -eu
trap 'rm -f {q_bundle}' EXIT
cd {q_root}
git bundle verify {q_bundle}
git fetch {q_bundle} {q_branch}
git merge --ff-only FETCH_HEAD
echo NEW_HEAD=$(git rev-parse HEAD)
echo NEW_TREE=$(git rev-parse 'HEAD^{{tree}}')
"""
            rc, out, err = _exec_remote(client, push_script)
            if rc != 0:
                raise SystemExit(f"Remote fast-forward failed (rc={rc}):\n{out}\n{err}")

            new_meta = {}
            for ln in out.splitlines():
                if ln.startswith(("NEW_HEAD=", "NEW_TREE=")):
                    k, v = ln.split("=", 1)
                    new_meta[k] = v.strip()

            if new_meta.get("NEW_HEAD") != local_head or new_meta.get("NEW_TREE") != local_tree:
                raise SystemExit(f"Post-push verification mismatch: expected {local_head}/{local_tree}, got {new_meta}")

            print(f"Pushed and fast-forwarded server {args.remote_root} to {local_head} (tree {local_tree}).")


if __name__ == "__main__":
    main()
