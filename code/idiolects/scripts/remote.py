"""SSH helper. Credentials stay in the user-supplied file, outside this project."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import sys

import paramiko


def connect(info_file: str, port: int) -> paramiko.SSHClient:
    text = Path(info_file).read_text(encoding="utf-8-sig")
    def field(label):
        match = re.search(rf"^{re.escape(label)}[：:]\s*(.+)$", text, re.M)
        if not match:
            raise ValueError(f"Missing connection field: {label}")
        return match.group(1).strip()
    known = Path.home() / ".cache" / "idiolects" / "known_hosts"
    known.parent.mkdir(parents=True, exist_ok=True)
    known.touch(mode=0o600, exist_ok=True)
    client = paramiko.SSHClient()
    client.load_host_keys(str(known))
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(field("公网地址"), port=port, username=field("SSH 账号"),
                   password=field("SSH 密码"), look_for_keys=False, allow_agent=False,
                   timeout=15, banner_timeout=20, auth_timeout=20)
    client.get_transport().set_keepalive(30)
    return client


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--info-file", default=os.environ.get("IDIOLECTS_SSH_INFO"))
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--script", help="Local shell script; otherwise read stdin")
    ap.add_argument("--put", nargs=2, metavar=("LOCAL", "REMOTE"))
    ap.add_argument("--get", nargs=2, metavar=("REMOTE", "LOCAL"))
    a = ap.parse_args()
    if not a.info_file:
        ap.error("--info-file or IDIOLECTS_SSH_INFO is required")
    with connect(a.info_file, a.port) as client:
        if a.put or a.get:
            with client.open_sftp() as sftp:
                if a.put:
                    sftp.put(*a.put)
                else:
                    sftp.get(*a.get)
            return
        script = Path(a.script).read_text() if a.script else sys.stdin.read()
        stdin, stdout, stderr = client.exec_command("bash -s", timeout=600)
        stdin.write(script)
        stdin.channel.shutdown_write()
        channel = stdout.channel
        # Drain both streams while running, avoiding SSH window deadlocks.
        import select
        while not channel.exit_status_ready() or channel.recv_ready() or channel.recv_stderr_ready():
            select.select([channel], [], [], 1)
            if channel.recv_ready():
                sys.stdout.buffer.write(channel.recv(65536)); sys.stdout.buffer.flush()
            if channel.recv_stderr_ready():
                sys.stderr.buffer.write(channel.recv_stderr(65536)); sys.stderr.buffer.flush()
        raise SystemExit(channel.recv_exit_status())


if __name__ == "__main__":
    main()
