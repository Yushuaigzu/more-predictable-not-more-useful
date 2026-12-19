"""Filter job diagnostics before persisting them. No credentials are read."""
from pathlib import Path
import os
import re
import sys
import threading

def redact(s):
    home = Path.home()
    s = s.replace(str(home), "~")
    for value in {home.name, os.environ.get("LOGNAME"), os.environ.get("USER")}:
        if value and len(value) > 4:
            s = s.replace(value, "[user]")
    s = re.sub(r"\b(?:\d{1,3}\.){3}\d{1,3}\b", "[ip]", s)
    s = re.sub(r"\becs-instance-[a-f0-9]+\b", "[node]", s)
    s = re.sub(r"(?i)(?:https?|ftp)://\S+", "[url]", s)
    s = re.sub(r"hf_[A-Za-z0-9]{20,}", "[token]", s)
    return s

def drain(infile, path):
    with path.open("x", encoding="utf-8") as out, infile:
        for line in infile:
            if isinstance(line, bytes):
                line = line.decode("utf-8", "replace")
            out.write(redact(line))
            out.flush()

def server_log(child, path):
    thread = threading.Thread(target=drain, args=(child.stdout, path), daemon=True)
    thread.start()
    return thread

if __name__ == "__main__":
    drain(sys.stdin.buffer, Path(sys.argv[1]))
