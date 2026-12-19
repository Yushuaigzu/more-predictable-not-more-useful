"""Shared, fresh GPU inventory without routing cluster traffic through a proxy."""
import json
import os
from pathlib import Path
import tempfile
import time

import requests

DEFAULT_MONITOR = "http://localhost:8000/api/gpu_monitor?force=1"


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(value, f, indent=2)
            f.write("\n")
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def direct_get(url, **kwargs):
    with requests.Session() as session:
        session.trust_env = False
        return session.get(url, **kwargs)


def inventory(url=DEFAULT_MONITOR, snapshot=None, max_age=20):
    if snapshot:
        data = json.loads(Path(snapshot).read_text())
        if not data.get("success") or time.time() - data["checked_at"] > max_age:
            raise RuntimeError("GPU inventory is stale or unavailable; awaiting a fresh monitor response")
        result = data["inventory"]
    else:
        response = direct_get(url, timeout=(3, 12))
        response.raise_for_status()
        result = response.json()
    if not result.get("success") or not isinstance(result.get("servers"), list):
        raise RuntimeError("GPU monitor returned an unsuccessful inventory")
    return result


def for_pilot(candidates, source):
    """Reserve only the source GPU being acquired, not every next idle GPU."""
    if source.get("migrated") or source.get("source_complete") or source.get("phase") == "maintenance":
        return candidates
    if source.get("phase") == "deploying":
        claim = source["claim"]
        return [(s, g) for s, g in candidates
                if (int(s["port"]), str(g["index"])) != (int(claim["port"]), str(claim["index"]))]
    return candidates[1:]  # first available large GPU has source priority
