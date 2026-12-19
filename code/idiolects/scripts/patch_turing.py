"""Apply the prefill tile size already selected by vLLM for pre-Ampere GPUs.

Only for this project's private vLLM 0.10.2 environment. Saves the unmodified
file and before/after hashes; no changes to weights or model architecture.
"""
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys

assert importlib.metadata.version("vllm") == "0.10.2"
p = Path(sys.prefix) / "lib/python3.12/site-packages/vllm/attention/ops/prefix_prefill.py"
original = p.with_suffix(".py.original")
old = p.read_bytes()
before = b"        BLOCK_M=128,\n        BLOCK_N=64,"
after = b"        BLOCK_M=BASE_BLOCK,\n        BLOCK_N=64,"
if not original.exists():
    assert old.count(before) == 1
    original.write_bytes(old)
    p.write_bytes(old.replace(before, after))
assert after in p.read_bytes()
report = dict(path=str(p), original_sha256=hashlib.sha256(original.read_bytes()).hexdigest(),
              patched_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
              change="BLOCK_M=BASE_BLOCK (64 on Turing, 128 on Ampere+) instead of unconditional 128")
print(json.dumps(report, indent=2))
