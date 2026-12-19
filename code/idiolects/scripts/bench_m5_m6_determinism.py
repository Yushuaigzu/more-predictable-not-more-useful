"""Benchmark M5/M6 decoding determinism (exact E0 200-pair protocol) and throughput
across max_num_seqs in {1, 4, 8, 16} and optional batch-invariant vLLM runtime_bi.

Runs on one locked idle GPU (via idle_pool raw_gpu mode). Never modifies models.yaml
or PROJECT/runtime.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import random
import shlex
import socket
import subprocess
import sys
import time
from urllib.request import build_opener, ProxyHandler

import httpx
from openai import OpenAI

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parent
sys.path.insert(0, str(ROOT))

from idiolects import config
from scripts.gpu_monitor import write_json

OUT_DIR = config.RESULTS / "E0/m5_m6_batch_benchmark"


def e0_prompts() -> list[str]:
    """Exact 200 prompts from idiolects/experiments/checks.py:49-50."""
    rng = random.Random(13)
    return [f"Summarize in one sentence: the agent opened drawer {rng.randint(1, 9)} and found a key {i}."
            for i in range(200)]


def realistic_prompts(n: int = 64) -> list[str]:
    """64 ~500-token ALFWorld-style prompts to measure realistic batched throughput."""
    rng = random.Random(101)
    rooms = ["desk", "shelf", "drawer", "cabinet", "countertop", "fridge", "microwave", "sinkbasin"]
    objs = ["mug", "apple", "pen", "book", "plate", "lamp", "soapbar", "spoon"]
    out = []
    for i in range(n):
        steps = []
        for s in range(1, 13):
            r = rng.choice(rooms)
            o = rng.choice(objs)
            steps.append(
                f"Step {s}\nThought: I should check {r} {s} to locate the {o} for task {i}.\n"
                f"Action: go to {r} {s}\n"
                f"Observation: You arrive at {r} {s}. On the {r} {s}, you see a {o} {s}, a bowl 1, and a cloth 2."
            )
        body = "\n\n".join(steps)
        out.append(
            f"You are continuing a household task (episode {i}). Here is the trajectory so far:\n\n{body}\n\n"
            f"Write your next single step in exactly two lines:\nThought: <one concise sentence>\nAction: <command>"
        )
    return out


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def gpu_info() -> dict:
    idx = os.environ.get("IDLE_POOL_GPU_INDEX") or os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "-i", str(idx), "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            text=True, timeout=5,
        ).strip()
        name, mem, drv = [x.strip() for x in out.split(",")]
        return {"index": idx, "name": name, "memory_total": mem, "driver": drv, "host": socket.gethostname()}
    except Exception as exc:
        return {"index": idx, "error": repr(exc), "host": socket.gethostname()}


def run_batch(client: OpenAI, served_name: str, prompts: list[str], max_tokens: int, workers: int) -> tuple[list[str], int, float]:
    t0 = time.monotonic()

    def one(p: str) -> tuple[str, int]:
        resp = client.chat.completions.create(
            model=served_name,
            messages=[{"role": "user", "content": p}],
            temperature=0.0,
            top_p=1.0,
            max_tokens=max_tokens,
        )
        text = (resp.choices[0].message.content or "").strip()
        if not text:
            raise RuntimeError("Empty completion returned during determinism check")
        toks = int(getattr(resp.usage, "completion_tokens", 0) or 0)
        return text, toks

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(one, prompts))
    elapsed = time.monotonic() - t0
    texts = [r[0] for r in results]
    total_toks = sum(r[1] for r in results)
    return texts, total_toks, elapsed


def wait_ready(proc: subprocess.Popen, port: int, served_name: str, timeout: float = 600.0) -> None:
    opener = build_opener(ProxyHandler({}))
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"vLLM exited early with rc={proc.returncode}")
        try:
            with opener.open(f"http://127.0.0.1:{port}/v1/models", timeout=3) as resp:
                data = json.load(resp)["data"]
                if served_name in {m["id"] for m in data}:
                    return
        except OSError:
            pass
        time.sleep(3)
    raise RuntimeError("vLLM startup timed out")


def vllm_version(python_bin: Path) -> str:
    try:
        return subprocess.check_output(
            [str(python_bin), "-c", "import vllm, torch; print(f'vllm={vllm.__version__} torch={torch.__version__}')"],
            text=True, timeout=30,
        ).strip()
    except Exception as exc:
        return f"unknown ({exc})"


def benchmark_config(model: str, label: str, python_bin: Path, max_num_seqs: int,
                     extra_env: dict[str, str], extra_args: list[str],
                     log_dir: Path, prompts_e0: list[str], prompts_real: list[str]) -> dict:
    roster = config.models()[model]
    model_path = PROJECT / "models" / model
    served_name = roster["hf_id"]
    port = free_port()
    cmd = [
        str(python_bin), "-m", "vllm.entrypoints.openai.api_server",
        "--model", str(model_path),
        "--served-model-name", served_name,
        "--host", "127.0.0.1",
        "--port", str(port),
        "--dtype", "bfloat16",
        "--seed", "13",
        "--max-model-len", str(roster["max_context"]),
        "--tensor-parallel-size", "1",
        "--gpu-memory-utilization", "0.85",
        "--max-num-seqs", str(max_num_seqs),
        "--max-num-batched-tokens", "1024",
        "--enforce-eager",
        "--disable-log-requests",
    ]
    if not extra_args:
        cmd += ["--enable-chunked-prefill", "--enable-prefix-caching"]
    else:
        cmd += extra_args
    cmd += shlex.split(roster.get("vllm_args", ""))
    if model == "M6":
        cmd += ["--limit-mm-per-prompt", '{"image":0}']

    env = dict(os.environ, TOKENIZERS_PARALLELISM="false")
    env.update(extra_env)

    log_path = log_dir / f"{model}_{label}.log"
    t_start = time.monotonic()
    with log_path.open("w") as logf:
        proc = subprocess.Popen(cmd, env=env, stdin=subprocess.DEVNULL, stdout=logf,
                                stderr=subprocess.STDOUT, start_new_session=True)
    try:
        wait_ready(proc, port, served_name, timeout=600.0)
        startup_s = time.monotonic() - t_start
        http_client = httpx.Client(trust_env=False, timeout=600.0)
        client = OpenAI(base_url=f"http://127.0.0.1:{port}/v1", api_key="local", http_client=http_client)
        try:
            # Exact E0 200-pair protocol (workers=16 matching checks.py:70-71)
            o1, tok1, t1 = run_batch(client, served_name, prompts_e0, max_tokens=64, workers=16)
            o2, tok2, t2 = run_batch(client, served_name, prompts_e0, max_tokens=64, workers=16)
            e0_identical = sum(a == b for a, b in zip(o1, o2))
            e0_det = e0_identical / len(prompts_e0)
            e0_sec = t1 + t2
            e0_rps = (2 * len(prompts_e0)) / e0_sec
            e0_tps = (tok1 + tok2) / e0_sec

            # Realistic 64x ~500-token batch (2 passes at workers=min(max_num_seqs, 16))
            rw = max(1, min(max_num_seqs, 16))
            r1, rtok1, rt1 = run_batch(client, served_name, prompts_real, max_tokens=128, workers=rw)
            r2, rtok2, rt2 = run_batch(client, served_name, prompts_real, max_tokens=128, workers=rw)
            real_identical = sum(a == b for a, b in zip(r1, r2))
            real_det = real_identical / len(prompts_real)
            real_sec = rt1 + rt2
            real_rps = (2 * len(prompts_real)) / real_sec
            real_tps = (rtok1 + rtok2) / real_sec
        finally:
            http_client.close()

        return {
            "label": label,
            "status": "ok",
            "runtime": vllm_version(python_bin),
            "max_num_seqs": max_num_seqs,
            "extra_env": extra_env,
            "extra_args": extra_args,
            "startup_s": round(startup_s, 1),
            "e0_identical": e0_identical,
            "e0_total": len(prompts_e0),
            "e0_determinism": round(e0_det, 4),
            "e0_pass_98": e0_det >= 0.98,
            "e0_seconds": round(e0_sec, 2),
            "e0_reqs_per_s": round(e0_rps, 2),
            "e0_toks_per_s": round(e0_tps, 1),
            "real_workers": rw,
            "real_identical": real_identical,
            "real_total": len(prompts_real),
            "real_determinism": round(real_det, 4),
            "real_seconds": round(real_sec, 2),
            "real_reqs_per_s": round(real_rps, 2),
            "real_toks_per_s": round(real_tps, 1),
            "log": str(log_path),
            "_e0_pass1": o1,
            "_real_pass1": r1,
        }
    except Exception as exc:
        tail = ""
        if log_path.is_file():
            tail = log_path.read_text(errors="replace")[-1500:]
        return {
            "label": label,
            "status": "error",
            "runtime": vllm_version(python_bin),
            "max_num_seqs": max_num_seqs,
            "extra_env": extra_env,
            "extra_args": extra_args,
            "error": repr(exc),
            "log_tail": tail,
        }
    finally:
        # Always tear down the entire process group even if leader already exited,
        # so child engine workers cannot stay alive holding GPU VRAM.
        try:
            os.killpg(proc.pid, 15)
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=15)
        except Exception:
            pass
        time.sleep(2)
        try:
            os.killpg(proc.pid, 9)
        except ProcessLookupError:
            pass
        time.sleep(2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["M5", "M6"], required=True)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--include-bi", action="store_true", help="Also benchmark separate runtime_bi with VLLM_BATCH_INVARIANT=1")
    ap.add_argument("--labels", default="", help="Optional comma-separated subset of benchmark labels (e.g. v0102_seq4)")
    ap.add_argument("--require-gpu-substring", default="", help="Refuse to run unless nvidia-smi GPU name contains this substring (case-insensitive)")
    args = ap.parse_args()

    info = gpu_info()
    if args.require_gpu_substring:
        gname = str(info.get("name") or "")
        if args.require_gpu_substring.lower() not in gname.lower():
            raise RuntimeError(
                f"GPU {gname!r} on {info.get('host')} does not match required {args.require_gpu_substring!r}"
            )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    log_dir = args.out_dir / "logs"
    log_dir.mkdir(exist_ok=True)
    out_file = args.out_dir / f"{args.model}.json"

    cur_py = PROJECT / "runtime/bin/python"
    bi_py = PROJECT / "runtime_bi/bin/python"

    plan = [
        ("v0102_seq1", cur_py, 1, {}, []),
        ("v0102_seq2", cur_py, 2, {}, []),
        ("v0102_seq4", cur_py, 4, {}, []),
        ("v0102_seq8", cur_py, 8, {}, []),
        ("v0102_seq16", cur_py, 16, {}, []),
        ("v0102_seq8_noprefix", cur_py, 8, {}, ["--enable-chunked-prefill", "--no-enable-prefix-caching"]),
    ]
    if args.include_bi and bi_py.is_file():
        plan.extend([
            ("bi_seq4", bi_py, 4, {"VLLM_BATCH_INVARIANT": "1"}, []),
            ("bi_seq8", bi_py, 8, {"VLLM_BATCH_INVARIANT": "1"}, []),
            ("bi_seq16", bi_py, 16, {"VLLM_BATCH_INVARIANT": "1"}, []),
        ])
    if args.labels:
        want = {x.strip() for x in args.labels.split(",") if x.strip()}
        plan = [item for item in plan if item[0] in want]
        if not plan:
            raise ValueError(f"No benchmark configs matched --labels={args.labels!r}")

    prompts_e0 = e0_prompts()
    prompts_real = realistic_prompts(64)
    report = {
        "model": args.model,
        "gpu": info,
        "started_at": time.time(),
        "done": False,
        "results": [],
    }
    write_json(out_file, report)

    ref_e0: list[str] | None = None
    ref_real: list[str] | None = None
    for label, py_bin, seqs, extra_env, extra_args in plan:
        print(f"=== Benchmarking {args.model} :: {label} (max_num_seqs={seqs}) ===", flush=True)
        res = benchmark_config(args.model, label, py_bin, seqs, extra_env, extra_args, log_dir, prompts_e0, prompts_real)
        e0_p1 = res.pop("_e0_pass1", None)
        real_p1 = res.pop("_real_pass1", None)
        if res.get("status") == "ok" and e0_p1 is not None:
            if label == "v0102_seq1" and ref_e0 is None:
                ref_e0 = e0_p1
                ref_real = real_p1
            if ref_e0 is not None:
                agree_e0 = sum(a == b for a, b in zip(e0_p1, ref_e0))
                res["e0_agree_vs_seq1_n"] = agree_e0
                res["e0_agree_vs_seq1"] = round(agree_e0 / len(ref_e0), 4)
            if ref_real is not None and real_p1 is not None:
                agree_real = sum(a == b for a, b in zip(real_p1, ref_real))
                res["real_agree_vs_seq1_n"] = agree_real
                res["real_agree_vs_seq1"] = round(agree_real / len(ref_real), 4)
        print(json.dumps({k: v for k, v in res.items() if k != "log_tail"}), flush=True)
        report["results"].append(res)
        report["updated_at"] = time.time()
        write_json(out_file, report)

    any_ok = any(r.get("status") == "ok" for r in report["results"])
    report["done"] = any_ok
    report["finished_at"] = time.time()
    write_json(out_file, report)
    if not any_ok:
        raise RuntimeError(f"All benchmark configurations failed for {args.model}; see {out_file}")
    print(f"Completed benchmark for {args.model} -> {out_file}", flush=True)


if __name__ == "__main__":
    main()
