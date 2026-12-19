"""Launch a verified local model only when every requested GPU is idle.

Run on the compute node. The manifest records the exact command and hardware;
the server binds to loopback and is reached through an SSH tunnel.
"""
import argparse
import csv
import datetime
import fcntl
import importlib.metadata
import json
import math
import os
from pathlib import Path
import shlex
import socket
import subprocess
import sys

import yaml


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--project", type=Path, required=True)
    ap.add_argument("--foreground", action="store_true",
                    help="Retain project GPU locks, exec vLLM for a supervising smoke runner")
    ap.add_argument("--record-dir", type=Path, help="New deployment directory, keeping project GPU locks")
    ap.add_argument("--roster", type=Path, required=True)
    ap.add_argument("--gpus", required=True)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--dtype", choices=["half", "bfloat16", "auto"], default="bfloat16")
    ap.add_argument("--cpu-offload-gb", type=float, default=0)
    ap.add_argument("--max-num-seqs", type=int, default=8)
    ap.add_argument("--max-num-batched-tokens", type=int, default=2048)
    ap.add_argument("--memory", type=float, default=.9)
    ap.add_argument("--allow-shared", action="store_true")
    ap.add_argument("--min-free-mb", type=int, default=0)
    ap.add_argument("--max-shared-util", type=int, default=60)
    ap.add_argument("--shared-headroom-mb", type=int, default=2048)
    ap.add_argument("--v0", action="store_true")
    ap.add_argument("--chunked-prefill", action="store_true")
    ap.add_argument("--tensor-parallel-size", type=int)
    ap.add_argument("--pipeline-parallel-size", type=int, default=1)
    ap.add_argument("--ray-address")
    args = ap.parse_args()
    project = args.project.resolve()
    roster = yaml.safe_load(args.roster.read_text())["models"]
    model = roster[args.model]
    if args.model == "J2":
        # The added judge is a WORK artifact. Use the original project UUID locks.
        path = project / "scoring_work" / "models" / "J2"
    else:
        path = project / "models" / ("M1" if args.model == "X1" else args.model)
    verified = json.loads((path / "VERIFIED.json").read_text())
    if (verified["hf_id"], verified["revision"]) != (model["hf_id"], model["revision"]):
        raise RuntimeError("Artifact verification does not match the frozen roster")
    indices = args.gpus.split(",")
    operations = project / "operations"
    if args.foreground:
        if not args.record_dir or not operations.is_dir() or args.allow_shared:
            raise RuntimeError("Foreground mode requires existing project locks and private records")
    else:
        operations.mkdir(exist_ok=True)
    records = args.record_dir.resolve() if args.record_dir else operations
    if args.record_dir:
        records.mkdir(exist_ok=False)
    locks = []
    hardware = []
    effective_memory = args.memory
    shared_gpu = False
    for idx in indices:
        id_text = subprocess.check_output(
            ["nvidia-smi", "-i", idx, "--query-gpu=index,uuid", "--format=csv,noheader,nounits"],
            text=True,
        )
        id_row = [x.strip() for x in next(csv.reader([id_text.strip()]))]
        lock = (operations / (id_row[1] + ".lock")).open("r+b" if args.record_dir else "a")
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        locks.append(lock)
        # Re-query GPU memory and utilization inside the exclusive UUID lock using
        # nvidia-smi memory.free (which excludes driver-reserved VRAM).
        text = subprocess.check_output(
            ["nvidia-smi", "-i", idx, "--query-gpu=index,uuid,name,memory.used,memory.total,memory.free,utilization.gpu", "--format=csv,noheader,nounits"],
            text=True,
        )
        row = [x.strip() for x in next(csv.reader([text.strip()]))]
        used_mb, total_mb, free_mb, util = int(row[3]), int(row[4]), int(row[5]), int(row[6])
        processes = subprocess.check_output(["nvidia-smi", "-i", idx, "--query-compute-apps=pid", "--format=csv,noheader,nounits"], text=True).strip()
        is_occupied = used_mb >= 128 or util >= 5 or bool(processes)
        if is_occupied:
            if not args.allow_shared:
                raise RuntimeError(f"GPU {idx} is occupied; refusing to launch")
            if util >= args.max_shared_util:
                raise RuntimeError(f"GPU {idx} is occupied (util={util}% >= {args.max_shared_util}%); refusing to launch")
            if args.min_free_mb and free_mb < args.min_free_mb:
                raise RuntimeError(f"GPU {idx} is occupied (free={free_mb} MiB < {args.min_free_mb} MiB); refusing to launch")
            usable_mb = free_mb - args.shared_headroom_mb
            if usable_mb <= 0:
                raise RuntimeError(f"GPU {idx} is occupied (free={free_mb} MiB <= headroom {args.shared_headroom_mb} MiB); refusing to launch")
            safe_util = math.floor((usable_mb / total_mb) * 1000) / 1000.0
            if safe_util < 0.15:
                raise RuntimeError(f"GPU {idx} is occupied (usable={usable_mb} MiB, safe_util={safe_util:.3f}); refusing to launch")
            effective_memory = min(effective_memory, safe_util)
            shared_gpu = True
        hardware.append(dict(
            zip(["index", "uuid", "name", "memory_used", "memory_total", "memory_free", "utilization"], row),
        ))
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", args.port))
    cmd = [sys.executable, "-m", "vllm.entrypoints.openai.api_server", "--model", str(path),
           "--served-model-name", model["hf_id"], "--host", "127.0.0.1", "--port", str(args.port),
           "--dtype", args.dtype, "--seed", "13", "--max-model-len", str(model["max_context"]),
           "--tensor-parallel-size", str(args.tensor_parallel_size or len(indices)),
           "--pipeline-parallel-size", str(args.pipeline_parallel_size), "--cpu-offload-gb", str(args.cpu_offload_gb),
           "--gpu-memory-utilization", str(effective_memory), "--max-num-seqs",
           str(min(args.max_num_seqs, model.get("max_num_seqs", args.max_num_seqs))),
           "--enforce-eager", "--disable-log-requests"]
    # Turing has 64 KiB shared memory; the V0 prefix-prefill Triton kernel needs
    # 96 KiB for Phi-4. Standard XFormers prefill avoids that unsupported path.
    if args.v0 and not args.chunked_prefill:
        cmd += ["--max-num-batched-tokens", str(model["max_context"])]
    else:
        cache_flag = "--no-enable-prefix-caching" if args.model == "J2" else "--enable-prefix-caching"
        cmd += ["--max-num-batched-tokens", str(args.max_num_batched_tokens), "--enable-chunked-prefill", cache_flag]
    cmd += shlex.split(model.get("vllm_args", ""))
    if args.model == "M6":
        cmd += ["--limit-mm-per-prompt", '{"image":0}']
    if args.model == "J":
        cmd += ["--reasoning-parser", "openai_gptoss"]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=args.gpus, TOKENIZERS_PARALLELISM="false")
    if args.v0:
        env.update(VLLM_USE_V1="0", VLLM_ATTENTION_BACKEND="XFORMERS")
    if args.ray_address:
        cmd += ["--distributed-executor-backend", "ray"]
        env.update(RAY_ADDRESS=args.ray_address, NCCL_IB_DISABLE="1", NCCL_SOCKET_IFNAME="eth0",
                   VLLM_HOST_IP=socket.gethostbyname(socket.gethostname()))
    logpath = records / f"server_{args.model}_{args.port}.log"
    if args.foreground:
        version = importlib.metadata.version("vllm")
        if version != "0.10.2" or args.dtype != "bfloat16":
            raise RuntimeError("Unexpected vLLM version or dtype")
        metadata = dict(model=args.model, revision=model["revision"], vllm=version,
                        gpu=hardware[0]["name"], dtype=args.dtype, seed=13,
                        max_num_seqs=args.max_num_seqs, port=args.port)
        metadata.update(gpu_indices=indices, gpu_types=[hw["name"] for hw in hardware],
                        context=model["max_context"], max_num_batched_tokens=args.max_num_batched_tokens,
                        tensor_parallel_size=args.tensor_parallel_size or len(indices))
        (records / "deployment.json").write_text(json.dumps(metadata, indent=2) + "\n")
        for lock in locks:
            os.set_inheritable(lock.fileno(), True)
        cmd[0] = os.path.relpath(sys.executable)
        cmd[cmd.index("--model")+1] = os.path.relpath(path)
        os.execve(sys.executable, cmd, env)
    with logpath.open("a") as log:
        child = subprocess.Popen(cmd, env=env, stdin=subprocess.DEVNULL, stdout=log,
                                 stderr=subprocess.STDOUT, start_new_session=True,
                                 pass_fds=tuple(f.fileno() for f in locks))
    record = dict(model=args.model, revision=model["revision"], host=socket.gethostname(), pid=child.pid,
                  port=args.port, hardware=hardware, shared_gpu=shared_gpu,
                  effective_memory_utilization=effective_memory, command=cmd, log=str(logpath),
                  started_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  packages={p: importlib.metadata.version(p) for p in ["vllm", "torch", "transformers", "openai"]})
    (records / f"server_{args.model}_{args.port}.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
