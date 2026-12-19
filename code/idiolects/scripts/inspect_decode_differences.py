"""Score the first differing token of archived E0 outputs using the original weights in FP32."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import socket
import sqlite3
import subprocess
import time

from gpu_monitor import write_json

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parent


def responses(model, half):
    path = ROOT / "results/E0" / f"check_{model}_{half}.sqlite"
    with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as conn:
        return {k: json.loads(v) for k, v in conn.execute("select k,v from cache")}


def cases(model, tok):
    a, b = responses(model, "a"), responses(model, "b")
    assert a.keys() == b.keys() and len(a) == 200
    changed, controls, skipped = [], [], []
    for key in sorted(a):
        x, y = a[key], b[key]
        assert x["model"] == y["model"] and x["execution_id"] == y["execution_id"] and x["request"] == y["request"]
        ids = tok.apply_chat_template(x["request"]["messages"], tokenize=True, add_generation_prompt=True)
        if any(len(ids) != r["response"]["usage"]["prompt_tokens"] for r in (x, y)):
            skipped.append([key, "prompt token count differs from server"])
            continue
        seq = [tok.encode(r["response"]["choices"][0]["message"]["content"], add_special_tokens=False) for r in (x, y)]
        shortest = min(map(len, seq))
        if not shortest:
            skipped.append([key, "empty response"])
            continue
        mismatch = x["text"] != y["text"]
        cut = next((i for i in range(shortest) if seq[0][i] != seq[1][i]), shortest) if mismatch else shortest // 2
        if cut == shortest:
            skipped.append([key, "divergence at termination or text normalization"])
            continue
        row = dict(key=key, changed=mismatch, cut=cut, input=ids + seq[0][:cut], observed=[s[cut] for s in seq])
        (changed if mismatch else controls).append(row)
    return changed + controls[:len(changed)], skipped


def load_model(model, path, device):
    import torch
    from safetensors import safe_open
    from transformers import AutoConfig, AutoModelForCausalLM
    from transformers.integrations.accelerate import init_empty_weights

    cfg = AutoConfig.from_pretrained(path, local_files_only=True)
    cfg = getattr(cfg, "text_config", cfg)
    cfg._attn_implementation = "eager"
    with init_empty_weights(include_buffers=False):
        net = AutoModelForCausalLM.from_config(cfg, attn_implementation="eager")
    net.eval()
    weight_map = json.loads((path / "model.safetensors.index.json").read_text())["weight_map"]
    prefix = "language_model." if model == "M6" else ""
    for module_name, module in net.named_modules():
        for name, buffer in module.named_buffers(recurse=False):
            module._buffers[name] = buffer.to(device)
        params = {}
        for name, param in module.named_parameters(recurse=False):
            key = prefix + module_name + "." + name
            if key not in weight_map and module_name == "lm_head" and cfg.tie_word_embeddings:
                key = prefix + "model.embed_tokens.weight"
            assert key in weight_map, key
            params[name] = (key, param)
        if not params:
            continue

        def before(mod, args, params=params):
            for name, (key, old) in params.items():
                with safe_open(path / weight_map[key], framework="pt", device="cpu") as f:
                    data = f.get_tensor(key)
                    assert data.shape == old.shape
                    mod._parameters[name] = torch.nn.Parameter(data.to(device, torch.float32), requires_grad=False)

        def after(mod, args, output, params=params):
            for name, (_, placeholder) in params.items():
                mod._parameters[name] = placeholder
        module.register_forward_pre_hook(before)
        module.register_forward_hook(after)
    return net


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=["M5","M6"])
    parser.add_argument("gpu",type=int)
    parser.add_argument("part",type=int)
    parser.add_argument("parts",type=int)
    args = parser.parse_args()
    target = PROJECT / "operations/decoder_checks" / f"{args.model}_{args.part}_of_{args.parts}.json"
    job_lock = target.with_suffix(".lock").open("a")
    fcntl.flock(job_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if target.exists():
        return
    metrics = ["nvidia-smi","-i",str(args.gpu),"--query-gpu=uuid,memory.used,utilization.gpu","--format=csv,noheader,nounits"]
    uuid, _, _ = subprocess.check_output(metrics,text=True).strip().split(", ")
    gpu_lock = (PROJECT / "operations" / (uuid+".lock")).open("a")
    fcntl.flock(gpu_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    _, used, util = subprocess.check_output(metrics,text=True).strip().split(", ")
    procs = subprocess.check_output(["nvidia-smi","-i",str(args.gpu),"--query-compute-apps=pid","--format=csv,noheader"],text=True)
    if int(used) >= 128 or int(util) >= 5 or procs.strip():
        raise RuntimeError("GPU is occupied")
    os.environ["CUDA_VISIBLE_DEVICES"] = uuid
    import torch
    from transformers import AutoTokenizer
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda:0")
    path = PROJECT / "models" / args.model
    tok = AutoTokenizer.from_pretrained(path,local_files_only=True)
    rows, skipped = cases(args.model,tok)
    rows = rows[args.part::args.parts]
    if not rows:
        raise RuntimeError(f"No diagnostic examples: {skipped[:2]}")
    print("Evaluating",len(rows),"prefixes on",uuid,flush=True)
    with torch.inference_mode():
        model = load_model(args.model,path,device)
        width = max(len(row["input"]) for row in rows)
        ids = torch.zeros((len(rows),width),dtype=torch.long,device=device)
        mask = torch.zeros_like(ids)
        for i,row in enumerate(rows):
            tokens = row.pop("input")
            ids[i,-len(tokens):] = torch.tensor(tokens)
            mask[i,-len(tokens):] = 1
        positions=(mask.cumsum(-1)-1).clamp_min(0)
        scores = model(input_ids=ids,attention_mask=mask,position_ids=positions,use_cache=False,logits_to_keep=1).logits[:, -1, :].cpu()
        assert torch.isfinite(scores).all()
        for row, value in zip(rows,scores):
            best, top_ids=value.topk(2)
            row.update(top_ids=top_ids.tolist(),top_gap=float(best[0]-best[1]),observed_scores=value[row["observed"]].tolist())
    write_json(target,dict(model=args.model,revision=json.loads((path/"VERIFIED.json").read_text())["revision"],
        host=socket.gethostname(),gpu=uuid,finished_at=time.time(),part=args.part,parts=args.parts,
        method="FP32 eager teacher-forced reference on re-tokenized cached text. Diagnostic only.",examples=rows,skipped=skipped))
    print(target,flush=True)


if __name__ == "__main__":
    main()
