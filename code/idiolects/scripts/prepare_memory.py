"""Freeze shared chunk boundaries using history only, with six verified tokenizers."""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from idiolects import config
from idiolects.memory import make_chunks, validate_chunks
from idiolects.schemas import io, load_instances
from idiolects.tokenization import tokenizer


def main():
    models = config.model_group("matrix")
    toks = [tokenizer(m) for m in models]
    cfg = config.task_cfg("longmemeval")
    rule = dict(max_sessions=cfg["sessions_per_chunk"], max_tokens=cfg["max_chunk_tokens"],
                tokenizers={m: config.models()[m]["revision"] for m in models})
    for split in ["dev", "test"]:
        path = config.instances_path("longmemeval", split)
        rows = load_instances(path)
        for i, inst in enumerate(rows):
            if inst.meta.get("memory_chunking") == rule:
                continue
            inst.meta["memory_chunks"] = make_chunks(inst.history, toks, rule["max_sessions"], rule["max_tokens"])
            validate_chunks(inst.history, inst.meta["memory_chunks"], max_sessions=rule["max_sessions"])
            inst.meta["memory_chunking"] = rule
            if (i + 1) % 10 == 0:
                print(split, i + 1, '/', len(rows), flush=True)
        io.write_all(path, rows)
        print(split, 'frozen chunks', sum(len(x.meta["memory_chunks"]) for x in rows), flush=True)
    (config.RESULTS / "operations/memory_chunking.json").write_text(json.dumps(rule, indent=2) + "\n")


if __name__ == "__main__":
    main()
