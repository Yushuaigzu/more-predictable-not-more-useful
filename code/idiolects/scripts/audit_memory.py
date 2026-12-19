"""Audit lossless frozen memory chunks and actual tokenizer context bounds."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from idiolects import config, reader, tasks
from idiolects.memory import render_chunk, validate_chunks
from idiolects.schemas import load_instances
from idiolects.tokenization import chat_tokens, tokenizer


def main():
    task = tasks.get("longmemeval")
    cfg = config.task_cfg("longmemeval")
    splits = {s: load_instances(config.instances_path("longmemeval", s)) for s in ["dev", "test"]}
    assert len(splits["dev"]) == cfg["n_dev"] and len(splits["test"]) == cfg["n_test"]
    assert not {x.instance_id for x in splits["dev"]} & {x.instance_id for x in splits["test"]}
    rows = splits["dev"] + splits["test"]
    chunks = []
    for inst in rows:
        validate_chunks(inst.history, inst.meta["memory_chunks"], max_sessions=cfg["sessions_per_chunk"])
        chunks.extend((inst.instance_id, render_chunk(inst.history, pieces)) for pieces in inst.meta["memory_chunks"])
    print("Lossless coverage and disjoint splits passed:", len(rows), "instances,", len(chunks), "chunks", flush=True)
    longest = max(splits["dev"], key=lambda x: len(task.material(x)))
    def check(mid):
        tok = tokenizer(mid)
        counts = [(len(tok.encode(text, add_special_tokens=False)), iid) for iid, text in chunks]
        maximum, iid = max(counts)
        assert maximum <= cfg["max_chunk_tokens"], (mid, maximum, iid)
        prefix = reader._lme_full_history(task, longest, mid)
        p = config.prompt("reader_lme_full").format(prefix=prefix, question=longest.meta["question"], question_date=longest.meta["question_date"])
        full_tokens = len(chat_tokens(mid, [{"role": "user", "content": p}]))
        assert full_tokens + config.load("tasks")["decoding"]["max_tokens_answer"] <= config.models()[mid]["max_context"]
        print(mid, "maximum chunk tokens", maximum, "full-reader prompt tokens", full_tokens, flush=True)
        return mid, dict(max_chunk_tokens=maximum, longest_chunk_instance=iid,
                         full_reader_tokens=full_tokens, full_reader_case=longest.instance_id)
    with ThreadPoolExecutor(6) as pool:
        models = dict(pool.map(check, config.model_group("matrix")))
    result = dict(instances={k: len(v) for k,v in splits.items()}, chunks=len(chunks), lossless=True,
                  disjoint_splits=True, models=models, purpose="Data/context audit; not model-performance evidence")
    (config.RESULTS / "operations/memory_audit.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
