"""E0 - infrastructure and sanity checks (T00).

  --stage pre    before E1: models resolve, smoke test, determinism, cache replay
  --stage post   after E1 + E3: replay fidelity, retrieval determinism, parser coverage,
                 word counter + judge validation sheets (exported for people, scored when filled)
"""
from __future__ import annotations

import random
import tempfile
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .. import config, tasks
from ..llm import LLM, Cache, pmap
from ..schemas import io, load_instances
from ..tables import write_cells
from ..textutil import count_words

ROWS = {
    "models": "Model ids and revisions resolve | 13 models | all load in vLLM",
    "smoke": "Chat-template smoke test | 13 models | well-formed reply to 5 fixed prompts",
    "det": "Decoding determinism | M1–M6, 200 repeated requests each | ≥ 98% identical outputs",
    "cache": "Cache replay | 500 cached requests | 100% served from cache, 0 GPU calls",
    "replay": "ALFWorld replay fidelity | 100 S episodes | 100% of observations match after replay",
    "retr": "MuSiQue retrieval determinism | 100 questions | identical top-2 for repeated queries",
    "parse": "Action parser coverage | S + M1–M6, 200 turns each per task | ≥ 98% of turns parse",
    "words": "Word counter | 50 summaries, hand-counted | exact match",
    "judge": "Judge J vs human (T3 correctness) | 100 answers, 2 annotators | Cohen's κ ≥ 0.80",
}
SMOKE = ["What is 17 + 25? Reply with the number only.", "Name the capital of France in one word.",
         "Reply with exactly: OK", "List three colors, comma-separated.", "Write one sentence about rain."]
ALL_MODELS = ["M1", "M2", "M3", "M4", "M5", "M6", "S", "J", "P1", "P2", "X1", "X2", "X3"]


def _set(key, value, ok):
    write_cells("T00", {(ROWS[key], "Measured value"): value, (ROWS[key], "Pass (Y/N)"): "Y" if ok else "N"})
    print(f"[E0] {ROWS[key].split(' | ')[0]}: {value} -> {'PASS' if ok else 'FAIL'}")


def pre(only_model=None):
    """Check one deployed model at a time; missing models remain explicitly pending."""
    out = config.RESULTS / "E0"
    out.mkdir(exist_ok=True, parents=True)
    rng = random.Random(13)
    prompts = [f"Summarize in one sentence: the agent opened drawer {rng.randint(1, 9)} and found a key {i}." for i in range(200)]
    for mid in ([only_model] if only_model else ALL_MODELS):
        m = config.models()[mid]
        c1, c2 = Cache(out / f"check_{mid}_a.sqlite"), Cache(out / f"check_{mid}_b.sqlite")
        a, b = LLM(cache=c1), LLM(cache=c2)
        record = dict(model=mid, revision=m["revision"], execution_id=m.get("execution_id"), time=time.time())
        served = [x.id for x in a._client(mid).models.list().data]
        record["resolve"] = a._served_name(mid) in served
        if not record["resolve"]:
            raise RuntimeError(f"{mid} is not served at its configured endpoint")
        smoke_cache = out / f"smoke_{mid}_{time.time_ns()}.sqlite"
        smoke_llm = LLM(cache=Cache(smoke_cache))
        outs = [smoke_llm.chat(mid, [{"role": "user", "content": p}], max_tokens=8192 if mid in ("J", "X1") else 64) for p in SMOKE]
        record["smoke_cache"] = str(smoke_cache)
        record["smoke_outputs"] = outs
        record["smoke"] = all(outs) and "42" in outs[0] and "paris" in outs[1].lower() and outs[2].strip().strip('"') == "OK"
        if not record["smoke"]:
            (out / f"model_{mid}.json").write_text(json.dumps(record, indent=2))
            raise RuntimeError(f"{mid} failed the fixed chat-template smoke test")
        if mid in config.model_group("matrix"):
            o1 = pmap(lambda p: a.chat(mid, [{"role": "user", "content": p}], max_tokens=64), prompts, 16)
            o2 = pmap(lambda p: b.chat(mid, [{"role": "user", "content": p}], max_tokens=64), prompts, 16)
            errors = [x for x in o1 + o2 if isinstance(x, Exception)]
            if errors:
                raise RuntimeError(f"{mid}: failed determinism requests") from errors[0]
            record["determinism"] = float(np.mean([x == y for x, y in zip(o1, o2)]))
            off = LLM(cache=c1, offline=True)
            take = 84 if mid in ("M1", "M2") else 83
            for p in prompts[:take]:
                off.chat(mid, [{"role": "user", "content": p}], max_tokens=64)
            record["cache_replayed"] = take
            record["cache_gpu_calls"] = off.calls
        (out / f"model_{mid}.json").write_text(json.dumps(record, indent=2) + "\n")
        print(f"[E0] {mid}: {json.dumps(record)}", flush=True)
        if record.get("determinism", 1.) < .98:
            report_pre()
            raise RuntimeError(f"{mid}: decoding determinism is below the 98% gate")
    report_pre()


def report_pre():
    """Aggregate the saved checks for the configured model revisions and deployments."""
    out = config.RESULTS / "E0"
    records = {m: json.loads((out / f"model_{m}.json").read_text()) for m in ALL_MODELS if (out / f"model_{m}.json").exists()}
    records = {mid: r for mid, r in records.items() if r.get("revision") == config.models()[mid]["revision"]
               and r.get("execution_id") == config.models()[mid].get("execution_id")}
    resolved = sum(r.get("resolve", False) for r in records.values())
    smoked = sum(r.get("smoke", False) for r in records.values())
    _set("models", f"{resolved}/13 resolve ({13-len(records)} pending)", resolved == 13)
    _set("smoke", f"{smoked}/13 pass ({13-len(records)} pending)", smoked == 13)
    rates = [records[m]["determinism"] for m in config.model_group("matrix") if m in records and "determinism" in records[m]]
    if rates:
        _set("det", f"min identical = {100 * min(rates):.1f}% ({len(rates)}/6 checked)", len(rates) == 6 and min(rates) >= .98)
    replayed = sum(r.get("cache_replayed", 0) for r in records.values())
    if replayed:
        _set("cache", f"{replayed}/500 from cache", replayed == 500 and all(r.get("cache_gpu_calls", 0) == 0 for r in records.values()))


def check_replay():
    # ALFWorld replay
    alf = tasks.get("alfworld")
    insts = load_instances(config.instances_path("alfworld", "test"))
    episode_ids = list(dict.fromkeys(x.meta["gamefile"] for x in insts))[:100]
    if episode_ids:
        cached = alf.source_cache("S")
        def replay(gf):
            from ..tasks.alfworld import TWEnv
            steps = cached[gf].steps
            env = TWEnv(gf, max_steps=len(steps) + 5)
            try:
                got = env.replay([s.action for s in steps])
                return len(got) == len(steps) and all(a.strip() == b.observation.strip() for a, b in zip(got, steps))
            finally:
                env.close()
        res = pmap(replay, episode_ids, 8, "replay")
        good = sum(r is True for r in res)
        _set("replay", f"{good}/100 complete episodes match ({len(episode_ids)} available)", good == 100)
    check_retrieval()


def check_retrieval():
    """Compare independent BM25 indices on 100 questions, including before the test split is frozen."""
    from ..tasks.musique import SearchEnv
    msq = tasks.get("musique")
    mi = load_instances(config.instances_path("musique", "test"))[:100]
    if len(mi) == 100:
        cases = [it.meta["raw"] for it in mi]
        origin = "frozen test"
    else:
        if not config.data_path(msq.cfg["path"]).is_file():
            return
        candidates = sorted(msq.load_raw(), key=lambda r: r["id"])
        cases = random.Random(config.load("tasks")["seed"]).sample(candidates, min(100, len(candidates)))
        origin = "raw candidate questions"
    evidence = []
    for ex in cases:
        first, second = (SearchEnv(ex, 2, []).bm25.top(ex["question"], 2) for _ in range(2))
        evidence.append(dict(id=ex["id"], origin=origin, first=first, second=second,
                             identical=first == second and len(set(first)) == 2))
    same = sum(r["identical"] for r in evidence)
    io.write_all(config.RESULTS / "E0/musique_retrieval.jsonl", evidence)
    _set("retr", f"{same}/100 identical ({origin})", same == 100 and len({r["id"] for r in evidence}) == 100)


def post():
    out = config.RESULTS / "E0"
    out.mkdir(parents=True, exist_ok=True)
    check_replay()
    # parser coverage from reader runs (E3) and source logs
    coverage = parser_coverage()
    complete = all(x["turns"] >= 200 for x in coverage.values())
    rates = [x["parsed"] / x["turns"] for x in coverage.values() if x["turns"]]
    checked = sum(x["turns"] >= 200 for x in coverage.values())
    _set("parse", f"{checked}/14 groups have ≥200 turns; min {100*min(rates):.1f}%" if rates else "0/14 groups checked",
         complete and min(rates, default=0) >= .98)
    (out / "parser_coverage.json").write_text(json.dumps(coverage, indent=2))
    # Diagnostic pilot parser coverage (E2) broken down per condition so Full/None/Default
    # parse regressions cannot be masked by pooling across conditions.
    if config.Paths("E2").runs.exists():
        e2_cov = parser_coverage(reader_exp="E2", include_source=False, by_condition=True)
        (out / "parser_coverage_e2.json").write_text(json.dumps(e2_cov, indent=2))
        e2_bad = {
            k: f"{v['parsed']}/{v['turns']} ({100 * v['parsed'] / v['turns']:.1f}%)"
            for k, v in e2_cov.items()
            if v["turns"] and (v["parsed"] / v["turns"]) < 0.98
        }
        if e2_bad:
            print(f"[E0] WARNING: E2 pilot parser coverage < 98%: {e2_bad}")
    # word counter sheet
    wsheet = out / "word_count_check.csv"
    sp = config.Paths("E2").summaries
    if not wsheet.exists() and sp.exists():
        s = pd.DataFrame(list(io.read(sp)))
        if len(s) >= 50:
            s = s.sample(n=50, random_state=13)
            s[["task", "instance_id", "writer", "budget", "text"]].assign(hand_count="").to_csv(wsheet, index=False)
            print(f"[E0] hand-count sheet prepared: {wsheet}; human validation pending")
    elif wsheet.exists():
        s = pd.read_csv(wsheet).dropna(subset=["hand_count"])
        if len(s):
            match = sum(int(h) == count_words(t) for h, t in zip(s.hand_count, s.text))
            _set("words", f"{match}/50 exact ({len(s)} annotated)", len(s) == 50 and match == 50)
    # judge sheet (T3 answers)
    jsheet = out / "judge_check.csv"
    rp = config.Paths("E2").runs
    if not jsheet.exists() and rp.exists():
        df = pd.DataFrame(list(io.read(rp)))
        df = df[(df.task == "longmemeval") & df.success.notna()]
        if len(df) >= 100:
            df = df.sample(n=100, random_state=13).reset_index(drop=True)
            im = {x.instance_id: x for x in load_instances(config.instances_path("longmemeval", "dev"))}
            df = df.assign(item_id=[f"judge-{i:03d}" for i in range(100)],
                           question=[im[i].meta["question"] for i in df.instance_id],
                           gold=[im[i].gold_answer[0] for i in df.instance_id], judge=df.success.astype(int),
                           annotator1="", annotator2="")
            df[["item_id", "instance_id", "reader", "writer", "condition", "judge"]].to_csv(out / "judge_check_key.csv", index=False)
            df[["item_id", "question", "gold", "answer", "annotator1", "annotator2"]].to_csv(jsheet, index=False)
            print(f"[E0] blinded judge-validation sheet prepared: {jsheet}; human validation pending")
    elif jsheet.exists():
        from sklearn.metrics import cohen_kappa_score
        s = pd.read_csv(jsheet).merge(pd.read_csv(out / "judge_check_key.csv"), on="item_id", validate="one_to_one")
        s = s.dropna(subset=["annotator1", "annotator2"])
        if len(s):
            if not all(set(s[c]) <= {0, 1} for c in ["judge", "annotator1", "annotator2"]):
                raise ValueError("Correctness annotations must be 0 or 1")
            kappas = [cohen_kappa_score(s.judge, s[c].astype(int)) for c in ["annotator1", "annotator2"]]
            kh = cohen_kappa_score(s.annotator1.astype(int), s.annotator2.astype(int))
            _set("judge", f"J/human κ={kappas[0]:.2f},{kappas[1]:.2f}; human/human κ={kh:.2f} (n={len(s)}/100)",
                 len(s) == 100 and all(np.isfinite(k) and k >= .8 for k in kappas))


def parser_coverage(reader_exp: str = "E3", include_source: bool = True, by_condition: bool = False):
    """Require source and every reader on both agent tasks; never drop failed turns."""
    mids = (["S"] if include_source else []) + list(config.model_group("matrix"))
    agent_tasks = ["alfworld", "musique"]
    if by_condition:
        groups: dict[str, dict[str, int]] = {}
    else:
        groups = {f"{mid}/{task}": dict(turns=0, parsed=0) for mid in mids for task in agent_tasks}

    def add(key: str, steps):
        group = groups.setdefault(key, dict(turns=0, parsed=0))
        group["turns"] += len(steps)
        group["parsed"] += sum(s["action"] != "<parse-failure>" for s in steps)

    if include_source:
        for task in agent_tasks:
            fingerprint = tasks.get(task).source_protocol("S")
            for row in io.read(config.RESULTS / "E1" / f"source_episodes_{task}_S.jsonl"):
                if row.get("protocol_hash") == fingerprint:
                    add(f"S/{task}/source" if by_condition else f"S/{task}", row["steps"])
    allowed_mids = set(mids)
    for row in io.read(config.Paths(reader_exp).runs):
        if row["reader"] not in allowed_mids or row["task"] not in agent_tasks:
            continue
        cond = row.get("condition") or "unknown"
        key = f"{row['reader']}/{row['task']}/{cond}" if by_condition else f"{row['reader']}/{row['task']}"
        add(key, row.get("transcript") or [])
    return dict(sorted(groups.items())) if by_condition else groups


def run(stage: str, only_model=None):
    if stage in ("pre", "all"):
        pre(only_model)
    if stage in ("post", "all"):
        post()
