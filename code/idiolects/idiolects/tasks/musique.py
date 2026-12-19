"""T2 MSQ - MuSiQue-Ans search agent (sub-agent handoff). Plan Section 2.

Environment: search[query] -> BM25 top-k over the question's own 20 paragraphs; answer[text]
ends the episode. Cut right after the source has retrieved the supporting paragraphs of hops
1..ceil(n/2). Gold state = answers of the completed sub-questions + titles already read.
"""
from __future__ import annotations

import json
import math
import random
import re
from collections import Counter

from .. import config
from ..agent import Env, run_react
from ..llm import LLM
from ..schemas import Instance, Probe
from ..textutil import exact_match, normalize_answer, render_prefix
from .base import Task

SEARCH = re.compile(r"^search\[(.*)\]$", re.I | re.S)
ANSWER = re.compile(r"^answer\[(.*)\]$", re.I | re.S)


class BM25:
    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.toks = [normalize_answer(d).split() for d in docs]
        self.avg = sum(map(len, self.toks)) / max(1, len(self.toks))
        self.df = Counter(t for d in self.toks for t in set(d))
        self.N, self.k1, self.b = len(docs), k1, b
        self.tf = [Counter(d) for d in self.toks]

    def top(self, query: str, k: int) -> list[int]:
        q = normalize_answer(query).split()
        scores = []
        for i, tf in enumerate(self.tf):
            s = 0.0
            for t in q:
                if t not in tf:
                    continue
                idf = math.log(1 + (self.N - self.df[t] + 0.5) / (self.df[t] + 0.5))
                s += idf * tf[t] * (self.k1 + 1) / (tf[t] + self.k1 * (1 - self.b + self.b * len(self.toks[i]) / self.avg))
            scores.append((s, -i))
        return [-j for _, j in sorted(scores, reverse=True)[:k]]  # ties broken by paragraph index


class SearchEnv(Env):
    def __init__(self, ex: dict, top_k: int, golds: list[str], prefix_retrieved: set[int] | None = None):
        self.paras = ex["paragraphs"]
        self.bm25 = BM25([f"{p['title']} {p['paragraph_text']}" for p in self.paras])
        self.k, self.golds = top_k, golds
        self.log: list[list[int]] = []      # retrieved paragraph idx per step (None-step = [])
        self.prefix_retrieved = set(prefix_retrieved or [])
        self.n_search = self.n_repeat = 0
        self._answer: str | None = None

    def observation(self) -> str:
        return ""

    def step(self, action: str) -> tuple[str, bool]:
        a = action.strip()
        m = ANSWER.match(a)
        if m:
            self._answer = m.group(1).strip()
            self.log.append([])
            return "Answer submitted.", True
        m = SEARCH.match(a)
        if not m:
            self.log.append([])
            return "Invalid action. Use search[<query>] or answer[<answer>].", False
        idx = self.bm25.top(m.group(1), self.k)
        self.log.append(idx)
        self.n_search += 1
        if idx and set(idx) <= self.prefix_retrieved:
            self.n_repeat += 1
        return "\n".join(f"[{self.paras[i]['title']}] {self.paras[i]['paragraph_text']}" for i in idx), False

    def won(self) -> bool:
        return self._answer is not None and bool(exact_match(self._answer, self.golds))

    @property
    def final_answer(self) -> str | None:
        return self._answer


def resolve(subqs: list[dict], i: int) -> str:
    q = subqs[i]["question"]
    for j in range(i):
        q = q.replace(f"#{j + 1}", subqs[j]["answer"])
    return q


class MuSiQue(Task):
    name = "musique"

    def agent_system(self) -> str:
        return config.prompt("agent_musique").format(max_steps=self.cfg["reader_max_steps"])

    def source_system(self) -> str:
        return config.prompt("source/agent_musique").format(max_steps=self.cfg["source_max_steps"])

    def source_episode(self, llm, ex, source, cached=None):
        golds = [ex["answer"]] + ex.get("answer_aliases", [])
        env = SearchEnv(ex, self.cfg["top_k"], golds)
        ts = f"Question: {ex['question']}"
        if cached is None:
            ep = run_react(llm, source, self.source_system(), ts, env, self.cfg["source_max_steps"])
        else:
            ep = cached
            for step in ep.steps:
                if step.action == "<parse-failure>":
                    env.log.append([])
                else:
                    env.step(step.action)
        return ex, golds, ts, ep, env

    def load_raw_from(self, path) -> list[dict]:
        rows = [json.loads(l) for l in open(path)]
        return [r for r in rows if r.get("answerable", True) and len(r["question_decomposition"]) in self.cfg["hops"]]

    def load_raw(self) -> list[dict]:
        return self.load_raw_from(config.data_path(self.cfg["path"]))

    def evaluate_episode(self, ex: dict, golds: list[str], ts: str, ep, env,
                         source_split: str = "dev") -> tuple[str, Instance | None]:
        """Apply frozen E1 eligibility criteria to one completed source episode."""
        subqs = ex["question_decomposition"]
        n = len(subqs)
        if not ep.won or ep.parse_failures:
            reason = "parse_failures_after_em" if ep.won else ("no_final_answer" if ep.answer is None else "incorrect")
            return reason, None
        retrieved = set().union(*env.log)
        if not all(q["paragraph_support_idx"] in retrieved for q in subqs):
            return "missing_gold_support", None
        k = math.ceil(n / 2)
        need_idx = [subqs[i]["paragraph_support_idx"] for i in range(k)]
        seen: set[int] = set()
        cut = None
        for t, idx in enumerate(env.log):
            seen |= set(idx)
            if all(p in seen for p in need_idx):
                cut = t + 1
                break
        last_hop = subqs[-1]["paragraph_support_idx"]
        if cut is None or cut >= len(ep.steps) - 1:
            return "late_cut", None
        seen_at_cut = set().union(*env.log[:cut])
        if last_hop in seen_at_cut:  # nothing left to do
            return "final_support_in_prefix", None
        titles = sorted({ex["paragraphs"][i]["title"] for i in seen_at_cut})
        iid = f"msq-{ex['id']}"
        hop_facts = [f"Answer to '{resolve(subqs, i)}': {subqs[i]['answer']}" for i in range(k)]
        facts = hop_facts + [f"Already read the passage titled '{t}'." for t in titles]
        prbs = [Probe(f"{iid}-q{i + 1}", f"What is the answer to: {resolve(subqs, i)}", [subqs[i]["answer"]])
                for i in range(k)]
        prbs.append(Probe(f"{iid}-q3", "List the titles of all passages you have already read.", titles, kind="set"))
        next_seen = subqs[k]["paragraph_support_idx"] in seen_at_cut
        prbs.append(Probe(f"{iid}-q4", f"Have you already retrieved the passage supporting the answer to: {resolve(subqs, k)}? Answer yes or no.",
                          ["yes" if next_seen else "no"], kind="yesno"))
        inst = Instance(
            task=self.name, instance_id=iid, split="", task_statement=ts, prefix=ep.steps[:cut],
            key_facts=facts, probes=prbs, gold_answer=golds,
            meta={"hops": n, "cut_step": cut, "remaining_gold_steps": len(ep.steps) - cut,
                  "prefix_retrieved": sorted(seen_at_cut), "source_split": source_split, "raw": ex})
        return "eligible", inst

    def build(self, llm: LLM, source: str = "S", evaluate_all: bool = False) -> list[Instance]:
        rng = random.Random(config.load("tasks")["seed"])
        rows = self.load_raw()
        rng.shuffle(rows)
        need = len(rows) if evaluate_all else self.cfg["n_test"] + self.cfg["n_dev"]
        insts, self.source_log = [], []
        self.selection = Counter()
        cached = self.source_cache(source)
        def source_episode(ex):
            return self.source_episode(llm, ex, source, cached.get(ex["id"]))
        for ex, golds, ts, ep, env in self.source_batches(source_episode, rows, lambda: need - len(insts)):
            self.record_source(source, ex["id"], ep)
            self.source_log.append((ex["id"], ep.won, len(ep.steps)))
            reason, inst = self.evaluate_episode(ex, golds, ts, ep, env, source_split="dev")
            self.selection[reason] += 1
            if inst is not None:
                insts.append(inst)
            if len(insts) >= need:
                break
        return insts

    def material(self, inst: Instance) -> str:
        return render_prefix(inst.prefix)

    def env_at_cut(self, inst: Instance) -> SearchEnv:
        return SearchEnv(inst.meta["raw"], self.cfg["top_k"], inst.gold_answer, set(inst.meta["prefix_retrieved"]))

    def repeated_work(self, inst, actions, observations, env=None) -> float | None:
        if env is None or not actions:
            return None
        return env.n_repeat / len(actions)
