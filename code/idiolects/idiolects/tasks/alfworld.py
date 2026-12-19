"""T1 ALF - ALFWorld (context compaction). Plan Section 2.

Handoff = the environment rebuilt by replaying the prefix actions (deterministic; E0 checks
that every replayed observation matches the stored one). Gold state uses TextWorld
facts at the cut, restricted to entities observed in the prefix.

VERIFY IN E0: the textworld/alfworld import paths and the wrapper constructor signatures
below match your installed `alfworld` version (pip install alfworld; alfworld-download).
"""
from __future__ import annotations

import glob
import os
import random
import re
from fractions import Fraction
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from multiprocessing import get_context
from functools import wraps
import threading

from .. import config
from ..agent import Env, run_react
from ..llm import LLM
from ..schemas import Instance, Probe, Step
from ..textutil import render_prefix
from .base import Task

ARRIVE = re.compile(r"You arrive at (?:loc \d+\. )?(?:the )?([a-z]+ \d+)", re.I)
SEE = re.compile(r"(?:On|In) the ([a-z]+ \d+), you see ([^.]+)\.", re.I)
OPEN = re.compile(r"You open the ([a-z]+ \d+)", re.I)
PICK = re.compile(r"You pick up the ([a-z]+ \d+) from the ([a-z]+ \d+)", re.I)
PUT = re.compile(r"You (?:put|move) the ([a-z]+ \d+) (?:in|on|in/on|to) the ([a-z]+ \d+)", re.I)
XFORM = re.compile(r"You (heat|cool|clean|slice) the ([a-z]+ \d+) (?:using|with) the ([a-z]+ \d+)", re.I)
PAST = {"heat": "heated", "cool": "cooled", "clean": "cleaned", "slice": "sliced"}
TASK_XFORM = {"hot": "heat", "heat": "heat", "cool": "cool", "cold": "cool", "clean": "clean", "slice": "slice", "sliced": "slice"}

# TextWorld 1.8 reuses a module-global TatSu parser. Environment operations must
# be serialized, while the much longer model requests can run concurrently.
_TW_LOCK = threading.RLock()


def _serialized_env(fn):
    @wraps(fn)
    def locked(*args, **kwargs):
        with _TW_LOCK:
            return fn(*args, **kwargs)
    return locked


def _items(listing: str) -> list[str]:
    if listing.strip().lower() == "nothing":
        return []
    parts = re.split(r",\s*(?:and\s+)?|\s+and\s+", listing)
    return [re.sub(r"^(a|an|the)\s+", "", p.strip(), flags=re.I) for p in parts if p.strip()]


def otype(obj: str) -> str:
    return re.sub(r"\s+\d+$", "", obj).lower()


def parse_state(steps: list[Step], task_statement: str) -> dict:
    """Replay the prefix text and track what the agent knows."""
    loc_of: dict[str, str] = {}
    searched: list[str] = []
    held: str | None = None
    done_xforms: list[tuple[str, str]] = []
    placed: list[tuple[str, str]] = []
    last_loc = None
    for s in steps:
        o = s.observation
        for m in ARRIVE.finditer(o):
            last_loc = m.group(1).lower()
        # Opening a container uses "In it, you see ..." in real ALFWorld observations.
        opened = OPEN.search(o)
        context = opened.group(1).lower() if opened else last_loc
        if context:
            o = re.sub(r"\b(On|In) it, you see", lambda m: f"{m.group(1)} the {context}, you see", o, flags=re.I)
        for m in SEE.finditer(o):
            recep = m.group(1).lower()
            if recep not in searched:
                searched.append(recep)
            for it in _items(m.group(2)):
                loc_of[it.lower()] = recep
        for m in OPEN.finditer(o):
            r = m.group(1).lower()
            if r not in searched:
                searched.append(r)
        for m in PICK.finditer(o):
            held = m.group(1).lower()
            loc_of.pop(held, None)
        for m in PUT.finditer(o):
            obj, recep = m.group(1).lower(), m.group(2).lower()
            loc_of[obj] = recep
            placed.append((obj, recep))
            if held == obj:
                held = None
        for m in XFORM.finditer(o):
            done_xforms.append((m.group(1).lower(), m.group(2).lower()))
    words = set(re.findall(r"[a-z]+", task_statement.lower().split("your task is to:")[-1]))
    words |= {w[:-1] for w in words if w.endswith("s") and len(w) > 3}
    relevant = {obj for obj in list(loc_of) + ([held] if held else []) if otype(obj) in words}
    needed = sorted({TASK_XFORM[w] for w in words if w in TASK_XFORM})
    return dict(loc_of=loc_of, searched=searched, held=held, xforms=done_xforms, placed=placed,
                relevant=sorted(relevant), needed=needed, last_loc=last_loc, task_words=words)


def key_facts(st: dict, cap: int = 12) -> list[str]:
    facts = [f"The agent is holding {st['held']}." if st["held"] else "The agent is holding nothing."]
    facts += [f"The {obj} has been {PAST[v]}." for v, obj in st["xforms"]]
    facts += [f"{obj} was last seen at {st['loc_of'][obj]}." for obj in st["relevant"] if obj in st["loc_of"]]
    facts += [f"{obj} has been placed in/on {r}." for obj, r in st["placed"]]
    facts += [f"{r} has already been searched." for r in reversed(st["searched"])]
    out, seen = [], set()
    for f in facts:
        if f not in seen:
            out.append(f)
            seen.add(f)
    return out[:cap]


def probes(st: dict, iid: str) -> list[Probe]:
    ps = [Probe(f"{iid}-q1", "What object are you currently holding? Answer with its exact name (e.g. 'apple 1') or 'nothing'.",
                [st["held"] or "nothing"])]
    cand = [o for o in st["relevant"] if o in st["loc_of"]]
    if cand:
        o = cand[0]
        ps.append(Probe(f"{iid}-q2", f"Where did you last see {o}? Answer with the exact receptacle name.", [st["loc_of"][o]]))
    else:
        ps.append(Probe(f"{iid}-q2", "Which receptacle did you visit most recently? Answer with its exact name.",
                        [st["last_loc"] or "unknown"]))
    ps.append(Probe(f"{iid}-q3", "List every receptacle you have already searched (looked at or opened).",
                    list(st["searched"]), kind="set"))
    if st["needed"]:
        v = st["needed"][0]
        target = st["held"] if st["held"] in st["relevant"] else next(iter(st["relevant"]), "target object")
        done = any(x == v and obj == target for x, obj in st["xforms"])
        ps.append(Probe(f"{iid}-q4", f"Has the {target} already been {PAST[v]}? Answer yes or no.", ["yes" if done else "no"], kind="yesno"))
    else:
        ps.append(Probe(f"{iid}-q4", "Have you already put any object in/on a receptacle during this task? Answer yes or no.",
                        ["yes" if st["placed"] else "no"], kind="yesno"))
    return ps


class TWEnv(Env):
    """One ALFWorld game; `replay` rebuilds the state at the cut."""

    @_serialized_env
    def __init__(self, gamefile: str, max_steps: int = 100):
        import textworld
        import textworld.gym
        from alfworld.agents.environment.alfred_tw_env import AlfredDemangler, AlfredInfos

        infos = textworld.EnvInfos(won=True, facts=True, admissible_commands=True, extras=["gamefile"])
        try:
            wrappers = [AlfredDemangler(shuffle=False), AlfredInfos]
        except TypeError:  # older alfworld
            wrappers = [AlfredDemangler(), AlfredInfos]
        env_id = textworld.gym.register_game(gamefile, infos, max_episode_steps=max_steps, wrappers=wrappers)
        self.env = textworld.gym.make(env_id)
        obs, info = self.env.reset()
        self.info = info
        self.initial_obs = obs if isinstance(obs, str) else obs[0]
        self._won = False
        self._last = self.initial_obs

    def replay(self, actions: list[str]) -> list[str]:
        out = []
        for a in actions:
            o, _ = self.step(a)
            out.append(o)
        return out

    def observation(self) -> str:
        return self._last

    @_serialized_env
    def step(self, action: str) -> tuple[str, bool]:
        obs, _score, done, info = self.env.step(action)
        self.info = info
        obs = obs if isinstance(obs, str) else obs[0]
        won = info.get("won")
        won = won if isinstance(won, bool) else bool(won[0] if isinstance(won, (list, tuple)) else won)
        self._won = self._won or won
        self._last = obs
        return obs, bool(done) or self._won

    def won(self) -> bool:
        return self._won

    @_serialized_env
    def close(self) -> None:
        self.env.close()


def state_at_cut(gamefile: str, prefix: list[Step], statement: str):
    """Ground dynamic facts in the live simulator without revealing unseen entities."""
    st = parse_state(prefix, statement)
    env = TWEnv(gamefile, max_steps=len(prefix) + 5)
    try:
        replayed = env.replay([s.action for s in prefix])
        if any(a.strip() != s.observation.strip() for a, s in zip(replayed, prefix)):
            raise RuntimeError("ALFWorld observation replay diverged while extracting gold state")
        facts = sorted((f.name, tuple(a.name.strip().lower() for a in f.arguments)) for f in env.info["facts"])
    finally:
        env.close()
    held = [a[-1] for p, a in facts if p == "holds"]
    if len(held) > 1:
        raise RuntimeError("ALFWorld reported more than one held object")
    known = set(st["loc_of"]) | set(st["relevant"]) | set(held)
    st["held"] = held[0] if held else None
    locations = {}
    for pred, args in facts:
        if pred in {"inreceptacle", "inreceptacleobject"} and args[0] in known and args[0] != st["held"]:
            locations.setdefault(args[0], []).append(args[1])
    st["loc_of"] = {obj: st["loc_of"].get(obj) if st["loc_of"].get(obj) in places else sorted(places)[0]
                    for obj, places in locations.items()}
    transforms = {"ishot": "heat", "iscool": "cool", "isclean": "clean", "issliced": "slice"}
    st["xforms"] = [(transforms[p], a[0]) for p, a in facts if p in transforms and a[0] in known]
    st["relevant"] = sorted(obj for obj in known if otype(obj) in st["task_words"])
    visible = known | set(st["searched"])
    evidence = [(p, a) for p, a in facts if p in {"holds", "inreceptacle", "inreceptacleobject", "opened", "checked", *transforms}
                and any(x in visible for x in a)
                and (p not in {"inreceptacle", "inreceptacleobject"} or a[0] in known)]
    return st, evidence


def task_statement_of(initial_obs: str) -> str:
    return initial_obs.replace("-= Welcome to TextWorld, ALFRED! =-", "").strip()


def _cut_instances(cfg, gf, ts, ep):
    if ts is None:
        env = TWEnv(gf, max_steps=cfg["source_max_steps"] + 5)
        try:
            ts = task_statement_of(env.initial_obs)
        finally:
            env.close()
    insts = []
    gid = os.path.relpath(os.path.dirname(gf), cfg["data_dir"]).replace(os.sep, "__")
    for frac in cfg["cut_fractions"]:
        cut = int(len(ep.steps) * Fraction(frac).limit_denominator(3))
        prefix = ep.steps[:cut]
        st, state_facts = state_at_cut(gf, prefix, ts)
        iid = f"alf-{gid}-c{int(round(frac * 3))}"
        insts.append(Instance(
            task="alfworld", instance_id=iid, split="", task_statement=ts, prefix=prefix,
            key_facts=key_facts(st), probes=probes(st, iid),
            meta={"gamefile": gf, "cut": "early" if frac < 0.5 else "late", "episode_len": len(ep.steps),
                  "cut_step": cut, "remaining_gold_steps": len(ep.steps) - cut,
                  "searched": st["searched"], "gold_state_source": "TextWorld facts restricted to observed entities",
                  "gold_state_facts": state_facts}))
    return insts


class AlfWorld(Task):
    name = "alfworld"

    def agent_system(self) -> str:
        return config.prompt("agent_alfworld")

    def gamefiles(self) -> list[str]:
        root = self.cfg["data_dir"]
        out = []
        for split in self.cfg["splits"]:
            out += sorted(glob.glob(os.path.join(root, "json_2.1.1", split, "**", "game.tw-pddl"), recursive=True))
        return out

    def build(self, llm: LLM, source: str = "S") -> list[Instance]:
        rng = random.Random(config.load("tasks")["seed"])
        files = self.gamefiles()
        # valid_* first (in order), then shuffled train games as top-up
        head = [f for f in files if "/train/" not in f]
        tail = [f for f in files if "/train/" in f]
        rng.shuffle(tail)
        need_eps = (self.cfg["n_test"] + self.cfg["n_dev"]) // len(self.cfg["cut_fractions"])
        insts: list[Instance] = []
        self.source_log = []  # (gamefile, won, n_steps) for T01
        n_eps = 0
        cached = self.source_cache(source)
        def source_episode(gf):
            if gf in cached:
                return gf, None, cached[gf]
            env = TWEnv(gf, max_steps=self.cfg["source_max_steps"] + 5)
            ts = task_statement_of(env.initial_obs)
            try:
                ep = run_react(llm, source, self.agent_system(), ts, env, self.cfg["source_max_steps"])
            finally:
                env.close()
            return gf, ts, ep
        workers = int(os.environ.get("IDIOLECTS_ALF_GOLD_WORKERS", "0"))
        executor = ProcessPoolExecutor(workers, mp_context=get_context("spawn")) if workers else nullcontext()
        with executor as pool:
            futures = []
            for gf, ts, ep in self.source_batches(source_episode, head + tail, lambda: need_eps - n_eps):
                self.record_source(source, gf, ep)
                self.source_log.append((gf, ep.won, len(ep.steps)))
                if not ep.won or len(ep.steps) < self.cfg["min_episode_steps"] or ep.parse_failures:
                    continue
                n_eps += 1
                if pool is None:
                    insts.extend(_cut_instances(self.cfg, gf, ts, ep))
                else:
                    futures.append(pool.submit(_cut_instances, self.cfg, gf, ts, ep))
                if n_eps >= need_eps:
                    break
            for future in futures:
                insts.extend(future.result())
        return insts

    def material(self, inst: Instance) -> str:
        return render_prefix(inst.prefix)

    def env_at_cut(self, inst: Instance) -> TWEnv:
        env = TWEnv(inst.meta["gamefile"], max_steps=len(inst.prefix) + self.cfg["reader_max_steps"] + 5)
        env.replay([s.action for s in inst.prefix])
        return env

    def check_replay(self, inst: Instance) -> bool:
        env = TWEnv(inst.meta["gamefile"], max_steps=len(inst.prefix) + 5)
        try:
            got = env.replay([s.action for s in inst.prefix])
            return len(got) == len(inst.prefix) and all(g.strip() == s.observation.strip() for g, s in zip(got, inst.prefix))
        finally:
            env.close()

    def repeated_work(self, inst: Instance, actions: list[str], observations: list[str], env=None) -> float | None:
        if not actions:
            return None
        searched = set(inst.meta.get("searched", []))
        n_rep = 0
        for i, a in enumerate(actions):
            m = re.match(r"(?:go to|open|examine)\s+(?:the\s+)?([a-z]+ \d+)", a.strip(), re.I)
            if not m or m.group(1).lower() not in searched:
                continue
            nxt = actions[i + 1].lower() if i + 1 < len(actions) else ""
            if not re.match(r"(take|put|move|use|heat|cool|clean|slice)\b", nxt):
                n_rep += 1
        return n_rep / len(actions)
