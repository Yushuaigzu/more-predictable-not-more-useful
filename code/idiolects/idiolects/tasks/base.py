"""Task interface. One subclass per dataset (plan Section 2)."""
from __future__ import annotations

from dataclasses import asdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os

from ..agent import Env, Episode
from ..llm import LLM
from ..schemas import Instance, Step, io
from .. import config


class Task:
    name: str = ""
    kind: str = "agent"   # agent (reader continues in an env) | memory (reader answers once)

    def __init__(self, cfg: dict):
        self.cfg = cfg

    # ---- E1: build instances ------------------------------------------------------------
    def build(self, llm: LLM, source: str = "S") -> list[Instance]:
        """Run the source agent, cut, extract gold state and probes. Returns ALL usable
        instances (shuffled with the global seed); E1 then splits test/dev."""
        raise NotImplementedError

    def record_source(self, source, instance_id, episode):
        """Keep complete source transcripts, including failures, for E0 and reproducibility."""
        path = config.RESULTS / "E1" / f"source_episodes_{self.name}_{source}.jsonl"
        identity = (instance_id, config.models()[source]["revision"], self.source_protocol(source))
        if not hasattr(self, "_recorded_sources"):
            self._recorded_sources = {(x["instance_id"], x["model_revision"], x.get("protocol_hash")) for x in io.read(path)}
        if identity not in self._recorded_sources:
            io.append(path, {"instance_id": instance_id, "source": source,
                             "model_revision": identity[1], "protocol_hash": identity[2], "task": self.name, **asdict(episode)})
            self._recorded_sources.add(identity)
            print(f"[E1 {self.name}] source={source} episode={instance_id} success={episode.won} "
                  f"steps={len(episode.steps)} parse_failures={episode.parse_failures}", flush=True)

    def source_protocol(self, source):
        model = config.models()[source]
        payload = dict(model=model["hf_id"], revision=model["revision"], execution_id=model.get("execution_id"),
                       prompt=self.source_system(), decoding=config.load("tasks")["decoding"],
                       task={k: v for k, v in self.cfg.items() if k not in {"n_dev", "n_test", "budgets", "data_dir", "path"}})
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()

    def source_cache(self, source):
        fingerprint = self.source_protocol(source)
        records = io.read(config.RESULTS / "E1" / f"source_episodes_{self.name}_{source}.jsonl")
        return {r["instance_id"]: Episode(steps=[Step(**s) for s in r["steps"]], won=r["won"], answer=r["answer"],
                                         parse_failures=r["parse_failures"], raw=r["raw"])
                for r in records if r.get("protocol_hash") == fingerprint}

    def source_batches(self, fn, items, remaining):
        """Bound concurrency and consume in the fixed sampling order, never finish order."""
        workers = max(1, int(os.environ.get("IDIOLECTS_SOURCE_WORKERS", "1")))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            start = 0
            while start < len(items) and remaining() > 0:
                size = min(workers, remaining())
                yield from pool.map(fn, items[start:start + size])
                start += size

    # ---- reading ------------------------------------------------------------------------
    def env_at_cut(self, inst: Instance) -> Env:
        raise NotImplementedError

    def agent_system(self) -> str:
        raise NotImplementedError

    def source_system(self) -> str:
        return self.agent_system()

    def material(self, inst: Instance) -> str:
        """What the writer summarizes (rendered prefix)."""
        raise NotImplementedError

    # ---- scoring ------------------------------------------------------------------------
    def repeated_work(self, inst: Instance, actions: list[str], observations: list[str], env=None) -> float | None:
        return None
