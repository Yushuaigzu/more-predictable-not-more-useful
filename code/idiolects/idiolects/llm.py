"""OpenAI-compatible client for vLLM servers, with a persistent SQLite cache.

Every request is keyed by (model hf_id, revision, messages, decoding params). A rerun of any
stage replays from the cache and costs no GPU time (checked in E0, T00 "Cache replay").
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Iterable
from pathlib import Path

from . import config

_CACHE_PATH = Path(os.environ.get("IDIOLECTS_CACHE", config.RESULTS / "llm_cache.sqlite"))


_THINK = re.compile(r"<think>.*?</think>\s*", re.S)


def strip_thinking(text: str) -> str:
    """Drop reasoning blocks (Qwen3 thinking mode, X1) so only the final answer is parsed or stored."""
    text = _THINK.sub("", text)
    if "<think>" in text:  # unterminated block = the answer never came
        text = text.split("<think>")[0]
    return text.strip()


class Cache:
    def __init__(self, path=_CACHE_PATH):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = str(path)
        self._local = threading.local()
        with self._conn() as c:
            c.execute("PRAGMA journal_mode=WAL")
            c.execute("CREATE TABLE IF NOT EXISTS cache (k TEXT PRIMARY KEY, v TEXT)")
        self.hits = 0
        self.misses = 0

    def _conn(self) -> sqlite3.Connection:
        if not hasattr(self._local, "c"):
            self._local.c = sqlite3.connect(self.path, timeout=60, isolation_level=None)
        return self._local.c

    def get(self, k: str):
        row = self._conn().execute("SELECT v FROM cache WHERE k=?", (k,)).fetchone()
        if row is None:
            self.misses += 1
            return None
        self.hits += 1
        return json.loads(row[0])

    def put(self, k: str, v) -> None:
        self._conn().execute("INSERT OR REPLACE INTO cache VALUES (?, ?)", (k, json.dumps(v)))


class LLM:
    """`llm.chat("M1", messages)` -> str."""

    def __init__(self, cache: Cache | None = None, offline: bool = False):
        from openai import OpenAI  # lazy: tests run without the package

        self._OpenAI = OpenAI
        self.cache = cache or Cache()
        self.offline = offline        # True = cache only; a miss raises (used by E0 cache check)
        self._clients: dict[str, object] = {}
        self.calls = 0

    def _client(self, mid: str):
        if mid not in self._clients:
            m = config.models()[mid]
            if m.get("base_url"):
                base, key = m["base_url"], os.environ.get(m.get("api_key_env", ""), "x")
            else:
                base, key = f"http://{config.load('models')['host']}:{m['port']}/v1", "EMPTY"
            self._clients[mid] = self._OpenAI(base_url=base, api_key=key, timeout=600, max_retries=0)
        return self._clients[mid]

    @staticmethod
    def _served_name(mid: str) -> str:
        m = config.models()[mid]
        return m.get("model") or m["hf_id"]

    def _key(self, mid: str, payload: dict) -> str:
        m = config.models()[mid]
        ident = {"hf_id": m.get("hf_id") or m.get("model"), "rev": m.get("revision"),
                 "execution_id": m.get("execution_id"), **payload}
        return hashlib.sha256(json.dumps(ident, sort_keys=True).encode()).hexdigest()

    def chat(self, mid: str, messages: list[dict], *, max_tokens: int = 512, temperature: float = 0.0,
             top_p: float = 1.0, stop: list[str] | None = None, sample: int = 0) -> str:
        m = config.models()[mid]
        if not m.get("revision") and m.get("hf_id"):
            raise ValueError(f"Pin the model revision before running {mid}")
        if m.get("chat_kwargs", {}).get("enable_thinking"):
            max_tokens = max(max_tokens, 8192)
        extra = dict(m.get("extra_body") or {})
        if m.get("chat_kwargs"):
            extra["chat_template_kwargs"] = m["chat_kwargs"]
        payload = {"kind": "chat", "messages": messages, "max_tokens": max_tokens, "temperature": temperature,
                   "top_p": top_p, "stop": stop, "extra": extra, "sample": sample}
        k = self._key(mid, payload)
        hit = self.cache.get(k)
        if hit is not None:
            return hit["text"]
        if self.offline:
            raise RuntimeError(f"cache miss in offline mode for {mid}")
        kwargs = dict(model=self._served_name(mid), messages=messages, max_tokens=max_tokens,
                      temperature=temperature, top_p=top_p, stop=stop, extra_body=extra or None)
        if temperature > 0:
            kwargs["seed"] = 13 + sample  # distinct, reproducible samples (E16-R3)
        response = self._retry(lambda: self._client(mid).chat.completions.create(**kwargs))
        text = strip_thinking(response.choices[0].message.content or "")
        if not text:
            raise RuntimeError(f"{mid} returned no final text (finish_reason={response.choices[0].finish_reason})")
        self.cache.put(k, {"text": text, "t": time.time(), "request": payload,
                           "model": m["hf_id"], "revision": m["revision"], "execution_id": m.get("execution_id"),
                           "response": response.model_dump()})
        self.calls += 1
        return text

    def prompt_logprobs(self, mid: str, token_ids: list[int]) -> list[float | None]:
        """Per-token log-prob of a tokenized prompt (vLLM `prompt_logprobs`). Used by E12."""
        payload = {"kind": "plp", "ids": token_ids}
        k = self._key(mid, payload)
        hit = self.cache.get(k)
        if hit is not None:
            return hit["lp"]
        if self.offline:
            raise RuntimeError(f"cache miss in offline mode for {mid}")

        def call():
            r = self._client(mid).completions.create(
                model=self._served_name(mid), prompt=token_ids, max_tokens=1, temperature=0.0,
                extra_body={"prompt_logprobs": 0})
            plp = (r.choices[0].model_extra or {}).get("prompt_logprobs") or (r.model_extra or {}).get("prompt_logprobs")
            if plp is None or len(plp) != len(token_ids):
                raise ValueError("Server did not return one prompt-logprob entry per input token")
            out = []
            for tok, entry in zip(token_ids, plp):
                if entry is None:
                    out.append(None)
                else:
                    e = entry.get(str(tok)) or entry.get(tok)
                    out.append(e["logprob"] if e else None)
            if any(v is None for v in out[1:]):
                raise ValueError("Missing log-probability for a scored input token")
            return out, r.model_dump()

        lp, response = self._retry(call)
        self.cache.put(k, {"lp": lp, "request": payload, "response": response,
                           "model": config.models()[mid]["hf_id"], "revision": config.models()[mid]["revision"]})
        return lp

    @staticmethod
    def _retry(fn: Callable, tries: int = 6):
        for i in range(tries):
            try:
                return fn()
            except Exception as error:  # network / server overload
                status = getattr(error, "status_code", None)
                if status is not None and 400 <= status < 500 and status not in {408, 429}:
                    raise
                if i == tries - 1:
                    raise
                time.sleep(min(60, 2 ** i))


def pmap(fn: Callable, items: Iterable, workers: int = 64, desc: str = "") -> list:
    """Parallel map (vLLM batches concurrent requests). Exceptions are returned, not raised,
    so one bad item never kills a long stage; callers record them as `error`."""
    items = list(items)

    def safe(x):
        try:
            return fn(x)
        except Exception as e:  # noqa: BLE001
            return e

    try:
        from tqdm import tqdm
    except ImportError:  # pragma: no cover
        tqdm = None
    with ThreadPoolExecutor(workers) as ex:
        it = ex.map(safe, items)
        if tqdm:
            it = tqdm(it, total=len(items), desc=desc)
        return list(it)
