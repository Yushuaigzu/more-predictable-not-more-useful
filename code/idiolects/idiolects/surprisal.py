"""Cross-surprisal XSUR (E12): mean per-token NLL of a summary under reader r, measured inside
r's own chat template, over the summary's tokens only."""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from . import config
from .llm import LLM

WRAP = "NOTES FROM EARLIER WORK ON THIS TASK:\n"


@lru_cache(maxsize=None)
def _tok(mid: str):
    from .tokenization import tokenizer
    return tokenizer(mid)


def xsur(llm: LLM, reader: str, summary: str) -> float:
    tok = _tok(reader)
    from .tokenization import NativeMistral
    if isinstance(tok, NativeMistral):
        body = tok.encode(WRAP + summary, add_special_tokens=False)
        prefix = tok.encode(WRAP, add_special_tokens=False)
        ids = tok.apply_chat_template([{"role": "user", "content": WRAP + summary}])
        offsets = [i for i in range(len(ids) - len(body) + 1) if ids[i:i + len(body)] == body]
        if len(offsets) != 1:
            raise ValueError("Could not uniquely align the native Ministral user-content tokens")
        common = 0
        while common < min(len(prefix), len(body)) and prefix[common] == body[common]:
            common += 1
        # Exclude a boundary token if it includes any part of the wrapper.
        first = common if common == len(prefix) else common + 1
        lp = llm.prompt_logprobs(reader, ids)
        span = [p for p in lp[offsets[0] + first:offsets[0] + len(body)] if p is not None]
        if not span:
            raise ValueError("No summary tokens were scored")
        return float(-np.mean(span))
    kwargs = config.models()[reader].get("chat_kwargs") or {}
    text = tok.apply_chat_template([{"role": "user", "content": WRAP + summary}], tokenize=False,
                                   add_generation_prompt=False, **kwargs)
    location = text.find(WRAP + summary)
    if location < 0:
        raise ValueError("Summary missing from rendered chat template")
    start = location + len(WRAP)
    end = start + len(summary)
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, offs = enc["input_ids"], enc["offset_mapping"]
    lps = llm.prompt_logprobs(reader, ids)
    span = [lp for (a, b), lp in zip(offs, lps) if a >= start and b <= end and b > a and lp is not None]
    if not span:
        raise ValueError("No summary tokens were scored")
    return float(-np.mean(span))
