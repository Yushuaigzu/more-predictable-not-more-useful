"""Style features for T21 (definitions are frozen with the plan; see `FEATURES`)."""
from __future__ import annotations

import re

import numpy as np

PRONOUNS = set("i me my mine we us our ours you your yours he him his she her hers it its they them their theirs "
               "this that these those".split())
STOP = PRONOUNS | set("a an the and or but if then of to in on at for with from by as is are was were be been being "
                      "have has had do does did not no so than too very can will just".split())
ACRO = re.compile(r"^[A-Z][A-Z0-9]{1,5}s?$")
NUM = re.compile(r"^\(?[-+]?\d[\d,.:/]*%?\)?[.,;:]?$")
BULLET = re.compile(r"^\s*(?:[-*•+]|\d+[.)]|#{1,6})\s+")
KV = re.compile(r"^\s*(?:\"?[\w][\w \-/]{0,30}\"?\s*:\s*\S|[{\[])")
SHORTHAND = re.compile(r"^(?:w/|w/o|->|=>|&|approx\.?|e\.g\.|i\.e\.|etc\.?|vs\.?|obj|loc|recep|q\d|h\d|s\d|#\d)$", re.I)

FEATURES = ["Words per sentence", "Bullet or header lines (%)", "Abbreviations per 100 words",
            "Undefined acronyms per 100 words", "Pronoun-to-noun ratio", "Numbers per 100 words", "Type–token ratio",
            "Key-value or JSON lines (%)"]


def _mattr(tokens: list[str], w: int = 50) -> float:
    if len(tokens) <= w:
        return len(set(tokens)) / max(1, len(tokens))
    return float(np.mean([len(set(tokens[i:i + w])) / w for i in range(len(tokens) - w + 1)]))


def features(text: str) -> dict[str, float]:
    words = text.split()
    n = max(1, len(words))
    lines = [l for l in text.splitlines() if l.strip()]
    sents = [s for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]
    acr = [w.strip(".,;:()[]") for w in words if ACRO.match(w.strip(".,;:()[]"))]
    defined = {m.group(1) for m in re.finditer(r"\(([A-Z][A-Z0-9]{1,5}s?)\)", text)}
    undefined = [a for a in acr if a not in defined]
    abbr = acr + [w for w in words if SHORTHAND.match(w.strip(",;:()[]"))]
    lw = [w.lower().strip(".,;:()[]\"'") for w in words]
    pron = sum(w in PRONOUNS for w in lw)
    content = sum(w.isalpha() and w not in STOP for w in lw)   # proxy for nouns (no POS tagger)
    return {
        "Words per sentence": n / max(1, len(sents)),
        "Bullet or header lines (%)": 100 * sum(bool(BULLET.match(l)) for l in lines) / max(1, len(lines)),
        "Abbreviations per 100 words": 100 * len(abbr) / n,
        "Undefined acronyms per 100 words": 100 * len(undefined) / n,
        "Pronoun-to-noun ratio": pron / max(1, content),
        "Numbers per 100 words": 100 * sum(bool(NUM.match(w)) for w in words) / n,
        "Type–token ratio": _mattr(lw),
        "Key-value or JSON lines (%)": 100 * sum(bool(KV.match(l)) for l in lines) / max(1, len(lines)),
    }
