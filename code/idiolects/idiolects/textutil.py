"""Word counting, truncation and answer normalization (budgets are in words: plan Section 1)."""
from __future__ import annotations

import re
import string
from collections import Counter


def count_words(text: str) -> int:
    return len(text.split())


def truncate_words(text: str, n: int) -> str:
    """Keep the first n whitespace-separated words, preserving line breaks between kept words."""
    out, k = [], 0
    for tok in re.split(r"(\s+)", text):
        if not tok:
            continue
        if tok.isspace():
            out.append(tok)
            continue
        if k == n:
            break
        out.append(tok)
        k += 1
    return "".join(out).rstrip()


def normalize_answer(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def exact_match(pred: str, golds: list[str]) -> int:
    p = normalize_answer(pred)
    return int(any(p == normalize_answer(g) for g in golds))


def token_f1(pred: str, golds: list[str]) -> float:
    best = 0.0
    pt = normalize_answer(pred).split()
    for g in golds:
        gt = normalize_answer(g).split()
        common = Counter(pt) & Counter(gt)
        same = sum(common.values())
        if same == 0:
            continue
        p, r = same / len(pt), same / len(gt)
        best = max(best, 2 * p * r / (p + r))
    return best


_LIST_PREFIX = re.compile(r"^\s*(?:[-*•+]\s+|\d+[.)]\s+)")


def _split_top_level_commas(text: str) -> list[str]:
    """Split on commas outside parentheses/brackets and outside numeric thousands
    separators (e.g. '2,000-yard club') so structured titles stay intact."""
    parts, buf = [], []
    depth = 0
    n = len(text)
    for idx, ch in enumerate(text):
        if ch in "([":
            depth += 1
        elif ch in ")]" and depth > 0:
            depth -= 1
        is_thousands_comma = (
            ch == ","
            and idx > 0
            and text[idx - 1].isdigit()
            and idx + 3 < n
            and text[idx + 1:idx + 4].isdigit()
            and (idx + 4 == n or not text[idx + 4].isdigit())
        )
        if ch == "," and depth == 0 and not is_thousands_comma:
            parts.append("".join(buf))
            buf = []
        else:
            buf.append(ch)
    parts.append("".join(buf))
    return parts


def _recombine_comma_items(pred_items: list[str], gold_items: list[str]) -> list[str]:
    """If gold items contain commas or semicolons (e.g. 'Richmond, Virginia' or
    'Federal Food, Drug, and Cosmetic Act'), greedily recombine adjacent split
    tokens that match a delimiter-containing gold item exactly."""
    delim_golds = {normalize_answer(x) for x in gold_items if ("," in x or ";" in x) and x.strip()}
    if not delim_golds or len(pred_items) < 2:
        return pred_items
    all_golds = {normalize_answer(x) for x in gold_items if x.strip()}
    merged: list[str] = []
    i = 0
    n = len(pred_items)
    while i < n:
        cur = pred_items[i]
        cur_norm = normalize_answer(cur)
        matched = False
        if cur_norm not in all_golds:
            max_span = min(n, i + 6)
            for j in range(max_span, i + 1, -1):
                seg = pred_items[i:j]
                cands = [", ".join(seg), "; ".join(seg)]
                # Also match Oxford-comma gold titles where split_list stripped trailing 'and ' on the final token.
                if j == n and not re.match(r"^and\s+", seg[-1], flags=re.I):
                    cands.append(", ".join(seg[:-1]) + ", and " + seg[-1])
                hit = next((c for c in cands if normalize_answer(c) in delim_golds), None)
                if hit is not None:
                    merged.append(hit)
                    i = j
                    matched = True
                    break
        if not matched:
            merged.append(cur)
            i += 1
    return merged


def _expand_and_items(pred_items: list[str], gold_items: list[str]) -> list[str]:
    """Split 'A and B' into ['A', 'B'] when safe: always if no gold item contains 'and',
    or when an item does not match any gold item and all split parts match gold items."""
    gold_has_and = any(re.search(r"\band\b", x, flags=re.I) for x in gold_items)
    all_golds = {normalize_answer(x) for x in gold_items if x.strip()}
    out: list[str] = []
    for item in pred_items:
        if re.search(r"\s+and\s+", item, flags=re.I) and normalize_answer(item) not in all_golds:
            pieces = [p.strip() for p in re.split(r"\s+and\s+", item, flags=re.I) if p.strip()]
            if len(pieces) > 1 and (not gold_has_and or all(normalize_answer(p) in all_golds for p in pieces)):
                out.extend(pieces)
                continue
        out.append(item)
    return out


def set_f1(pred_items: list[str], gold_items: list[str]) -> float:
    cleaned = [x for x in pred_items if x.strip()]
    recombined = _recombine_comma_items(cleaned, gold_items)
    expanded = _expand_and_items(recombined, gold_items)
    p = {normalize_answer(x) for x in expanded if x.strip()}
    g = {normalize_answer(x) for x in gold_items if x.strip()}
    if not p and not g:
        return 1.0
    if not p or not g:
        return 0.0
    tp = len(p & g)
    if tp == 0:
        return 0.0
    prec, rec = tp / len(p), tp / len(g)
    return 2 * prec * rec / (prec + rec)


def split_list(text: str) -> list[str]:
    """Parse a comma/semicolon/newline separated list answer without mangling titles.

    Preserves 'and' inside titles (e.g. 'Snow White and the Huntsman'), commas inside
    parentheses (e.g. 'Green Lake (Chisago City, Minnesota)'), and leading digits/years
    (e.g. '1969 Mexican Grand Prix'). Only strips explicit bullet or numbered-list markers.
    """
    text = (text or "").strip()
    if not text:
        return []
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    if len(lines) > 1:
        raw_parts = lines
    elif ";" in text:
        raw_parts = text.split(";")
    else:
        raw_parts = _split_top_level_commas(text)
    out = []
    for idx, p in enumerate(raw_parts):
        item = _LIST_PREFIX.sub("", p.strip()).strip()
        if len(raw_parts) > 1 and idx == len(raw_parts) - 1 and re.match(r"^and\s+", item):
            # Handle Oxford-comma trailing "..., and <last item>" only on a lowercase conjunction.
            item = re.sub(r"^and\s+", "", item).strip()
        if item:
            out.append(item)
    return out


def render_prefix(steps) -> str:
    """The one neutral trajectory format every writer sees (plan Section 2)."""
    lines = []
    for i, s in enumerate(steps, 1):
        lines.append(f"Step {i} | Thought: {s.thought.strip()} | Action: {s.action.strip()} | "
                     f"Observation: {s.observation.strip()}")
    return "\n".join(lines)
