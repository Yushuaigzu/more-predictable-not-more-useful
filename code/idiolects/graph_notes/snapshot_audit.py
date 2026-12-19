"""Test-only byte-span checks against frozen BPE data. No inference or live fallback.

The graph material uses ASCII and a single arrow. Reproduce merge order for
small boundary fixtures from the stored vocabulary and merge tables. This
audit is independent of the pinned Python tokenizers, whose tests are separate.
"""
import base64
import json
import re
from functools import lru_cache
from jinja2.sandbox import ImmutableSandboxedEnvironment
from .scorer import checked_snapshot, require


def byte_alphabet():
    # Inverse of the byte-to-Unicode alphabet stored by ByteLevel BPE.
    direct = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    others = [b for b in range(256) if b not in direct]
    return {**{chr(b): b for b in direct}, **{chr(i+256): b for i, b in enumerate(others)}}


def graph_pattern(pattern):
    # The only non-ASCII character allowed below is a symbol, not a letter.
    for old, new in [(r"[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]", "[A-Z]"),
                     (r"[\p{Ll}\p{Lm}\p{Lo}\p{M}]", "[a-z]"),
                     (r"\p{L}\p{N}", "A-Za-z0-9"), (r"\p{L}", "[A-Za-z]"),
                     (r"\p{N}", "[0-9]")]:
        pattern = pattern.replace(old, new)
    return re.compile(pattern)


class SnapshotAudit:
    def __init__(self, reader):
        path = checked_snapshot(reader)
        cfg = json.loads((path / "tokenizer_config.json").read_bytes())
        self.template = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
            extensions=["jinja2.ext.loopcontrols"]).from_string(cfg["chat_template"])
        self.template_args = {name: cfg.get(name) for name in ("bos_token", "eos_token")}
        self.reader = reader
        self.special = {}
        if reader == "M3":
            raw = json.loads((path / "tekken.json").read_bytes())
            params = raw["config"]
            shift = params["default_num_special_tokens"]
            self.vocab = {base64.b64decode(v["token_bytes"]): v["rank"] + shift
                          for v in raw["vocab"] if v["rank"] + shift < params["default_vocab_size"]}
            self.pattern = graph_pattern(params["pattern"])
            self.shortcut = True
            self.special = {v["content"]: int(i) for i, v in cfg["added_tokens_decoder"].items()}
        else:
            doc = json.loads((path / "tokenizer.json").read_bytes())
            model = doc["model"]
            self.shortcut = model["ignore_merges"]
            self.vocab = model["vocab"]
            self.merges = {tuple(pair if isinstance(pair, list) else pair.split(" ")): i
                           for i, pair in enumerate(model["merges"])}
            self.special = {v["content"]: v["id"] for v in doc["added_tokens"]}
            if reader != "M6":
                self.pattern = graph_pattern(doc["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"])
                self.byte_map = byte_alphabet()
                self.symbols = {b: symbol for symbol, b in self.byte_map.items()}
        # Only relevant control strings and whitespace occur in the fixtures.
        self.split = re.compile("(" + "|".join(re.escape(s) for s in sorted(
            (s for s in self.special if not s.startswith(("<unused", "<SPECIAL_"))),
            key=len, reverse=True)) + ")")
        self.segment = lru_cache(maxsize=4096)(self._segment)

    def _segment(self, text):
        if self.reader == "M3":
            term = text.encode()
            pieces = [bytes([x]) for x in term]
        elif self.reader == "M6":
            term = text.replace(" ", "▁")
            pieces = list(term)
        else:
            term = "".join(self.symbols[b] for b in text.encode())
            pieces = list(term)
        if self.shortcut and term in self.vocab:
            pieces = [term]
        while len(pieces) > 1:
            best = None
            for i, (a, b) in enumerate(zip(pieces, pieces[1:])):
                rank = (self.vocab.get(a+b) if self.reader == "M3" else self.merges.get((a, b)))
                if rank is not None and (best is None or rank < best[0]):
                    best = (rank, i)
            if best is None:
                break
            i = best[1]
            pieces[i:i+2] = [pieces[i] + pieces[i+1]]
        result = []
        for piece in pieces:
            if self.reader == "M3":
                bs = piece
            elif self.reader == "M6":
                bs = piece.replace("▁", " ").encode()
            else:
                bs = bytes(self.byte_map[x] for x in piece)
            result.append((self.vocab[piece], bs))
        return result

    def inspect(self, parts):
        before, note, after = parts
        body = before + note + after
        require(body.replace("→", "").isascii(), "Outside the graph audit alphabet")
        text = self.template.render(messages=[{"role": "user", "content": body}],
            add_generation_prompt=False, enable_thinking=False, **self.template_args)
        start = len(text[:text.index(body) + len(before)].encode())
        end = start + len(note.encode())
        raw = bytearray()
        ids, spans = [], []
        for chunk in self.split.split(text):
            if not chunk:
                continue
            if chunk in self.special:
                units = [(self.special[chunk], chunk.encode())]
            else:
                words = [chunk] if self.reader == "M6" else self.pattern.findall(chunk)
                require("".join(words) == chunk, "Pretokenization lost text")
                units = [unit for word in words for unit in self.segment(word)]
            for token, bs in units:
                ids.append(token)
                spans.append((len(raw), len(raw)+len(bs)))
                raw.extend(bs)
        require(raw == text.encode(), "Byte reconstruction mismatch")
        return ids, spans, start, end


def main():
    """Offline structural audit only. No scores. Independent of model clients."""
    import gc
    from . import scorer as s
    schedule = s.jobs(s.config.RESULTS)
    for mid in s.MODELS:
        audit = SnapshotAudit(mid)
        totals = {ctx: dict(rows=0, left_overlap=0, right_overlap=0) for ctx in ("N", "R")}
        for job in schedule:
            parts = job.parts()
            ids, offsets, start, end = audit.inspect(parts)
            selected = s.inside(offsets, start, end)
            require(selected == list(range(selected[0], selected[-1]+1)), "Gap in note")
            require(0 < selected[0] and selected[-1] < len(ids)-1, "Missing chat frame")
            require(offsets[selected[0]-1][0] < start and offsets[selected[-1]+1][1] > end,
                    "Omitted whole token")
            if mid == "M3":
                require(ids[:2] == [1, 3] and ids[-1] == 4, "Unexpected M3 frame")
                require(s.locate_native(ids, ids[2:-1], *parts) == selected, "M3 offset mismatch")
            stats = totals[job.context]
            stats["rows"] += 1
            stats["left_overlap"] += int(offsets[selected[0]][0] != start)
            stats["right_overlap"] += int(offsets[selected[-1]][1] != end)
        require(all(v["rows"] == 8640 for v in totals.values()), "Incomplete snapshot audit")
        print("BPE data only", mid, json.dumps(totals), flush=True)
        audit.segment.cache_clear()
        del audit
        gc.collect()


if __name__ == "__main__":
    main()
