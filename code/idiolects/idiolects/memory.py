"""Deterministic, question-blind memory chunks shared by every writer."""
from .tasks.longmemeval import render_session


def render_piece(history, piece):
    session = history[piece["session"]]
    turns = [dict(t) for t in session["turns"][piece["start"]:piece["end"]]]
    if "char_start" in piece:
        turns[0]["content"] = turns[0]["content"][piece["char_start"]:piece["char_end"]]
    return render_session({**session, "turns": turns})


def render_chunk(history, pieces):
    return "\n\n".join(render_piece(history, p) for p in pieces)


def validate_chunks(history, chunks, tokenizers=(), max_sessions=6, max_tokens=16000):
    """Check chronological, lossless coverage independently of the chunk builder."""
    covered, previous = {}, (-1, -1)
    for chunk in chunks:
        if not chunk or len({p["session"] for p in chunk}) > max_sessions:
            raise ValueError("Invalid session count in memory chunk")
        for p in chunk:
            session = history[p["session"]]
            if not 0 <= p["start"] <= p["end"] <= len(session["turns"]):
                raise ValueError("Invalid memory turn range")
            if "char_start" in p and p["end"] != p["start"] + 1:
                raise ValueError("Character slices must reference exactly one turn")
            for ti in range(p["start"], p["end"]):
                key = (p["session"], ti)
                text = session["turns"][ti]["content"]
                a, b = p.get("char_start", 0), p.get("char_end", len(text))
                if key < previous or a != covered.get(key, 0) or not 0 <= a <= b <= len(text):
                    raise ValueError("Memory chunk reorders, duplicates or omits history")
                if key in covered and "char_start" not in p:
                    raise ValueError("Repeated complete turn in memory chunks")
                covered[key] = b
                previous = key
        rendered = render_chunk(history, chunk)
        if any(len(t.encode(rendered, add_special_tokens=False)) > max_tokens for t in tokenizers):
            raise ValueError("Memory chunk exceeds a writer's token cap")
    expected = {(si, ti): len(t["content"]) for si, s in enumerate(history) for ti, t in enumerate(s["turns"])}
    if covered != expected:
        raise ValueError("Memory chunks do not cover the complete history")


def make_chunks(history, tokenizers, max_sessions=6, max_tokens=16000):
    def fits(pieces):
        text = render_chunk(history, pieces)
        return all(len(t.encode(text, add_special_tokens=False)) <= max_tokens for t in tokenizers)

    units = []
    for si, session in enumerate(history):
        whole = dict(session=si, start=0, end=len(session["turns"]))
        if fits([whole]):
            units.append(whole)
            continue
        start = 0
        while start < len(session["turns"]):
            end = start + 1
            piece = dict(session=si, start=start, end=end)
            if not fits([piece]):
                content = session["turns"][start]["content"]
                offset = 0
                while offset < len(content):
                    lo, hi = offset, len(content)
                    while lo < hi:
                        mid = (lo + hi + 1) // 2
                        if fits([{**piece, "char_start": offset, "char_end": mid}]):
                            lo = mid
                        else:
                            hi = mid - 1
                    if lo == offset:
                        raise ValueError("A session header alone exceeds the context limit")
                    boundary = content.rfind(" ", offset + 1, lo)
                    if lo < len(content) and boundary > offset:
                        lo = boundary + 1
                    units.append({**piece, "char_start": offset, "char_end": lo})
                    offset = lo
                start += 1
                continue
            while end < len(session["turns"]) and fits([{**piece, "end": end + 1}]):
                end += 1
            units.append({**piece, "end": end})
            start = end
    chunks, current = [], []
    for piece in units:
        candidate = current + [piece]
        if current and (len({p["session"] for p in candidate}) > max_sessions or not fits(candidate)):
            chunks.append(current)
            current = []
        current.append(piece)
    if current:
        chunks.append(current)
    return chunks
