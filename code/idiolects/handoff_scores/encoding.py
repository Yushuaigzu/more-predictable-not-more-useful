"""Whole-note token selection in the actual reader's chat template."""
from functools import lru_cache

from idiolects import config, tokenization
from graph_notes.scorer import inside, locate_native, require

MAX_INPUT = 32768


@lru_cache(maxsize=16)
def generation_prompt(tok, mid, text):
    kwargs = config.models()[mid].get("chat_kwargs") or {}
    return tok.apply_chat_template([dict(role="user", content=text)], tokenize=True,
                                   add_generation_prompt=True, **kwargs)


def encode(tok, mid, job):
    if mid == "M3":
        require(isinstance(tok, tokenization.NativeMistral), "Native Tekken is required")
    if job.context == "H2":
        require(not job.after, "Unexpected suffix in writer context")
        prompt = generation_prompt(tok, mid, job.before)
        note = tok.encode(job.note, add_special_tokens=False)
        require(len(note) > 0 and len(prompt) > 0, "Empty writer prefix or note")
        ids = prompt + note
        return ids, list(range(len(prompt),len(ids)))
    require(job.context in ("R","H1"), "Unknown context")
    text = job.prompt()
    messages = job.messages()
    # R mirrors the first chat call including the full reader suffix.
    # H1 is a user turn, in the same template mode as context N.
    generation = job.context == "R"
    kwargs = config.models()[mid].get("chat_kwargs") or {}
    if mid == "M3":
        ids = tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=generation, **kwargs)
        body = tok.encode(text, add_special_tokens=False)
        after = job.after
        if ids[2:-1] != body and after.rstrip() != after:
            # Only allow trimming performed by the native template itself.
            trimmed = tok.encode(text.rstrip(), add_special_tokens=False)
            if ids[2:-1] == trimmed:
                after, body = after.rstrip(), trimmed
        ix = locate_native(ids, body, job.before, job.note, after)
    else:
        rendered = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=generation, **kwargs)
        # Some chat templates strip a final newline in the LongMemEval template.
        # Anchor the slot in the actual rendered string, never by the note text alone.
        anchor = text if text in rendered else text.rstrip()
        require(anchor.startswith(job.before+job.note) and rendered.count(anchor) == 1,
                "Cannot locate complete user message")
        start = rendered.index(anchor) + len(job.before)
        enc = tok(rendered, add_special_tokens=False, return_offsets_mapping=True)
        ids, offsets = enc["input_ids"], enc["offset_mapping"]
        require(len(ids) == len(offsets), "Invalid offsets")
        ix = inside(offsets, start, start+len(job.note))
    require(ix and ix[0]>0 and ix[-1]<len(ids) and ix == list(range(ix[0],ix[-1]+1)),
            "Invalid token span")
    return ids, ix
