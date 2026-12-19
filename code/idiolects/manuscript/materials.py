"""Assemble only the pinned, data-independent material and prompt functions."""
from inspect import getsource
import re

from dialects_v2 import design as d, notation, order, phase_b, routing, sensitivity, worker
from .analyze import require

NOTES_DIGEST = "9f4a972c3e92eaa4f71b7df97942ec401ba8dc70624fa3f5c89e3c035c0ebb29"


def source():
    """Inline local helper names. No project imports, service code, paths or machine settings."""
    require(set(notation.LINKS) == set(order.LINKS), "Layout parser changed")
    values = {name: getattr(d, name) for name in
              ("MODELS", "LETTERS", "BUDGETS", "COND", "BASE", "LINKS", "LAYOUTS", "JOIN", "DOMAINS", "PILOT")}
    values.update(SEEDS={s: d.SEEDS[s] for s in ("pilot-d", "test-d", "order", "notation")},
                  CONNECTORS=order.LINKS, BREAKS=notation.BREAKS, ARMS=notation.ARMS,
                  MODES=order.MODES, METHODS={"two_one": routing.TWO}, BRIDGE=routing.BRIDGE)
    blocks = ['"""Synthetic generator, rendering and prompts. No model calls are needed for replay."""',
              "from collections import Counter\nimport hashlib\nimport json\nimport random\nimport re",
              "\n".join(f"{k} = {v!r}" for k, v in values.items()) + '\nID = re.compile(r"[A-Z]\\d{2}")',
              "def require(condition, message):\n    if not condition:\n        raise ValueError(message)"]
    for fn in (d.digest, d.shuffled, d.trace, d.worlds, d.rules, d.table, d.render, d.verify_note, d.note_prompt,
               d.reader, phase_b.menus, phase_b.tally, worker.summarize, phase_b.write_case,
               routing.stage, routing.inventory, routing.options, routing.prompt, routing.choices, routing.notes,
               routing.jobs, order.displays, order.jobs, sensitivity.layout, notation.render, notation.renderings):
        block = re.sub(r"\b[dw]\.(?=\w)", "", getsource(fn).rstrip())
        if fn == d.worlds:
            block = block.replace('"pilot"', '"pilot-d"')
        if fn == order.jobs:
            block = block.replace("def jobs(", "def order_jobs(")
        if fn in (notation.render, notation.renderings):
            block = block.replace("render(", "notation_render(")
        if fn in (order.jobs, order.displays, sensitivity.layout, notation.render):
            block = block.replace("notation.LINKS", "LINKS").replace("LINKS", "CONNECTORS")
        blocks.append(block)
    return "\n\n\n".join(blocks) + "\n"
