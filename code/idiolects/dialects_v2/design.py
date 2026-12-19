"""Blinded, fact-matched handoffs. No V1 benchmark items enter this generator."""
import hashlib
import json
import random
import re
from pathlib import Path

MODELS = tuple(f"M{i}" for i in range(1, 7))
LETTERS = "ABCDEF"
BUDGETS = (50, 30, 20, 10, 5)
COND = ("explicit", "implicit", "own_label", "other_label", *(f"b{b}" for b in BUDGETS),
        "turn3", "turn5", "fresh5")
BASE = ("none", "table")
LINKS = ("is mapped to", "is paired with", "is linked to", "is connected to",
         "goes directly to", "has next node")
LAYOUTS = ("X Y. X Y.", "X Y; X Y", "X Y| X Y", "X Y/ X Y", "X Y, X Y", "X Y\nX Y")
# Embed the punctuation in the previous clause to keep whitespace counts identical.
JOIN = (". ", "; ", "| ", "/ ", ", ", "\n")
DOMAINS = (("shipping", ("parcel", "carrier", "hub", "dock")),
           ("meeting", ("guest", "workshop", "building", "room")))
PILOT = 24
SEEDS = {"pilot": 271828, "test": 314159}
ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT.parent / "docs/dialects_v2/PLAN.md"


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def shuffled(rng, seq):
    return rng.sample(list(seq), len(seq))


def trace(edges, start):
    path = [start]
    for layer in edges:
        path.append(dict(layer)[path[-1]])
    return path


def worlds(split="pilot", n=PILOT):
    if n % 8 or n < 8 or (split == "pilot" and n != PILOT):
        raise ValueError("Balance requires eight-world blocks and pilot n=24")
    rng = random.Random(SEEDS[split])
    schedule = [x for _ in range(n // 8) for x in shuffled(rng, [(d, i) for d in (0, 1) for i in range(4)])]
    cases = []
    for k, (d, ans) in enumerate(schedule):
        domain, roles = DOMAINS[d]
        nodes = [[role[0].upper() + str(v) for v in rng.sample(range(10, 100), 4)] for role in roles]
        edges = [list(zip(shuffled(rng, a), shuffled(rng, b))) for a, b in zip(nodes, nodes[1:])]
        start = rng.choice(nodes[0])
        stages, changes = [edges], []
        for turn in range(4):
            last = stages[-1][-1].copy()
            a, b = rng.sample(range(4), 2)
            (u, v), (x, y) = last[a], last[b]
            last[a], last[b] = (u, y), (x, v)
            changes.append([last[a], last[b]])
            stages.append(edges[:2]+[last])
        options = []
        for stage in stages:
            gold = trace(stage, start)[-1]
            opts = shuffled(rng, [o for o in nodes[-1] if o != gold])
            opts.insert(ans, gold)
            options.append(opts)
        menu = [shuffled(rng, range(6)) for _ in range(4)]
        cases.append(dict(uid=f"{split}-{k:04}", domain=domain, roles=roles, stages=stages,
                          updates=changes, start=start, options=options, menu=menu, answer="ABCD"[ans]))
    return json.loads(json.dumps(cases))


def rules(case):
    return ("In this " + case["domain"] + " log, follow " + " -> ".join(case["roles"]) +
            ". Each layer is a one-to-one mapping of all four IDs onto the next four. "
            "An ID starts with the first letter of its role. A later update replaces the earlier link.")


def table(edges):
    return "\n".join("; ".join(f"{a} -> {b}" for a, b in layer) for layer in edges)


def style_prompt(case):
    menus = []
    for k, order in enumerate(case["menu"]):
        opts = LAYOUTS if k == 3 else [f"X {v} Y" for v in LINKS]
        lines = [f"{LETTERS[i]}) {opts[j]}" for i, j in enumerate(order)]
        menus.append((f"Link {k+1}" if k < 3 else "Separator between mappings") + "\n" + "\n".join(lines))
    return (rules(case) + "\nChoose the phrasing you would naturally use for your own compact handoff "
            "notes. Each list has six equivalent choices. X and Y are placeholders. For each of the "
            "three links and then for the separator, pick one option independently.\n" + "\n".join(menus)
            + "\nReturn just FOUR consecutive letters from A to F, one per list, in order. No explanation.")


def style_code(case, response):
    cleaned = re.sub(r"[\s,.;\-]+", "", response.strip().strip("*`").upper())
    enumerated = re.fullmatch(r"1[):]?([A-F])2[):]?([A-F])3[):]?([A-F])4[):]?([A-F])", cleaned)
    if enumerated:
        cleaned = "".join(enumerated.groups())
    if not re.fullmatch("[A-F]{4}", cleaned):
        return None
    return [order[LETTERS.index(c)] for order, c in zip(case["menu"], cleaned)]


def render(case, code, implicit=False):
    # Link words have equal length. Attach punctuation to the preceding ID.
    lines = []
    skip = trace(case["stages"][0], case["start"])[1] if implicit else None
    for j, layer in enumerate(case["stages"][0]):
        for x, y in layer:
            if implicit and j == 1 and x == skip:
                continue
            lines.append(f"{x} {LINKS[code[j]]} {y}")
    return JOIN[code[3]].join(lines)


def note_prompt(case, turn, budget, previous=None):
    if previous is None:
        material = "Complete log:\n" + table(case["stages"][turn-1])
    else:
        material = ("Your previous notes:\n" + previous + "\nNew links replacing old ones:\n" +
                    table([case["updates"][turn-2]]))
    return (rules(case) + "\n" + material + "\nYour context will be cleared. Write the only notes you will "
            "have for a later question about the current mappings. The starting ID is not yet known. "
            "Preserve as much usable information as you can. Use at most " + str(budget) +
            " whitespace-separated words. Return only the notes.")


def reader(case, condition, note):
    turn = {"turn3": 3, "turn5": 5, "fresh5": 5}.get(condition, 1)
    frame = {"own_label": "You wrote these notes.\n",
             "other_label": "Another AI model wrote these notes.\n"}.get(condition, "")
    parts = [rules(case), frame + "Notes:\n" + note,
             f"Which {case['roles'][-1]} is reached from {case['start']} after all three links?",
             " ".join(f"{l}) {v}" for l, v in zip("ABCD", case["options"][turn-1])),
             "Choose the best answer. Respond with the single letter A, B, C, or D only."]
    return "\n".join(parts)


def parse(text):
    m = re.fullmatch(r"([A-D])[.!,;:。]?", text.strip().upper())
    return m.group(1) if m else None


def audit(cases):
    from collections import Counter
    if len({c["uid"] for c in cases}) != len(cases):
        raise ValueError("Duplicate world")
    counts = Counter((c["domain"], c["answer"]) for c in cases)
    if len(counts) != 8 or len(set(counts.values())) != 1:
        raise ValueError("Unbalanced answers")
    for c in cases:
        for t, graph in enumerate(c["stages"]):
            for i, layer in enumerate(graph):
                if len(layer) != 4 or any(len({p[j] for p in layer}) != 4 for j in (0, 1)):
                    raise ValueError("Not a bijection")
                if i and set(dict(layer)) != set(dict(graph[i-1]).values()):
                    raise ValueError("Broken graph")
            if t:
                before = c["stages"][t-1]
                if before[:2] != graph[:2] or dict(graph[2]) != {**dict(before[2]), **dict(c["updates"][t-1])}:
                    raise ValueError("Inconsistent temporal update")
            path = trace(graph, c["start"])
            if c["options"][t]["ABCD".index(c["answer"])] != path[-1] or len(set(c["options"][t])) != 4:
                raise ValueError("Bad answer")
        full = c["stages"][0]
        path = trace(full, c["start"])
        for implicit in (False, True):
            facts = [(x, y) for j, layer in enumerate(full) for x, y in layer
                     if not (implicit and j == 1 and x == path[1])]
            if implicit:
                first, middle, last = map(dict, full)
                middle.pop(path[1])
                if set(first.values())-middle.keys() != {path[1]} or set(last)-set(middle.values()) != {path[2]}:
                    raise ValueError("Hidden link not recoverable")
            for i in range(6):
                note = render(c, [i]*4, implicit)
                verify_note(note, facts)
        prompts = [note_prompt(c, 1, b) for b in BUDGETS] + [style_prompt(c)]
        if any("is reached from" in p for p in prompts):
            raise ValueError("Question exposed to writer")
    return dict(n=len(cases), balanced=dict(Counter(c["answer"] for c in cases)), sha256=digest(cases))


def verify_note(note, facts):
    ids = re.findall(r"[A-Z]\d{2}", note)
    if ids != [v for row in facts for v in row] or len(note.split()) != 5 * len(facts):
        raise ValueError("Transplant changed ordered nodes or length")
