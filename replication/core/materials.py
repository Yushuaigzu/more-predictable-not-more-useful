"""Synthetic generator, rendering and prompts. No model calls are needed for replay."""


from collections import Counter
import hashlib
import json
import random
import re


MODELS = ('M1', 'M2', 'M3', 'M4', 'M5', 'M6')
LETTERS = 'ABCDEF'
BUDGETS = (50, 30, 20, 10, 5)
COND = ('explicit', 'implicit', 'own_label', 'other_label', 'b50', 'b30', 'b20', 'b10', 'b5', 'turn3', 'turn5', 'fresh5')
BASE = ('none', 'table')
LINKS = ('is mapped to', 'is paired with', 'is linked to', 'is connected to', 'goes directly to', 'has next node')
LAYOUTS = ('X Y. X Y.', 'X Y; X Y', 'X Y| X Y', 'X Y/ X Y', 'X Y, X Y', 'X Y\nX Y')
JOIN = ('. ', '; ', '| ', '/ ', ', ', '\n')
DOMAINS = (('shipping', ('parcel', 'carrier', 'hub', 'dock')), ('meeting', ('guest', 'workshop', 'building', 'room')))
PILOT = 24
SEEDS = {'pilot-d': 282842, 'test-d': 316227, 'order': 331662, 'notation': 264575}
CONNECTORS = (' ', ' -> ', '-', '->', ':', '→')
BREAKS = (' ', '  \n', '; ', ', ')
ARMS = ('native', 'layers', 'fixed')
MODES = ('shuffled', 'aligned', 'adjacent', 'compact')
METHODS = {'two_one': ('02', '23')}
BRIDGE = ('01', '12', '23', '02')
ID = re.compile(r"[A-Z]\d{2}")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def shuffled(rng, seq):
    return rng.sample(list(seq), len(seq))


def trace(edges, start):
    path = [start]
    for layer in edges:
        path.append(dict(layer)[path[-1]])
    return path


def worlds(split="pilot-d", n=PILOT):
    if n % 8 or n < 8 or (split == "pilot-d" and n != PILOT):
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


def verify_note(note, facts):
    ids = re.findall(r"[A-Z]\d{2}", note)
    if ids != [v for row in facts for v in row] or len(note.split()) != 5 * len(facts):
        raise ValueError("Transplant changed ordered nodes or length")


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


def menus(case):
    for j, initial in enumerate(case["menu"]):
        title = ("Separator between mappings" if j==3 else
                 "Wording for "+case["roles"][j]+" to "+case["roles"][j+1])
        options = LAYOUTS if j==3 else [f"X {link} Y" for link in LINKS]
        for k in range(6):
            order = initial[k:]+initial[:k]
            prompt = (rules(case)+"\nChoose the single expression you would naturally use in your own "
                      "compact handoff notes. X and Y stand for IDs.\n"+title+"\n"+
                      "\n".join(f"{l}) {options[x]}" for l,x in zip(LETTERS,order))+
                      "\nPick exactly one. Answer only A, B, C, D, E, or F.")
            yield j,order,prompt


def tally(case, raw):
    require(len(raw)==24, "Incomplete ballot")
    votes = [Counter() for _ in range(4)]
    hashes = []
    for answer,(j,order,prompt) in zip(raw,menus(case)):
        require(answer in list(LETTERS), "Invalid ballot")
        votes[j][order[LETTERS.index(answer)]] += 1
        hashes.append(digest(prompt))
    code = [max(order,key=v.__getitem__) for order,v in zip(case["menu"],votes)]
    return dict(raw=raw,code=code,prompt_sha256=hashes,
                counts=[[v[i] for i in range(6)] for v in votes],
                tie=[sum(z==max(v.values()) for z in v.values())>1 for v in votes])


def summarize(case, call, turn, budget, previous=None):
    prompt = note_prompt(case, turn, budget, previous)
    raw = [call(prompt, 256)]
    if len(raw[0].split()) > budget:
        raw.append(call(prompt+f"\nThe first attempt exceeded {budget} words. Shorten it to {budget} words at most.", 256))
    tokens = raw[-1].split()
    cut = len(tokens) > budget
    note = " ".join(tokens[:budget]) if cut else raw[-1]
    if not note.strip():
        raise ValueError("Empty note")
    return dict(prompt=prompt, raw=raw, budget=budget, note=note, truncated=cut,
                words=len(note.split()), chars=len(note), turn=turn)


def write_case(case, style, call):
    notes = {f"b{b}":summarize(case,call,1,b) for b in BUDGETS}
    previous=notes["b50"]["note"]
    for turn in range(2,6):
        item=summarize(case,call,turn,50,previous)
        notes[f"turn{turn}"]=item
        previous=item["note"]
    notes["fresh5"]=summarize(case,call,5,50)
    return dict(uid=case["uid"],style=style,notes=notes)


def stage(arm):
    return {"turn3":2,"turn5":4,"fresh5":4}.get(arm,0)


def inventory(case):
    g=case["stages"][0]
    return [sorted({a for a,b in layer}) for layer in g]+[sorted(b for a,b in g[-1])]


def options(case,arm,dest):
    if dest==3:
        return case["options"][stage(arm)]
    return sorted(inventory(case)[dest],key=lambda x:digest([case["uid"],"options",dest,x]))


def prompt(case,arm,note,link,source):
    i,j=map(int,link)
    roles=case["roles"]
    frame={"own_label":"You wrote these notes.\n","other_label":"Another AI model wrote these notes.\n"}.get(arm,"")
    order=options(case,arm,j)
    route=" -> ".join(roles[i:j+1])
    count="one link" if j-i==1 else "two links"
    return "\n".join([
        rules(case),
        frame+"Notes:\n"+note,
        "Use the notes to follow "+route+". If a link is missing, a one-to-one mapping lets you "
        "eliminate targets assigned to other sources.",
        "Starting at "+source+", which "+roles[j]+" do you reach after "+count+"?",
        " ".join(f"{letter}) {x}" for letter,x in zip("ABCD",order)),
        "Choose the best answer. Respond with the single letter A, B, C, or D only."])


def choices(case,arm,writer,note,links,hidden="-"):
    ids=inventory(case)
    for link in links:
        for source in ids[int(link[0])]:
            code=".".join([writer,hidden,link,source])
            yield case["uid"],arm,code,prompt(case,arm,note,link,source)


def notes(case,authors,diagnostic=False):
    yield "none","-","(none)","-"
    yield "table","-",table(case["stages"][0]),"-"
    for m in MODELS:
        row=authors[m]
        require(row["uid"]==case["uid"],"Misaligned writer")
        code=row["style"]["code"]
        for arm in (("explicit","implicit") if diagnostic else COND):
            if arm=="implicit":
                starts=[case["start"]] if diagnostic else inventory(case)[0]
                for start in starts:
                    masked=dict(case,start=start)
                    layer=case["stages"][0]
                    missing=dict(layer[0])[start]
                    facts=[(x,y) for i,r in enumerate(layer) for x,y in r if i!=1 or x!=missing]
                    note=render(masked,code,True)
                    verify_note(note,facts)
                    yield arm,m,note,start
            elif arm in ("explicit","own_label","other_label"):
                yield arm,m,render(case,code),"-"
            else:
                yield arm,m,row["notes"][arm]["note"],"-"


def jobs(case,authors,method):
    links=BRIDGE if method=="diagnostic" else METHODS[method]
    for arm,writer,text,hidden in notes(case,authors,method=="diagnostic"):
        yield from choices(case,arm,writer,text,links,hidden)


def displays(case,link):
    edges=case["stages"][0]
    rows=[trace(edges,a) for a,b in edges[0]]
    original=[(a,b) for layer in edges for a,b in layer]
    aligned=[(row[i],row[i+1]) for i in range(3) for row in rows]
    adjacent=[(row[i],row[i+1]) for row in rows for i in range(3)]
    require(link in CONNECTORS and sorted(original)==sorted(aligned)==sorted(adjacent),"Missing unordered edges")
    out={}
    for mode,units in zip(MODES,(original,aligned,adjacent,rows)):
        text=" ".join(link.join(v)+";" for v in units)
        ids=re.findall(r"[A-Z][0-9]{2}",text)
        require(ids==[item for unit in units for item in unit],"Incorrect ID sequence")
        if mode=="compact":
            decoded=[(ids[i],ids[i+1]) for i in range(16) if i%4!=3]
            require(len(ids)==16 and sorted(decoded)==sorted(original),"Wrong path semantics")
        else:
            require(len(ids)==24,"Wrong endpoint count")
            require(sorted(text[:-1].split("; "))==sorted(link.join(v) for v in original),"String mismatch")
        out[mode]=text
    require(len({(len(out[a]),len(out[a].split())) for a in MODES[:3]})==1,"Text length mismatch")
    return out


def order_jobs(case):
    for arm in BASE:
        note="(none)" if arm=="none" else table(case["stages"][0])
        yield case["uid"],arm,"-",reader(case,arm,note)
    for j,link in enumerate(CONNECTORS):
        for mode,text in displays(case,link).items():
            yield case["uid"],mode,str(j),reader(case,"explicit",text)


def layout(edges, text):
    """Only accept unambiguous ID sequences that reproduce the entire directed graph."""
    text = text.strip().upper()
    matches = list(ID.finditer(text))
    step = {16:4, 24:2}.get(len(matches))
    if not step or matches[0].start() or matches[-1].end() != len(text):
        return None
    links = {sep.strip() for sep in CONNECTORS}
    found = []
    for j,(left,right) in enumerate(zip(matches, matches[1:]), 1):
        gap = text[left.end():right.start()]
        if not gap:
            return None
        if j % step:
            if gap.strip() not in links:
                return None
            found.append((left.group(), right.group()))
        elif gap.strip() not in ("", ";", ","):
            return None
    if sorted(found) != sorted((u,v) for layer in edges for u,v in layer):
        return None
    return "chains" if step == 4 else "pairs"


def notation_render(case,template,arm):
    link,gap,layout=template
    require(link in CONNECTORS and gap in BREAKS and layout in ("layers","chain") and arm in ARMS,"Bad notation")
    edges=case["stages"][0]
    facts=[(x,y) for layer in edges for x,y in layer]
    if arm=="native" and layout=="chain":
        note=gap.join(link.join(trace(edges,x)) for x,y in edges[0])
        ids=re.findall("[A-Z][0-9]{2}",note)
        require(len(ids)==16 and ids[::4]==[x for x,y in edges[0]] and
                sorted((ids[i],ids[i+1]) for i in range(16) if i%4!=3)==sorted(facts),
                "Chain lost a fact")
    else:
        if arm=="fixed":link=link.strip()+" "
        note="\n".join(gap.join(x+link+y for x,y in layer) for layer in edges)
        ids=re.findall("[A-Z][0-9]{2}",note)
        require(ids==[v for pair in facts for v in pair],"Reordered or missing edges")
        require(arm!="fixed" or len(note.split())==24,"Spacing mismatch")
    return note


def renderings(case,templates):
    # Identical prompts share one measured answer. Map references back to individual recipes.
    prompts={}
    refs={}
    def add(text):
        p=reader(case,"explicit",text)
        if p not in prompts:
            prompts[p]=len(prompts)
        return prompts[p]
    refs["none"]=add("(none)")
    refs["table"]=add(table(case["stages"][0]))
    for arm in ARMS:
        refs[arm]=[add(notation_render(case,t,arm)) for t in templates]
    jobs=[(case["uid"],"presentation",str(k),p) for p,k in prompts.items()]
    return jobs,refs
