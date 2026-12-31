"""Regenerate the artificial graphs, verify every reader input, then score the original letter choices."""
import json
from pathlib import Path

import numpy as np

import materials as mat
from materials import require


def match(actual, expected, label):
    require(np.array_equal(actual, expected), f"Replay mismatch in {label}")


def order(data):
    cases = mat.worlds("order", 160)
    raw = data["order_answers"]
    require(raw.shape == (len(cases), 26, 6) and np.isin(raw, np.arange(4)).all(), "Bad order choices")
    digest = mat.digest([mat.digest(prompt) for case in cases for *_, prompt in mat.order_jobs(case)])
    require(digest == data["order_digest"].tobytes().hex(), "Direct-answer prompts changed")
    gold = [c["options"][0].index(mat.trace(c["stages"][0], c["start"])[-1]) for c in cases]
    y = raw == np.asarray(gold)[:, None, None]
    match(y[:, :2], data["order_bases"], "direct controls")
    for i, name in enumerate(mat.MODES):
        match(y[:, 2+i::4], data["order_"+name], name)
    return y.size


def notation(data):
    cases = mat.worlds("notation", 160)
    raw = data["notation_answers"]
    require(raw.shape == (len(cases), 34, 6) and np.isin(raw, np.arange(4)).all(), "Bad notation choices")
    templates = [(mat.CONNECTORS[a], mat.BREAKS[b], "chain" if c else "layers")
                 for a, b, c in data["notation_templates"]]
    digests = []
    for i, case in enumerate(cases):
        jobs, refs = mat.renderings(case, templates)
        digests.extend(mat.digest(job[3]) for job in jobs)
        answers = raw[i]
        require(len(jobs) == len(answers), "Presentation count changed")
        gold = case["options"][0].index(mat.trace(case["stages"][0], case["start"])[-1])
        for arm in mat.ARMS:
            match(answers[refs[arm]] == gold, data["notation_"+arm][i], "transplanted notation")
        require(data["notation_topics"][i] == int(case["domain"] == "shipping"), "Topic changed")
    require(mat.digest(digests) == data["notation_digest"].tobytes().hex(), "Notation prompts changed")
    return data["notation_answers"].size


def generate(case, ballots, free):
    names = {"b50", "b30", "b20", "b10", "b5", "turn2", "turn3", "turn4", "turn5", "fresh5"}
    authors = {}
    layout = []
    require(len(free) == 6, "Incomplete writing")
    for w, model in enumerate(mat.MODELS):
        vote = mat.tally(case, [mat.LETTERS[i] for i in ballots[w].ravel()])
        require(set(free[w]) == names, "Missing free note")
        for k, text in free[w].items():
            limit = int(k[1:]) if k.startswith("b") else 50
            require(0 < len(text.split()) <= limit, "Unexpected length")
        authors[model] = dict(uid=case["uid"], style=vote, notes={k: {"note": v} for k, v in free[w].items()})
        layout.append((None, "pairs", "chains").index(mat.layout(case["stages"][0], free[w]["b50"])))
    return authors, layout


def route(case, arm, answers):
    """Decode choices by source index. Use predicted intermediate even on mistakes."""
    edges = case["stages"][mat.stage(arm)]
    starts, _, mid, _ = mat.inventory(case)
    options = mat.options(case, arm, 2)
    middle = np.array([mid.index(v) for v in options])[answers[0]]
    endpoints = np.array(mat.options(case, arm, 3))[answers[1]]
    gold = [mat.trace(edges, start) for start in starts]
    expected = np.array([mid.index(path[2]) for path in gold])[:, None]
    end = np.array([path[3] for path in gold])[:, None]
    last = endpoints[expected[:, 0]]
    composed = endpoints[middle, np.arange(6)]
    return np.stack([middle == expected, last == end, composed == end], axis=-1).transpose(1, 0, 2)


def replay(data, notes, split):
    formal = split == "test"
    cases = mat.worlds("test-d" if formal else "pilot-d", 240 if formal else 24)
    require(mat.digest(cases) == data["case_digest_"+split].tobytes().hex(), "Graph generator drift")
    raw = data["answers_"+split]
    ballots = data["ballots_"+split]
    require(raw.shape == (len(cases), 92, 2, 4, 6) and 0 <= raw.min() <= raw.max() <= 3, "Bad choices")
    require(ballots.shape == (len(cases), 6, 4, 6) and 0 <= ballots.min() <= ballots.max() <= 5, "Bad ballots")
    require(len(notes[split]) == len(cases), "Wrong number of worlds")
    digests = []
    switches, total = 0, 0
    for i, case in enumerate(cases):
        authors, layouts = generate(case, ballots[i], notes[split][i])
        styles = [row["style"]["code"] for row in authors.values()]
        if formal:
            match(styles, data["style_codes"][i], "menu choices")
            match(layouts, data["checked_layout"][i], "strict layout")
        require(data["domain_"+split][i] == int(case["domain"] == "shipping"), "Topic changed")
        digests.extend(mat.digest(prompt) for *_, prompt in mat.jobs(case, authors, "two_one"))
        starts = mat.inventory(case)[0]
        labels = {}
        for j, (arm, writer, _, missing) in enumerate(mat.notes(case, authors)):
            w = mat.MODELS.index(writer) if writer != "-" else 0
            x = route(case, arm, raw[i, j])
            expected = data[f"graph_{arm}_{split}"][i, w]
            if arm == "implicit":
                target = starts.index(missing)
                match(x[:, target, 2], expected[:, target], "masked endpoint")
                if formal:
                    match(x, data["visible_paths"][i, w, :, target], "masked map")
            else:
                match(x[:, :, 2], expected, arm)
                if formal and arm == "explicit":
                    match(x, data["explicit_paths"][i, w], "complete map")
            if arm in ("other_label", "own_label"):
                middle = np.array([mat.inventory(case)[2].index(v) for v in mat.options(case, arm, 2)])
                labels[arm, w] = raw[i, j, 1][middle[raw[i, j, 0]], np.arange(6)]
        require(j == 91, "Presentation count changed")
        for w in range(6):
            switches += int(np.sum(labels["own_label", w] != labels["other_label", w]))
            total += labels["own_label", w].size
    require(mat.digest(digests) == data["reader_digest_"+split].tobytes().hex(), "Reader prompts changed")
    return dict(worlds=len(cases), ballots=ballots.size, answers=raw.size,
                paired_frame_endpoints=total, frame_switches=switches)


def main():
    root = Path(__file__).resolve().parent
    with np.load(root/"outcomes.npz", allow_pickle=False) as archive:
        data = dict(archive)
    notes = json.loads((root/"synthetic_notes.json").read_text(encoding="utf8"))
    report = {split: replay(data, notes, split) for split in ("dev", "test")}
    report["order_answers"] = order(data)
    report["notation_answers"] = notation(data)
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
