"""Extract de-identified outcome arrays for verification from the pinned experiments."""
import json
from collections import defaultdict

import numpy as np

from dialects_v2 import audit, design, legacy, notation, order, route_check, sensitivity, worker
from dialects_v2.audit import require
from dialects_v2.verify_results import close
from idiolects import protocol
from .sources import checked_graphs

MODELS = design.MODELS


def components(paths):
    """Connected components under any shared subquestion, including indirect overlap."""
    parent = list(range(len(paths)))
    seen = {}

    def root(x):
        while x != parent[x]:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, path in enumerate(paths):
        require(len(path) > 0, "Empty decomposition")
        for code in path:
            parent[root(i)] = root(seen.setdefault(code, i))
    return np.unique([root(i) for i in parent], return_inverse=True)[1]


def musique_splits(dev, test):
    def extract(case):
        paths = tuple(v["id"] for v in case["meta"]["raw"]["question_decomposition"])
        require(case["instance_id"].split("__")[-1].split("_") == list(map(str, paths))
                and len(paths) == case["meta"]["hops"], "Decomposition mismatch")
        return paths

    left, right = [list(map(extract, cases)) for cases in [dev, test]]
    ids = {k for row in left for k in row}
    ends = {row[-1] for row in left}
    joint = components(left + right)
    a, b = np.split(joint, [len(left)])
    last_groups = np.unique([parts[-1] for parts in left + right], return_inverse=True)[1]
    indirect = np.isin(b, a)
    direct = np.array([bool(ids.intersection(row)) for row in right])
    last = np.array([row[-1] in ends for row in right])
    require((direct <= indirect).all() and (last <= direct).all(), "Bad overlap masks")
    return dict(components_dev=a, components_test=b, joint_last=last_groups,
                overlap_last=last, overlap_any=direct,
                overlap_connected=indirect)


def compat(dev, test, tasks):
    """Check substantive input equality, retaining the documented changes to serving limits."""
    for k in ("task", "task_config", "seed", "decoding", "writer", "prompts", "component_versions"):
        require(dev[k] == test[k], "Changed configuration " + k)
    exp = test["experiment"]
    require(dev["conditions"]["default"] == exp["conditions"][0] and dev["budget"] == "medium"
            and exp["budgets"] == ["medium"] and dev["budget_words"] == test["task_config"]["budgets"]["medium"]
            and exp["split"] == "test" and dev["split"] == "dev" and dev["task"] == tasks["dev"][0]["task"]
            and set(dev["models"]) == set(test["models"]) == set(MODELS)
            and exp["writers"] == exp["readers"] == list(MODELS), "Different panel or default condition")
    for name, meta in (("dev", dev), ("test", test)):
        require(protocol.digest(tasks[name]) == meta["instance_hash"], "Changed input " + name)
    require(dev["instance_ids"] == [i["instance_id"] for i in tasks["dev"]], "Development set changed")
    changes = {}
    for m in MODELS:
        a, b = dev["models"][m], test["models"][m]
        diffs = {k: [a.get(k), b.get(k)] for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)}
        require(diffs.keys() <= {"execution_id", "max_num_seqs"}, "Non-serving model drift " + m)
        if diffs:
            changes[m] = diffs
    return changes


def historical(archive, summary):
    values, changes = {}, {}
    for variant, folds in summary["E1"]["variants"].items():
        values["confusion_" + variant] = np.array([folds[t]["confusion"] for t in audit.TASKS], int)
    dev_ref = json.loads(archive.read(audit.RESULT + "E19_dev/summary.json"))["tasks"]
    matrices = {}
    for exp, split in [("E19_dev", "dev"), ("E4", "test")]:
        data = {}
        for row in audit.rows(archive, exp + "/runs.jsonl"):
            if row["condition"] != "default":
                require(split == "dev", "Unexpected test condition")
                continue
            key = audit.key(row)
            require(row["exp"] == exp and row["sample"] == 0 and row["budget"] == "medium"
                    and key not in data and row["success"] in (0, 1), "Invalid or duplicated run")
            data[key] = int(row["success"])
        matrices[split] = data
    nll = legacy.records(archive, "E12/xsur.jsonl", column="xsur")
    require(set(nll) == set(matrices["test"]), "Missing NLL pairs")
    other = {k: {} for k in ("none", "full", "tight", "loose")}
    for exp in ("E3", "E7"):
        for row in audit.rows(archive, exp+"/runs.jsonl"):
            key = audit.key(row)
            group = row["condition"] if exp == "E3" else row["budget"]
            require(row["sample"] == 0 and row["exp"] == exp and row["success"] in (0, 1)
                    and key not in other[group] and (row["writer"] is None) == (exp == "E3"),
                    "Bad context control or alternative budget")
            other[group][key] = int(row["success"])
    for k in ("tight", "loose"):
        require(set(other[k]) == set(nll), "Missing context pairs")
    controls = {(t, i, None, r) for t, i, _, r in nll}
    require(controls == set(other["none"]) == set(other["full"]), "Missing benchmarks")
    expected = defaultdict(set)
    for t in audit.TASKS:
        cases = {s: audit.cases(archive, t, s) for s in ["dev", "test"]}
        meta = [json.loads(archive.read(audit.RESULT + p + t + ".json"))
                for p in ["E19_dev/e19_protocol_", "E4/protocol_"]]
        changes[t] = compat(*meta, cases)
        ids = {}
        for split, items in cases.items():
            names = [c["instance_id"] for c in items]
            require(len(set(names)) == len(names) == summary["audit"]["splits"][t + "/" + split]["n"],
                    "Changed split size")
            expected[split].update((t, i, w, r) for i in names for w in MODELS for r in MODELS)
            ids[split] = [(t, i) for i in names if audit.primary(t, i)]
            vals = legacy.matrix(matrices[split], ids[split])
            if split == "dev":
                ref = dev_ref[t]["default"]["cells_pct"]
                target = np.array([[ref[w][r] / 100 for r in MODELS] for w in MODELS])
            else:
                target = summary["E2"][t]["success"]
                values[t + "_nll"] = legacy.matrix(nll, ids[split])
                for k in ("tight", "loose"):
                    values[f"{t}_{k}"] = legacy.matrix(other[k], ids[split]).astype(np.uint8)
                for k in ("none", "full"):
                    values[f"{t}_{k}"] = np.array([[other[k][t, i, None, r] for r in MODELS]
                                                    for _, i in ids[split]], np.uint8)
            close(vals.mean(axis=0), target, "Archival means changed " + split + "/" + t)
            values[t + "_" + split] = vals.astype(np.uint8)
            values[t + "_groups_" + split] = np.unique(legacy.groups(ids[split]), return_inverse=True)[1]
        require(not set(ids["dev"]).intersection(ids["test"]), "Overlapping instance IDs")
        if t == "musique":
            values.update(musique_splits(cases["dev"], cases["test"]))
        else:
            require(not set(legacy.groups(ids["dev"])).intersection(legacy.groups(ids["test"])),
                    "Overlapping clusters")
    require(all(expected[s] == matrices[s].keys() for s in matrices), "Unexpected outcome keys")
    return values, changes


def d_records(summary, cohort, texts):
    folder, cases, score = checked_graphs(summary, cohort)
    split = "dev" if cohort == "pilot-d" else "test"
    n = len(cases)
    writers = [worker.verified(folder, "write", m, score["protocol"]) for m in MODELS]
    require(all(len(x) == n for x in writers), "Incomplete material")
    # Rows for a reader are grouped by world. Index each world by its explicit keys.
    hits = {k: np.full((n, 1 if k in design.BASE else 6, 6, 4), -1, np.int8)
            for k in (*design.BASE, *design.COND)}
    # The missing start and the queried start index both run from 0 to 3.
    # Each path gets to be a hidden target once and an intact control three times.
    hidden = np.full((n, 6, 6, 4, 4, 3), -1, np.int8)
    full = np.full((n, 6, 6, 4, 3), -1, np.int8)
    styles, layouts, domains, votes = [], [], [], []
    texts[split] = []
    for i, case in enumerate(cases):
        require(all(rows[i]["uid"] == case["uid"] for rows in writers), "Misordered notes")
        domains.append(int(case["domain"] == "shipping"))
        styles.append([rows[i]["style"]["code"] for rows in writers])
        votes.append([[design.LETTERS.index(v) for v in rows[i]["style"]["raw"]] for rows in writers])
        texts[split].append([{arm: item["note"] for arm, item in rows[i]["notes"].items()} for rows in writers])
        layouts.append([(None, "pairs", "chains").index(sensitivity.layout(
            case["stages"][0], rows[i]["notes"]["b50"]["note"])) for rows in writers])
    width = 92 * 8
    answers = np.full((n, width, 6), -1, np.int8)
    hashes = None
    for j, m in enumerate(MODELS):
        records = worker.verified(folder, "read", m, score["protocol"])
        require(len(records) == width*n, "Incomplete reader")
        prompts = design.digest([row["prompt_sha256"] for row in records])
        require(hashes is None or hashes == prompts, "Unmatched inputs")
        hashes = prompts
        answers[:, :, j] = np.array(["ABCD".index(row["raw"]) for row in records]).reshape(n, width)
        for i, case in enumerate(cases):
            maps = route_check.decode(case, records[i*width:(i+1)*width], ["02", "23"])
            require(len(maps) == 92, "Presentation count")
            starts = sorted(dict(case["stages"][0][0]))
            for (arm, writer, missing), lookup in maps.items():
                a = 0 if writer == "-" else MODELS.index(writer)
                edges = case["stages"][{"turn3": 2, "turn5": 4, "fresh5": 4}.get(arm, 0)]
                require((arm in design.BASE) == (writer == "-") and (arm == "implicit") == (missing != "-"),
                        "Mismatched treatment")
                for s, src in enumerate(starts):
                    path = route_check.evaluate(edges, lookup, src, "two_one")
                    fields = [path["lookup_02"], path["lookup_23"], path["endpoint"]]
                    if arm == "implicit":
                        hidden[i, a, j, starts.index(missing), s] = fields
                        if missing != src:
                            continue
                    if arm == "explicit":
                        full[i, a, j, s] = fields
                    require(hits[arm][i, a, j, s] == -1, "Duplicate endpoint")
                    hits[arm][i, a, j, s] = path["endpoint"]
    require((hidden >= 0).all() and (full >= 0).all(), "Missing comparison paths")
    require(score["endpoint_count"] == sum(x.size for x in hits.values()), "Endpoint count")
    for key, outcomes in hits.items():
        require((outcomes >= 0).all(), "Missing arm")
        if key in design.BASE:
            close(outcomes.mean(), score["controls"][key], "Control drift")
        else:
            close(outcomes.mean((0, 3)), score["arms"][key]["matrix"], "Bad terminal matrix " + key)
    main = np.arange(4)
    for arm, x in [("explicit", full), ("implicit", hidden[:, :, :, main, main, :])]:
        close(x.mean((0, 1, 2, 3)), [score["paths"][arm][k] for k in ["lookup_02", "lookup_23", "endpoint"]],
              "Segment accuracies")
    out = {"graph_" + k + "_" + split: v for k, v in hits.items()}
    out["answers_" + split] = answers.reshape(n, 92, 2, 4, 6)
    out["ballots_" + split] = np.array(votes, np.int8).reshape(n, 6, 4, 6)
    out["reader_digest_" + split] = np.frombuffer(bytes.fromhex(hashes), dtype=np.uint8)
    out["case_digest_" + split] = np.frombuffer(bytes.fromhex(design.digest(cases)), dtype=np.uint8)
    out["domain_" + split] = np.array(domains, np.uint8)
    if split == "test":
        out.update(visible_paths=hidden, explicit_paths=full, style_codes=np.array(styles, np.int8),
                   checked_layout=np.array(layouts, np.int8))
        for arm in score["budgets"]:
            out["truncated_"+arm] = np.array([[author[i]["notes"][arm]["truncated"] for author in writers]
                                              for i in range(n)], bool)
            close(out["truncated_"+arm].mean(), score["budgets"][arm]["cut"], "Budget truncation flags")
        for j, m in enumerate(MODELS):
            count = summary["sensitivity"]["coverage"]["b50"]["authors"][m]
            require(np.bincount(out["checked_layout"][:, j], minlength=3)[1:].tolist()
                    == [count["pairs"], count["chains"]], "Coverage drift")
    return out


def order_records(summary):
    folder = worker.OUT / "order"
    proof, check = summary["order/evidence"], summary["order/verified"]
    require(proof["verified"] and check["verified"] and proof["protocol"] == check["protocol"]
            and worker.file_hash(folder / "cases.json") == proof["sha256"]["cases"], "Invalid order study")
    cases, readers = worker.load(folder / "cases.json"), {}
    for m in MODELS:
        require(worker.file_hash(folder / f"read_{m}.done.json") == check["shards"][m], "Bad order marker")
        readers[m] = worker.verified(folder, "read", m, check["protocol"])
    arms, control, counts = order.matrix(cases, readers)
    score = summary["order/score"]
    require(counts == score["unique_prompts"] and len(cases) == score["n"] == 160, "Changed order sample")
    for key, values in arms.items():
        close(values.mean(0), score["arms"][key]["matrix"], "Bad order matrix")
    choice = summary["order/protocol"]["policy"]
    out = {"order_" + k: x.astype(np.uint8) for k, x in arms.items()}
    out["order_answers"] = np.array([["ABCD".index(t["raw"]) for t in readers[m]]
                                     for m in MODELS], dtype=np.int8).T.reshape(len(cases), 26, 6)
    digests = {design.digest([t["prompt_sha256"] for t in readers[m]]) for m in MODELS}
    require(len(digests) == 1, "Unmatched order prompts")
    out["order_digest"] = np.frombuffer(bytes.fromhex(digests.pop()), dtype=np.uint8)
    out.update(order_bases=control.astype(np.uint8), order_common=np.array(choice["common"]),
               order_individual=np.array(choice["individual"]))
    return out


def notation_records(summary):
    """Read the separate 160-world rendering study and its frozen 24-world calibration."""
    folder = worker.OUT / "notation"
    setup, proof = summary["notation/protocol"], summary["notation/verified"]
    cases = worker.load(folder/"cases.json")
    profile = worker.load(folder/"profile.json")
    require(cases == design.worlds("notation", 160) and design.digest(profile) == setup["profile"]
            and proof["protocol"] == setup["protocol"] and proof["verified"], "Changed notation study")
    rows, manifest = notation.layout(cases, profile)
    require(design.digest(manifest) == setup["manifest"], "Wrong notation prompts")
    flat = [record for block in rows for record in block]
    answers = np.empty((len(flat), 6), dtype=np.int8)
    for j, m in enumerate(MODELS):
        require(worker.file_hash(folder/f"read_{m}.done.json") == proof["shards"][m], "Changed presentation log")
        records = worker.verified(folder, "read", m, setup["protocol"])
        worker.verify_rows(records, flat)
        answers[:, j] = ["ABCD".index(x["raw"]) for x in records]
    answers = answers.reshape(len(cases), -1, 6)
    hits = answers == np.array(["ABCD".index(c["answer"]) for c in cases])[:, None, None]
    templates = np.array([[order.LINKS.index(link), notation.BREAKS.index(gap), int(group == "chain")]
                          for link, gap, group in profile["templates"]], np.int8)
    result = dict(notation_answers=answers, notation_templates=templates,
                  notation_profiles=notation.indicators(profile).astype(np.uint8),
                  notation_calibration=np.array([x["domain"] == "shipping" for x in profile["rows"]], np.uint8),
                  notation_topics=np.array([x["domain"] == "shipping" for x in cases], np.uint8),
                  notation_digest=np.frombuffer(bytes.fromhex(manifest["prompts_sha256"]), dtype=np.uint8))
    for arm in notation.ARMS:
        refs = [manifest["references"][c["uid"]][arm] for c in cases]
        result["notation_"+arm] = hits[np.arange(len(cases))[:, None], refs].astype(np.uint8)
    return result


def extract(archive, summary):
    arrays, runtime = historical(archive, summary)
    texts = {}
    for cohort in ("pilot-d", "test-d"):
        arrays.update(d_records(summary, cohort, texts))
    arrays.update(order_records(summary))
    arrays.update(notation_records(summary))
    require(all(a.dtype.kind in "biuf" and np.isfinite(a).all() for a in arrays.values()),
            "Only finite numeric arrays are allowed")
    return arrays, runtime, texts
