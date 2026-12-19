"""Check every re-estimated study against archived values and the new analyses against raw counts."""
from collections import Counter

import numpy as np

from dialects_v2 import stats
from .analyze import TASKS, TARGETS, PAIRS, IDS, H, model, require, interval


def crosscheck(data, result, mixed, frozen):
    n = Counter()
    worst = 0.

    def check(key, value, reference):
        nonlocal worst
        if isinstance(value, dict):
            if key.startswith(("order.", "notation.")):
                value = {k: v for k, v in value.items() if k != "se"}
            require(value.keys() <= reference.keys(), "Missing checks for " + key)
            for name, v in value.items():
                check(key+"."+name, v, reference[name])
            return
        x, y = np.asarray(value), np.asarray(reference)
        require(x.shape == y.shape and np.allclose(x, y, rtol=0, atol=1e-9), f"Mismatch {key}: {x} vs {y}")
        n[key.split(".")[0]] += x.size
        worst = max(worst, float(np.max(np.abs(x-y))))

    def test(key, actual, reference):
        check(key, {k: v for k, v in actual.items() if k != "ci90"}, reference)

    check("panel", H, stats.weights())
    check("E1", result["attribution"], frozen["E1"]["variants"])
    for task, row in result["legacy"].items():
        scores = frozen["E3"][task]
        lang = frozen["E2"][task]
        check("E2.own", row["own_ranks"], lang["own_rank"])
        for target, key in (("raw_rank", "raw_rank"), ("standardized_rank", "xsur_rank"),
                            ("success_rank", "success_rank")):
            check("E2."+key, row[target], [lang[key]["first"], lang[key]["last"]])
        check("E2.estimate", row["nll_effect"], lang["self_nll_z"]["estimate"])
        check("E2.cluster", row["clustered"]["nll"], lang["self_nll_z"])
        check("E3.n", [row["n"], row["clusters"]], [scores["primary"][k] for k in ["n", "clusters"]])
        check("E3.mean", row["accuracy"], scores["success"])
        check("E3.cluster", row["clustered"]["success"], scores["primary"])
        check("E3.budgets", row["budgets"], scores)
        for k, values in row["baselines"].items():
            check("E3.control", values, [scores["bounds"][k][model(i)] for i in IDS])
        test("E3.instance", row["effect"], scores["per_instance"])
    reference = {(rec["row"], rec["col"]): rec["value"] for rec in frozen["refit"]["cells"]["T09"]["output"]}
    require(set(mixed) == set(TASKS), "Missing mixed model")
    for t, label in zip(TASKS, ["T1 ALF", "T2 MSQ", "T3 LME"]):
        row = mixed[t]
        values = {"β_self odds ratio [95% CI]": "{odds_ratio:.2f} [{low:.2f}, {high:.2f}]".format(**row),
                  "One-sided p": f"{row['p']:.3f}", "Holm-adjusted p": f"{row['holm']:.3f}"}
        for key, value in values.items():
            require(reference[label, key] == value, "Mixed-model display mismatch " + t + " " + key)
            n["T09_display"] += 1
    graph, source = result["graph"], frozen["test-d/score"]
    test("D.primary", graph["primary"], source["arms"]["explicit"]["effect"])
    check("D.controls", graph["controls"], source["controls"])
    for name, row in graph["arms"].items():
        check("D."+name, row["effect"], source["arms"][name]["effect"])
        check("D.acc", row["accuracy"], source["arms"][name]["acc"])
        for domain, sub in graph["domains"].items():
            check("D.domain."+name, sub[name]["effect"], source["arms"][name]["domain"][domain])
    for k, values in graph["secondary"].items():
        check("D.change."+k, values["accuracy"]["estimate"], source["secondary"][k]["mean_performance_difference"])
        test("D."+k, {name: x for name, x in values.items() if name != "accuracy"}, source["secondary"][k])
    gap = graph["paired_free_minus_controlled"]
    reference = frozen["sensitivity"]["subsets"]["all"]["difference"]
    check("D.free", 100*np.array([gap["estimate"], *gap["ci95"]]),
          [reference["estimate_pp"], *reference["ci95_pp"]])
    order, source = result["order"], frozen["order/score"]
    for key, row in order["levels"].items():
        check("order."+key, row, source["arms"][key]["worlds"])
    for key, row in order["differences"].items():
        check("order."+key, row, source["comparisons"][key.replace("_", "_minus_")]["worlds"])
    for i, key in enumerate(("none", "table")):
        check("order."+key, interval(data["order_bases"][:, i].mean(1)), source["controls"][key])
    for k in ["individual", "common", "adaptation"]:
        check("order."+k, order[k], source["adaptation"]["paired" if k == "adaptation" else k])
    for i, row in enumerate(order["by_reader"]):
        check("order.reader", row, source["comparisons"]["adjacent_minus_shuffled"]["by_reader"][i])

    ref = frozen["notation/score"]
    notation = result["notation"]
    check("notation.weights", notation["weights"], ref["profiles"]["valid"]["weights"])
    check("notation.means", notation["scenarios"], ref["profiles"]["valid"])
    check("notation.intervals", notation["both_samples"], ref["resampled"]["intervals"])
    check("notation.n", notation["replicates"], ref["resampled"]["n"])
    check("notation.chains", notation["chain_minus_pairs"], ref["chain_minus_pairs"])

    transfer = result["transfer"]
    check("transfer", transfer["historical"], frozen["transfer"]["transfer"])
    predictor = frozen["pairing/predictor"]
    require(predictor["locked_at"] < frozen["test-d/lock"]["locked_at"], "Incorrect ordering")
    check("transfer.weights", transfer["predictor"], predictor["weights"])
    check("transfer.omit", transfer["deletions"], frozen["sensitivity"]["leave_out"])
    for target, row in transfer["graph"].items():
        if target == "difference":
            ref = frozen["sensitivity"]["slope_difference"]
            ref = dict(ref, domains=ref["domains_pp"])
        else:
            ref = frozen["pairing/transfer"]["results"][target]
        check("transfer."+target, row, ref)
    new = result["posthoc"]
    for t in (*TASKS, "musique_disjoint", *TARGETS):
        if t in TARGETS:
            dev, test_y = [data[f"graph_{t}_{split}"].sum(axis=3) for split in ["dev", "test"]]
            scale = 4
        else:
            task = t.split("_")[0]
            dev, test_y = data[task + "_dev"], data[task + "_test"]
            if t == "musique_disjoint":
                test_y = test_y[~data["overlap_connected"]]
            scale = 1
        # Independently select on integer totals, including deterministic tie breaks.
        calibration = dev.astype(int).sum(0)
        y = test_y.astype(int).sum(0) / (len(test_y)*scale)
        shared = int(calibration.sum(axis=1).argmax())
        assignments = [int(col.argmax()) for col in calibration.T]
        record = new["policy"][t]
        require(record["writer"] == model(shared) and record["per_reader"] == list(map(model, assignments)),
                "Choice changed " + t)
        scores = dict(self=float(np.trace(y)/6), common=float(y[shared].sum()/6), uniform=float(y.sum()/36),
                      individual=float(sum(y[i, j] for j, i in enumerate(assignments))/6))
        check("policy."+t, scores, record["scores"])
        check("policy."+t, stats.delta(y), record["self_effect"]["estimate"])
        for key, row in record["gaps"].items():
            if key == "other_five":
                contrast = sum(y[shared, i]-y[i, i] for i in IDS if i != shared)/5
            else:
                left, right = key.split("_")
                contrast = scores[left]-scores[right]
            check("policy."+key, contrast, row["estimate"])
        if t == "musique_disjoint":
            continue
        swaps = new["swaps"][t]
        check("swaps."+t, swaps["estimate"], stats.delta(y))
        for i, j in PAIRS:
            p = swaps["pairs"][model(i)+"-"+model(j)]
            score = (y[i, i]+y[j, j]-y[i, j]-y[j, i])/2
            check("swaps.pair", [p["first"]["estimate"], p["second"]["estimate"], p["swap"]["estimate"]],
                  [y[i, i]-y[j, i], y[j, j]-y[i, j], score])
    for k in ("free", "controlled"):
        arm = "b50" if k == "free" else "explicit"
        check("verified_pairs."+k, new["exact"]["all"][k]["estimate"], graph["arms"][arm]["effect"]["estimate"])
    filled = data["visible_paths"].astype(int).sum(axis=(1, 2, 3, 4))
    means = frozen["test-d/score"]["paths"]
    for i, k in enumerate(("two_hop", "last_hop", "endpoint")):
        ref = ("lookup_02", "lookup_23", "endpoint")[i]
        row = new["missing"][k]
        for name, arm in (("explicit", "explicit"), ("hidden", "implicit")):
            check("missing."+k, row[name]["estimate"], means[arm][ref])
        check("missing.intact", row["visible"]["estimate"],
              (filled[:, i].mean()-144*means["implicit"][ref])/432)
    return {"checks": dict(n), "compared": sum(n.values()), "max_absolute_error": worst,
            "display_caveat": "T09 checks compare rounded displays. No language model was rerun."}
