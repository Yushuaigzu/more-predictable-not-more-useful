"""Reproduce the probability-scale analyses using only numeric arrays, NumPy and SciPy."""
import argparse
from itertools import combinations, permutations
import json
from pathlib import Path

import numpy as np
from scipy import stats

TASKS = ("alfworld", "musique", "longmemeval")
TARGETS = ("explicit", "b50", "b30", "b20", "b10", "b5")
CONTRASTS = dict(E5=("implicit", "explicit"), E6=("b5", "b50"), E7=("turn5", "fresh5"),
                 E8=("own_label", "other_label"))
FAMILY = np.array([0, 0, 1, 1, 2, 3])
IDS = np.arange(6)
PAIRS = tuple((a, b) for a, b in combinations(IDS, 2) if FAMILY[a] != FAMILY[b])
DRAWS, SEED = 2000, 13


def require(condition, message):
    if not condition:
        raise ValueError(message)


def coefficient(families=FAMILY):
    """Residualize the diagonal indicator on intercept, row, column and family."""
    n = len(families)
    w, r = np.indices((n, n)).reshape(2, -1)
    self = (w == r).astype(float)
    family = (families[w] == families[r]) & (w != r)
    x = np.column_stack([np.ones(n*n), np.eye(n)[w, 1:], np.eye(n)[r, 1:], family])
    residual = self - x @ np.linalg.lstsq(x, self, rcond=None)[0]
    h = (residual / (self @ residual)).reshape(n, n)
    require(np.allclose(h, h.T) and np.allclose(h.sum(axis=0), 0)
            and np.allclose(h.ravel()[family].sum(), 0), "Unexpected regression weights")
    return h


H = coefficient()
WEIGHT = np.array([-2*H[a, b] for a, b in PAIRS])
require(np.allclose(H[(FAMILY[:, None] == FAMILY) & ~np.eye(6, dtype=bool)], 0),
        "Only cross-family pairs should contribute for this particular panel")
require(len(PAIRS) == 13 and min(WEIGHT) > 0 and np.isclose(WEIGHT.sum(), 1), "Invalid pair weights")


def delta(matrix):
    return (matrix * H).sum(axis=(-1, -2))


def interval(x):
    """A two-sided interval across independent whole items. Fractions throughout."""
    x = np.asarray(x, float)
    require(x.ndim == 1 and len(x) >= 2 and np.isfinite(x).all(), "Invalid sample")
    mean, se = float(x.mean()), float(x.std(ddof=1)/np.sqrt(len(x)))
    span = float(stats.t.ppf(.975, len(x)-1) * se)
    return dict(n=len(x), estimate=mean, se=se, ci95=[mean-span, mean+span])


def tests(x):
    out = interval(x)
    mu, se, df = out["estimate"], out["se"], len(x)-1
    require(se > 1e-14, "Degenerate test")
    half = float(stats.t.ppf(.95, df) * se)
    out.update(ci90=[mu-half, mu+half], p=float(2*stats.t.sf(abs(mu)/se, df)),
               tost=float(stats.t.sf((.02-abs(mu))/se, df)))
    return out


def holm(values):
    result, prev = {}, 0.
    for i, key in enumerate(sorted(values, key=values.get)):
        prev = max(prev, min(1., (len(values)-i)*values[key]))
        result[key] = prev
    return result


def resample(groups, rng, strata=None, draws=DRAWS):
    """Return integer multiplicities. Every row from a cluster receives the same weight."""
    groups = np.asarray(groups)
    strata = np.zeros(len(groups), int) if strata is None else np.asarray(strata)
    require(groups.ndim == strata.ndim == 1 and len(groups) == len(strata) > 0, "Empty grouping")
    count = np.zeros((draws, len(groups)), dtype=np.int32)
    total = 0
    for stratum in np.unique(strata):
        keep = strata == stratum
        labels, index = np.unique(groups[keep], return_inverse=True)
        n = len(labels)
        total += n
        picks = rng.integers(n, size=(draws, n))
        times = np.zeros((draws, n), dtype=np.int32)
        np.add.at(times, (np.arange(draws)[:, None], picks), 1)
        count[:, keep] = times[:, index]
    require(total == len(np.unique(groups)), "Cluster crosses strata")
    return count


def boot_mean(count, x):
    size = count.sum(1)
    require(len(x) == count.shape[1] and min(size) > 0, "Empty bootstrap sample")
    return (count @ x.reshape(len(x), -1) / size[:, None]).reshape((len(count), *x.shape[1:]))


def bounds(replicates):
    return np.quantile(replicates, [.025, .975], axis=0).tolist()


def policies(dev, test):
    """The first sample axis can index distinct bootstrap draws. Ties go to the first model."""
    require(dev.shape == test.shape and dev.ndim == 3 and dev.shape[1:] == (6, 6),
            "Expected matched batches of writer-by-reader means")
    # Integer and quarter-step observation totals may become inexact fractions on division.
    shared_mean = dev.mean(2)
    shared = (shared_mean >= shared_mean.max(1, keepdims=True)-1e-12).argmax(1)
    individual = (dev >= dev.max(1, keepdims=True)-1e-12).argmax(1)
    rows = np.arange(len(dev))
    own = test[:, IDS, IDS]
    common = test[rows, shared]
    chosen = test[rows[:, None], individual, IDS]
    others = IDS != shared[:, None]
    scores = dict(self=own.mean(1), common=common.mean(1), individual=chosen.mean(1),
                  uniform=test.mean((1, 2)))
    gaps = dict(common_self=(common-own).mean(1), individual_common=(chosen-common).mean(1),
                individual_self=(chosen-own).mean(1), other_five=((common-own)*others).sum(1)/5)
    require(np.allclose(gaps["common_self"], gaps["other_five"] * 5/6),
            "Shared writer must coincide with self for exactly one reader")
    return scores, gaps, shared, individual


def model(i):
    return "M" + str(i + 1)


def reader_selection(dev, test, a, b, joint=None):
    require(np.isfinite(dev).all() and np.isfinite(test).all(), "Incomplete matrix")
    d = dev.mean(0, keepdims=True)
    t = test.mean(0, keepdims=True)
    scores, gaps, w, by_reader = policies(d, t)
    fixed = policies(np.broadcast_to(d, (len(b), 6, 6)), boot_mean(b, test))[1]
    ca, cb = (a, b) if joint is None else np.split(joint, [len(dev)], axis=1)
    _, selected, draws, assignments = policies(boot_mean(ca, dev), boot_mean(cb, test))
    frequency = np.bincount(draws, minlength=6) / len(draws)
    alternatives = (assignments[:, :, None] == IDS).mean(0)
    ties = np.flatnonzero(np.abs(d[0].mean(1)-d[0].mean(1).max()) < 1e-12)
    all_best = [np.flatnonzero(np.abs(col-col.max()) < 1e-12) for col in d[0].T]
    # Descriptive bounds across assignments tied on calibration labels. Never used to choose.
    tie_range = [float(np.mean([fn(t[0, options, r]) for r, options in enumerate(all_best)]))
                 for fn in (min, max)]
    return dict(n_dev=len(dev), n_test=len(test), writer=model(w[0]),
                common_ties=list(map(model, ties)), selection_frequency=frequency.tolist(),
                per_reader=list(map(model, by_reader[0])),
                reader_ties=[list(map(model, opts)) for opts in all_best],
                individual_tie_range=tie_range,
                reader_selection_frequency=alternatives.tolist(),
                writer_dev=d[0].mean(1).tolist(), writer_test=t[0].mean(1).tolist(),
                common_by_reader=t[0, w[0]].tolist(), self_by_reader=t[0].diagonal().tolist(),
                scores={k: float(x[0]) for k, x in scores.items()},
                gaps={k: dict(estimate=float(x[0]), ci95=bounds(fixed[k]), reselected=bounds(selected[k]))
                      for k, x in gaps.items()},
                self_effect=dict(estimate=float(delta(t)[0]), ci95=bounds(boot_mean(b, delta(test)))))


def swaps(samples):
    """Signed gains for the two readers and each pair, with no independent-pair assumption."""
    a, b = np.asarray(PAIRS).T
    y = np.asarray(samples, float)
    first = y[:, a, a] - y[:, b, a]
    second = y[:, b, b] - y[:, a, b]
    changes = (first + second) / 2.
    require(np.allclose(changes @ WEIGHT, delta(y), atol=1e-12, rtol=0), "Bad pair decomposition")
    return first, second, changes


def pair_report(x, counts):
    first, second, gain = swaps(x)
    vals = np.stack([first, second, gain], axis=-1)
    lo, hi = bounds(boot_mean(counts, vals))
    rows = {}
    for k, (i, j) in enumerate(PAIRS):
        a, b, mean = vals[:, k].mean(0)
        def describe(value, s):
            return dict(estimate=float(value), ci95=[lo[k][s], hi[k][s]])
        rows[model(i)+"-"+model(j)] = dict(weight=float(WEIGHT[k]), first=describe(a, 0),
                                            second=describe(b, 1), swap=describe(mean, 2))
    return dict(estimate=float(delta(x).mean()), pairs=rows,
                both_self=int(((first.mean(0) > 0) & (second.mean(0) > 0)).sum()),
                both_other=int(((first.mean(0) < 0) & (second.mean(0) < 0)).sum()),
                same_winner=int(((first.mean(0) * second.mean(0)) < 0).sum()),
                ties=int(((first.mean(0) * second.mean(0)) == 0).sum()))


def verified_pairs(free, explicit, layout, domain, counts):
    first, second = np.asarray(PAIRS).T
    a, b = layout[:, first], layout[:, second]
    keep = (a > 0) & (b > 0)
    free_swap, menu_swap = swaps(free)[2], swaps(explicit)[2]
    masks = dict(all=np.ones_like(keep), exact=keep, chains=(a == 2) & (b == 2),
                 edges=(a == 1) & (b == 1), mixed=keep & (a != b))
    out = {}
    for key, mask in masks.items():
        weights = mask*WEIGHT
        denom = weights.sum(axis=1)
        used = counts @ denom
        ok = used > 0
        info = dict(worlds=int(mask.any(1).sum()), observations=int(mask.sum()),
                    distinct_pairs=int(mask.any(0).sum()), coverage=float(denom.mean()),
                    by_pair={model(i)+"-"+model(j): int(c) for (i, j), c in zip(PAIRS, mask.sum(0))},
                    shipping_mass=float(denom[domain == 1].sum()/denom.sum()) if denom.any() else None,
                    shipping_worlds=int(mask[domain == 1].any(1).sum()), resamples=int(ok.sum()))
        for name, contrast in (("free", free_swap), ("controlled", menu_swap), ("gap", free_swap-menu_swap)):
            numer = (weights*contrast).sum(1)
            info[name] = dict(estimate=float(numer.sum()/denom.sum()) if denom.any() else None,
                              ci95=bounds((counts @ numer)[ok] / used[ok])
                              if info["worlds"] > 1 and ok.all() else None)
        out[key] = info
    require(sum(out[k]["observations"] for k in ("chains", "edges", "mixed")) == out["exact"]["observations"],
            "Nonexhaustive layout categories")
    return out


def missing_edge(full, hidden):
    """Compare all four masked versions with all four explicit paths within each graph."""
    require(hidden.shape == (*full.shape[:3], 4, 4, 3) and full.shape[1:] == (6, 6, 4, 3),
            "Bad map dimensions")
    eye = np.eye(4, dtype=bool)
    # Pair at the same queried start. Off-diagonal paths from masked notes were not E5 endpoints.
    matched = np.broadcast_to(full[:, :, :, None], hidden.shape)
    output = {}
    for pos, key in enumerate(("two_hop", "last_hop", "endpoint")):
        def by_mask(x, mask):
            return x[..., pos][:, :, :, mask].mean((1, 2, 3))
        base, intact = by_mask(matched, eye), by_mask(matched, ~eye)
        require(np.allclose(base, intact), "Unbalanced reference")
        target, visible = by_mask(hidden, eye), by_mask(hidden, ~eye)
        output[key] = dict(explicit=interval(base), hidden=interval(target), visible=interval(visible),
                           hidden_change=interval(target-base), visible_change=interval(visible-base),
                           difference=interval(target-visible))
    return output


def d_results(data):
    arm_names = set(TARGETS).union(*CONTRASTS.values(), {"turn3"})
    arms = {arm: data[f"graph_{arm}_test"].mean(3) for arm in arm_names}
    primary = tests(delta(arms["explicit"]))
    comparisons = {k: tests(delta(arms[a]-arms[b])) for k, (a, b) in CONTRASTS.items()}
    adjusted = holm({k: v["p"] for k, v in comparisons.items()})
    for k, (a, b) in CONTRASTS.items():
        comparisons[k].update(holm=adjusted[k], accuracy=interval((arms[a]-arms[b]).mean(axis=(1, 2))))
    domains = {}
    for i, d in enumerate(("meeting", "shipping")):
        mask = data["domain_test"] == i
        domains[d] = {k: dict(accuracy=float(x[mask].mean()), effect=interval(delta(x[mask])))
                      for k, x in sorted(arms.items())}
    return dict(primary=primary, secondary=comparisons, domains=domains,
                paired_free_minus_controlled=interval(delta(arms["b50"] - arms["explicit"])),
                controls={k: float(data[f"graph_{k}_test"].mean()) for k in ["none", "table"]},
                arms={k: dict(accuracy=float(x.mean()), effect=interval(delta(x))) for k, x in sorted(arms.items())})


def identity_rank(x):
    # Ranks are descriptive within the six models. The first permutation is identity.
    values = x[np.array(list(permutations(IDS))), IDS].mean(1)
    start = int((values > values[0]+1e-12).sum())+1
    end = int((values >= values[0]-1e-12).sum())
    return [start, end]


def legacy_results(data):
    nll = np.vstack([data[t + "_nll"] for t in TASKS])
    success = np.vstack([data[t + "_test"] for t in TASKS])
    alternate = {k: np.vstack([data[t + "_" + k] for t in TASKS]) for k in ("tight", "loose")}
    require(nll.shape == success.shape and np.isfinite(nll).all(), "Missing likelihood")
    z = (nll - nll.mean((0, 1))) / nll.std((0, 1), ddof=1)
    # Match the archived alphabetical ordering of task-prefixed cluster IDs.
    group_ids = np.concatenate([data[t + "_groups_test"] + len(success)*sorted(TASKS).index(t) for t in TASKS])
    out = {}
    offset = 0
    for t in (*TASKS, "pooled"):
        if t == "pooled":
            sel = slice(None)
        else:
            n = len(data[t + "_test"])
            sel = slice(offset, offset+n)
            offset += n
        familiarity = z[sel].mean(0)
        y = success[sel].astype(float)
        groups = group_ids[sel]
        counts = resample(groups, np.random.default_rng(SEED))
        require(len(y) == len(groups), "Invalid cluster IDs")
        by_cluster = {k: dict(estimate=float(v.mean()), ci95=bounds(boot_mean(counts, v)))
                      for k, v in [("success", delta(y)), ("nll", delta(z[sel]))]}
        budgets = {}
        for key, values in alternate.items():
            v = delta(values[sel])
            for name, contrast in [(key, v), (key+"_minus_medium", v-delta(y))]:
                budgets[name] = dict(estimate=float(contrast.mean()), ci95=bounds(boot_mean(counts, contrast)))
        baselines = {key: data[t+"_"+key].mean(0).tolist() for key in ("none", "full")} if t != "pooled" else {}
        out[t] = dict(n=len(y), clusters=len(np.unique(groups)), clustered=by_cluster,
                      budgets=budgets, baselines=baselines,
                      accuracy=float(y.mean()), standardized_rank=identity_rank(-familiarity),
                      raw_rank=identity_rank(-nll[sel].mean(0)), success_rank=identity_rank(y.mean(0)),
                      own_ranks=(1+(familiarity < familiarity.diagonal()).sum(0)).tolist(),
                      nll_effect=float(delta(familiarity)), effect=tests(delta(y)))
    return out


def order_results(data):
    layout = {k: data["order_" + k].astype(float) for k in ("shuffled", "aligned", "adjacent", "compact")}
    levels = {k: interval(x.mean((1, 2))) for k, x in layout.items()}
    gains = {a+"_"+b: interval((layout[a]-layout[b]).mean((1, 2)))
             for a, b in [("adjacent", "shuffled"), ("aligned", "shuffled"),
                          ("adjacent", "aligned"), ("compact", "adjacent")]}
    compact = layout["compact"]
    adaptive = compact[:, data["order_individual"], IDS]
    single = compact[:, int(data["order_common"])]
    return dict(levels=levels, differences=gains, adaptation=interval((adaptive-single).mean(1)),
                individual=interval(adaptive.mean(1)), common=interval(single.mean(1)),
                by_reader=[interval(x) for x in (layout["adjacent"]-layout["shuffled"]).mean(1).T])


def notation_results(data):
    """Estimate performance under each author's distribution of observed templates."""
    rng = np.random.default_rng(SEED)
    tags = data["notation_templates"]
    profiles = data["notation_profiles"]
    require(profiles.shape == (24, 6, len(tags)) and np.isin(profiles, (0, 1)).all()
            and profiles.sum(-1).max() == 1,
            "A note can contribute at most one template")
    calibration, topics = data["notation_calibration"], data["notation_topics"]
    require(len(calibration) == len(profiles) and tags.shape == (len(tags), 3)
            and len(np.unique(tags, axis=0)) == len(tags), "Malformed notation metadata")
    a = resample(np.arange(len(calibration)), rng, calibration)
    b = resample(np.arange(len(topics)), rng, topics)
    counts = profiles.sum(0)
    require((counts.sum(-1) > 0).all(), "An author has no retained templates")
    weights = counts/counts.sum(-1, keepdims=True)
    draws = boot_mean(a, profiles)
    size = draws.sum(-1, keepdims=True)
    ok = (size > 0).all((1, 2))
    simulated = draws[ok]/size[ok]
    results, tables, resampled = {}, {}, {}
    for key in ("native", "layers", "fixed"):
        x = data["notation_"+key].astype(float)
        require(x.shape == (len(topics), len(tags), 6) and np.isin(x, (0, 1)).all(), "Invalid notation panel")
        tables[key] = weights @ x
        outcome = delta(simulated @ boot_mean(b[ok], x))
        resampled[key] = bounds(outcome)
    tables["native_minus_layers"] = tables["native"] - tables["layers"]
    tables["layers_minus_fixed"] = tables["layers"] - tables["fixed"]
    for k, table in tables.items():
        results[k] = dict(accuracy=interval(table.mean((1, 2))), delta=interval(delta(table)))
    selected = tags[:, 2] == 1
    change = data["notation_native"].astype(float)-data["notation_layers"]
    # Order-study choices were determined by the six semicolon-delimited chain templates.
    ids = np.flatnonzero(selected & (tags[:, 1] == 2))
    ids = ids[np.argsort(tags[ids, 0])]
    require(np.array_equal(tags[ids, 0], IDS), "Missing connector")
    history = data["notation_native"][:, ids].mean(0)
    require(int(data["order_common"]) == int(history.mean(1).argmax()) and
            np.array_equal(data["order_individual"], history.argmax(0)), "Connector policy drift")
    return dict(weights=weights.tolist(), retained=counts.sum(-1).tolist(), scenarios=results,
                chain_minus_pairs=interval(change[:, selected].mean((1, 2))),
                replicates=int(ok.sum()), both_samples=resampled)


def attribution(data):
    """Re-score aggregate held-out predictions. Re-training requires the original texts."""
    report = {}
    for variant in ("first12", "middle12", "format", "full"):
        folds = data["confusion_"+variant]
        require(folds.shape == (3, 6, 6) and np.min(folds) >= 0, "Missing confusion counts")
        report[variant] = {}
        for task, c in zip(TASKS, folds):
            require(np.all(c.sum(1) == c.sum()/6), "Unbalanced authors")
            macro = (2*c.diagonal() / (c.sum(0) + c.sum(1))).mean()
            report[variant][task] = dict(n=int(c.sum()), estimate=float(c.trace()/c.sum()), macro_f1=float(macro))
    return report


def transfer(data):
    """Cross-family prediction. Success slopes in pp per RMS unit of the training residual."""
    rng = np.random.default_rng(SEED)
    w, r = np.nonzero(FAMILY[:, None] != FAMILY)
    eye = np.eye(len(FAMILY))
    design = np.column_stack([eye[w], eye[r, 1:]])
    q, _ = np.linalg.qr(design)
    require(np.linalg.matrix_rank(design) == q.shape[1] == 11, "Bad cross-family panel")

    def residual(x):
        return x - (x @ q) @ q.T

    def normalize(x):
        scale = np.sqrt(np.mean(x**2, axis=1, keepdims=True))
        require(scale.min() > 1e-12, "Degenerate predictor")
        return x/scale

    def familiarity(train, test):
        # Estimate scales from training first and second moments only.
        reader = eye[r] / eye[r].sum(0)
        variance = train[:, 1] @ reader - (train[:, 0] @ reader)**2
        require(variance.min() > 0, "Degenerate NLL")
        return residual(-test[:, 0] / np.sqrt(variance[:, r]))

    def means(x, group):
        labels, idx = np.unique(group, return_inverse=True)
        n = len(labels)
        counts = rng.multinomial(n, np.full(n, 1/n), size=DRAWS)
        observed = np.ones((1, len(group)), dtype=int)
        return boot_mean(np.vstack([observed, counts[:, idx]]), x)

    history = {}
    for t in TASKS:
        x = data[t+"_nll"][:, w, r]
        y = data[t+"_test"][:, w, r]
        history[t] = means(np.stack([x, x*x, y], 1), data[t+"_groups_test"])
    tasks = {}
    for t, test in history.items():
        train = np.mean([v for k, v in history.items() if k != t], axis=0)
        f, y = normalize(familiarity(train, train)), normalize(residual(train[:, 2]))
        g, z = familiarity(train, test), 100*residual(test[:, 2])
        tasks[t] = np.stack([f*g, f*z, y*z], axis=1).mean(axis=2)
    tasks["equal_task"] = np.mean(list(tasks.values()), axis=0)
    names = ("familiarity_to_familiarity_z", "familiarity_to_success_pp", "success_to_success_pp")
    previous = {t: {k: dict(estimate=float(v[0]), ci95=bounds(v[1:])) for k, v in zip(names, values.T)}
                for t, values in tasks.items()}

    train = np.mean(list(history.values()), axis=0)
    predictor = normalize(familiarity(train, train))
    require(np.max(np.abs(predictor @ design)) < 1e-9, "Unexpected main effect")
    targets = ("explicit", "b50")
    outcomes = np.stack([data["graph_"+t+"_test"].mean(3) for t in targets], axis=1)
    targets_y = 100 * outcomes[:, :, w, r]
    targets_y = np.concatenate([targets_y, np.diff(targets_y, axis=1)], axis=1)
    domains = {}
    for i, name in enumerate(("meeting", "shipping")):
        x = targets_y[data["domain_test"] == i]
        require(len(x)*2 == len(targets_y), "Unbalanced domains")
        domains[name] = means(x, np.arange(len(x)))
    evaluation = np.mean(list(domains.values()), axis=0)
    adaptive = (evaluation * predictor[:, None, :]).mean(2)
    fixed = (evaluation * predictor[0]).mean(2)
    graph = {k: dict(estimate_pp=float(adaptive[0, j]), ci95_pp=bounds(adaptive[1:, j]),
                     fixed_ci95_pp=bounds(fixed[1:, j]),
                     domains={d: float((v[0, j]*predictor[0]).mean()) for d, v in domains.items()})
             for j, k in enumerate((*targets, "difference"))}
    deletions = {}
    for m in IDS:
        keep, rest = (w != m) & (r != m), IDS != m
        z = np.column_stack([eye[w[keep]], eye[r[keep]], predictor[0, keep]])
        # Keep the original predictor unit and refit writer and reader effects.
        coefs = np.linalg.lstsq(z, targets_y.mean(0)[:2, keep].T, rcond=None)[0][-1]
        smaller = outcomes.mean(0)[:, rest][:, :, rest]
        own = 100 * (smaller * coefficient(FAMILY[rest])).sum((1, 2))
        deletions[model(m)] = dict(own_pp=dict(zip(targets, own.tolist())),
                                   slopes_pp=dict(zip(targets, coefs.tolist())))
    return dict(historical=previous, predictor=predictor[0].tolist(), graph=graph, deletions=deletions)


def simulate(data):
    """Rules use only calibration labels. Policy tests are retrospective on already seen results."""
    rng = np.random.default_rng(SEED)
    results, pairs = {}, {}
    for t in TASKS:
        dev, test = (data[f"{t}_{k}"].astype(float) for k in ["dev", "test"])
        a, b = (resample(data[f"{t}_groups_{k}"], rng) for k in ["dev", "test"])
        # MSQ cluster IDs can overlap. Draw joint last-hop groups for re-selection only.
        shared = resample(data["joint_last"], rng) if t == "musique" else None
        results[t] = reader_selection(dev, test, a, b, shared)
        pairs[t] = pair_report(test, b)

    keep = ~data["overlap_connected"]
    a = resample(data["components_dev"], rng)
    b = resample(data["components_test"][keep], rng)
    results["musique_disjoint"] = reader_selection(data["musique_dev"].astype(float),
                                                  data["musique_test"][keep].astype(float), a, b)
    overlap = {k: int(data["overlap_"+k].sum()) for k in ["any", "last", "connected"]}
    overlap.update(remaining=int(keep.sum()), dev_clusters=len(np.unique(data["components_dev"])),
                   test_clusters=len(np.unique(data["components_test"][keep])),
                   full_clusters=len(np.unique(data["components_test"])))
    a, b = (resample(np.arange(len(dom)), rng, dom) for dom in [data["domain_dev"], data["domain_test"]])
    for arm in TARGETS:
        dev, test = (data[f"graph_{arm}_{k}"].mean(axis=3) for k in ("dev", "test"))
        results[arm] = reader_selection(dev, test, a, b)
        pairs[arm] = pair_report(test, b)
    exact = verified_pairs(data["graph_b50_test"].mean(3), data["graph_explicit_test"].mean(3),
                           data["checked_layout"], data["domain_test"], b)
    return dict(retrospective=True, replicates=DRAWS, seed=SEED, policy=results, swaps=pairs,
                overlap=overlap, exact=exact, missing=missing_edge(data["explicit_paths"], data["visible_paths"]))


def analyze(data):
    return dict(legacy=legacy_results(data), graph=d_results(data), order=order_results(data),
                notation=notation_results(data), transfer=transfer(data),
                attribution=attribution(data), posthoc=simulate(data))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, nargs="?", default=Path("outcomes.npz"))
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    with np.load(args.data, allow_pickle=False) as file:
        result = analyze(dict(file))
    if args.json:
        args.json.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print("Graph primary", result["graph"]["primary"])
    print("Graph Holm p", {k: round(v["holm"], 6) for k, v in result["graph"]["secondary"].items()})
    print("Task        Dev pick   Self   Shared   By reader   Shared minus self [95% CI] (pp)")
    for key, row in result["posthoc"]["policy"].items():
        scores, gap = row["scores"], row["gaps"]["common_self"]
        print(f"{key:18} {row['writer']}  {scores['self']:7.2%} {scores['common']:7.2%} "
              f"{scores['individual']:7.2%}    {100*gap['estimate']:+.2f} "
              f"[{100*gap['ci95'][0]:+.2f}, {100*gap['ci95'][1]:+.2f}]")


if __name__ == "__main__":
    main()
