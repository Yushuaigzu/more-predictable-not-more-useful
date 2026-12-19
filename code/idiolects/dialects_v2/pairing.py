"""Exploratory out-of-task transfer for 26 fixed, cross-family writer-reader pairs."""
import argparse
from pathlib import Path
import subprocess
import time

import numpy as np

from . import audit, design as d, ledger, legacy, transfer, worker as w
from .audit import require

TARGETS = ("explicit", "b50")
REPS = 2000
SEED = 13
OUT = w.OUT/"pairing"


def input_hashes():
    paths = [Path(x.__file__) for x in (audit, d, legacy, transfer, w)]
    paths += [Path(__file__), d.PLAN.with_name("PAIRING.md"), d.ROOT/"configs/models.yaml"]
    return {p.name: w.file_hash(p) for p in paths}


def standardized_weights(moments, writers, readers, residual):
    """Equal-task training NLL, divided by the within-reader training SD."""
    eye = np.eye(len(d.MODELS))
    reader = eye[readers]
    by_reader = reader / reader.sum(0)
    mean = moments[:, 0] @ by_reader
    variance = moments[:, 1] @ by_reader - mean**2
    require(variance.min() > 1e-14, "Degenerate reader scale")
    paired = (-moments[:, 0] / np.sqrt(variance[:, readers])) @ residual
    rms = np.sqrt(np.mean(paired**2, axis=1, keepdims=True))
    require(rms.min() > 1e-12, "Degenerate familiarity residual")
    weights = paired/rms
    require(np.max(np.abs(weights @ np.column_stack((eye[writers], reader)))) < 1e-9,
            "Unremoved author or reader effect")
    return weights


def training(rng, reps=REPS):
    """Read only V1 and re-estimate the predictor on historical cluster draws."""
    a, b, residual = transfer.panel()
    with audit.snapshot() as z:
        xs = legacy.records(z, "E12/xsur.jsonl", column="xsur")
    require(len(xs) == 36000, "Incomplete V1 E12")
    tasks, sample = [], {}
    for task, count in zip(audit.TASKS, (300, 400, 282)):
        ids = sorted({(t, i) for t, i, _, _ in xs if t == task and audit.primary(t, i)})
        require(len(ids) == count, "Changed training sample")
        x = legacy.matrix(xs, ids)[:, a, b]
        units = legacy.groups(ids)
        sample[task] = dict(instances=count, clusters=len(set(units)))
        # Only the first two moments are used. No correctness labels enter the fit.
        tasks.append(transfer.moments(x, np.zeros_like(x), units, rng, reps))
    weights = standardized_weights(np.mean(tasks, axis=0), a, b, residual)
    pairs = [[d.MODELS[i], d.MODELS[j]] for i, j in zip(a, b)]
    return weights, dict(source=audit.SERVER, seed=SEED, replicates=reps, sample=sample,
                         cells=pairs, weights=weights[0].tolist(), inputs=input_hashes())


def freeze_weights():
    target = OUT/"predictor.json"
    if target.exists():
        frozen = w.load(target)
        require(frozen["inputs"] == input_hashes(), "Pairing analysis changed")
        return frozen
    require(not (w.OUT/"test-d"/"lock.json").exists(), "Too late to freeze a prediction")
    _, record = training(np.random.default_rng(SEED))
    record.update(locked_at=time.time(), git=subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=d.ROOT, text=True).strip())
    w.save(target, record, exclusive=True)
    return record


def fit(cubes, domains, weights, rng):
    a, b, _ = transfer.panel()
    groups = sorted(set(domains))
    require(len(groups) == 2, "Missing domain")
    domains = np.asarray(domains)
    targets = np.stack([cubes[k][:, a, b] for k in TARGETS], axis=1)
    require(np.isfinite(targets).all() and np.min(targets) >= 0 and np.max(targets) <= 1
            and targets.shape == (len(domains), len(TARGETS), len(a)), "Incomplete target")
    require(weights.shape[1] == len(a), "Changed pairs")
    reps = len(weights)-1
    out = {k: dict(domains={}) for k in TARGETS}
    draws = []
    for name in groups:
        rows = targets[domains == name]
        n = len(rows)
        require(2*n == len(domains), "Unbalanced test domains")
        counts = rng.multinomial(n, np.full(n, 1/n), size=reps)
        means = (counts @ rows.reshape(n, -1) / n).reshape(reps, len(TARGETS), len(a))
        draws.append(means)
        for j, key in enumerate(TARGETS):
            out[key]["domains"][name] = float(100*np.mean(rows[:, j] * weights[0]))
    test = np.mean(draws, axis=0)
    fixed = 100*np.mean(test * weights[0], axis=-1)
    double = 100*np.mean(test * weights[1:, None, :], axis=-1)
    x = np.column_stack((np.eye(6)[a], np.eye(6)[b], weights[0]))
    for j, key in enumerate(TARGETS):
        y = targets[:, j].mean(axis=0)
        value = 100*np.mean(y * weights[0])
        coef = np.linalg.lstsq(x, y, rcond=None)[0][-1]
        require(abs(value - 100*coef) < 1e-9, "Slope disagrees with OLS")
        out[key].update(estimate_pp=float(value),
                        ci95_pp=np.quantile(double[:, j], [.025, .975]).tolist(),
                        fixed_ci95_pp=np.quantile(fixed[:, j], [.025, .975]).tolist())
    return out


def eligibility(folder, frozen):
    proof = w.load(folder/"evidence.json")
    lock = w.load(folder/"lock.json")
    require(folder.name == "test-d" and proof["verified"] and proof["cohort"] == "test-d"
            and frozen["locked_at"] < lock["locked_at"] and proof["protocol"] == lock["protocol"],
            "Need a later verified formal sample")
    for key, sha in proof["sha256"].items():
        require(w.file_hash(folder/(key+".json")) == sha, "Changed formal evidence " + key)
    pilot = folder.parent/"pilot-d"
    ledger.sample_gate(lock, w.load(pilot/"score.json"))
    require(lock["pilot_gate"]["receipt"] == w.load(pilot/"receipt.json"), "Pilot source changed")
    return lock, proof


def evaluate():
    from . import verify_d
    folder = w.OUT/"test-d"
    frozen = w.load(OUT/"predictor.json")
    lock, proof = eligibility(folder, frozen)
    rng = np.random.default_rng(SEED)
    weights, refit = training(rng)
    for key in refit:
        if key == "weights":
            require(np.allclose(weights[0], frozen[key], rtol=0, atol=1e-10), "Changed pairing prediction")
        else:
            require(frozen[key] == refit[key], "Changed prediction " + key)
    cases, score = w.load(folder/"cases.json"), w.load(folder/"score.json")
    require(len(cases) == score["n"] == lock["n"] == proof["worlds"], "Wrong denominator")
    cubes, _, _ = verify_d.reconstruction(folder, cases, score)
    for k in TARGETS:
        require(np.allclose(cubes[k].mean(axis=0), score["arms"][k]["matrix"], atol=1e-12, rtol=0),
                "Pairing outcome differs from certified score")
    slopes = fit(cubes, [c["domain"] for c in cases], weights, rng)
    result = dict(exploratory=True, protocol=lock["protocol"], worlds=len(cases), pairs=26,
                  quality=score["gates"], prediction_sha256=w.file_hash(OUT/"predictor.json"),
                  score_sha256=proof["sha256"]["score"], results=slopes)
    w.save(OUT/"transfer.json", result, exclusive=True)
    return result


if __name__ == "__main__":
    cmd = argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("step", choices=("freeze", "evaluate"))
    if cmd.parse_args().step == "freeze":
        frozen = freeze_weights()
        print("Frozen predictor", len(frozen["cells"]), "pairs", w.file_hash(OUT/"predictor.json"))
    else:
        print(evaluate())
