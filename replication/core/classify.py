"""Re-fit the two synthetic authorship diagnostics on fixed graphs and de-identified materials."""
import argparse
import json
from pathlib import Path
import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline

from materials import LINKS, require, worlds


def classify(data, notes):
    cases = worlds("test-d", 240)
    labels = np.tile(np.arange(6), len(cases))
    groups = np.repeat(np.arange(len(cases)), 6)
    codes = data["style_codes"]
    require(codes.shape == (len(cases), 6, 4) and np.isin(codes, np.arange(6)).all(),
            "Invalid menu codes")
    require(np.array_equal(data["domain_test"], [c["domain"] == "shipping" for c in cases]),
            "Incorrect held-out topics")
    require(len(notes["test"]) == len(cases) and all(len(row) == 6 for row in notes["test"]),
            "Incomplete free writing panel")
    initial = np.array([case["menu"] for case in cases])
    position = (initial[:, None] == codes[..., None]).argmax(-1)
    results = {}
    for label, x in (("code", codes), ("position", position)):
        features = np.eye(6)[x].reshape(len(labels), -1)
        predicted = cross_val_predict(LogisticRegression(C=1., max_iter=1000), features, labels,
                                      groups=groups, cv=GroupKFold(n_splits=4))
        results[label] = int(np.sum(predicted == labels))
    topics = np.repeat(data["domain_test"], 6)
    phrases = [re.compile(r"\b" + r"\s+".join(phrase.split()) + r"\b", re.I) for phrase in LINKS]
    count = 0
    for arm in ("b50", "b30", "b20", "b10", "b5"):
        raw = [author[arm] for row in notes["test"] for author in row]
        count += sum(any(p.search(note) for p in phrases) for note in raw)
        if arm != "b50":
            continue
        x = np.asarray([re.sub("[0-9]+", "0", re.sub("[A-Za-z][0-9]{2}", "#", text)) for text in raw])
        predicted = np.full(len(x), -1)
        for topic in (0, 1):
            held = topics == topic
            clf = make_pipeline(TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2,
                                                sublinear_tf=True, max_features=200000),
                                LogisticRegression(max_iter=2000, C=10, random_state=13))
            predicted[held] = clf.fit(x[~held], labels[~held]).predict(x[held])
        results["masked_free50"] = int(np.sum(predicted == labels))
    results["phrase_matches"] = count
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    with np.load(root/"outcomes.npz", allow_pickle=False) as outcomes:
        observed = classify(outcomes, json.loads((root/"synthetic_notes.json").read_text(encoding="utf8")))
    print(json.dumps(observed, sort_keys=True))
    if args.check:
        expected = json.loads((root/"classification.json").read_text())
        require(observed == expected, "Classification counts differ. Check the solver and library versions.")
