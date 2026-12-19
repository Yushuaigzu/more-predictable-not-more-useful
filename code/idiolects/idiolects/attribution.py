"""Writer attribution (E11): which model wrote this summary? Grouped 5-fold CV by instance, so the
same instance never appears in train and test."""
from __future__ import annotations

import numpy as np


def _report(y_true, y_pred, labels) -> dict:
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    off = cm.astype(float).copy()
    np.fill_diagonal(off, 0)
    sym = off + off.T
    i, j = np.unravel_index(np.argmax(sym), sym.shape)
    return {"accuracy": accuracy_score(y_true, y_pred), "macro_f1": f1_score(y_true, y_pred, average="macro"),
            "recall": dict(zip(labels, recall_score(y_true, y_pred, labels=labels, average=None))),
            "confused": f"{labels[i]}–{labels[j]}", "confusion": cm.tolist(), "labels": labels}


def heldout_extra_indices(train_groups, test_groups, extra_groups):
    """An instance's paraphrases must be evaluated by its held-out-fold model."""
    if set(train_groups) & set(test_groups):
        raise ValueError("Training and test groups overlap")
    return [i for i, g in enumerate(extra_groups) if g in set(test_groups)]


def instance_groups(frame):
    # The two ALF cuts share one trajectory and cannot be split across CV folds.
    return [f"{t}/{i.rsplit('-c', 1)[0] if t == 'alfworld' else i}"
            for t, i in zip(frame.task, frame.instance_id)]


def char_ngram_cv(texts: list[str], writers: list[str], groups: list[str], seed: int = 13,
                  test_texts=None) -> tuple[dict, np.ndarray]:
    """-> (report, out-of-fold predictions)."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline

    labels = sorted(set(writers))
    y = np.array(writers)
    pred = np.empty(len(texts), dtype=object)
    extra_pred = {name: np.full(len(data[0]), None, dtype=object) for name, data in (test_texts or {}).items()}
    for tr, te in GroupKFold(n_splits=5).split(texts, y, groups):
        clf = make_pipeline(TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True, max_features=200_000),
                            LogisticRegression(max_iter=2000, C=10, random_state=seed))
        clf.fit([texts[i] for i in tr], y[tr])
        pred[te] = clf.predict([texts[i] for i in te])
        for name, (X, Y, G) in (test_texts or {}).items():
            ix = heldout_extra_indices([groups[i] for i in tr], [groups[i] for i in te], G)
            if ix:
                extra_pred[name][ix] = clf.predict([X[i] for i in ix])
    report = _report(list(y), list(pred), labels)
    report["extra"] = {}
    for name, (_, Y, _) in (test_texts or {}).items():
        if any(x is None for x in extra_pred[name]):
            raise ValueError(f"Extra evaluation set {name} has groups outside the original CV split")
        report["extra"][name] = _report(list(Y), list(extra_pred[name]), labels)
    return report, pred


def fit_char_ngram(texts, writers, seed: int = 13):
    """Fit on all original summaries; used to score paraphrased texts (T19, T20 last rows)."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    clf = make_pipeline(TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True, max_features=200_000),
                        LogisticRegression(max_iter=2000, C=10, random_state=seed))
    return clf.fit(texts, writers)


def modernbert_cv(texts, writers, groups, model="answerdotai/ModernBERT-base", epochs=3, seed=13,
                  test_texts: dict | None = None, revision=None) -> dict:
    """Fine-tune per fold; extras are (texts, writers, groups), evaluated out of fold."""
    import torch
    from sklearn.model_selection import GroupKFold
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer, Trainer, TrainingArguments,
                              DataCollatorWithPadding, set_seed)

    labels = sorted(set(writers))
    lab2id = {l: i for i, l in enumerate(labels)}
    tok = AutoTokenizer.from_pretrained(model, revision=revision)

    class DS(torch.utils.data.Dataset):
        def __init__(self, X, Y):
            self.enc = tok(X, truncation=True, max_length=1024)
            self.y = [lab2id[v] for v in Y]

        def __len__(self):
            return len(self.y)

        def __getitem__(self, i):
            d = {k: torch.tensor(v[i]) for k, v in self.enc.items()}
            d["labels"] = torch.tensor(self.y[i])
            return d

    y = np.array(writers)
    pred = np.empty(len(texts), dtype=object)
    extra_pred = {name: np.full(len(data[0]), None, dtype=object) for name, data in (test_texts or {}).items()}
    for fold, (tr, te) in enumerate(GroupKFold(n_splits=5).split(texts, y, groups)):
        set_seed(seed)
        m = AutoModelForSequenceClassification.from_pretrained(model, revision=revision, num_labels=len(labels), attn_implementation="sdpa")
        bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        args = TrainingArguments(output_dir=f"/tmp/mbert_f{fold}", num_train_epochs=epochs, per_device_train_batch_size=16,
                                 learning_rate=3e-5, seed=seed, report_to=[], save_strategy="no", bf16=bf16,
                                 fp16=torch.cuda.is_available() and not bf16)
        tr_ = Trainer(model=m, args=args, train_dataset=DS([texts[i] for i in tr], y[tr]),
                      data_collator=DataCollatorWithPadding(tok))
        tr_.train()
        out = tr_.predict(DS([texts[i] for i in te], y[te]))
        pred[te] = [labels[i] for i in out.predictions.argmax(-1)]
        for name, (X, Y, G) in (test_texts or {}).items():
            ix = heldout_extra_indices([groups[i] for i in tr], [groups[i] for i in te], G)
            if ix:
                o = tr_.predict(DS([X[i] for i in ix], [Y[i] for i in ix]))
                extra_pred[name][ix] = [labels[i] for i in o.predictions.argmax(-1)]
        del tr_, m
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    extra_reports = {}
    for name, (_, Y, _) in (test_texts or {}).items():
        if any(x is None for x in extra_pred[name]):
            raise ValueError(f"Extra evaluation set {name} has groups outside the original CV split")
        extra_reports[name] = _report(list(Y), list(extra_pred[name]), labels)
    return {"cv": _report(list(y), list(pred), labels), **extra_reports}
