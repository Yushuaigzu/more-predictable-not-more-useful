"""Isolated transport and sample tests. No live endpoint and no delivery writes."""
import io
import json
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from idiolects import judge
from scoring_common import REPORTS, line, sha
from . import HF_ID
from .judge_run import call, checkpoint, evaluate, expand
from .materials import Pair, control, distinct, protocol, questions, render, targets


def response(text):
    msg = SimpleNamespace(content=text)
    return SimpleNamespace(choices=[SimpleNamespace(message=msg)])


class Offline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.q = questions()
        cls.data = targets(cls.q)
        cls.unique = distinct(cls.data)

    def test_sources(self):
        self.assertEqual(len(self.data), 13536)
        self.assertEqual(len(self.unique), 10688)
        self.assertEqual(sum(t.writer is None for t in self.data), 3384)
        self.assertEqual(len(distinct([t for t in self.data if t.source == "E4"])), 7999)

    def test_groups_stable_and_blind(self):
        self.assertEqual(self.unique, distinct(reversed(self.data)))
        self.assertEqual(protocol(self.q, self.data, self.unique),
                         json.loads((REPORTS / "A3_sample.json").read_bytes()))
        groups, donors = control(self.q, self.unique)
        self.assertEqual(groups["repeat_a"], groups["repeat_b"])
        self.assertEqual(len(set(groups["repeat_a"])), 200)
        self.assertEqual(len({p.iid for p in groups["gold"]}), 100)
        for a, b, donor in zip(groups["gold"], groups["swapped"], donors, strict=True):
            self.assertEqual(a.iid, b.iid)
            self.assertNotEqual(a.iid, donor)
            self.assertNotEqual(a.response, b.response)
            x, y = self.q[a.iid], self.q[donor]
            self.assertNotIn("preference", x["meta"]["question_type"])
            self.assertEqual(x["meta"]["question_type"], y["meta"]["question_type"])
            self.assertEqual(a.response, x["gold_answer"][0])
            self.assertEqual(b.response, y["gold_answer"][0])
        for p in self.unique:
            q = self.q[p.iid]
            self.assertEqual(render(self.q,p), judge.lme_templates()[q["meta"]["question_type"]].format(
                question=q["meta"]["question"], answer=q["gold_answer"][0], response=p.response))

    def test_retry_exactly_once(self):
        api = Mock()
        transport = api.chat.completions.create
        transport.side_effect = [response("Unknown"), response(" YES.\n"), response("never"), response("nope")]
        r = call(api, "TEST")
        self.assertEqual((r["label"], r["raw_output"]), (1, " YES.\n"))
        transport.assert_called_with(model=HF_ID, messages=[{"role":"user","content":"TEST"}],
                                     max_tokens=16, temperature=0., top_p=1., seed=13)
        self.assertEqual(transport.call_count, 2)
        r = call(api, "TEST")
        self.assertIsNone(r["label"])
        self.assertEqual(transport.call_count, 4)
        self.assertEqual(len(r["failed_attempts"]), 2)

    def test_cutoffs_and_missing(self):
        def entry(i, label):
            return dict(label=label, raw_output=("No","yes")[label] if label is not None else None,
                        prompt_sha256=str(i), failed_attempts=[])
        def batch(yes=95,no=95,match=196):
            return {"gold":[entry(i,int(i<yes)) for i in range(100)],
                    "swapped":[entry(i,int(i>=no)) for i in range(100)],
                    "repeat_a":[entry(i,1) for i in range(200)],
                    "repeat_b":[entry(i,int(i<match)) for i in range(200)]}
        self.assertTrue(evaluate(batch())["passed"])
        for kwargs in [dict(yes=94), dict(no=94), dict(match=195)]:
            self.assertFalse(evaluate(batch(**kwargs))["passed"])
        b = batch(100,100,200)
        b["gold"][0] = entry(0,None)
        self.assertFalse(evaluate(b)["passed"])
        b["repeat_b"].pop()
        with self.assertRaises(ValueError):
            evaluate(b)

    def test_checkpoint_and_provenance(self):
        p = self.unique[0]
        row = dict(instance_id=p.iid, answer_sha256=p.key[1], prompt_sha256=sha(render(self.q,p)),
                   raw_output="no", label=0)
        self.assertEqual(checkpoint(io.BytesIO(line(row)), self.unique, self.q), {p.key:row})
        with self.assertRaises(ValueError):
            checkpoint(io.BytesIO(line(dict(row,label=1))), self.unique, self.q)
        with self.assertRaises(ValueError):
            checkpoint(io.BytesIO(line(dict(row,answer_sha256="wrong"))), self.unique, self.q)
        same = [t for t in self.data if t.pair.key == p.key]
        labels = list(expand(same,{p.key:row}))
        self.assertEqual(len(labels),len(same))
        self.assertTrue(all(ok and l["label"] == 0 and l["answer_sha256"] == sha(p.response)
                            for ok,l in labels))


if __name__ == "__main__":
    unittest.main()
