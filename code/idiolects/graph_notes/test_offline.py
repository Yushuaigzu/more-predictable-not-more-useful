"""Run with python -B -m unittest -v graph_notes.test_offline. No endpoint calls."""
import gc
import hashlib
import importlib.metadata as metadata
import json
import os
from collections import Counter
from functools import lru_cache
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                  HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false")

from dialects_v2 import design, routing
from idiolects import config, tokenization
from . import scorer as s
from .checks import e12_samples, e12_gate, question_gate, samples
from .snapshot_audit import SnapshotAudit

CROSS = ("prefix he", "llo P94 → H12 wor", "ld end")
TAIL = ("test:\n", "end.", "\nFollow.")
PINS = {"transformers": "4.55.4", "tokenizers": "0.21.4",
        "huggingface-hub": "0.36.2", "mistral-common": "1.13.1"}


@lru_cache(maxsize=1)
def work():
    return s.jobs(config.RESULTS)


def fixtures():
    data = work()
    yield CROSS
    yield TAIL
    # All arms and contexts plus non-ASCII and a trailing punctuation case.
    for job in data[:12]:
        yield job.parts()
    yield next(j for j in data if j.context == "R" and "→" in j.note).parts()
    yield next(j for j in data if j.context == "R" and j.note.endswith(".")).parts()


class FakePromptClient:
    """FAKE positional values for slicing and interruption tests only."""
    def __init__(self, interrupt=None):
        self.prompts = []
        self.interrupt = interrupt

    def prompt_logprobs(self, reader, ids):
        if self.interrupt is not None and len(self.prompts) == self.interrupt:
            raise KeyboardInterrupt
        self.prompts.append((reader, ids))
        return [None] + [-float(i) for i in range(1, len(ids))]


class FakeCharacterTokenizer:
    """FAKE character offsets, only for isolated I/O and failure tests."""
    def apply_chat_template(self, messages, **kwargs):
        assert len(messages) == 1 and messages[0]["role"] == "user"
        assert not kwargs["add_generation_prompt"] and not kwargs["tokenize"]
        return "<u>" + messages[0]["content"] + "</u>"

    def __call__(self, text, **kwargs):
        return dict(input_ids=list(map(ord, text)), offset_mapping=[(i, i+1) for i in range(len(text))])


class Materials(unittest.TestCase):
    def test_jobs_all_readers_and_verified_edges(self):
        with patch.object(design, "verify_note", wraps=design.verify_note) as verify:
            schedule = s.jobs(config.RESULTS)
        self.assertEqual(verify.call_count, 1440)
        for args, _ in verify.call_args_list:
            self.assertEqual((len(args[0].split()), len(args[1])), (60, 12))
        keys = set()
        counts = Counter()
        for j in schedule:
            self.assertTrue(j.note.strip())
            for mid in s.MODELS:
                key = (mid, j.context, j.case["uid"], j.writer, j.arm)
                self.assertNotIn(key, keys)
                keys.add(key)
                counts[mid, j.context] += 1
        self.assertEqual(len(keys), 103680)
        self.assertEqual(dict(counts), {(m, ctx): 8640 for m in s.MODELS for ctx in "NR"})
        self.assertEqual(Counter((j.context, j.arm) for j in schedule),
                         Counter({(c, a): 1440 for c in "NR" for a in s.ARMS}))

    def test_exact_prompts_and_after_note(self):
        for job in work():
            before, note, after = job.parts()
            if job.context == "N":
                self.assertEqual((before, after), ("NOTES FROM EARLIER WORK ON THIS TASK:\n", ""))
            else:
                source = routing.inventory(job.case)[0][0]
                self.assertEqual(before + note + after,
                                 routing.prompt(job.case, "explicit", note, "02", source))
                self.assertTrue(before.endswith("Notes:\n"))
                self.assertIn(f"Starting at {source},", after)

    def test_six_snapshots_pins_and_file_lists(self):
        for mid in s.MODELS:
            path = s.checked_snapshot(mid)
            marker = json.loads((path / "VERIFIED.json").read_bytes())
            self.assertEqual(marker["revision"], config.models()[mid]["revision"])
            self.assertTrue(all((path/name).stat().st_size for name in marker["files"]))
        self.assertEqual(config.models()["M1"]["chat_kwargs"], {"enable_thinking": False})
        self.assertEqual(config.models()["M2"]["chat_kwargs"], {"enable_thinking": False})
        self.assertEqual(list(s.WORKERS.values()), [8, 8, 1, 4, 1, 2])

    def test_e12_unique_lookup_and_smoke_selection_only(self):
        for mid in s.MODELS:
            self.assertEqual(len(e12_samples(config.RESULTS, mid)), 5)
        checks, timing = samples(work())
        self.assertEqual(len(checks), 20)
        self.assertEqual(len({j.case["uid"] for j in checks}), 20)
        self.assertEqual({j.writer for j in checks}, set(s.MODELS))
        self.assertEqual({j.arm for j in checks}, set(s.ARMS))
        for j in checks:
            self.assertEqual(j.parts()[:2], j.parts(1)[:2])
            self.assertNotEqual(j.parts()[2], j.parts(1)[2])
        self.assertEqual(Counter(j.context for j in timing), Counter(N=250, R=250))
        self.assertFalse({j.case["uid"] for j in checks} & {j.case["uid"] for j in timing})


class Boundaries(unittest.TestCase):
    def audit(self, mid, tok=None):
        audit = SnapshotAudit(mid)
        for parts in fixtures():
            ids, spans, start, end = audit.inspect(parts)
            ix = s.inside(spans, start, end)
            if parts == CROSS:
                self.assertTrue(any(a < start < b for a, b in spans))
                self.assertTrue(any(a < end < b for a, b in spans))
                self.assertEqual((spans[ix[0]][0]-start, end-spans[ix[-1]][1]), (3, 4))
            if parts == TAIL:
                self.assertEqual(end - spans[ix[-1]][1], int(mid != "M6"))
            self.assertTrue(all(a < start or b > end for a, b in
                                spans[:ix[0]] + spans[ix[-1]+1:]))
            self.assertEqual(ix, list(range(ix[0], ix[-1]+1)))
            if mid == "M3":
                self.assertEqual((ids[:2], ids[-1]), ([1, 3], 4))
                self.assertEqual(s.locate_native(ids, ids[2:-1], *parts), ix)
            if tok is not None:
                actual_ids, actual_ix = s.encode(tok, mid, parts)
                self.assertEqual(actual_ids, ids)
                self.assertEqual(actual_ix, ix)
        audit.segment.cache_clear()

    def pinned(self, mid):
        needed = ("mistral-common",) if mid == "M3" else ("transformers", "tokenizers", "huggingface-hub")
        for package in needed:
            try:
                version = metadata.version(package)
            except metadata.PackageNotFoundError:
                self.skipTest(f"missing {package}=={PINS[package]}")
            self.assertEqual(version, PINS[package])
        s.checked_snapshot(mid)
        tok = tokenization.tokenizer(mid)
        if mid == "M3":
            self.assertIsInstance(tok, tokenization.NativeMistral)
        self.audit(mid, tok)
        checks, _ = samples(work())
        for job in checks:
            a, ai = s.encode(tok, mid, job.parts())
            b, bi = s.encode(tok, mid, job.parts(1))
            self.assertNotEqual(a, b)
            self.assertEqual(ai, bi)
            self.assertEqual(a[:ai[-1]+1], b[:bi[-1]+1])
        for job in work()[:12]:
            ids, ix = s.encode(tok, mid, job.parts())
            fake = FakePromptClient()
            row = s.score(fake, tok, mid, job)
            self.assertEqual(fake.prompts, [(mid, ids)])
            self.assertEqual(row["token_ids"], [ids[i] for i in ix])
            self.assertEqual(row["logprobs"], [-float(i) for i in ix])
        tokenization._load.cache_clear()


def add_boundary_tests(mid):
    def snapshot(self):
        self.audit(mid)
        gc.collect()
    def pinned(self):
        self.pinned(mid)
    setattr(Boundaries, "test_snapshot_bpe_" + mid, snapshot)
    setattr(Boundaries, "test_pinned_library_" + mid, pinned)


for model in s.MODELS:
    add_boundary_tests(model)


class IsolatedFakeTests(unittest.TestCase):
    def setUp(self):
        area = s.ROOT / "work"
        area.mkdir(exist_ok=True)
        self.tmp = tempfile.TemporaryDirectory(dir=area, prefix="FAKE-only-")
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "FAKE-unittest.jsonl"
        self.tok = FakeCharacterTokenizer()

    def test_fake_client_exact_schema_and_slicing(self):
        for job in work()[:12]:
            fake = FakePromptClient()
            row = s.score(fake, self.tok, "M1", job)
            self.assertEqual(set(row), {"uid", "writer", "arm", "context", "reader",
                                        "note_sha256", "token_ids", "logprobs"})
            self.assertEqual(row["note_sha256"], hashlib.sha256(job.note.encode()).hexdigest())
            self.assertEqual(fake.prompts[0][1], list(map(ord, "<u>"+"".join(job.parts())+"</u>")))
            self.assertEqual(row["token_ids"], list(map(ord, job.note)))
            start = len(job.parts()[0]) + 3
            self.assertEqual(row["logprobs"], [-float(i) for i in range(start, start+len(job.note))])
        self.assertFalse(self.path.exists())

    def test_fake_transport_through_project_llm_prompt_logprobs(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        from idiolects.llm import LLM

        # Do not construct OpenAI or a disk cache. Exercise the original
        # LLM.prompt_logprobs with an in-memory FAKE transport and response.
        llm = object.__new__(LLM)
        llm.cache, llm.offline = s.NoCache(), False
        transport = Mock()
        llm._clients = {"M1": transport}
        job = work()[1]
        ids, kept = s.encode(self.tok, "M1", job.parts())
        entries = [None] + [{str(t): {"logprob": -float(i)}} for i, t in enumerate(ids[1:], 1)]
        transport.completions.create.return_value = SimpleNamespace(
            choices=[SimpleNamespace(model_extra={"prompt_logprobs": entries})],
            model_extra={}, model_dump=lambda: {})
        row = s.score(llm, self.tok, "M1", job)
        transport.completions.create.assert_called_once_with(
            model=config.models()["M1"]["hf_id"], prompt=ids, max_tokens=1,
            temperature=0.0, extra_body={"prompt_logprobs": 0})
        self.assertEqual(row["token_ids"], [ids[i] for i in kept])
        self.assertEqual(row["logprobs"], [-float(i) for i in kept])
        self.assertEqual(list(self.path.parent.iterdir()), [])

    def test_fake_interrupt_torn_tail_resume_and_replay(self):
        batch = work()[:12]
        with self.assertRaises(KeyboardInterrupt):
            s.run(FakePromptClient(interrupt=5), self.tok, "M5", batch, self.path)
        prefix = self.path.read_bytes()
        self.assertEqual(len(prefix.splitlines()), 5)
        with self.path.open("ab") as stream:
            stream.write(b'{"uid":"torn')
        client = FakePromptClient()
        self.assertEqual(s.run(client, self.tok, "M5", batch, self.path), 7)
        complete = self.path.read_bytes()
        self.assertTrue(complete.startswith(prefix))
        self.assertEqual(len(complete.splitlines()), 12)
        self.assertEqual(s.run(client, self.tok, "M5", batch, self.path), 0)
        self.assertEqual(len(client.prompts), 7)
        self.assertEqual(self.path.read_bytes(), complete)

    def test_fake_committed_corruption_or_wrong_identity_stops(self):
        batch = work()[:2]
        first = s.score(FakePromptClient(), self.tok, "M5", batch[0])
        for edits in (dict(note_sha256="broken"), dict(reader="M6"), dict(token_ids=[]),
                      dict(logprobs=[None]), dict(logprobs=[float("nan")]*len(first["token_ids"]))):
            line = (json.dumps(dict(first, **edits))+"\n").encode()
            self.path.write_bytes(line)
            with self.assertRaises(ValueError):
                s.run(FakePromptClient(), self.tok, "M5", batch, self.path)
            self.assertEqual(self.path.read_bytes(), line)
        for raw in (b"bad\n", (json.dumps(first)+"\n").encode()*2):
            self.path.write_bytes(raw)
            with self.assertRaises(ValueError):
                s.run(FakePromptClient(), self.tok, "M5", batch, self.path)
            self.assertEqual(self.path.read_bytes(), raw)

    def test_fake_missing_prompt_values_rejected(self):
        fake = FakePromptClient()
        for response in ([], [None], None, float("nan"), float("inf")):
            fake.prompt_logprobs = lambda mid, ids: (response if isinstance(response, list)
                                                     else [response]*len(ids))
            with self.assertRaises(ValueError):
                s.score(fake, self.tok, "M1", work()[1])
        with self.assertRaises(ValueError):
            s.inside([(0, 4), (4, 7)], 3, 6)

    def test_fake_gate_thresholds(self):
        self.assertTrue(e12_gate([(0, 0.009)]*5)["passed"])
        self.assertFalse(e12_gate([(0, 0.01)]*5)["passed"])
        self.assertFalse(e12_gate([(0, 0.02), (0.02, 0)]*2 + [(0, 0)])["passed"])

    def test_fake_question_ids_and_rounding(self):
        row = dict(uid="FAKE", writer="FAKE", arm="FAKE", token_ids=[1], logprobs=[-1.0])
        result = question_gate([(row, row)] * 20)
        self.assertTrue(result["passed"])
        self.assertEqual((result["matching_ids"], result["exact"]), (20, 20))
        self.assertEqual(result["max_abs_logprob_difference"], 0)
        changed = dict(row, logprobs=[-1.00000001])
        result = question_gate([(row, row)]*19 + [(row, changed)])
        self.assertTrue(result["passed"])
        self.assertEqual((result["matching_ids"], result["exact"]), (20, 19))
        self.assertAlmostEqual(result["mean_absolute_difference"], 1e-8/20, places=15)
        self.assertAlmostEqual(result["max_abs_logprob_difference"], 1e-8, places=15)
        for changed in (dict(row, token_ids=[2]), dict(row, token_ids=[1, 2], logprobs=[-1., -1.])):
            result = question_gate([(row, row)]*19 + [(row, changed)])
            self.assertFalse(result["passed"])
            self.assertEqual(result["matching_ids"], 19)
            self.assertIsNone(result["max_abs_logprob_difference"])

    def test_fake_question_strict_cutoff_and_length_weighting(self):
        one = dict(uid="FAKE", writer="FAKE", arm="FAKE", token_ids=[1], logprobs=[0.])
        edge = dict(one, logprobs=[-0.01])
        self.assertFalse(question_gate([(one, edge)]*20)["passed"])
        self.assertTrue(question_gate([(one, dict(one, logprobs=[-0.0099]))]*20)["passed"])
        # Opposite signs on separate notes must not cancel.
        changed = dict(one, logprobs=[-0.02])
        self.assertFalse(question_gate([(one, changed), (changed, one)]*10)["passed"])
        # A long note still has weight 1/20. A large single token gap is diagnostic.
        many = dict(one, token_ids=[1]*100, logprobs=[-1.]*100)
        altered = dict(many, logprobs=[-0.5, -1.5] + [-1.125]*98)
        result = question_gate([(one, one)]*19 + [(many, altered)])
        self.assertTrue(result["passed"])
        self.assertAlmostEqual(result["mean_absolute_difference"], 98*0.125/100/20)
        self.assertEqual(result["max_abs_logprob_difference"], 0.5)
        # Mean first, absolute value second for a single note.
        balanced = dict(many, logprobs=[-0.5, -1.5]*50)
        result = question_gate([(many, balanced)]*20)
        self.assertTrue(result["passed"])
        self.assertEqual((result["exact"], result["mean_absolute_difference"]), (0, 0.0))

    def test_fake_question_rejects_incomplete_or_invalid_pairs(self):
        row = dict(uid="FAKE", writer="FAKE", arm="FAKE", token_ids=[1], logprobs=[-1.0])
        for size in (19, 21):
            with self.assertRaises(ValueError):
                question_gate([(row, row)] * size)
        for bad in ([], [None], [float("nan")], [float("inf")], [-1, -2]):
            with self.assertRaises(ValueError):
                question_gate([(row, dict(row, logprobs=bad))]*20)


if __name__ == "__main__":
    unittest.main()
