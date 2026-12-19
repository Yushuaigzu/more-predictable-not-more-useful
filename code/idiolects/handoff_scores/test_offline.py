"""Token boundaries, frozen schedule, validation and interrupted-write recovery."""
import gc
import json
from pathlib import Path
import tempfile
import unittest

from idiolects import tokenization
from graph_notes import scorer as a1
from graph_notes.snapshot_audit import SnapshotAudit
from graph_notes.test_offline import FakePromptClient
from scoring_common import REPORTS, ROOT
from .encoding import encode, generation_prompt
from .materials import COUNTS, Job, jobs, inventory
from .scorer import run, score, verify_row


def example(ctx, parts):
    return Job("musique","test-item","M1",ctx,*parts)


class FakeTokenizer:
    """Character spans including deliberate merges for the two boundary checks."""
    def apply_chat_template(self,messages,tokenize=True,add_generation_prompt=False,**_):
        self.messages = messages
        body = messages[0]["content"].strip()
        text = "<user>"+body+"</user>"+("<assistant>" if add_generation_prompt else "")
        return self.encode(text,add_special_tokens=False) if tokenize else text

    def encode(self,text,add_special_tokens=False):
        assert not add_special_tokens
        return list(map(ord,text))

    def __call__(self,text,**kwargs):
        offsets = []
        i = 0
        while i < len(text):
            last = i+2 if text[i:i+2] in ("ab","yz") else i+1
            offsets.append((i,last))
            i=last
        return dict(input_ids=[ord(text[i]) for i,j in offsets],offset_mapping=offsets)


class Construction(unittest.TestCase):
    def test_control_selection(self):
        plan = jobs()
        self.assertEqual(inventory(plan), json.loads((REPORTS / "A2_schedule.json").read_bytes()))
        self.assertEqual({k:len(v) for k,v in plan.items()},COUNTS)
        for ctx in plan:
            self.assertEqual({j.task for j in plan[ctx][:500]}, {"musique","alfworld","longmemeval"})
        self.assertEqual([j.key()[:3] for j in plan["H1"]],[j.key()[:3] for j in plan["H2"]])
        for j in plan["R"]:
            if j.task=="longmemeval":
                self.assertIn("\n\nCurrent date: ",j.after)
            elif j.task=="alfworld":
                self.assertTrue(j.after.endswith("Continue the task."))
                self.assertIn("\n\nCurrent observation: ",j.after)
            else:
                self.assertTrue(j.after.endswith("Continue the task."))
        for j in plan["H2"]:
            self.assertTrue(j.before.endswith("words [c3_v4]."))
            self.assertEqual(j.before,j.prompt())

    def test_user_boundary_and_trim(self):
        tok = FakeTokenizer()
        # R merges the left 'ab' and right 'yz'. H1 merges only at the left.
        for ctx,tail,expected in (("R","z tail\n"," → α "),("H1",""," → α y")):
            j = example(ctx,("prefix a","b → α y",tail))
            ids,ix = encode(tok,"M1",j)
            self.assertEqual([ids[k] for k in ix],list(map(ord,expected)))
            self.assertEqual(tok.messages,j.messages())
            row=score(FakePromptClient(),tok,"M1",j)
            self.assertEqual(row["prompt_tokens"],len(ids))
            self.assertEqual(row["logprobs"],[-float(k) for k in ix])
            verify_row(row,j,tok,"M1")
        with self.assertRaises(ValueError):
            encode(tok,"M1",example("R",("a","by","z")))

    def test_h2_separate_assistant_body(self):
        tok=FakeTokenizer()
        j=example("H2",("prefix a","b → α y",""))
        ids,ix=encode(tok,"M1",j)
        self.assertEqual(ids[:ix[0]],list(map(ord,"<user>prefix a</user><assistant>")))
        self.assertEqual(ids[ix[0]:],list(map(ord,j.note)))
        with self.assertRaises(ValueError):
            encode(tok,"M1",example("H2",("a","b","tail")))

    def test_overlength_precedes_request(self):
        client = FakePromptClient()
        with self.assertRaisesRegex(ValueError,"32768"):
            score(client,FakeTokenizer(),"M1",example("H2",("x"*32768,"note","")))
        self.assertEqual(client.prompts,[])

    def test_resumption(self):
        data = {c:[example(c,("hi a","b test "+str(i),"")) for i in range(2)] for c in COUNTS}
        tok = FakeTokenizer()
        with tempfile.TemporaryDirectory(dir=ROOT/"work",prefix="FAKE-only-") as tmp:
            out=Path(tmp)/"unit.jsonl"
            with self.assertRaises(KeyboardInterrupt):
                run(FakePromptClient(3),tok,"M5",data,out,1)
            prefix=out.read_bytes()
            self.assertEqual(len(prefix.splitlines()),3)
            with out.open("ab") as f:
                f.write(b'{"unfinished"')
            self.assertEqual(run(FakePromptClient(),tok,"M5",data,out,1),3)
            self.assertTrue(out.read_bytes().startswith(prefix))
            self.assertEqual(run(FakePromptClient(),tok,"M5",data,out,1),0)
            lines=out.read_text().splitlines()
            lines[-1]=json.dumps(dict(json.loads(lines[-1]),prompt_tokens=1))
            out.write_text("\n".join(lines)+"\n")
            with self.assertRaises(ValueError):
                run(FakePromptClient(),tok,"M5",data,out,1)


class RealBoundaries(unittest.TestCase):
    def check_reader(self,mid):
        a1.checked_snapshot(mid)
        tok = tokenization.tokenizer(mid)
        audit = SnapshotAudit(mid)
        for ctx,parts in (("R", ("prefix he","llo P94 → H12 wor","ld end")),
                          ("R", ("test:\n","end.","\nFollow.")),
                          ("H1", ("prefix he","llo P94 → H12 wor","")),
                          ("H1", ("test:\n","end.",""))):
            job=example(ctx,parts)
            ids,ix=encode(tok,mid,job)
            ref,offsets,start,end=audit.inspect(parts)
            covered=a1.inside(offsets,start,end)
            self.assertEqual([ids[i] for i in ix],[ref[i] for i in covered])
            self.assertEqual(ids, tok.apply_chat_template(job.messages(),tokenize=True,
                add_generation_prompt=ctx=="R",**(a1.config.models()[mid].get("chat_kwargs") or {})))
        for text in ("abc."," α → é 👋", "Line\nTwo!\nEnd"):
            job=example("H2",("prefix",text,""))
            ids,ix=encode(tok,mid,job)
            prefix=tokenization.chat_tokens(mid,job.messages())
            body=tok.encode(text,add_special_tokens=False)
            self.assertEqual(ids,prefix+body)
            self.assertEqual(ix,list(range(len(prefix),len(ids))))
        for ctx in COUNTS:
            for name in ("musique","alfworld","longmemeval"):
                job=next(j for j in jobs()[ctx] if j.task==name)
                ids,ix=encode(tok,mid,job)
                if ctx=="R":
                    self.assertEqual(ids,tokenization.chat_tokens(mid,job.messages()))
                elif ctx=="H2":
                    self.assertEqual(ids[:ix[0]],tokenization.chat_tokens(mid,job.messages()))
                self.assertTrue(0 < ix[0] <= ix[-1] < len(ids))
        audit.segment.cache_clear()
        generation_prompt.cache_clear()
        tokenization._load.cache_clear()
        gc.collect()


for model in a1.MODELS:
    setattr(RealBoundaries,"test_reader_"+model,lambda self,mid=model:self.check_reader(mid))


if __name__=="__main__":
    unittest.main()
