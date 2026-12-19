"""Record every completed short repeat test including failures before any study blocks."""
import argparse

from . import worker as w, design as d, phase_b as b
from .audit import require


def summarize(folder):
    proto=w.load(folder/"lock.json")["protocol"]
    records=[]
    blocked=0
    for path in sorted((folder/"checks").glob("*.json")):
        rec=w.load(path)
        stage=rec["stage"]
        mid=rec["model"]
        name=stage+"_"+mid
        stamp=rec["started_ns"]
        require(rec["protocol"]==proto and mid in d.MODELS and stage in ("write","read") and
                path.name==f"{name}_{stamp}.json" and rec["prompts"]==b.repeat() and
                len(rec["a"])==len(rec["b"])==50,"Malformed preflight")
        pairs=[(x,y) for x,y in zip(rec["a"],rec["b"]) if x!=y]
        mismatches=sum(d.parse(x)!=d.parse(y) for x,y in pairs)
        different_leading=sum(x.strip()[:1]!=y.strip()[:1] for x,y in pairs)
        require(rec["matches"]==50-len(pairs),"Incorrect raw agreement")
        if stage=="read":
            require(all(x in list("ABCD") for x in rec["a"]+rec["b"]),"Invalid read repeat")
        meta=folder/f"{name}.json"
        complete=(folder/f"{name}.done.json").exists()
        used=None
        if complete and (folder/"receipt.json").is_file():
            hashes=w.load(meta)["blocks"]
            total=0
            for chunk,digest in hashes.items():
                source=folder/"blocks"/name/chunk
                require(w.file_hash(source)==digest,"Changed block")
                total+=int(w.load(source)["started_ns"]==stamp)
            used=total
        elif rec["matches"]<49:
            used=sum(w.load(path)["started_ns"]==stamp for path in (folder/"blocks"/name).glob("*.json"))
        if rec["matches"]<49:
            require(used==0,"A rejected deployment provided experiment data")
            blocked+=1
        records.append(dict(stage=stage,model=mid,started_ns=stamp,revision=rec["revision"],
                            execution_id=rec["execution_id"],workers=rec["workers"],matches=rec["matches"],
                            different_leading=different_leading,parser_disagreement=mismatches,
                            blocks=used,accepted=rec["matches"]>=49,source=path.name,sha256=w.file_hash(path)))
    return dict(protocol=proto,rejected=blocked,attempts=records)


def run(split):
    folder=w.OUT/split
    result=summarize(folder)
    w.save(folder/"preflights.json",result)
    print(split,"short tests",len(result["attempts"]),"rejected",result["rejected"])
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("split")
    run(p.parse_args().split)
