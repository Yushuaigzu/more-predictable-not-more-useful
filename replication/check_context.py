"""Check the Appendix A compute estimate and Appendix C normalization and ranks."""
from pathlib import Path
from itertools import permutations
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads((ROOT/path).read_bytes())


def timing():
    periods = read('results/timing.json')
    info = read('data/scores/run_info.json')
    hours = {}
    # Each row pools intervals for one device. Its overlap is elapsed time counted more than once.
    for group,n in [('handoffs',1006),('graphs',26)]:
        jobs = periods[group]
        assert sum(j['jobs'] for j in jobs)==n
        assert all(0 <= j['overlap_seconds'] < j['seconds'] for j in jobs)
        hours[group] = sum(j['seconds']-j['overlap_seconds'] for j in jobs)/3600
    for name,count,total in [('A1',6,103680),('A2',18,105480),('A3',1,10688)]:
        times = periods[name]
        assert len(times)==count and sum(t['total'] for t in times)==total
        for t in times:
            assert t['samples']==500 and t['devices']==(2 if name=='A3' else 1)
            if name=='A1':
                assert t['total']==info['rows']['A1']['files'][f"A1_scores_{t['model']}.jsonl"]
            if name=='A2':
                assert t['total']==6*(982 if t['context']=='R' else 974)
        hours[name] = sum(t['seconds']*t['total']*t['devices']/t['samples'] for t in times)/3600
    assert [round(x,3) for x in hours.values()]==[440.770,22.313,1.677,14.112,.515]
    assert round(sum(hours.values()),3)==479.388
    print(f"GPU-hours from aggregate timings {sum(hours.values()):.3f}, rounded to the nearest ten {round(sum(hours.values()),-1):.0f}.")


def ranks():
    normal = read('data/results/dialects_v2/normalizations.json')
    assert normal['notes']==982*6 and normal['n']==982*36
    e2 = read('data/results/dialects_v2/E2.json')['legacy_normalizations']
    table = (ROOT/'results/generated/tab-units.tex').read_text().splitlines()
    for line,unit in zip(table,e2,strict=True):
        entry = normal['results'][unit['normalization']]
        assert abs(entry['self_z']-float(unit['dself_z']))<=1e-10 and entry['rank']['first']==1
        assert f"{-entry['self_z']:+.3f} & 1" in line
    with np.load(ROOT/'code/analysis/derived.npz',allow_pickle=False) as archive:
        n = archive['pred'][0]
    x = ((n-n.mean((0,1)))/n.std((0,1),ddof=1)).mean(0)
    for omit in [None,*range(6)]:
        keep = [i for i in range(6) if i!=omit]
        scores = np.array([x[list(p),keep].sum() for p in permutations(keep)])
        assert (scores>=scores[0]).sum()==1 and len(scores)==(720 if omit is None else 120)
    print('Matched Table 13 under three normalizations and checked all six leave-one-out ranks.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('Enable Python assertions.')
    timing()
    ranks()
