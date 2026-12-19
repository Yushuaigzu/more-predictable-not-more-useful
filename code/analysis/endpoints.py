"""Verify every graph score paired with A1 from the archived two-step answers."""
from sources import G,CHECK,MS,ARMS,read,np
from dialects_v2 import route_check
from collections import defaultdict

def check():
    cases=read(G/'cases.json')
    endpoints=0
    with np.load(CHECK/'test-d.npz',allow_pickle=False) as d:
        archived={arm:d[arm] for arm in ARMS}
        for j,m in enumerate(MS):
            by_graph=defaultdict(list)
            for r in read(G/f'read_{m}.json')['rows']:
                if r['condition'] in ARMS: by_graph[r['uid']].append(r)
            assert len(by_graph)==240
            for k,c in enumerate(cases):
                maps=route_check.decode(c,by_graph[c['uid']],('02','23'))
                assert len(maps)==36
                starts=sorted(dict(c['stages'][0][0]))
                for (arm,w,hide),path in maps.items():
                    assert hide=='-'
                    outcomes=[route_check.evaluate(c['stages'][0],path,s,'two_one')['endpoint'] for s in starts]
                    assert np.array_equal(outcomes,archived[arm][k,MS.index(w),j])
                    endpoints+=4
    assert endpoints==207360
    print('Verified all',endpoints,'archived graph endpoints.')
if __name__=='__main__': check()
