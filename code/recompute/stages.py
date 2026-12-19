"""核对单行命令和依赖。"""
from recompute import groups,needs
ARTIFACT={
 'parse':'locations',
 'mixed':'mixed 混合/mixed 混合/refit 混合/rfull',
 'legacy_order':'order_replay','authors':'char bert_counts E1',
 'graphs':'graphs','history':'audit E2 E3 E9 E10 transfer section1 panel writing',
 'lengths':'order_length lme_length section2 normalizations',
 'diags':'section3 section4 section5 mediation',
 'more_history':'source16 historical source41 distance memory',
 'cells_local':'style errors cellstats',
 'environment':'env games','paper':'analysis paper_checks','extra_data':'additional',
 'interventions':'interventions','calibration':'calibration','cross':'cross','power':'power',
 'more_graphs':'more_graphs','extras':'extras','sample':'sample','scope':'scope 历史分层','repeat':'repeat',
 'boundaries':'boundaries','integrity':'integrity',
 'nine':'九项','caches':'caches','review_run':'review_run','bindings':'bindings 原环境核验'}
assert set(groups)==set(ARTIFACT)
PRODUCER={item:k for k,v in ARTIFACT.items() for item in v.split()}
def producer(q):
    fp=q['evidence'].split('::')[0].removesuffix('.json')
    return PRODUCER[fp if fp.startswith('混合/') else fp.split('/')[0]]
def closure(group):
    starts=set(group.split())
    assert starts<=set(groups),starts-set(groups)
    while True:
        old=starts.copy()
        for k in old:starts.update(needs.get(k,[]))
        if old==starts:return starts
def missing(items):
    return [(q['uid'],q['group'],producer(q)) for q in items if producer(q) not in closure(q['group'])]
if __name__=='__main__':
    from makebook import *
    items,_=gather()
    wrong=missing(items)
    print('检查命令',len(wrong),Counter((b,c) for a,b,c in wrong))
    print('具体',wrong[:16])

