"""把结果族映射到产生结果的代码及直接输入。路径短名在索引和对账表首部给出。"""
from book import *
HIST='S!R/E4/runs.jsonl'
NOTES='S!R/E4/summaries.jsonl'
XS='S!R/E12/xsur.jsonl'
INST='S!I/data/instances/{task}/{dev,test}.jsonl'
TEST='V/test-d/{cases,read_M*,write_M*}.json'
ORDER='V/order/{cases,read_M*}.json'
SAMPLE=('sample','i/experiments/cells.py::E1 + o/sample.py::samples','S!R/E1/source_episodes_{alfworld,musique}_S.jsonl + '+INST)
MSAMPLE=('sample','i/tasks/musique.py::MuSiQue.evaluate_episode + s/run_musique_train_expansion.py::aggregate','S!R/E1/{source_episodes_musique_S,musique_source_train/source_episodes_train_S}.jsonl + I/data/raw/musique/{*.jsonl,official_data.zip}')
LENGTH=('lengths','i/tasks/longmemeval.py::render_session + o/lengths.py::lme',INST+' + I/data/tokenizers/M*/')
AUDIT=('history','v/audit.py::audit',INST+' + '+HIST+' + '+XS)
PANEL=('history','v/stats.py::weights + o/history.py::matrices',HIST+' + S!R/E4/protocol_alfworld.json')
E1=('authors','v/legacy.py::attribution + v/stats.py::cluster_ci',NOTES)
E2=('history','v/legacy.py::familiarity + v/stats.py::ranks',XS+' + '+HIST)
E3=('history','v/legacy.py::utility + v/stats.py::cluster_ci','S!R/{E3,E4,E5,E7}/runs.jsonl')
XFER=('history','v/transfer.py::moments,slopes,run',XS+' + '+HIST)
MATRIX=('history','s/compute_paper_diagnostics.py::summarize_matrix_cube',HIST)
SPANS=('lengths','s/compute_paper_diagnostics.py::_count_scored_tokens,_xsur_matrix_metrics',XS+' + '+NOTES+' + I/data/tokenizers/M*/')
GLMM=('mixed','a/glmm.R::E4/fit','S!R/E4/{runs.jsonl,glmm_input.csv}')
PGLMM=('mixed','m/mixed.R::逐任务 glmer','P/Supplement.zip!outcomes.npz ← '+HIST)
ORDERL=('lengths','v/order_verify.py::verify_notes + o/lengths.py::lengths',ORDER+' + I/data/tokenizers/M*/')
REPLAY=('paper','P/Supplement.zip!replay.py::replay','P/Supplement.zip!{outcomes.npz,synthetic_notes.json} ← '+TEST)
MED=('diags','a/mediation.py::effects,main','S!R/E12/mediation_input.csv + '+XS+' + '+HIST)
GPR=('graphs','v/score_d.py::score + v/stats.py::describe',TEST)
GORD=('graphs','v/order.py::matrix,summarize',ORDER)
CROSS=('cross','m/analyze.py::coefficient,swaps,pair_report + o/cross.py::paperproof',TEST+' + P/Supplement.zip!outcomes.npz')
PROTO=('cross','v/stats.py::describe + o/cross.py::paperproof','docs/prereg_v1.md + docs/dialects_v2/PLAN_D.md + a/glmm.R')
def ppath(k):
    if k.startswith('legacy'):fn='legacy_results';up=HIST+' + '+XS+' + S!R/{E3,E7}/runs.jsonl'
    elif k.startswith('graph'):fn='d_results';up=TEST
    elif k.startswith('notation'):fn='notation_results';up='V/notation/{cases,read_M*,manifest}.json'
    elif k.startswith('order'):fn='order_results';up=ORDER
    elif k.startswith('transfer'):fn='transfer';up=XS+' + '+HIST
    elif k.startswith('posthoc.swaps'):fn='swaps,pair_report';up=HIST if k.split('.')[2] in TASKS else TEST
    elif k.startswith('posthoc.policy'):
        fn='policies';up='S!R/{E19_dev,E4}/runs.jsonl' if k.split('.')[2].split('_')[0] in TASKS else 'V/{pilot-d,test-d}/{read_M*,write_M*}.json'
    elif k.startswith('posthoc.exact'):fn='verified_pairs';up=TEST
    elif k.startswith('posthoc.missing'):fn='missing_edge';up=TEST
    else:fn='analyze';up='P/Supplement.zip!outcomes.npz'
    if k.startswith('transfer.graph'):up+=' + '+TEST
    return ('paper','m/analyze.py::'+fn,up)
def gpath(suffix):
    split,_,f=suffix.partition('/')
    if split.startswith('ledger'):return ('graphs','v/ledger.py::reconcile','A/acl02-v2-*/{records.zip,inventory.json}')
    if split=='sensitivity.json':return ('graphs','v/sensitivity.py::run,coverage,omissions',TEST+' + V/pairing/predictor.json')
    if split=='pilot':return ('graphs','v/design.py::style_code + o/graphs.py::pilots','V/pilot/{cases,write_M*}.json')
    if f=='preflights.json':return ('graphs','v/ledger.py::verify_preflights + o/graphs.py::checks',f'V/{split}/checks/*.json + V/{split}/blocks/*/*.json')
    if f=='recovery.json':return ('graphs','o/graphs.py::recovery','V/test-d/{attempts/read_*_recovery_*.json,blocks/read_M*/*.json,read_M*.json}')
    if f=='notation_holdout.json':return ('graphs','v/notation.py::stability',f'V/{split}/write_M*.json + V/pilot_b/write_M*.json')
    if split=='notation' and f=='profile.json':return ('graphs','v/notation.py::calibrate','V/pilot_b/{cases,write_M*}.json')
    script={'test-d':'score_d.py::score','pilot-d':'score_d.py::score','pilot_b':'score.py::aggregate',
        'pilot-c':'score.py::aggregate','notation':'notation.py::analyze','order':'order.py::summarize','bridge':'bridge.py::summarize'}[split]
    up='V/'+split+'/{cases,read_M*,write_M*}.json'
    if split in ['notation','order','bridge']:
        up={'notation':'V/notation/{cases,manifest,read_M*}.json + V/pilot_b/write_M*.json','order':ORDER,'bridge':'V/bridge/{cases,read_M*}.json + V/pilot-c/{write_M*,read_M*}.json'}[split]
    if f=='diagnostics.json':script='diagnostics.py::run'
    if f=='independent.json':
        script={'notation':'notation_verify.py::verify_all','bridge':'route_check.py::bridge','order':'order_verify.py::verify'}.get(split,
             'verify_d.py::run' if split.endswith('-d') else 'verify_results.py::run')
    return ('graphs','v/'+script,up)
def dsroute(k):
    if k.startswith('section1'):
        if 'anova_ss' in k:fn='anova_ss_decomposition'
        elif 'msq_chain' in k:fn='compute_msq_chain_clustering'
        else:fn='compute_section1'
        return ('history','s/compute_paper_diagnostics.py::'+fn,HIST)
    if k.startswith('section2'):return MED if 't23_collinearity' in k else SPANS
    if k.startswith('section3'):
        t=k.split('.')[1]
        more={'alf':'S!R/E1/source_episodes_alfworld_S.jsonl + S!R/E5/runs.jsonl','msq':'S!R/E8/errors.jsonl + S!R/{E7,E14}/summaries.jsonl','lme':INST+' + S!R/E14/summaries.jsonl'}[t]
        return ('diags','s/compute_paper_diagnostics.py::_'+t+'_forensics','S!R/{E3,E4}/runs.jsonl + S!R/E4/summaries.jsonl + S!R/E9/content.jsonl + '+more)
    if k.startswith('section4'):return ('diags','s/compute_paper_diagnostics.py::compute_section4,_did_from_arr','S!R/E15/runs.jsonl')
    if k.startswith('section5'):return ('diags','s/compute_paper_diagnostics.py::compute_section5','S!R/E9/content.jsonl + S!R/{E7,E10,E14}/summaries.jsonl')
    raise ValueError(k)
def pct(x):
    p=short(x.src); k=x.key; tail=k.split('.')[-1].split('[')[0]
    if p.startswith('D/') or p in ['V/E10.json','V/sensitivity.json','V/normalizations.json','P/mixed.json']:return 1
    if p=='P/analysis.json':
        if k.startswith('transfer.') or '.nll.' in k:return 1
        return 100 if tail in ('accuracy','ci90','ci95','common','coverage','estimate','individual','individual_tie_range','reselected','selection_frequency','self','shipping_mass','uniform','writer_dev') else 1
    if p=='V/E1.json':return 100 if tail in ('estimate','ci95') else 1
    if p=='V/E2.json':return 100 if tail=='success' else 1
    if p=='V/E3.json':return 100 if tail in ('estimate','ci95','success','mean_success','by_writer','by_reader') or '.bounds.' in k else 1
    if p=='V/E9.json':return 100 if tail in ('estimate','ci95') else 1
    if p.endswith('/diagnostics.json') and k.startswith('stability.'):return 1
    if p.endswith(('/score.json','/diagnostics.json','/independent.json','/notation_holdout.json')):
        return 100 if tail in ('acc','accuracy','accuracy_author_balanced','ci95','estimate','explicit','implicit','none','table','endpoint','previous','four_fraction','power','cut','delta','first_ok','lookup_02','lookup_23','matrix','node_recall','path','position_accuracy','raw_diagonal_minus_others','recovered','tie_rate','changed_given_valid','fixed','layers','native') else 1
    return 1

