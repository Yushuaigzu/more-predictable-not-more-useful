"""Check E18 stage ordering and D pilot quantities with the saved records only."""
from records import *
from statcheck import *
from history import fmt
from scipy.stats import chi2,norm
f=r/'E18_msq_intervention'
stem='ctrl_stem_only'
files=[base/'idiolects/scripts/run_msq_reserve_intervention.py',f/'summaries.jsonl',f/'controlled_pairs.jsonl']
with zipfile.ZipFile(v1) as archive:
    assert all(archive.read(str(i.relative_to(base)))==i.read_bytes() for i in files)
rows=list(jl(files[1]))
lookup={(x['instance_id'],x['condition']):(j,x) for j,x in enumerate(rows,1)}
g='closedbook_guess_M1'
pairs=list(jl(files[2]));assert len(pairs)==106
success=0;gs=Counter()
for p in pairs:
    i=p['instance_id'];num,rec=lookup[i,g]
    a=rec['meta']
    assert rec['text']==p['guess_text'] and a['guess_status']==p['guess_status']
    b=p['guess_status']!='abstained_or_invalid' and fmt(p['guess_text']) in [fmt(k) for k in p['gold_answer']]
    assert p['is_guess_correct']==a['is_guess_correct']==b
    success+=int(b);gs[a['guess_status']]+=1
    assert p[stem]==p['verified_stem']
    for k in [stem,'ctrl_open','ctrl_conjecture']:
        nn,note=lookup[i,k]
        assert nn>num and note['text']==p[k] and p[k].startswith(p[stem]) and len(p[k].split())<=100
        assert hashlib.sha256(p[k].encode()).hexdigest()==p[k+'_sha256']
q=dict(n=len(pairs),correct=success,guess_status=gs,last_guess=max(x for (i,k),(x,vv) in lookup.items() if k==g),
       first_control=min(x for (i,k),(x,vv) in lookup.items() if k.startswith('ctrl_')),stems_with_gold=sum(i['gold_alias_in_stem'] for i in pairs),
       verified_against_archive=[str(i.relative_to(base)) for i in files])
print(q)
pilot=np.load(here/'pilot-d.npz',allow_pickle=False)
d=delta(pilot['explicit'].mean(3));sd=d.std(ddof=1)
hi=sd*np.sqrt(23/chi2.ppf(.1,23))
m=max(160,int(np.ceil(((norm.ppf(.975)+norm.ppf(.90))*hi/.02)**2/8))*8)
trial={}
while m<=800:
    arr=(d[np.random.default_rng(13).integers(0,len(d),(2000,m))]-d.mean())*hi/sd+.02
    pw=np.mean(abs(arr.mean(1))*np.sqrt(m)/arr.std(1,ddof=1)>t.ppf(.975,m-1))
    trial[m]=pw
    if pw>=.90:break
    m+=8
po=dict(sd=sd,upper=hi,n=m,power=trial,prior=js(v/'pilot-d/score.json')['power'])
assert m==po['prior']['n'] and abs(hi-po['prior']['upper_sd'])<1e-12 and all(trial[i['n']]==i['power'] for i in po['prior']['trials'])
print(po)
save('分析时序与功效.json',dict(E18=q,Dpilot=po))
