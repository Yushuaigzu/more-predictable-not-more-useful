#!/usr/bin/env python3
"""Rebuild generated LaTeX macros, table bodies and plot data.

Pass --release DIR for the extracted release and --output NEW_DIR.
Explicit numbers in the prose are outside this script.
"""
import argparse, csv, itertools, json, math, random, re
from collections import defaultdict
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

HERE = Path(__file__).resolve().parent
if not __debug__:
    raise RuntimeError("Run with assertions enabled")
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--release", type=Path, required=True, help="extracted repository containing data/, results/ and code/")
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
OUT = args.output.resolve()
if args.release:
    base = args.release.resolve()
    RES = base / "data/results"
    SENS = base / "data/acceptance/phase4b/review/sensitivity.json"
    RECORD = base / "results/experiment_record.md"
    SA = base / "code/analysis"
    HUMAN = base / "results/human_check/summary.json"







OUT.mkdir(parents=True, exist_ok=False)
load = lambda p: json.loads((RES / p).read_text(encoding="utf-8"))
A = load("paper/analysis.json"); MIX = load("paper/mixed.json")
E1 = load("dialects_v2/E1.json"); E2 = load("dialects_v2/E2.json")
E3 = load("dialects_v2/E3.json"); SCORE = load("dialects_v2/test-d/score.json")
MODELS = ["M1", "M2", "M3", "M4", "M5", "M6"]; FAM = [0, 0, 1, 1, 2, 3]
PAIRS = [(j, k) for j, k in itertools.combinations(range(6), 2) if FAM[j] != FAM[k]]
TASKS = [("alfworld", "ALFWorld"), ("musique", "MuSiQue"), ("longmemeval", "LongMemEval-O")]

def q(x, d):
    # 12 significant decimals first, so binary noise never decides a tie
    v = Decimal(f"{x:.12f}").quantize(Decimal(1).scaleb(-d), ROUND_HALF_UP)
    return f"{abs(v) if v == 0 else v:f}"
def s(x, d):                      # signed, math minus
    t = q(x, d); return f"$-${t[1:]}" if t.startswith("-") else ("+" + t if float(t) else t)
def ci(c, d, k=1): return f"[{s(c[0]*k, d)}, {s(c[1]*k, d)}]"
pc = lambda x, d=1: q(100 * x, d)
def pp(o, d=2): return s(100 * o["estimate"], d)
def ppci(o, d=2): return f"{pp(o, d)} {ci(o['ci95'], d, 100)}"
def pv(x): return "$<$.001" if x < .001 else ("1" if x >= .9995 else q(x, 3).lstrip("0"))

N = {}
def rows(name, lines): (OUT / f"{name}.tex").write_text("\n".join(x + r"\\" for x in lines) + "\n", encoding="utf-8")
def raw(name, text): (OUT / (f"{name}.dat" if text.startswith("x y") else f"{name}.tex")).write_text(text + "\n", encoding="utf-8")

# ---------------------------------------------------------------- benchmark items
items = defaultdict(lambda: [[None] * 6 for _ in range(6)])
succ = defaultdict(lambda: [[None] * 6 for _ in range(6)])
with open(RES / "E12/mediation_input.csv", newline="") as fh:
    for r in csv.DictReader(fh):
        key = (r["task"], r["instance_id"]); w, c = int(r["writer"][1]) - 1, int(r["reader"][1]) - 1
        assert items[key][w][c] is None
        items[key][w][c] = float(r["xsur"]); succ[key][w][c] = float(r["success"])
assert len(items) == 982 and all(x is not None for m in items.values() for row in m for x in row)
def cluster(key):
    t, i = key
    if t == "alfworld": return t, re.sub(r"-c\d+$", "", i)
    if t == "musique": return t, i.split("__")[1].split("_")[-1]
    return t, i
groups = defaultdict(list)
for key in items: groups[cluster(key)].append(key)
assert {t: sum(g[0] == t for g in groups) for t, _ in TASKS} == {"alfworld": 150, "musique": 229, "longmemeval": 282}
# reader scale: mean and sample SD over that reader's 5,892 notes
stat = []
for c in range(6):
    v = [items[k][w][c] for k in items for w in range(6)]; m = sum(v) / len(v)
    stat.append((m, (sum((x - m) ** 2 for x in v) / (len(v) - 1)) ** .5))
def weight(j, k):
    n = FAM.count(FAM[j]) * FAM.count(FAM[k]); return {4: 3 / 34, 2: 5 / 68, 1: 1 / 17}[n]
def swap(M):
    """M[w][r], larger is better. {pair: (gain of j from self, gain of k from self)}"""
    return {(j, k): (M[j][j] - M[k][j], M[k][k] - M[j][k]) for j, k in PAIRS}
def delta(M): return sum(weight(*p) * (a + b) / 2 for p, (a, b) in swap(M).items())
def direction(M, eps=1e-12):
    c = [0, 0, 0, 0]  # same winner, both self, both other, tie
    for a, b in swap(M).values():
        c[3 if min(abs(a), abs(b)) < eps else 0 if a * b < 0 else 1 if a > 0 else 2] += 1
    return c
def mean(keys, src, sign=1, z=False):
    M = [[0.] * 6 for _ in range(6)]
    for k in keys:
        for w in range(6):
            for c in range(6): M[w][c] += src[k][w][c]
    n = len(keys)
    return [[sign * ((M[w][c] / n - stat[c][0]) / stat[c][1] if z else M[w][c] / n) for c in range(6)] for w in range(6)]
FZ = mean(list(items), items, -1, True); SU = mean(list(items), succ)
assert abs(delta(FZ) + E2["pooled"]["self_nll_z"]["estimate"]) < 1e-9
assert abs(delta(SU) - A["legacy"]["pooled"]["effect"]["estimate"]) < 1e-9
dirs = {"nll": direction(FZ), "succ": direction(SU)}
for t, _ in TASKS:
    ks = [k for k in items if k[0] == t]
    dirs["nll_" + t] = direction(mean(ks, items, -1, True)); dirs["succ_" + t] = direction(mean(ks, succ))
    sw = A["posthoc"]["swaps"][t]
    assert dirs["succ_" + t] == [sw["same_winner"], sw["both_self"], sw["both_other"], sw["ties"]], t
# grouped bootstrap of likelihood swaps (retrospective; signs do not depend on reader scaling)
rng = random.Random(13); gl = list(groups)
gs = []
for g in gl:
    v = [0.] * 36
    for k in groups[g]:
        for w in range(6):
            for c in range(6): v[6 * w + c] += -items[k][w][c] / stat[c][1]
    gs.append((v, len(groups[g])))
boot = {p: [[], [], []] for p in PAIRS}; same = defaultdict(int); m5 = 0
for _ in range(2000):
    tot = [0.] * 36; n = 0
    for i, m in __import__("collections").Counter(rng.choices(range(len(gs)), k=len(gs))).items():
        v, cnt = gs[i]; n += m * cnt
        for x in range(36): tot[x] += m * v[x]
    M = [[tot[6 * w + c] / n for c in range(6)] for w in range(6)]
    for p, (a, b) in swap(M).items():
        for h, x in zip(boot[p], (a, b, (a + b) / 2)): h.append(x)
    same[direction(M)[0]] += 1
    cm = [[M[w][c] - 0 for c in range(6)] for w in range(6)]
    m5 += all(max(range(6), key=lambda w: cm[w][c]) == 4 for c in range(6))
def pct(v):
    v = sorted(v); f = lambda p: (lambda i: v[int(i)] + (i - int(i)) * (v[min(int(i) + 1, len(v) - 1)] - v[int(i)]))(p * (len(v) - 1))
    return f(.025), f(.975)
N["nllSameBootRange"] = f"{min(same)} to {max(same)}"
N["nllSameBootMode"] = pc(same[dirs['nll'][0]] / 2000, 0)
N["nllSameAtLeastNine"] = pc(sum(v for k, v in same.items() if k >= 9) / 2000, 1)
N["mfiveBest"] = pc(m5 / 2000, 1)
print("bootstrap same-winner counts:", dict(sorted(same.items())), "M5 best in all columns:", m5)
for k, v in dirs.items():
    c = k.replace("_", "").replace("longmemeval", "lme").replace("musique", "msq").replace("alfworld", "alf")
    N["same" + c], N["bothself" + c], N["bothother" + c], N["tie" + c] = map(str, v)

# ---------------------------------------------------------------- which writer is best for each reader (retrospective)
def top(M): return [max(range(6), key=lambda w: M[w][c]) for c in range(6)]
wf = [sum(r) / 6 for r in FZ]; ws = [sum(r) / 6 for r in SU]
def spear(a, b):
    ra, rb = ([sorted(v).index(x) for x in v] for v in (a, b)); return 1 - 6 * sum((x - y) ** 2 for x, y in zip(ra, rb)) / 210
ss = []
for g in gl:
    v = [0.] * 36
    for k in groups[g]:
        for w in range(6):
            for c in range(6): v[6 * w + c] += succ[k][w][c]
    ss.append((v, len(groups[g])))
rng = random.Random(13); allsix = defaultdict(int); colwise = [0] * 6; meanwin = 0; DR = 2000
from collections import Counter
strata = {t: [i for i, g in enumerate(gl) if g[0] == t] for t, _ in TASKS}
for _ in range(DR):
    tot = [0.] * 36
    for t in strata:
        for i, m in Counter(rng.choices(strata[t], k=len(strata[t]))).items():
            for x in range(36): tot[x] += m * ss[i][0][x]
    b = top([tot[6 * w:6 * w + 6] for w in range(6)])
    allsix[sum(x == 5 for x in b)] += 1
    for c in range(6): colwise[c] += b[c] == 5
    sm = [sum(tot[6 * w:6 * w + 6]) for w in range(6)]; meanwin += max(range(6), key=lambda w: sm[w]) == 5
assert top(FZ) == [4] * 6 and top(SU) == [5] * 6
N["gemmaAll"] = pc(allsix[6] / DR, 0); N["gemmaMean"] = pc(meanwin / DR, 1); N["gemmaMinCol"] = pc(min(colwise) / DR, 0)
N["gemmaSucc"] = pc(ws[5]); N["llamaSucc"] = pc(ws[4]); N["writerRho"] = s(spear(wf, ws), 2)
print("best success writer", top(SU), "n readers with M6 best:", dict(allsix), colwise, "M6 highest mean", meanwin)
print("writer familiarity", [round(x, 3) for x in wf], "success", [round(100 * x, 1) for x in ws], "rho", spear(wf, ws))
for t, _ in TASKS:
    ks = [k for k in items if k[0] == t]; f, u = mean(ks, items, -1, True), mean(ks, succ)
    print(t, "fam best", [x + 1 for x in top(f)], "succ best", [x + 1 for x in top(u)], "succ writer means", [round(100 * sum(r) / 6, 1) for r in u], "rho", round(spear([sum(r) for r in f], [sum(r) for r in u]), 2))
cor = json.loads(SENS.read_text(encoding="utf-8"))["pooled"]["corr"]
N["itemCorr"] = f"{s(cor[0], 3)} {ci(cor[1], 3)}"

b50 = SCORE["arms"]["b50"]; ex = SCORE["arms"]["explicit"]

# ---------------------------------------------------------------- figure 1: 720 assignments
pts = []
for p in itertools.permutations(range(6)):
    pts.append((sum(FZ[p[r]][r] for r in range(6)) / 6, 100 * sum(SU[p[r]][r] for r in range(6)) / 6))
selfp = pts[0]
assert sum(x > selfp[0] + 1e-12 for x, _ in pts) == 0
assert 1 + sum(y > selfp[1] + 1e-10 for _, y in pts) == 483 and sum(y >= selfp[1] - 1e-10 for _, y in pts) == 487
raw("fig-assign", "x y\n" + "\n".join(f"{x:.5f} {y:.5f}" for x, y in pts[1:]))
N["selfFamiliarity"] = f"{selfp[0]:.5f}"; N["selfSuccess"] = f"{selfp[1]:.5f}"
N["selfSuccessPct"] = q(selfp[1], 1); N["meanAssignPct"] = q(sum(y for _, y in pts) / 720, 1)

# ---------------------------------------------------------------- figure 2: swap planes
F50 = A["posthoc"]["swaps"]["b50"]["pairs"]
free = {p: (F50[f"M{p[0]+1}-M{p[1]+1}"]["first"]["estimate"] * 100, F50[f"M{p[0]+1}-M{p[1]+1}"]["second"]["estimate"] * 100) for p in PAIRS}
def plane(sw, name):
    a, b = [], []
    for p, (x, y) in sw.items():
        hi, lo = max(x, y), min(x, y)
        (a if lo < 0 < hi else b).append(f"{hi:.5f} {lo:.5f}")
    raw(f"fig-{name}-same", "x y\n" + "\n".join(a)); raw(f"fig-{name}-self", "x y\n" + "\n".join(b))
    return len(a), len(b)
print("planes", plane(swap(FZ), "nll"), plane(free, "free"))

# ---------------------------------------------------------------- inline numbers
L = A["legacy"]; P = L["pooled"]; G = A["graph"]
cl = P["clustered"]["nll"]
N["nllSelf"] = f"{s(cl['estimate'], 3)} {ci(cl['ci95'], 3)}"; N["nllAbs"] = q(abs(cl["estimate"]), 3)
for t, c in (("alfworld", "alf"), ("musique", "msq"), ("longmemeval", "lme")):
    N["nll" + c] = s(L[t]["clustered"]["nll"]["estimate"], 3); N["rank" + c] = str(L[t]["standardized_rank"][0])
    N["pp" + c] = ppci(L[t]["clustered"]["success"]); N["tost" + c] = pv(L[t]["effect"]["tost"])
    N["mid" + c] = pc(E1["variants"]["middle12"][t]["estimate"])
    # Predictability sign convention for prose: positive = own note more predictable (-NLL).
    N["pred" + c] = s(-L[t]["clustered"]["nll"]["estimate"], 3)
N["ownRanks"] = ", ".join(map(str, P["own_ranks"])); N["rawRank"] = str(P["raw_rank"][0])
N["ppPool"] = ppci(P["clustered"]["success"])
H = A["transfer"]["historical"]["equal_task"]
N["transF"] = f"{s(H['familiarity_to_familiarity_z']['estimate'],3)} {ci(H['familiarity_to_familiarity_z']['ci95'],3)}"
N["transS"] = f"{s(H['familiarity_to_success_pp']['estimate'],2)} {ci(H['familiarity_to_success_pp']['ci95'],2)}"
T = A["transfer"]["graph"]
for k, c in (("explicit", "Ctrl"), ("b50", "Free"), ("difference", "Diff")):
    N["slope" + c] = f"{s(T[k]['estimate_pp'],2)} {ci(T[k]['ci95_pp'],2)}"
    N["slopeMeet" + c] = s(T[k]["domains"]["meeting"], 2); N["slopeShip" + c] = s(T[k]["domains"]["shipping"], 2)
R = G["primary"]
N["main"] = pp(R); N["mainCI"] = ci(R["ci95"], 2, 100); N["mainNinety"] = ci(R["ci90"], 2, 100); N["mainP"] = pv(R["p"])
AR = G["arms"]; N["freeSelf"] = ppci(AR["b50"]["effect"])
N["accCtrl"] = pc(AR["explicit"]["accuracy"]); N["accFree"] = pc(AR["b50"]["accuracy"]); N["accFive"] = pc(AR["b5"]["accuracy"])
N["accHidden"] = pc(AR["implicit"]["accuracy"]); N["accOwn"] = pc(AR["own_label"]["accuracy"]); N["accOther"] = pc(AR["other_label"]["accuracy"])
N["accTurn"] = pc(AR["turn5"]["accuracy"]); N["accFresh"] = pc(AR["fresh5"]["accuracy"])
N["none"] = pc(G["controls"]["none"]); N["table"] = pc(G["controls"]["table"])
D = G["domains"]
for k, c in (("explicit", "Ctrl"), ("b50", "Free")):
    N["meet" + c] = ppci(D["meeting"][k]["effect"]); N["ship" + c] = ppci(D["shipping"][k]["effect"])
    N["meetPt" + c] = pp(D["meeting"][k]["effect"]); N["shipPt" + c] = pp(D["shipping"][k]["effect"])
N["freeMinusCtrl"] = ppci(G["paired_free_minus_controlled"])
N["label"] = ppci(G["secondary"]["E8"]["accuracy"])
O = A["order"]
for k, c in (("shuffled", "Shuf"), ("aligned", "Align"), ("adjacent", "Adj"), ("compact", "Comp")): N["ord" + c] = pc(O["levels"][k]["estimate"])
for k, c in (("adjacent_shuffled", "AS"), ("aligned_shuffled", "LS"), ("adjacent_aligned", "AL"), ("compact_adjacent", "CA")): N["gain" + c] = ppci(O["differences"][k], 1)
N["adapt"] = ppci(O["adaptation"]); N["ordCommon"] = pc(O["common"]["estimate"]); N["ordIndiv"] = pc(O["individual"]["estimate"])
Q = A["posthoc"]["policy"]
N["polCommon"] = pc(Q["b50"]["scores"]["common"]); N["polSelf"] = pc(Q["b50"]["scores"]["self"]); N["polGain"] = ppci(Q["b50"]["gaps"]["common_self"], 1)
m25 = F50["M2-M5"]; N["exFirst"] = pp(m25["first"], 1); N["exSecond"] = pp(m25["second"], 1); N["exSwap"] = pp(m25["swap"], 1)
MS = A["posthoc"]["missing"]["endpoint"]; N["intact"] = pc(MS["visible"]["estimate"])
X = A["posthoc"]["exact"]["exact"]; N["exactGap"] = ppci(X["gap"]); N["exactMass"] = pc(X["coverage"]); N["exactShip"] = pc(X["shipping_mass"]); N["exactObs"] = str(X["observations"]); N["exactWorlds"] = str(X["worlds"])
raw("numbers", "\n".join(rf"\defineResult{{{k}}}{{{v}}}" for k, v in N.items()))

ol = []
for y, (k, n) in zip((4, 3, 2, 1), (("shuffled", "Shuffled"), ("aligned", "Aligned"), ("adjacent", "Adjacent"), ("compact", "Compact"))):
    o = O["levels"][k]; e, (a, b) = 100 * o["estimate"], [100 * z for z in o["ci95"]]
    col = "warm" if k == "compact" else "cool"
    ol.append(rf"\draw[{col},line width=1.2pt] (axis cs:{a:.3f},{y})--(axis cs:{b:.3f},{y}); \fill[{col}] (axis cs:{e:.3f},{y}) circle[radius=2.4pt];")
    ol.append(rf"\node[anchor=east,font=\small] at (axis cs:18.5,{y}) {{{n}}}; \node[anchor=south,font=\scriptsize,yshift=2pt] at (axis cs:{e:.3f},{y}) {{{q(e,1)}}};")
raw("fig-order", "\n".join(ol))

# ---------------------------------------------------------------- table bodies
out = []
for t, name in TASKS:
    l, m = L[t], MIX[t]; b = l["baselines"]
    out.append(" & ".join([name, str(l["n"]), str(l["clusters"]), pc(sum(b["none"]) / 6), pc(l["accuracy"]), pc(sum(b["full"]) / 6),
        f"{q(m['odds_ratio'],2)} [{q(m['low'],2)}, {q(m['high'],2)}]", pv(m["holm"]), ppci(l["clustered"]["success"]), pv(l["effect"]["tost"])]))
rows("tab-benchmark", out)
out = []
def cnt(d): return " / ".join(map(str, d))
sw = lambda k: (lambda x: [x["same_winner"], x["both_self"], x["both_other"], x["ties"]])(A["posthoc"]["swaps"][k])
# two panels with their own units (prediction in reader SD, use in points)
out.append(r"\multicolumn{3}{@{}l}{\emph{Prediction}: \selfeff{} in reader SD of $-$NLL}")
out.append(" & ".join(["Handoffs, N", f"+{q(-cl['estimate'],3)}", cnt(dirs["nll"])]))
out.append(r"\midrule\multicolumn{3}{@{}l}{\emph{Use}: \selfeff{} in percentage points}")
out.append(" & ".join(["Handoffs", pp(P["clustered"]["success"]), cnt(dirs["succ"])]))
out.append(" & ".join(["Graphs, controlled", pp(AR["explicit"]["effect"]), cnt(sw("explicit"))]))
out.append(" & ".join(["Graphs, free (50)", pp(AR["b50"]["effect"]), cnt(sw("b50"))]))
rows("tab-direction", out)
DIR_ROWS = list(out)
out = []
for t, name in TASKS:
    out.append(" & ".join([name, f"+{q(-L[t]['clustered']['nll']['estimate'],3)}", cnt(dirs["nll_" + t]), pp(L[t]["clustered"]["success"]), cnt(dirs["succ_" + t])]))
rows("tab-direction-task", out)
rows("tab-free", [" & ".join([n, pc(AR[k]["accuracy"]), ppci(AR[k]["effect"], 1), pp(D["meeting"][k]["effect"], 1), pp(D["shipping"][k]["effect"], 1), str(sw(k)[0])]) for k, n in [("explicit", "Controlled"), ("b50", "Free, 50"), ("b30", "Free, 30"), ("b20", "Free, 20"), ("b10", "Free, 10"), ("b5", "Free, 5")]])
names = ["Qwen3-8B", "Qwen3-14B", "Ministral-8B", "Mistral-Nemo", "Llama-3.1-8B", "Gemma-3-12B"]
bold = lambda v, x, txt: rf"\textbf{{{txt}}}" if x == max(v) else txt
rows("tab-writers", [" & ".join([names[w], bold(wf, wf[w], s(wf[w], 2)), bold(ws, ws[w], pc(ws[w]))] + [bold(v := [sum(r) for r in mean([k for k in items if k[0] == tt], succ)], v[w], pc(v[w] / 6)) for tt, _ in TASKS]) for w in range(6)])
lab = {"E5": "Link hidden", "E6": "5 vs.\\ 50 words", "E7": "Updated vs.\\ fresh", "E8": "Own vs.\\ other label"}
rows("tab-secondary", [" & ".join([lab[k], ppci(G["secondary"][k]), pv(G["secondary"][k]["holm"]), pp(G["secondary"][k]["accuracy"])]) for k in lab])
out = []
for t, name in TASKS:
    v = E1["variants"]; out.append(" & ".join([name, str(v["middle12"][t]["n"])] + [f"{pc(v[x][t]['estimate'])} [{pc(v[x][t]['ci95'][0])}, {pc(v[x][t]['ci95'][1])}]" for x in ("full", "format", "first12", "middle12")]))
rows("tab-attribution", out)
out = []
for t, name in TASKS + [("pooled", "Pooled")]:
    l = L[t]; f = lambda r: str(r[0]) if r[0] == r[1] else f"{r[0]}--{r[1]}"
    out.append(" & ".join([name, f"{s(-l['clustered']['nll']['estimate'],3)} {ci([-l['clustered']['nll']['ci95'][1], -l['clustered']['nll']['ci95'][0]],3)}", f(l["raw_rank"]), f(l["standardized_rank"]), f(l["success_rank"]), ", ".join(map(str, l["own_ranks"]))]))
rows("tab-familiarity", out)
rows("tab-budgets", [" & ".join([name] + [ppci(L[t]["budgets"][k]) for k in ("tight", "loose", "tight_minus_medium", "loose_minus_medium")]) for t, name in TASKS + [("pooled", "Pooled")]])
H = A["transfer"]["historical"]
rows("tab-transfer", [" & ".join([name] + [f"{s(H[t][k]['estimate'],d)} {ci(H[t][k]['ci95'],d)}" for k, d in (("familiarity_to_familiarity_z", 3), ("familiarity_to_success_pp", 2), ("success_to_success_pp", 2))]) for t, name in TASKS + [("equal_task", "Equal task weight")]])
rows("tab-deletions", [" & ".join([m, s(v["own_pp"]["explicit"], 2), s(v["own_pp"]["b50"], 2), s(v["slopes_pp"]["explicit"], 2), s(v["slopes_pp"]["b50"], 2)]) for m, v in A["transfer"]["deletions"].items()])
armn = [("explicit", "Controlled"), ("b50", "Free, 50"), ("b30", "Free, 30"), ("b20", "Free, 20"), ("b10", "Free, 10"), ("b5", "Free, 5"), ("turn3", "Update 3"), ("turn5", "Update 5"), ("fresh5", "Fresh rewrite"), ("implicit", "Hidden link"), ("own_label", "``You wrote''"), ("other_label", "``Another wrote''")]
rows("tab-arms", [" & ".join([n, pc(AR[k]["accuracy"]), ppci(AR[k]["effect"]), pp(D["meeting"][k]["effect"]), pp(D["shipping"][k]["effect"])]) for k, n in armn])
out = []
zsw = swap(FZ)
for p in PAIRS:
    f = F50[f"M{p[0]+1}-M{p[1]+1}"]; a, b = zsw[p]; c = [pct(x) for x in boot[p]]
    cell = lambda e, i: f"{s(e,2)} {ci(i,2)}"
    out.append(" & ".join([f"M{p[0]+1}--M{p[1]+1}", pc(weight(*p)), cell(a, c[0]), cell(b, c[1]), s((a + b) / 2, 2), ppci(f["first"], 1), ppci(f["second"], 1), pp(f["swap"], 1)]))
rows("tab-pairs", out)
pn = [("alfworld", "ALFWorld"), ("musique", "MuSiQue"), ("longmemeval", "LongMemEval-O"), ("explicit", "Controlled"), ("b50", "Free, 50"), ("b30", "Free, 30"), ("b20", "Free, 20"), ("b10", "Free, 10"), ("b5", "Free, 5")]
out = []
for k, n in pn:
    o = Q[k]; g = o["gaps"]; r = g["common_self"]["reselected"]
    out.append(" & ".join([n, o["common_ties"][0]] + [pc(o["scores"][x]) for x in ("self", "uniform", "common", "individual")] + [ppci(g["common_self"], 1), ci(r, 1, 100)]))
rows("tab-policy", out)
def mat(name, M, k=100, d=1):
    L_ = []
    for w in range(6):
        c_ = []
        for c in range(6):
            t = q(k * M[w][c], d) if name != "nll" else s(M[w][c], 2)
            t = rf"\underline{{{t}}}" if M[w][c] == max(M[x][c] for x in range(6)) else t
            c_.append(rf"\textbf{{{t}}}" if w == c else t)
        L_.append(" & ".join([MODELS[w]] + c_))
    rows("mat-" + name, L_)
mat("nll", FZ); mat("succ", SU)
# heat-map coordinates for Figure 1 (x = reader, y = writer, v = cell mean)
raw("fig-mat-nll", "x y v\n" + "\n".join(f"{c+1} {w+1} {FZ[w][c]:.4f}" for w in range(6) for c in range(6)))
raw("fig-mat-succ", "x y v\n" + "\n".join(f"{c+1} {w+1} {100*SU[w][c]:.3f}" for w in range(6) for c in range(6)))
for t, _ in TASKS: mat(t, mean([k for k in items if k[0] == t], succ))
def armmat(o):
    for k in ("matrix", "cells", "mean", "means"):
        if k in o: return o[k]
    raise KeyError(list(o))
try: mat("explicit", armmat(ex)); mat("b50", armmat(b50))
except KeyError as e: print("arm keys:", e)
print("\n".join(f"{k}: {v}" for k, v in N.items()))

# ================================================================ tables parsed from the verified record (05)
REC = RECORD.read_text(encoding="utf-8")
REC = re.sub(r"\[来源[:：][^\]]*\]", "", re.sub(r"\]\([^)]*\)", "]", REC))
def rec(unit, *head):
    """Body rows of the table in section `unit` whose header row contains every string in `head`."""
    sec = re.search(rf"### {unit}　.*?(?=\n### |\n## )", REC, re.S).group(0).split("\n")
    hit = [i for i, l in enumerate(sec) if l.startswith("|") and all(h in l for h in head) and sec[i + 1].startswith("| ---")]
    assert len(hit) == 1, (unit, head, len(hit)); out = []
    for l in sec[hit[0] + 2:]:
        if not l.startswith("|"): break
        out.append([c.strip() for c in l.strip().strip("|").split(" | ")])
    return out
def tx(c, d=None):
    """Record cell to TeX: numbers keep the recorded precision unless d is given."""
    c = re.sub(r"\]?\.(value|estimate|or_self|ci95_low|ci95_high|p_one_sided|p_two_sided)\]?", "", c)
    c = c.replace("pp", "").replace("%", "").replace("<br>", " ").replace("区间", "")
    m = re.match(r"^\s*([+−-]?[\d.]+)\s*\[?\s*([+−-]?[\d.]+)\s*\]?\s*(?:至|,)\s*([+−-]?[\d.]+)\s*\]*\s*$", c)
    f = lambda x: (lambda y: "$-$" + y[1:] if y[0] in "−-" else y)(x if d is None else dq(x, d))
    if m: return f"{f(m[1])} [{f(m[2])}, {f(m[3])}]"
    c = c.strip().rstrip("]").strip(); return f(c) if re.match(r"^[+−-]?[\d.]+$", c) else c
def dq(x, d):
    v = Decimal(x.replace("−", "-")).quantize(Decimal(1).scaleb(-d), ROUND_HALF_UP)
    return ("+" if x[0] == "+" and v >= 0 else "") + (f"{abs(v)}" if v == 0 else f"{v}")
NM = {"ALF": "ALFWorld", "MSQ": "MuSiQue", "LME": "LongMemEval-O", "合并": "Pooled"}
R18 = {r[0]: r for r in rec("R18", "任务与提示", "非对角收益")}
R20 = {r[0]: r for r in rec("R20", "R1 匹配子集")}; R22 = {r[0]: r for r in rec("R22", "入选后自读差")}
T3 = ["ALF", "MSQ", "LME"]
lin = lambda n, cs: " & ".join([n] + cs)
rows("tab-robust", [lin("Default prompt", [tx(R18[t + " 默认"][4]) for t in T3]),
    lin("Neutral rewrite", [tx(R18[t + " P1"][4]) for t in T3]),
    lin("Written for a stranger", [tx(R18[t + " 陌生"][4]) for t in T3]),
    lin("Fixed fields", [tx(R18[t + " 固定字段"][4]) for t in T3]),
    lin("Tuned prompts", [tx(R22[t][4], 1) for t in T3]),
    lin("History from M2", [tx(R20[t][3], 1) for t in T3[:2]] + ["---"])])
rows("tab-robust-gain", [lin("Neutral rewrite", [tx(R18[t + " P1"][3]) for t in T3]),
    lin("Written for a stranger", [tx(R18[t + " 陌生"][3]) for t in T3]),
    lin("Fixed fields", [tx(R18[t + " 固定字段"][3]) for t in T3]),
    lin("Tuned prompts", [tx(R22[t][3].split("<br>", 1)[1], 1) for t in T3])])
rows("tab-family", [lin(NM[r[0]], [tx(r[1]), tx(r[3]), tx(r[4])]) for r in rec("R12", "家族差")])
rows("tab-content", [lin(NM[r[0]], [r[3]] + [x for c in r[4:6] for x in (lambda a: (tx(a[0]), q(float(a[1].replace("p = ", "")), 3).lstrip("0")))(c.split("<br>"))]) for r in rec("R16", "全员保留的实例")])
rows("tab-kfr", [lin(r[0], [x for c in r[1:] for x in c.split("／")]) for r in rec("R16", "作者", "ALF", "MSQ", "LME") if len(r) == 4])
G_ = {"ALF 早切点": "ALFWorld, early cut", "ALF 晚切点": "ALFWorld, late cut", "MSQ 三跳": "MuSiQue, 3 hops", "MSQ 四跳": "MuSiQue, 4 hops", "LME 信息提取": "LME, extraction", "LME 跨会话": "LME, multi-session", "LME 更新": "LME, updates", "LME 时间": "LME, temporal", "LME 单会话偏好": "LME, preference", "LME 拒答（另列）": "LME, abstention"}
rows("tab-groups", [lin(G_[r[0]], [r[1], r[2], tx(r[3])]) for r in rec("R14", "分组", "成功率")])
K_ = {"自读": "self", "同族": "same family", "跨族": "cross-family"}
rows("tab-errors", [lin(f"{NM[r[0].split()[0]]}, {K_[r[0].split()[1]]}", r[2:]) for r in rec("R15", "笔记缺失", "步数")])
rows("tab-upgrade", [lin(r[0].replace("合并", "pooled"), [r[1], tx(r[2]), tx(r[3]), tx(r[4]), tx(r[5])]) for r in rec("R19", "旧稿差")])
I_ = {"无笔记": "No note", "M1 自然": "M1, free", "M6 自然": "M6, free", "M1 结构化": "M1, structured", "主干": "Shared core", "主干加猜测": "Core + guess", "主干加待办": "Core + open question"}
rows("tab-intervene", [lin(I_[r[0]], [dq(r[1], 1), tx(r[2], 1), tx(r[4], 1), tx(r[5], 1)]) for r in rec("R21", "平均词数")])
V_ = {"保留分组": "Own grouping", "统一分层": "Uniform layers", "分层并定空格": "Uniform, spaced"}
nota = [r for r in rec("R38", "自读差或差之差") if r[0] in V_]
rows("tab-notation", [lin(V_[r[0]], [tx(r[1], 1), tx(r[2]), "[" + ", ".join(tx(x) for x in r[3].replace("]", "").split(" 至 ")) + "]"]) for r in nota])
rows("tab-within", [lin(NM[r[0]], [r[1].replace(",", "{,}"), tx(r[2].split("／")[0]), tx(r[3].split("／")[0])]) for r in rec("R04", "原文任务")])
rows("tab-readers", [lin(r[0], [tx(c, 1) for c in r[1:]]) for r in rec("R48", "缺边差")])

# ================================================================ remaining formal results, parsed from the record
def nums(c):
    c = re.sub(r"<br>", " ", c); c = re.sub(r"\[\d\]\]", " ", c)
    c = re.sub(r"(\.[a-z_][a-z_0-9]*)+(\[\d\])*\]?", " ", c)
    return [x.replace(",", "") for x in re.findall(r"[+−-]?\d[\d,]*(?:\.\d+)?(?:e[−-]\d+)?", c)]
def n1(x, d=None):
    y = x if d is None else dq(x, d)
    return "$-$" + y[1:] if y[0] in "−-" else y
def iv(c, d=2, k=0):
    a = nums(c)[k:k + 3]; assert len(a) == 3, c
    return f"{n1(a[0], d)} [{n1(a[1], d)}, {n1(a[2], d)}]"
def num(c, d=None, k=0): return n1(nums(c)[k], d)
def pv(x):
    v = float(x.replace("−", "-")); return "$<$.001" if v < .001 else f"{v:.3f}".lstrip("0")
def tab(name, body): rows("tab-" + name, [" & ".join(r) for r in body])
def many(c, d=1): return [n1(x, d) for x in nums(c)]
CN = {"自由 50 词": "Free, 50", "自由 30 词": "Free, 30", "自由 20 词": "Free, 20", "自由 10 词": "Free, 10", "自由 5 词": "Free, 5",
      "受控措辞": "Controlled", "MSQ 去关联": "MuSiQue, unlinked", **NM}

tab("rw-id", [[{"P1": "GLM-4-9B", "P2": "Granite-3.3-8B"}[r[0]]] + many(r[2]) + [num(r[3], 1)] for r in rec("R04", "改写者", "预测篇数")])
tab("recall", [[{"字符 LR": "$n$-grams"}.get(r[0], r[0])] + [num(c, 1) for c in r[1:]] for r in rec("R04", "分类器", "M1")])
tab("units", [[{"读者词元": "Token", "UTF 字节": "Byte", "空白词": "Word"}[r[0]], s(-float(nums(r[1])[0].replace("−", "-")), 3), r[2]] for r in rec("R06", "正文单位")])
F_ = {"句长": "Sentence length", "代词对实词比": "Pronoun ratio", "列表或标题比例": "Lists and headings", "数字": "Digits", "缩写": "Contractions", "词汇多样性": "Lexical diversity", "未定义首字母缩略词": "Undefined acronyms", "键值行比例": "Key--value lines"}
tab("style", [[F_[r[j]], iv(r[j + 1])] for j in (0, 2) for r in rec("R07", "风格特征")])
tab("distance", [[NM[r[0]], iv(r[2]), pv(r[3]), iv(r[4])] for r in rec("R07", "加入距离后的自读 OR")])
tab("mediation", [[NM[r[0]], num(r[1], 2), iv(r[2], 1), iv(r[3], 1)] for r in rec("R07", "总量 pp")])
tab("reference", [[r[0]] + [n1(x, 1) for c in r[1:] for x in nums(c)] for r in rec("R09", "读者", "ALF（无笔记／Full）")])
tab("pairing", [[NM[r[0]]] + many(r[1]) for r in rec("R10", "自读／同族异模型／跨族（%）")])
tab("variance", [[NM[r[0]], r[1].split()[0], r[2].split()[0]] + [num(c, 1) for c in r[3:]] for r in rec("R10", "最高作者均值")])
tab("length", [[r[0]] + [n1(nums(c)[0], 1) for c in r[1:4]] + [num(r[4], 1)] for r in rec("R10", "最终截断率", "作者")])
tab("probe", [[NM[r[0]], nums(r[3])[0].replace("43200", "43{,}200").replace("57600", "57{,}600"), num(r[4], 1), iv(r[5])] for r in rec("R11", "探针题次")])
S_ = {"平均 Full 高于无笔记": "Full better than no note", "两者均值不同": "Full and no note differ", "同时去掉 M5 行列": "Without M5", "仅 M1、M2、M6": "Only M1, M2, M6"}
tab("alfsub", [[S_[r[0]], r[1], iv(r[2]), pv(nums(r[3])[0])] for r in rec("R11", "ALF 子集")])
tab("readerself", [[r[0]] + [num(c, 1) for c in (r[1], r[2], r[3], r[5])] for r in rec("R14", "Full 均值（%）")])
A_ = {"按作者汇总，未搜索": "No search, by writer", "按读者汇总，未搜索": "No search, by reader", "紧档，明示答案": "States answer, tight", "中档，明示答案": "States answer, medium", "宽档，明示答案": "States answer, loose", "陌生，明示答案": "States answer, stranger", "固定字段，明示答案": "States answer, fixed fields"}
tab("answers", [[A_[r[0]]] + [num(c, 1) for c in r[2:]] for r in rec("R15", "测量", "每模型分母")])
Q_ = {"知识更新": "Knowledge update", "跨会话": "Multi-session", "单会话助手": "Single, assistant", "单会话偏好": "Single, preference", "单会话用户": "Single, user", "时间推理": "Temporal"}
tab("qtype", [[Q_[r[0]], nums(r[1])[0]] + [num(c, 1) for c in r[2:]] for r in rec("R16", "题型", "题／格")])
tab("gate", [[NM[r[0].split()[0]] + ", " + {"P1": "GLM", "P2": "Granite"}[r[0].split()[1]], r[2]] + many(r[3]) + [num(r[4], 2), n1(nums(r[5])[-1], 2)] for r in rec("R17", "任务与改写者")])
tab("version", [[r[0].replace("合并", "pooled")] + [iv(c) for c in r[2:5]] for r in rec("R19", "作者新减旧") if "拒答" not in r[0]])
C_ = {"主干加待办 减 无笔记": "Core + question $-$ no note", "主干 减 无笔记": "Core $-$ no note", "主干加猜测 减 主干加待办": "Core + guess $-$ core + question", "M1 自然 减 无笔记": "M1 free $-$ no note", "M6 自然 减 M1 自然": "M6 free $-$ M1 free", "M6 自然 减 无笔记": "M6 free $-$ no note", "主干加猜测 减 主干": "Core + guess $-$ core", "主干加待办 减 主干": "Core + question $-$ core", "M1 结构化 减 M1 自然": "M1 structured $-$ M1 free", "M1 结构化 减 无笔记": "M1 structured $-$ no note"}
tab("contrasts", [[C_[r[0]], iv(r[1], 1), pv(nums(r[2])[0])] for r in rec("R21", "材料对比")])
tab("suffix", [[{"加猜测": "Guess", "加待办": "Open question"}[r[0]]] + [iv(c, 1) for c in r[1:]] for r in rec("R21", "不搜索变化 pp")])
P_ = {"contract_v1": "Writer--reader contract", "epistemic_w": "Evidence status, writer only", "epistemic_wr": "Evidence status, both", "surgical_w": "Targeted rules, writer only", "surgical_wr": "Targeted rules, both", "focused_2slot": "Focused, two slots", "focused_prose": "Focused, prose"}
tab("prompts", [[P_[re.search(r"`(.+?)`", r[0])[1]], {"开": "1", "再": "2", "末": "3"}[r[0][0]]] + [iv(c, 1) for c in r[1:4]] + [{"通过": "yes", "未过": "no"}[r[4]]] for r in rec("R22", "轮次及候选")])
tab("paths", [[{"无笔记": "No note", "完整表格": "Full table", "受控显式": "Controlled"}[r[0]]] + [num(c, 1) for c in r[2:]] for r in rec("R28", "材料", "前两跳查对")])
tab("ctrlreader", [[r[0]] + [num(c, 1) for c in (r[1], r[2], r[3], r[5])] for r in rec("R28", "按菜单计的最高票并列率")])
tab("missing", [[{"前两跳": "First two hops", "末跳": "Last hop", "终点": "Endpoint"}[r[0]]] + [num(c, 1) for c in r[1:4]] + [iv(c, 1) for c in r[4:7]] for r in rec("R29", "部分", "受遮路径")])
len_, idn = rec("R30", "实际均词数"), rec("R30", "原文识别率")
tab("freediag", [[a[0], num(a[2], 1), num(a[3], 1), num(a[4], 1), num(a[5], 1), num(b[1], 1), num(b[2], 1), b[5]] for a, b in zip(len_, idn)])
W_ = {"首轮到第二轮": "Rounds 1--2", "第二到第三轮": "Rounds 2--3", "第三到第四轮": "Rounds 3--4", "第四到第五轮": "Rounds 4--5", "第五轮与重写": "Round 5 vs.\\ fresh"}
tab("similar", [[W_[r[0]], r[1], r[2], iv(r[3], 3)] for r in rec("R31", "阶段", "同作者")])
L_ = {"自称与他称": "Own vs.\\ other", "自称与无声明": "Own vs.\\ none", "他称与无声明": "Other vs.\\ none"}
tab("switch", [[L_[r[0]], r[3].replace(",", "{,}"), num(r[4], 1)] for r in rec("R32", "配对", "改选比例")])
tab("slopes", [[{"受控": "Controlled", "自由最长档": "Free, 50", "自由减受控（事后）": "Difference"}[r[0]], iv(r[1]), num(r[3], 2), num(r[4], 2)] for r in rec("R33", "斜率与联合区间")])
U_ = {"全部": "All", "会议": "Meetings", "物流": "Shipping", "附录 · 全员编号齐全": "All IDs present", "附录 · 全员有向边核实": "All edges verified"}
tab("subsets", [[U_[r[0]], nums(r[1])[0]] + [iv(c) for c in r[2:5]] for r in rec("R34", "图集")])
tab("verify", [[r[0]] + r[2:] for r in rec("R34", "作者", "编号齐全")])
D_ = {"ALF": "ALFWorld", "MSQ": "MuSiQue", "LME": "LongMemEval-O", **CN}
tab("alldirections", [[D_[r[0]], num(r[1])] + r[2:] for r in rec("R35", "矩阵", "同一作者占优")])
X_ = {"未筛": "All pairs", "双方通过": "Both verified", "均整链": "Both as chains", "均逐边": "Both edge by edge", "一链一逐边": "One of each"}
tab("layout", [[X_[a[0]], a[3].replace(",", "{,}"), num(a[4], 1)] + [iv(c) for c in b[1:4]] for a, b in zip(rec("R36", "保留原总权重"), rec("R36", "自由互换均值 pp"))])
tab("picks", [[CN[r[0]]] + [c.replace("]", "").replace(" 或 ", "/") for c in r[1:7]] for r in rec("R37", "并列解均值范围")])
tab("custom", [[CN[r[0]]] + [x for c in r[1:3] for x in (iv(c, 1), "[" + ", ".join(n1(v, 1) for v in nums(c)[3:5]) + "]")] for r in rec("R37", "定制减统一", "定制减自读")])
# The record rounds 930/5,760 = 16.146 points to +16.2; use the unrounded policy gain (same quantity as polGain).
_cp = OUT / "tab-custom.tex"; _ct = _cp.read_text(encoding="utf-8")
assert _ct.count("Free, 50 & +0.0 [+0.0, +0.0] & [$-$3.3, +0.0] & +16.2 [+14.4, +17.8]") == 1
_cp.write_text(_ct.replace("+16.2 [+14.4, +17.8]", N["polGain"], 1), encoding="utf-8")
N_ = {"删除同家族异模型格": "Without same-family cells", "仅全员可提取的图": "Graphs with all six notations", "以标准表格补缺": "Table format where missing", "剔除与原表同款的记法": "Without table-like notation"}
tab("notationsens", [[N_[r[0]]] + [iv(c) for c in r[1:4]] for r in rec("R38", "版本", "统一分层", "分层并定空格")])
tab("layouts", [[{"无笔记": "No note", "原表格": "Original table", "随机分层": "Shuffled", "对齐分层": "Aligned", "相邻逐边": "Adjacent", "紧凑整链": "Compact"}[r[0]], r[2].replace(",", "{,}"), iv(r[3], 1)] for r in rec("R39", "呈现", "正确回答")])
B_ = {"相邻减随机": "Adjacent $-$ shuffled", "对齐减随机": "Aligned $-$ shuffled", "相邻减对齐": "Adjacent $-$ aligned", "紧凑减相邻": "Compact $-$ adjacent"}
tab("ordertopic", [[B_[r[0]]] + [iv(c, 1) for c in r[1:4]] for r in rec("R39", "配对差 pp", "物流")])
tab("orderreader", [[r[0]] + [iv(c, 1) for c in r[1:]] for r in rec("R39", "读者", "相邻减随机")])
Y_ = {"空格": "Space", "两侧带空格的 ASCII 箭头": "Spaced ASCII arrow", "短横": "Hyphen", "紧凑 ASCII 箭头": "Unspaced ASCII arrow", "冒号": "Colon", "单字符箭头": "Unicode arrow"}
tab("orderconn", [[Y_[r[0]]] + [iv(c, 1) for c in r[1:4]] + [iv(r[4].replace("0.15624999999999997", ""), 1)] for r in rec("R39", "连接符", "相邻减随机")])
tab("connector", [[r[0], Y_[r[1].replace("]", "").strip()], "0 (same choice)" if "选择相同" in r[2] else iv(r[2])] for r in rec("R40", "选定的写法")])

# Cells whose two-decimal record value rounds differently from the unrounded result: round once, from the source JSON.
_e18 = load("E18_msq_intervention/summary.json"); _e9 = load("dialects_v2/E9.json")["E18"]
_ind = load("dialects_v2/test-d/independent.json")["reader_accuracy"]
_not = load("dialects_v2/notation/score.json"); _ord = load("dialects_v2/order/score.json")
_dia = load("diagnostics/diagnostics.json")["section3"]["lme"]["question_type_writer_success_pct"]
_im, _ic, _oc = _e18["matrix"], _e18["contrasts"], _ord["comparisons"]
_em = lambda k: _ic[k]["overall"]["pooled"]["em_pp"]
_cs = lambda k: A["posthoc"]["policy"][k]["gaps"]
def refine(table, row, col, part, x, d=1, sign=True):
    """Replace one number: 1-based column; part 0 = estimate, 1 = lower bound, 2 = upper bound."""
    p = OUT / f"tab-{table}.tex"; ls = p.read_text(encoding="utf-8").split("\n")
    hit = [i for i, l in enumerate(ls) if l.split(" & ")[0] == row]; assert len(hit) == 1, (table, row)
    c = ls[hit[0]].removesuffix(r"\\").split(" & ")
    m = list(re.finditer(r"(?:\$-\$|\+)?\d+\.\d+", c[col - 1])); m = m[part]
    c[col - 1] = c[col - 1][:m.start()] + (s if sign else q)(x, d) + c[col - 1][m.end():]
    ls[hit[0]] = " & ".join(c) + r"\\"; p.write_text("\n".join(ls), encoding="utf-8")
refine("qtype", "Single, preference", 7, 0, _dia["single-session-preference"]["M5"], sign=False)
refine("intervene", "No note", 4, 0, _im["none"]["POOLED"]["zero_search_pct"], sign=False)
refine("intervene", "No note", 5, 0, _im["none"]["POOLED"]["copied_whole_token_pct"], sign=False)
refine("intervene", "Shared core", 5, 0, _im["ctrl_stem_only"]["POOLED"]["copied_whole_token_pct"], sign=False)
refine("intervene", "Core + open question", 3, 1, _im["ctrl_open"]["POOLED"]["em_ci95_lo"], sign=False)
refine("contrasts", "M6 free $-$ M1 free", 2, 1, _em("natural_m6_vs_natural_m1")["ci95_lo"])
refine("contrasts", "Core + question $-$ core", 2, 2, 100 * _e9["ctrl_open"]["vs_stem"]["em"]["ci95"][1])
refine("contrasts", "M1 structured $-$ M1 free", 2, 1, _em("schema_m1_rescue_vs_natural")["ci95_lo"])
refine("contrasts", "M1 structured $-$ no note", 2, 0, _em("schema_m1_vs_none")["diff"])
refine("suffix", "Guess", 3, 0, 100 * _e9["ctrl_conjecture"]["vs_stem"]["zero_search"]["estimate"])
refine("suffix", "Guess", 4, 1, 100 * _e9["ctrl_conjecture"]["vs_stem"]["copy"]["ci95"][0])
refine("suffix", "Open question", 2, 2, 100 * _e9["ctrl_open"]["vs_stem"]["em"]["ci95"][1])
refine("suffix", "Open question", 4, 2, 100 * _e9["ctrl_open"]["vs_stem"]["copy"]["ci95"][1])
refine("ctrlreader", "M1", 4, 0, 100 * _ind["M1"]["explicit"], sign=False)
refine("ctrlreader", "M3", 3, 0, 100 * _ind["M3"]["table"], sign=False)
refine("missing", "First two hops", 6, 1, 100 * A["posthoc"]["missing"]["two_hop"]["visible_change"]["ci95"][0])
refine("slopes", "Controlled", 4, 0, T["explicit"]["domains"]["shipping"], 2)
refine("slopes", "Difference", 2, 2, T["difference"]["ci95_pp"][1], 2)
refine("readers", "M1", 2, 0, 100 * _ind["M1"]["explicit"], sign=False)
refine("readers", "M1", 4, 0, 100 * (_ind["M1"]["implicit"] - _ind["M1"]["explicit"]))
refine("readers", "M4", 6, 0, 100 * _ind["M4"]["own_label"], sign=False)
refine("notation", "Uniform, spaced", 2, 1, 100 * _not["profiles"]["valid"]["fixed"]["accuracy"]["ci95"][0], sign=False)
refine("layouts", "No note", 3, 1, 100 * _ord["controls"]["none"]["ci95"][0], sign=False)
refine("orderreader", "M3", 5, 1, 100 * _oc["compact_minus_adjacent"]["by_reader"][2]["ci95"][0])
refine("orderreader", "M4", 5, 1, 100 * _oc["compact_minus_adjacent"]["by_reader"][3]["ci95"][0])
refine("orderreader", "M6", 2, 1, 100 * _oc["adjacent_minus_shuffled"]["by_reader"][5]["ci95"][0])
refine("orderconn", "Space", 2, 0, 100 * _oc["adjacent_minus_shuffled"]["by_connector"][0]["estimate"])
refine("orderconn", "Colon", 4, 2, 100 * _oc["adjacent_minus_aligned"]["by_connector"][4]["ci95"][1])
refine("orderconn", "Unicode arrow", 3, 0, 100 * _oc["aligned_minus_shuffled"]["by_connector"][5]["estimate"])
refine("custom", "MuSiQue, unlinked", 5, 0, 100 * _cs("musique_disjoint")["individual_self"]["reselected"][0])
refine("custom", "Controlled", 2, 0, 100 * _cs("explicit")["individual_common"]["estimate"])
refine("custom", "Free, 20", 4, 2, 100 * _cs("b20")["individual_self"]["ci95"][1])

# ================================================================ supplementary results (A1-A4)
def _rows_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))
def _signed4(x): return s(float(x), 4)
def _sdci(r, k="pred_sd", d=4):
    return f"{s(float(r[k]), d)} [{s(float(r[k + '_lo']), d)}, {s(float(r[k + '_hi']), d)}]"
def _pp_o(r, k, d=2):
    return f"{s(float(r[k]), d)} [{s(float(r[k + '_lo']), d)}, {s(float(r[k + '_hi']), d)}]"
def _pv(x):
    v = float(x)
    return "$<$.001" if v < .001 else ("1" if v >= .9995 else f"{v:.3f}".lstrip("0"))

NS = {}
A1G = _rows_csv(SA / "A1_graphs.csv")
def a1row(arm, ctx):
    hit = [r for r in A1G if r["arm"] == arm and r["context"] == ctx]
    assert len(hit) == 1, (arm, ctx)
    return hit[0]

rN, rR = a1row("explicit", "N"), a1row("explicit", "R")
NS["a1PrimSd"] = f"{s(float(rN['primary_sd']), 4)} [{s(float(rN['primary_sd_lo']), 4)}, {s(float(rN['primary_sd_hi']), 4)}]"
NS["a1PrimNat"] = f"{s(float(rN['raw_t_nat_token']), 4)} [{s(float(rN['raw_t_nat_token_lo']), 4)}, {s(float(rN['raw_t_nat_token_hi']), 4)}]"
NS["a1PrimR"] = _sdci(rR)
NS["a1PrimRNat"] = _sdci(rR, "pred_nat_token", 4)
NS["a1PrimP"] = _pv(rN["primary_p"])
NS["a1PrimT"] = q(float(rN["primary_t"]), 3)
NS["a1NonIdN"] = _sdci(rN, "non_id_sd")
NS["a1NonIdR"] = _sdci(rR, "non_id_sd")
NS["a1Corr"] = (f"{s(float(rN['r_delta_pred_accuracy']), 3)} "
                f"[{s(float(rN['r_delta_pred_accuracy_lo']), 3)}, {s(float(rN['r_delta_pred_accuracy_hi']), 3)}]")
NS["a1PickCtrl"] = _pp_o(rN, "pick_minus_own_pp")
NS["a1PickCtrlR"] = _pp_o(rR, "pick_minus_own_pp")
NS["a1PickB10N"] = _pp_o(a1row("b10", "N"), "pick_minus_own_pp")
NS["a1PickB5N"] = _pp_o(a1row("b5", "N"), "pick_minus_own_pp")
for arm, tag in (("b50", "50"), ("b30", "30"), ("b20", "20"), ("b10", "10"), ("b5", "5")):
    NS["a1f" + tag + "N"] = _sdci(a1row(arm, "N"))
    NS["a1f" + tag + "R"] = _sdci(a1row(arm, "R"))

# A2 contexts (same 974 items after the two pre-specified exclusions)
A2C = _rows_csv(SA / "A2_contexts.csv")
def a2row(ctx, cohort="matched", task="pooled"):
    hit = [r for r in A2C if r["cohort"] == cohort and r["task"] == task and r["context"] == ctx]
    assert len(hit) == 1, (ctx, cohort, task)
    return hit[0]
A2FULLN, A2FULLR = a2row("N", "full"), a2row("R", "full")
NS["a2FullN"] = _sdci(A2FULLN, "pred_sd", 3)
NS["a2FullR"] = _sdci(A2FULLR, "pred_sd", 3)
NS["a2FullRNat"] = _sdci(A2FULLR, "pred_nat_token", 3)
for ctx in ("N", "R", "H1", "H2"):
    r = a2row(ctx)
    NS["a2" + ctx + "Sd"] = _sdci(r, "pred_sd", 3)
    NS["a2" + ctx + "Nat"] = _sdci(r, "pred_nat_token", 3)
    NS["a2" + ctx + "Pick"] = _pp_o(r, "pick_minus_own_pp")
    NS["a2" + ctx + "Same"] = r["same_winner"]
    NS["a2" + ctx + "Both"] = r["both_self"]
# Direction table: add the A2 contexts (974 matched items) after the neutral-heading row.
_extra = []
for ctx in ("R", "H1", "H2"):
    r = a2row(ctx)
    _extra.append(" & ".join(["Handoffs, " + ctx, "+" + q(float(r["pred_sd"]), 3),
                               " / ".join([r["same_winner"], r["both_self"], r["both_other"], r["ties"]])]))
rows("tab-direction", DIR_ROWS[:2] + _extra + DIR_ROWS[2:])
NS["a2Succ"] = _pp_o(a2row("R"), "success_self_pp")
NS["a2SuccFull"] = _pp_o(A2FULLR, "success_self_pp")
NS["a2BestN"] = a2row("N")["best_writer"]
NS["a2BestR"] = a2row("R")["best_writer"]
NS["a2BestH1"] = a2row("H1")["best_writer"]
NS["a2BestH2"] = a2row("H2")["best_writer"]
for ctx in ("N", "R", "H1", "H2"):
    NS["a2BestEach" + ctx] = a2row(ctx)["best_for_each_reader"].replace("|", ", ")

# A3 second judge (LongMemEval-O; rule J1 = original, J2 = GLM-4-32B-0414, both = both correct)
A3J = _rows_csv(SA / "A3_judges.csv")
def a3row(rule, scope="longmemeval"):
    hit = [r for r in A3J if r["rule"] == rule and r["scope"] == scope]
    assert len(hit) == 1, (rule, scope)
    return hit[0]
for rule, tag in (("J1", "J1"), ("J2", "J2"), ("both", "Both")):
    r = a3row(rule)
    NS["a3Succ" + tag] = f"{q(float(r['success_pct']), 2)} [{q(float(r['success_pct_lo']), 2)}, {q(float(r['success_pct_hi']), 2)}]"
    NS["a3Gemma" + tag] = _pp_o(r, "gemma_minus_llama_pp")
    NS["a3Self" + tag] = _pp_o(r, "self_pp")
    NS["a3Tost" + tag] = _pv(r["tost_p"])
    NS["a3Tost90" + tag] = f"[{s(float(r['tost90_lo']), 2)}, {s(float(r['tost90_hi']), 2)}]"
print("A3 tost columns", [tuple((k, a3row(x)[k]) for k in ("tost90_lo", "tost90_hi", "tost_p")) for x in ("J1", "J2", "both")])
rJ2pool = a3row("J2", "pooled")
NS["a3SelfPooledJ2"] = _pp_o(rJ2pool, "self_pp")
NS["a3GemmaPooledJ2"] = _pp_o(rJ2pool, "gemma_minus_llama_pp")
A3A = _rows_csv(SA / "A3_agreement.csv")
def a3a(group):
    hit = [r for r in A3A if r["group"] == group]
    assert len(hit) == 1, group
    return hit[0]
e4 = a3a("E4")
NS["a3Agree"] = f"{q(float(e4['agreement_pct']), 2)} [{q(float(e4['agreement_pct_lo']), 2)}, {q(float(e4['agreement_pct_hi']), 2)}]"
NS["a3Kappa"] = f"{q(float(e4['kappa']), 3)} [{q(float(e4['kappa_lo']), 3)}, {q(float(e4['kappa_hi']), 3)}]"
NS["a3OnlyJ2"] = e4["only_J2"]
pref = a3a("E4_type_single-session-preference")
NS["a3PrefAgree"] = f"{q(float(pref['agreement_pct']), 2)} [{q(float(pref['agreement_pct_lo']), 2)}, {q(float(pref['agreement_pct_hi']), 2)}]"
NS["a3PrefKappa"] = f"{q(float(pref['kappa']), 3)} [{q(float(pref['kappa_lo']), 3)}, {q(float(pref['kappa_hi']), 3)}]"
NS["a3PrefN"] = pref["n_questions"]

# A4 blind human check
A4 = json.loads(HUMAN.read_text(encoding="utf-8"))
def a4judge(name):
    return next(x for x in A4["judge_metrics"] if x["judge"] == name and x["writer"] == "overall")
for name, tag in (("judge1", "1"), ("judge2", "2")):
    x = a4judge(name)
    NS["a4Agree" + tag] = f"{q(x['agreement_pct'], 2)} [{q(x['agreement_lo_pct'], 2)}, {q(x['agreement_hi_pct'], 2)}]"
    NS["a4Sens" + tag] = f"{q(x['sensitivity_pct'], 2)} [{q(x['sensitivity_lo_pct'], 2)}, {q(x['sensitivity_hi_pct'], 2)}]"
    NS["a4Spec" + tag] = f"{q(x['specificity_pct'], 2)} [{q(x['specificity_lo_pct'], 2)}, {q(x['specificity_hi_pct'], 2)}]"
    NS["a4FP" + tag] = str(x["fp_rows"])
    NS["a4FN" + tag] = str(x["fn_rows"])
ia = A4["initial_agreement"]
NS["a4Kappa"] = f"{q(ia['kappa'], 4)} [{q(ia['lo'], 4)}, {q(ia['hi'], 4)}]"
NS["a4AgreeObs"] = q(100 * ia["observed"], 2)
NS["a4Disagree"] = str(ia["disagree"])
NS["a4NegRows"] = str(A4["checks"]["negative_rows"])
for w in A4["writer_success"]:
    if w["writer"].startswith("M"):
        NS["a4W" + w["writer"][1]] = f"{q(w['success_pct'], 2)} [{q(w['success_lo_pct'], 2)}, {q(w['success_hi_pct'], 2)}]"
    elif w["writer"] == "overall":
        NS["a4Overall"] = f"{q(w['success_pct'], 2)} [{q(w['success_lo_pct'], 2)}, {q(w['success_hi_pct'], 2)}]"
c4 = A4["contrast"]
NS["a4Contrast"] = f"{s(c4['estimate_pp'], 2)} [{s(c4['lo_pp'], 2)}, {s(c4['hi_pp'], 2)}]"

# bare values for running text
NS["a2FullNv"] = q(float(A2FULLN["pred_sd"]), 3)
NS["a2FullRv"] = q(float(A2FULLR["pred_sd"]), 3)
NS["a2FullRNatv"] = q(float(A2FULLR["pred_nat_token"]), 3)
NS["a2RPickv"] = s(float(a2row("R")["pick_minus_own_pp"]), 2)
NS["a2Rnatsv"] = q(float(a2row("R")["pred_nat_token"]), 3)
NS["a1PrimSdv"] = s(float(rN["primary_sd"]), 4)
NS["a1PrimRv"] = s(float(rR["pred_sd"]), 4)
NS["a1PrimNatv"] = s(float(rN["raw_t_nat_token"]), 4)
NS["a4Contrastv"] = s(c4["estimate_pp"], 2)
NS["a3GemmaJ1v"] = s(float(a3row("J1")["gemma_minus_llama_pp"]), 2)
NS["a3GemmaJ2v"] = s(float(a3row("J2")["gemma_minus_llama_pp"]), 2)
NS["a3GemmaBothv"] = s(float(a3row("both")["gemma_minus_llama_pp"]), 2)
NS["a2Succv"] = s(float(a2row("R")["success_self_pp"]), 2)
NS["a2H1Rdsv"] = q(float(a2row("R")["pred_sd"]), 3)
NS["a2H1Sdv"] = q(float(a2row("H1")["pred_sd"]), 3)
NS["a2H2Sdv"] = q(float(a2row("H2")["pred_sd"]), 3)
NS["a1f50Nv"] = q(float(a1row("b50","N")["pred_sd"]), 3)
NS["a1f50Rv"] = q(float(a1row("b50","R")["pred_sd"]), 3)
NS["a1f30Nv"] = q(float(a1row("b30","N")["pred_sd"]), 3)
NS["a1f20Nv"] = q(float(a1row("b20","N")["pred_sd"]), 3)
NS["a1f10Nv"] = q(float(a1row("b10","N")["pred_sd"]), 3)
NS["a1f5Nv"] = q(float(a1row("b5","N")["pred_sd"]), 3)
for k in ("5", "6"):
    w = next(x for x in A4["writer_success"] if x["writer"] == "M" + k)
    NS["a4W" + k + "v"] = q(w["success_pct"], 2)
NS["a4Agree1v"] = q(a4judge("judge1")["agreement_pct"], 1)
NS["a4Agree2v"] = q(a4judge("judge2")["agreement_pct"], 1)
NS["a3Kappav"] = q(float(e4["kappa"]), 3)
NS["a4Kappav"] = q(ia["kappa"], 3)
raw("numbers_supp", "\n".join(rf"\defineResult{{{k}}}{{{v}}}" for k, v in NS.items()))

# --- new table bodies (A1-A4)
lines = []
for arm, lab in (("explicit", "Controlled"), ("b50", "Free, 50"), ("b30", "Free, 30"),
                 ("b20", "Free, 20"), ("b10", "Free, 10"), ("b5", "Free, 5")):
    rn = _sdci(a1row(arm, "N")) if arm != "explicit" else NS["a1PrimSd"]
    lines.append(" & ".join([lab, rn, _sdci(a1row(arm, "R")), ppci(AR[arm]["effect"], 2)]))
rows("tab-a1", lines)

lines = []
for ctx, lab in (("N", "Neutral heading (N)"), ("R", "Reader prefix (R)"),
                 ("H1", "Known history (H1)"), ("H2", "Writing prompt (H2)")):
    r = a2row(ctx)
    assert r["all_self_first"] == r["all_self_last"] == "1", (ctx, "check assignment rank")
    lines.append(" & ".join([lab, _sdci(r, "pred_sd", 3), _sdci(r, "pred_nat_token", 3),
                             _pp_o(r, "pick_minus_own_pp"), _pp_o(r, "success_self_pp"),
                             f"{r['all_self_first']} / {math.factorial(len(MODELS))}"]))
rows("tab-a2-context", lines)

lines = []
for ctx, lab in (("N", "N"), ("R", "R"), ("H1", "H1"), ("H2", "H2")):
    r = a2row(ctx)
    lines.append(" & ".join([lab] + r["best_for_each_reader"].split("|") + [r["best_writer"], r["best_success_writer"]]))
rows("tab-a2-best", lines)

lines = []
for rule, lab in (("J1", "Original (gpt-oss-20b)"), ("J2", "Second (GLM-4-32B)"), ("both", "Both judges accept")):
    r = a3row(rule)
    lines.append(" & ".join([lab, q(float(r["success_pct"]), 2), _pp_o(r, "gemma_minus_llama_pp"),
                             _pp_o(r, "self_pp"), f"[{s(float(r['tost90_lo']), 2)}, {s(float(r['tost90_hi']), 2)}]",
                             _pv(r["tost_p"])]))
rows("tab-a3", lines)

lines = []
for name, lab in (("judge1", "Original (gpt-oss-20b)"), ("judge2", "Second (GLM-4-32B)")):
    x = a4judge(name)
    lines.append(" & ".join([lab,
        f"{q(x['agreement_pct'], 2)} [{q(x['agreement_lo_pct'], 2)}, {q(x['agreement_hi_pct'], 2)}]",
        f"{q(x['sensitivity_pct'], 2)} [{q(x['sensitivity_lo_pct'], 2)}, {q(x['sensitivity_hi_pct'], 2)}]",
        f"{q(x['specificity_pct'], 2)} [{q(x['specificity_lo_pct'], 2)}, {q(x['specificity_hi_pct'], 2)}]",
        f"{x['fp_rows']} / {x['fn_rows']}"]))
rows("tab-a4-judge", lines)

lines = []
for w in A4["writer_success"]:
    if w["writer"].startswith("M"):
        i = int(w["writer"][1]) - 1
        lines.append(" & ".join([names[i], f"{q(w['success_pct'], 2)} [{q(w['success_lo_pct'], 2)}, {q(w['success_hi_pct'], 2)}]"]))
lines.append(" & ".join(["Overall", NS["a4Overall"]]))
rows("tab-a4-writer", lines)

print("supplementary numbers and tables written:", len(NS))

