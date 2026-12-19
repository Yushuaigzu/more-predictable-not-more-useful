"""Vector figures for the paper. Run with a local Python containing reportlab.
Only verified, completed results are shown. Rendered charts are not experiment inputs.
"""
import argparse
import hashlib
import json
from pathlib import Path
import os

from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor,Color
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

from idiolects import config

OUT=config.RESULTS/"dialects_v2"
INK="#172D3C"
TEXT="#334F5E"
MUTED="#4F6771"
GRID="#DCE4E6"
RULE="#91A5AB"
TEAL="#006E67"
ORANGE="#AD4A22"
BLUE="#345899"
PALE="#E6F4F1"
MODELS=tuple("M"+str(i) for i in range(1,7))


def fonts(directory):
    for name,suffix in [("Book",""),("Bold","-Bold"),("Code","Mono")]:
        pdfmetrics.registerFont(TTFont(name,str(directory/("DejaVuSans"+suffix+".ttf"))))


def read(path):
    return json.loads(path.read_text())


def verified(folder):
    receipt=read(folder/"receipt.json")
    proof=read(folder/"independent.json")
    score=folder/"score.json"
    if not proof["verified"] or proof["score_sha256"]!=receipt["score"] or receipt["score"]!=hashlib.sha256(score.read_bytes()).hexdigest():
        raise ValueError("Unverified score "+folder.name)
    return read(score)


class Plot:
    width=792

    def __init__(self,folder,name,h,title,tag):
        folder.mkdir(exist_ok=True,parents=True)
        self.path=folder/(name+".pdf")
        self.temp=folder/(name+".pdf.tmp")
        self.h=h
        self.c=canvas.Canvas(str(self.temp),pagesize=(self.width,h),invariant=1,pageCompression=1)
        self.c.setTitle(title)
        self.c.setAuthor("ACL02")
        self.txt(22,27,title,19,INK,"Bold")
        self.txt(770,26,tag,12,TEAL,"Bold","right")
        self.line(22,41,770,41,RULE,1)

    def txt(self,x,y,text,size=13,color=INK,font="Book",anchor="left"):
        text=str(text)
        w=pdfmetrics.stringWidth(text,font,size)
        left=x-{"left":0,"right":w,"center":w/2}[anchor]
        if left<1 or left+w>=self.width or y-size<0 or y+size*.25>self.h:
            raise ValueError(f"Label outside figure: {text}")
        self.c.setFillColor(HexColor(color) if isinstance(color,str) else color)
        self.c.setFont(font,size)
        self.c.drawString(left,self.h-y,text)

    def box(self,x,y,w,h,c):
        self.c.setFillColor(HexColor(c) if isinstance(c,str) else c)
        self.c.rect(x,self.h-y-h,w,h,fill=1,stroke=0)

    def line(self,x1,y1,x2,y2,c=GRID,t=1):
        self.c.setStrokeColor(HexColor(c))
        self.c.setLineWidth(t)
        self.c.line(x1,self.h-y1,x2,self.h-y2)

    def point(self,x,y,color=TEAL,diamond=False,size=4.2):
        self.c.setFillColor(HexColor(color))
        if diamond:
            path=self.c.beginPath()
            path.moveTo(x,self.h-y-size*1.25)
            path.lineTo(x+size*1.25,self.h-y)
            path.lineTo(x,self.h-y+size*1.25)
            path.lineTo(x-size*1.25,self.h-y)
            path.close()
            self.c.drawPath(path,fill=1,stroke=0)
        else:self.c.circle(x,self.h-y,size,fill=1,stroke=0)

    def axis(self,x0,x1,y0,y1,limits,ticks,ref=0,fmt=lambda v:f"{v:g}"):
        def at(z):return x0+(x1-x0)*(z-limits[0])/(limits[1]-limits[0])
        for t in ticks:
            x=at(t)
            self.line(x,y0,x,y1,GRID,.8)
            self.txt(x,y1+17,fmt(t),11.5,MUTED,anchor="center")
        self.line(at(ref),y0,at(ref),y1,RULE,1.1)
        return at

    def whisker(self,at,y,estimate,span,color=TEAL,diamond=False):
        if span:
            lo,hi=map(at,sorted(span))
            self.line(lo,y,hi,y,color,2.1)
            for x in (lo,hi):self.line(x,y-3.8,x,y+3.8,color,1.25)
        self.point(at(estimate),y,color,diamond)

    def finish(self,lines):
        y=self.h-13-17*(len(lines)-1)
        self.line(22,y-17,770,y-17,RULE,.8)
        for i,text in enumerate(lines):self.txt(22,y+17*i,text,11.7,TEXT)
        self.c.showPage()
        self.c.save()
        os.replace(self.temp,self.path)
        print(self.path.name)


def dot(p,at,y,rec,mult=100,color=TEAL,shape=False):
    ci=rec.get("ci95")
    p.whisker(at,y,rec["estimate"]*mult,[v*mult for v in ci] if ci else None,color,shape)


def history(out):
    a,b,c=[read(OUT/f"E{i}.json") for i in (1,2,3)]
    p=Plot(out,"historical-evidence",423,"Author identity, familiarity and downstream utility","E1–E3  ·  EXPLORATORY")
    for x,top,bottom in [(174,"Writer identification","Accuracy (%)"),(411,"Own-note familiarity","Lower NLL (reader SD)"),
                          (611,"Own-note utility","Success change (pp)")]:
        p.txt(x,64,top,14,INK,"Bold")
        p.txt(x,81,bottom,12,MUTED)
    p.point(178,100,TEAL)
    p.txt(188,104,"Middle 12",11.8,TEXT)
    p.point(269,100,ORANGE,True)
    p.txt(279,104,"Length + format",11.8,TEXT)
    p.txt(411,104,"Positive favors own notes",11.8,TEXT)
    p.txt(611,104,"Positive favors own notes",11.8,TEXT)
    p.box(19,287,755,44,"#F0F5F6")
    acc=p.axis(176,382,115,272,(10,62),[16.66667,30,45,60],16.66667,lambda t:"16.7" if t<17 else f"{t:g}")
    familiar=p.axis(415,573,115,325,(-.005,.33),[0,.1,.2,.3])
    utility=p.axis(619,765,115,325,(-3.4,2.4),[-3,-2,-1,0,1,2])
    for i,(task,label) in enumerate([("alfworld","ALFWorld"),("musique","MuSiQue"),
                                    ("longmemeval","LongMemEval-Oracle"),("pooled","Pooled")]):
        y=(134,189,244,308)[i]
        p.txt(22,y-2,label,12.1 if i==2 else 13.7,INK,"Bold")
        p.txt(22,y+16,f'{b[task]["n"]} instances',11.8,MUTED)
        if i<3:
            for var,dy,col,diamond in [("middle12",-9,TEAL,False),("format",10,ORANGE,True)]:
                v=a["variants"][var][task]
                dot(p,acc,y+dy,v,100,col,diamond)
                p.txt(acc(100*v["ci95"][1])+6,y+dy+4,f'{100*v["estimate"]:.1f}',11.7,TEXT)
        else:p.txt(177,y+5,"5,820 notes in E1",12.2,TEXT,"Bold")
        for at,v,mult,fmt in [(familiar,b[task]["self_nll_z"],-1,"+.3f"),(utility,c[task]["primary"],100,"+.2f")]:
            dot(p,at,y+6,v,mult,BLUE)
            p.txt(at(mult*v["estimate"]),y-5,format(mult*v["estimate"],fmt),12,INK,"Bold","center")
    p.finish(["Intervals are 95% cluster bootstraps. E1 holds out each task and matches all six writers on 970 instances.",
              "E2 and E3 use 982 instances. Familiarity is the negative of the within-reader standardized NLL contrast.",
              "The original one-sided utility tests passed in 0 of 3 tasks. The pooled estimate is descriptive."])


def tile(p,x,y,w,h,val):
    # Perceptually ordered sequential scale, with direct labels for color-independent reading.
    lower=(.950,.979,.977)
    upper=(.015,.321,.346)
    v=min(max(val,0),1)
    color=Color(*(a+(b-a)*v for a,b in zip(lower,upper)))
    p.box(x,y,w,h,color)
    color="#FFFFFF" if v>.68 else "#092530"
    p.txt(x+w/2,y+h/2+4.5,f"{100*val:.1f}",12.2,color,"Bold","center")


def notation(out):
    s=verified(OUT/"notation")
    rec=s["profiles"]["valid"]
    styles={t["template"][0]:t["native"]["by_reader"] for t in s["by_template"]
            if t["template"][1:]==["; ","chain"]}
    p=Plot(out,"notation-transfer",428,"Readers respond to notation and grouping","E4  ·  EXPLORATORY")
    p.txt(22,65,"Same paths, different connectors",14,INK,"Bold")
    p.txt(22,84,"Accuracy on compact chains (%)",12.5,MUTED)
    p.txt(424,65,"Matching the reader to the source of a style",14,INK,"Bold")
    p.txt(424,84,"Adjusted own-style interaction (percentage points)",12.5,MUTED)
    for j,m in enumerate(MODELS):
        p.txt(122+48*j,112,m,12,TEXT,"Bold","center")
    for i,link in enumerate([" ","-",":", "->","→"," -> "]):
        top=122+i*35
        p.txt(23,top+21,"X"+link+"Y",13,INK,"Code")
        for j,v in enumerate(styles[link]):tile(p,99+j*48,top,46,33,v)
    p.line(406,60,406,345,GRID,1)
    p.point(429,106,TEAL)
    p.txt(440,110,"Test worlds only",11.9,TEXT)
    p.point(563,106,ORANGE,True)
    p.txt(574,110,"Test + calibration worlds",11.9,TEXT)
    at=p.axis(570,762,131,324,(-5.4,3.4),[-5,-3,-1,0,1,3])
    for i,(k,label) in enumerate([("native","Original grouping"),("layers","Fixed layers"),("fixed","Fixed layers + length")]):
        y=164+i*64
        v=rec[k]["delta"]
        p.txt(424,y-4,label,12.2,INK,"Bold")
        p.txt(424,y+14,f"{v['estimate']*100:+.2f} pp",12.4,TEXT)
        dot(p,at,y-6,v)
        p.whisker(at,y+7,v["estimate"]*100,[100*x for x in s["resampled"]["intervals"][k]],ORANGE,True)
    p.finish(["Left, each cell averages 160 new worlds. All chains use semicolons. IDs are placeholders in these examples.",
              "Right, the full style distributions come from 130 usable notes out of 144. Length matching fixes whitespace words.",
              "Intervals are 95% paired t intervals or bootstrap intervals that also resample the 24 calibration worlds."])


def layout_controls(out):
    s=verified(OUT/"order")
    v=read(OUT/"order/independent.json")
    p=Plot(out,"order-controls",436,"Edge order and repeated node mentions","E4  ·  EXPLORATORY")
    p.txt(22,65,"Reading accuracy by notation (%)",14,INK,"Bold")
    p.txt(22,84,"Same graphs, six fixed readers",12.5,MUTED)
    labels=["Layers","Aligned","Adjacent","Compact"]
    keys=["shuffled","aligned","adjacent","compact"]
    for j,key in enumerate(keys):
        p.txt(130+74*j,109,labels[j],11.7,INK,"Bold","center")
    links=read(OUT/"order/protocol.json")["policy"]["connectors"]
    for i,k in enumerate([" ","-",":","->","→"," -> "]):
        y=119+32*i
        p.txt(22,y+20,"X"+k+"Y",13.3,INK,"Code")
        for j,key in enumerate(keys):
            v1=s["arms"][key]["by_connector"][links.index(k)]["estimate"]
            tile(p,94+j*74,y,72,30,v1)
    p.txt(22,330,"Mean",13,INK,"Bold")
    for j,k in enumerate(keys):
        p.txt(130+74*j,330,f'{100*s["arms"][k]["worlds"]["estimate"]:.1f}',13,INK,"Bold","center")
    p.line(404,60,404,345,GRID,1)
    p.txt(422,65,"Paired accuracy changes",14,INK,"Bold")
    p.txt(422,84,"Difference with 95% intervals (percentage points)",12.3,MUTED)
    keys=["adjacent_minus_shuffled","aligned_minus_shuffled","adjacent_minus_aligned","compact_minus_adjacent"]
    pairs=[s["comparisons"][key]["worlds"] for key in keys]
    lo=10*int(min(0,min(x["ci95"][0]*100 for x in pairs))//10-1)
    hi=10*int(max(0,max(x["ci95"][1]*100 for x in pairs))//10+1)
    at=p.axis(586,763,116,321,(lo,hi),list(range(lo,hi+1,20 if hi-lo>45 else 10)))
    for i,(lbl,rec) in enumerate(zip(["Adjacent − layers","Aligned − layers","Adjacent − aligned","Compact − adjacent"],pairs)):
        y=139+i*51
        p.txt(423,y-3,lbl,12.3,INK,"Bold")
        p.txt(423,y+13,f'{rec["estimate"]*100:+.2f} pp',12,TEXT)
        dot(p,at,y,rec,100,TEAL if i<3 else ORANGE,i==3)
    p.finish(["Layers, aligned layers and adjacent edges are permutations of the same 12 clauses. Compact chains omit repeated IDs.",
              f'Actual input lengths also match in {v["token_matched"]:,} of {v["comparisons"]:,} reader × world × connector sets for the first three layouts.',
              "The 160 worlds are the sampling units. The last contrast also changes syntax and length."])


def handoff(out,split):
    s=verified(OUT/split)
    formal=split.startswith("test-")
    method={"two_one":"two links then one","one_one_one":"one link at a time"}[s["method"]]
    pilot="FORMAL TEST" if formal else "PILOT ONLY"
    p=Plot(out,"matched-handoff",440,"Own-style reading and the four planned contrasts",pilot)
    p.txt(22,64,f'{s["n"]} independent worlds   /   Four starts per world   /   Reading protocol, {method}',12.6,TEXT)
    main=s["arms"]["explicit"]["effect"]
    comparisons=[main]+[s["secondary"][key] for key in ["E5","E6","E7","E8"]]
    names=[("E4","Matched facts"),("E5","Hidden − explicit"),("E6","5 − 50 words"),
           ("E7","Sequential − fresh"),("E8","Self − other label")]
    bound=max(abs(t) for a in comparisons for t in (a.get("ci95") or [a["estimate"]]))*100
    edge=max(3,int(bound//2+1)*2)
    step=max(1,edge//2)
    p.txt(22,96,"Test",12.5,INK,"Bold")
    p.txt(64,96,"Condition or difference",12.5,INK,"Bold")
    p.txt(266,96,"Own-reader effect (pp)",12.5,INK,"Bold")
    p.txt(548,96,"Estimate [95% CI]",12.5,INK,"Bold")
    p.txt(759,96,"p",12.5,INK,"Bold","right")
    p.box(20,110,752,44,PALE)
    x1,x2=264,517
    p.box(x1+(edge-2)/(2*edge)*(x2-x1),111,(x2-x1)*2/edge,42,"#C6E4DF")
    at=p.axis(x1,x2,110,322,(-edge,edge),[-edge,-step,0,step,edge])
    for i,((code,name),a) in enumerate(zip(names,comparisons)):
        y=133+42*i
        p.txt(22,y+4,code,13.5,INK,"Bold")
        p.txt(64,y+4,name,13.2,INK,"Bold" if i==0 else "Book")
        dot(p,at,y,a,100,TEAL if not i else BLUE,bool(i))
        limits=a.get("ci95")
        label=f'{a["estimate"]*100:+.2f}'
        if limits:label+=f' [{limits[0]*100:+.2f}, {limits[1]*100:+.2f}]'
        p.txt(535,y+4,label,12.2,INK,"Bold" if not i else "Book")
        val=a["holm"] if i else a["p"]
        p.txt(767,y+4,("—" if val is None else "<.001" if val<.001 else f"{val:.3f}"),12.2,INK,"Book","right")
    tost="—" if main.get("tost") is None else f'{main["tost"]:.4g}'
    p.txt(22,364,f'E4 equivalence test (±2 pp)   p = {tost}     /     Table {s["controls"]["table"]:.1%}     /     Matched facts {s["arms"]["explicit"]["acc"]:.1%}',13.1,TEAL,"Bold")
    p.finish(["The model controls writer, reader and shared family. Positive E4 estimates favor the reader’s own style.",
              "E5–E8 are changes in that interaction. Their p values are Holm-adjusted. Intervals are unadjusted and two-sided.",
              "The shaded range applies only to E4. Terminal accuracy is computed by following each reader’s reported mappings."])


def budgets(out,split):
    s=verified(OUT/split)
    hold=read(OUT/split/"diagnostics.json")["writing"]
    steps=["b50","b30","b20","b10","b5"]
    p=Plot(out,"budget-sensitivity",432,"Compression, retained identifiers and reading","E6  ·  "+("FORMAL SAMPLE" if split.startswith("test-") else "PILOT ONLY"))
    p.txt(22,65,"Notes and answers",14,INK,"Bold")
    p.txt(431,65,"Own-reader interaction",14,INK,"Bold")
    p.txt(22,83,"Share of observations (%)",12.6,MUTED)
    p.txt(431,83,"Estimate and 95% interval (pp)",12.6,MUTED)
    series=[("ID recall",TEAL),("Endpoint",BLUE),("Clipped",ORANGE)]
    for i,(label,col) in enumerate(series):
        p.point(34+118*i,110,col,i==2)
        p.txt(45+118*i,114,label,12.2,TEXT)
    xx=[66+(50-int(k[1:]))*304/45 for k in steps]
    yy=lambda t:313-168*t
    for t in (0,.25,.5,.75,1):
        p.line(57,yy(t),384,yy(t))
        p.txt(46,yy(t)+4,str(round(t*100)),12,MUTED,anchor="right")
    curve=[[],[],[]]
    for k in steps:
        q=s["budgets"][k]
        vals=[q["node_recall"],s["arms"][k]["acc"],q["cut"]]
        for i,y in enumerate(vals):curve[i].append(yy(y))
    for j,(_,col) in enumerate(series):
        for k,v in enumerate(curve[j]):
            if k:p.line(xx[k-1],curve[j][k-1],xx[k],v,col,2)
            p.point(xx[k],v,col,j==2)
    maxval=max(abs(t) for k in steps for t in (s["arms"][k]["effect"].get("ci95") or [0]))*100
    mx=max(4,2*int(maxval//2+1))
    at=p.axis(500,695,128,316,(-mx,mx),[-mx,-mx/2,0,mx/2,mx])
    for j,k in enumerate(steps):
        p.txt(xx[j],334,k[1:],12.4,INK,anchor="center")
        y=145+39*j
        a=s["arms"][k]["effect"]
        dot(p,at,y,a)
        p.txt(433,y+4,k[1:]+" w",12.4,INK)
        p.txt(765,y+4,f'{a["estimate"]*100:+.2f}',12.5,INK,"Bold","right")
    p.txt(221,354,"Whitespace-word limit",12.4,MUTED,anchor="center")
    x=s["secondary"]["E6"]
    complete=hold["unclipped_contrast"]["n"]
    p.finish([f'Five minus fifty words changes the own-reader effect by {x["estimate"]*100:+.2f} pp (Holm p = {x["holm"]:.4g}).',
              f'All six writers met both endpoint budgets without clipping in {complete} of {s["n"]} worlds. The analysis keeps all worlds.',
              "Visible identifiers are a coverage proxy. Correct relations, omitted information and formatting may all vary."])


def pair_transfer(out):
    root=OUT/"test-d"
    verified(root)
    pred=read(OUT/"pairing/transfer.json")
    check=read(OUT/"sensitivity.json")
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    if not (pred["score_sha256"]==check["score_sha256"]==sha(root/"score.json")
            and pred["prediction_sha256"]==sha(OUT/"pairing/predictor.json")
            and check["transfer_sha256"]==sha(OUT/"pairing/transfer.json")
            and pred["exploratory"] and check["posthoc"]):
        raise ValueError("Unmatched prediction and outcome records")
    p=Plot(out,"pair-transfer",530,"Can familiar writing predict a better handoff?","EXPLORATORY")
    p.txt(22,64,f'{pred["pairs"]} directed cross-family pairs   /   {pred["worlds"]} new worlds   /   Accuracy change per SD of historical familiarity (pp)',12.5,TEXT)
    p.txt(22,94,"Notes",13,INK,"Bold")
    p.txt(188,94,"Prediction slope (pp)",13,INK,"Bold")
    p.txt(406,94,"Estimate [95% CI]",13,INK,"Bold")
    p.txt(667,94,"Shipping",13,INK,"Bold","right")
    p.txt(766,94,"Meeting",13,INK,"Bold","right")
    p.box(20,170,752,34,"#F2F5F6")
    at=p.axis(186,374,104,204,(-.5,1.5),[-.5,0,.5,1,1.5])
    arms=[("Matched facts","explicit",BLUE,False),("Free, ≤50 words","b50",TEAL,True)]
    for i,(name,key,color,shape) in enumerate(arms+[("Free − matched*",None,TEXT,False)]):
        t=pred["results"][key] if key else check["slope_difference"]
        domains=t["domains"] if key else t["domains_pp"]
        a=t["estimate_pp"]
        lo,hi=t["ci95_pp"]
        y=119+34*i
        if key:
            p.point(27,y,color,shape)
        p.txt(40,y+4,name,12.3,INK,"Bold" if key else "Book")
        p.whisker(at,y,a,(lo,hi),color,shape)
        p.txt(405,y+4,f"{a:+.2f}  [{lo:+.2f}, {hi:+.2f}]",12.4,INK)
        for x,k in ((667,"shipping"),(766,"meeting")):
            p.txt(x,y+4,f"{domains[k]:+.2f}",12.4,TEXT,anchor="right")
    p.txt(22,252,"Omit one model in both roles*",14,INK,"Bold")
    p.txt(282,252,"Remaining slope (pp)",12.3,TEXT)
    p.txt(663,252,"Matched",12,INK,"Bold","right")
    p.txt(766,252,"Free",12,INK,"Bold","right")
    at=p.axis(182,557,262,431,(-1.25,3.75),[-1,0,1,2,3])
    for j,label in enumerate(MODELS):
        item=check["leave_out"][label]["slopes_pp"]
        y=276+28*j
        p.txt(23,y+4,label,12.4,INK,"Bold")
        p.txt(65,y+4,f'{item["pairs"]} pairs',12.2,TEXT)
        for k,(_,key,color,shape) in enumerate(arms):
            a=item[key]
            p.point(at(a),y+(-3.5 if k==0 else 3.5),color,shape,3.5)
            p.txt((663,766)[k],y+4,f"{a:+.2f}",12.3,INK,anchor="right")
    p.finish(["Prior familiarity was fixed before the new sample. Slopes adjust for writer and reader. Both arms use the same worlds.",
              "Intervals resample historical clusters and new worlds together. Domain columns and omission checks show point estimates.",
              "* Post hoc. The interval for the slope difference spans zero. Omission checks retain the original familiarity scale."])


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--fonts",type=Path,default=Path("/usr/share/fonts/truetype/dejavu"))
    p.add_argument("--out",type=Path,default=OUT/"figures")
    a=p.parse_args()
    fonts(a.fonts)
    history(a.out)
    if (OUT/"notation/independent.json").is_file():notation(a.out)
    if (OUT/"order/independent.json").is_file():layout_controls(a.out)
    if (OUT/"sensitivity.json").is_file():pair_transfer(a.out)
    for split in ("test-d","pilot-d"):
        if (OUT/split/"independent.json").is_file() and (OUT/split/"diagnostics.json").is_file():
            handoff(a.out,split)
            budgets(a.out,split)
            break


if __name__=="__main__":
    main()
