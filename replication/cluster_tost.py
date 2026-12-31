"""Compute cluster-robust TOST for the handoffs on the probability scale."""
from pathlib import Path
import argparse,csv
import numpy as np
from scipy.stats import t
from core import analyze as a

def results(root):
    with np.load(root/'code/analysis/derived.npz') as z:
        result=[]
        for task in a.TASKS:
            i=z['tasks']==task
            x=a.delta(z['success'][i])
            g,inv=np.unique(z['groups'][i],return_inverse=True)
            # Sum centered item contributions within cluster and correct for finite G.
            residuals=np.bincount(inv,weights=x-x.mean())
            n=len(g)
            se=(residuals@residuals*n/(n-1))**.5/len(x)
            p=t.sf((.02-abs(x.mean()))/se,n-1)
            result.append([task,len(x),n,100*x.mean(),100*se,p])
    return result
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('release',type=Path)
    ap.add_argument('output',type=Path)
    args=ap.parse_args()
    values=results(args.release)
    assert {v[0]:round(v[-1],3) for v in values}=={'alfworld':.052,'musique':.206,'longmemeval':.016}
    with args.output.open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['task','items','clusters','effect_pp','cluster_se_pp','p_tost']);w.writerows(values)
    print('Cluster TOST',values)
