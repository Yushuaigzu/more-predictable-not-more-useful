"""Refit the original logistic mixed models. Anonymous row IDs stay in a temporary directory."""
import csv, os, subprocess, tempfile
import numpy as np
from sources import OUT,SUP, TASKS

def panels(d):
    yi=d['success']
    lm=d['tasks']=='longmemeval'
    for rule in ('J1','J2','both'):
        y=yi.copy()
        if rule=='J2': y[lm]=d['glm']
        if rule=='both': y[lm]*=d['glm']
        yield rule,y

def run(d):
    with tempfile.TemporaryDirectory() as folder:
        jobs=[]
        for rule,y in panels(d):
            path=folder+'/'+rule+'.csv'
            with open(path,'w',newline='') as f:
                w=csv.writer(f)
                w.writerow(['task','item','writer','reader','success'])
                for i,t in enumerate(d['tasks']):
                    for j,k in np.ndindex(6,6): w.writerow([t,i+1,j+1,k+1,int(y[i,j,k])])
            jobs.append((rule,subprocess.Popen([os.environ.get('IDIOLECTS_RSCRIPT','Rscript'),'--vanilla',str(SUP/'idiolects/manuscript/mixed.R'),
                            path,str(OUT/f'mixed_{rule}.csv')])))
        for rule,p in jobs:
            if p.wait()!=0: raise RuntimeError('Mixed model failed '+rule)
            print(rule,(OUT/f'mixed_{rule}.csv').read_text(),flush=True)
if __name__=='__main__':
    with np.load(OUT/'derived.npz', allow_pickle=False) as d: run(d)
