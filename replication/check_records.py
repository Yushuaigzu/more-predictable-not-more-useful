"""Trace referenced measurements through the published record and cited files."""
import ast
from collections import Counter
import csv
from functools import cache
import gzip
import json
from pathlib import Path
import re
import numpy as np

from check_index import ROOT, lines, rows

TAG = re.compile(r'\[来源: ((?:[^\[\]]|\[[^\[\]]*\])*)\]')
# The public archive contains a standalone NPZ and extracts of two larger audits.
RELOCATED = {
    'Supplement.zip!outcomes.npz': 'replication/core/outcomes.npz',
    '方法与定向复核.json': 'results/replication/R04_counts.json',
    '探针与受控措辞敏感性.json': 'results/replication/menu.json',
}


@cache
def obj(path):
    return json.loads((ROOT/path).read_bytes())


@cache
def table(path):
    with (ROOT/path).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.reader(f))


@cache
def array(path, field):
    with np.load(ROOT/path,allow_pickle=False) as data:
        return data[field]


@cache
def abort_cells(path):
    totals = Counter()
    errors = Counter()
    with gzip.open(ROOT/path,'rb') as f:
        for i,entry in enumerate(f,1):
            v = json.loads(entry)
            if v['task']=='alfworld':
                key = v['writer'],v['reader']
                totals[key] += 1
                errors[key] += v['error']=='parse'
    assert i==36000 and len(totals)==36
    return sum(100*errors[k] >= 2*totals[k] for k in totals)


@cache
def resolve(path, field):
    span = re.fullmatch(r'L(\d+)(?:-L(\d+))?', field)
    if span:
        a,b = int(span[1]),int(span[2] or span[1])
        if path.endswith('.gz'):
            assert (a,b)==(1,36000)
            return abort_cells(path)
        content = table(path) if path.endswith('.csv') else lines(path)
        assert 1 <= a <= b <= len(content), (path, field)
        return content[a-1] if a==b else content[a-1:b]
    if path.endswith('.npz'):
        return array(path,field)
    value = obj(path)
    for key in re.sub(r'\[(\d+)\]',r'.\1',field).split('.'):
        value = value[int(key)] if isinstance(value,list) else value[key]
    return value


def sources():
    record = lines('results/experiment_record.md')
    refs = rows('docs/index/record_sources.tsv')
    cited = {int(s['record_line']) for s in refs}
    assert len(cited)==314 and len(refs)==2399 and len({s['file'] for s in refs})==61
    index = {}
    for i in sorted(cited):
        text = record[i-1]
        for j,match in enumerate(TAG.finditer(text),1):
            original, field = match[1].split('::',1)
            path = RELOCATED.get(Path(original).name,original)
            index[i,j] = (path,field,text[:match.start()].rstrip())
    assert [(int(r['record_line']),int(r['reference'])) for r in refs] == list(index)
    for row,(path,field,_) in zip(refs,index.values()):
        assert row['file']==path and row['selector']==field, row
        resolve(path,field)
    return index


def numeric_tokens(text):
    return re.findall(r'[-+]?(?:\d*\.\d+|\d+)(?:e[-+]?\d+)?',text.replace('−','-'))


def equal_at_precision(value,text):
    # Printed cell data can only establish the number at the precision in the cited file.
    digits = len(text.partition('.')[2])
    return abs(value-float(text)) <= .5*10**(-digits)+1e-10


def csv_value(path, fields, line, pos, component):
    name = Path(path).name
    if '/cells/' in path:
        pieces = numeric_tokens(fields[2])
        if name=='T27.csv':
            component += 1   # The record uses the two endpoints, excluding the estimate.
        return pieces[component], 'printed'
    if name=='e15_version_drift_did.csv':
        if line < 913:
            columns = [3,10,13,16,17,18,28,29,30]
        else:
            columns = [3,*range(19,31)]
        return fields[columns[pos-1]],'numeric'
    if name=='e4_matrix_anova_variance.csv':
        return fields[[2,3,4,7][pos-3]],'numeric'
    if name=='e9_e10_paraphrase_gate.csv':
        return fields[[3,6,7,8,9,11,14][pos-1]],'numeric'
    if name=='kfr_hall_iw_sensitivity.csv':
        if 10 <= pos <= 12:
            return numeric_tokens(fields[6])[pos-10],'printed'
        return fields[{1:2,2:3,3:1,13:7}[pos]],'numeric'
    raise ValueError(path)


def measure(row, index, part):
    line, idx = int(row['record_line']),int(row['reference'])
    path,field,prefix = index[line,idx]
    exp,loc,n = row['id'].split('.')
    pos = int(n)
    assert loc==f'L{line}' and prefix.endswith(row['record_display']), row
    value = resolve(path,field)
    if path.endswith('.csv'):
        return csv_value(path,value,line,pos,part)
    if path.endswith('.py'):
        assert 'BUDGETS' in value
        start, = [i for i in (1260,1270,1442,1504,1532) if i <= line < i+5]
        return ast.literal_eval(value.split('=',1)[1].strip())[line-start],'numeric'
    if path.endswith('.gz'):
        return value,'derived'
    if path.endswith('.npz') or (line==1331 and pos==6):
        own,other = [array('replication/core/outcomes.npz',f'graph_{k}_label_test').astype(bool)
                     for k in ['own','other']]
        gains,losses = int((own & ~other).sum()),int((other & ~own).sum())
        if pos==4: return gains,'derived'
        if pos==5: return losses,'derived'
        return value-gains-losses,'derived'
    if path.endswith('.json') and field.startswith('L'):
        return value.split(':',1)[1].rstrip(','),'numeric'
    if isinstance(value,list):
        assert field.endswith('.confusion')
        return sum(map(sum,value)),'derived'
    if isinstance(value,dict):
        if field=='write':
            stage = {1:'ballots',2:'final'}[pos]
            return sum(x[stage]['n'] for x in value.values()),'derived'
        assert field=='parse'
        return min(y for x in value.values() for y in x.values()),'derived'
    if isinstance(value,str):
        try:
            return float(value),'numeric'
        except ValueError:
            return numeric_tokens(value)[part],'printed'
    if exp=='R11' and pos in [2,3] and field.endswith('.n'):
        return value*(36 if pos==2 else 144),'derived'
    if exp=='R15' and field=='legacy.musique.n':
        return value*6,'derived'
    if exp=='R16' and pos==2 and '.question_type_n.' in field:
        return value*36,'derived'
    if exp=='R20' and pos==3 and field.endswith('.n'):
        return value*36,'derived'
    if exp=='R22' and pos==2 and field.endswith('.clustered.n'):
        return value*30,'derived'
    if (line,pos) in {(1052,6),(1185,2)}:
        return value*6,'derived'
    if (line,pos)==(1185,4):
        return 100*value/(6*resolve(*index[1185,2][:2])),'derived'
    if line==1185 and pos in [5,7]:
        return int(field.split('.')[-1]),'derived'
    if line==1331 and pos in [7,8]:
        return value*resolve(path,field.rsplit('.',1)[0]+'.n'),'derived'
    if line==1487 and pos in [2,4]:
        return value*36,'derived'
    if 1599<=line<=1604 and pos in [1,2]:
        total = 6 if line<=1600 else 36
        return value*total*(resolve(path,'n') if pos==1 else 1),'derived'
    if exp=='R48' and pos in (3,6):
        other,metric,_ = index[line,idx+1]
        return value-resolve(other,metric),'derived'
    return value,'numeric'


def main():
    index = sources()
    counts,components = Counter(),Counter()
    for r in rows('results/measurements.tsv'):
        line,idx = int(r['record_line']),int(r['reference'])
        k = (line,*index[line,idx][:2])
        actual, kind = measure(r,index,components[k])
        assert (r['file'],r['selector'],r['check']) == (*k[1:],kind), r['id']
        components[k] += 1
        expected = float(r['value'])
        if kind=='printed':
            valid = equal_at_precision(expected*float(r['scale']),actual)
        else:
            valid = abs(float(actual)-expected) <= 1e-9
        assert valid, (r['id'],r['record_display'],expected,actual,k)
        counts[kind] += 1
    assert sum(counts.values())==2275
    print('Resolved 2,399 source references on 314 lines in 61 files.')
    print('Verified 2,275 measurements by source type',dict(counts))


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('Enable Python assertions.')
    main()
