"""Validate the paper index and summaries against the portable release."""
from pathlib import Path
from functools import cache
import csv
import json
import math
import re
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def rows(name):
    with (ROOT/name).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f, delimiter='\t'))


@cache
def lines(name):
    return (ROOT/name).read_text(encoding='utf-8').splitlines()


def clean(s):
    s = (s.replace('$-$','-').replace('{,}',',').replace('$<$','<')
         .replace(r'\%','%').replace(r'\lme{}','LongMemEval-O'))
    s = re.sub(r'\\(?:textbf|underline|emph)\{([^{}]+)\}',r'\1',s)
    return s.strip().rstrip('\\')


def index():
    sources = rows('docs/index/sources.tsv')
    ids = {s['result']: s for s in sources}
    assert len(sources) == len(ids) == 80
    assert set(ids) == {f'Table {n}' for n in range(1,76)} | {f'Figure {n}' for n in range(1,6)}
    for info in sources:
        for key in ['generated','sources']:
            if info[key]:
                for path in info[key].split(' | '):
                    assert (ROOT/path).is_file(), path
    cells = rows('docs/index/cells.tsv')
    manual = rows('docs/index/manual_tables.tsv')
    assert len(cells) == 1886 and len(manual) == 28
    assert {r['table'] for r in cells+manual} == {f'Table {n}' for n in range(1,76)}
    for cell in cells + manual:
        assert cell['page'] == ids[cell['table']]['page']
    for r in manual:
        if r['table'] == 'Table 5':
            config, rev = r['evidence'].split(' · ')
            config, line = config.split(' L')
            model, family, short = r['display'].split(' | ')
            entry = lines(config)[int(line)-1]
            assert model in entry and rev in entry and rev[:8] == short
    coords = set()
    for c in cells:
        path = c['generated_file']
        assert path in ids[c['table']]['generated'].split(' | ')
        pos = (path, int(c['line']), int(c['column']))
        assert pos not in coords and pos[1] >= 1 and pos[2] >= 2, pos
        coords.add(pos)
        record = clean(lines(path)[pos[1]-1]).split(' & ')
        assert record[0] == c['row_label'] and clean(record[pos[2]-1]) == c['display'], pos
    macros = rows('docs/index/macros.tsv')
    assert len(macros) == len({r['macro'] for r in macros}) == 258
    for m in macros:
        file, line = m['definition'].split(':')
        text = lines('results/generated/'+file)[int(line)-1]
        match = re.fullmatch(r'\\defineResult\{(\w+)\}\{(.*)\}', text)
        assert match and match[1] == m['macro'] and clean(match[2]) == m['value'], m['macro']
    print('Matched index for 75 tables and 5 figures, including 1,886 generated table cells and 258 macros.')


def heatmaps():
    with np.load(ROOT/'code/analysis/derived.npz', allow_pickle=False) as d:
        x = d['pred'][0]
        assert x.shape == d['success'].shape == (982,6,6)
        values = {'predictability_sd': ((x-x.mean((0,1)))/x.std((0,1),ddof=1)).mean(0),
                  'success_pct': d['success'].mean(0)*100}
    coords = set()
    for r in rows('docs/index/figure1.tsv'):
        m,w,j = r['measure'], int(r['writer'][1:])-1, int(r['reader'][1:])-1
        assert 0 <= w < 6 and 0 <= j < 6 and (m,w,j) not in coords
        coords.add((m,w,j))
        v = float(values[m][w,j])
        assert abs(v-float(r['computed'])) <= 1e-9, (m,w,j,v)
        assert round(v, 2 if m=='predictability_sd' else 0) == float(r['display']), r
    assert len(coords) == 72
    print('Matched 72 Figure 1 cells from 982 handoffs.')


def summaries():
    measurements = rows('results/measurements.tsv')
    ledger = {r['id']: r for r in measurements}
    assert len(measurements) == len(ledger) == 2275
    for key, r in ledger.items():
        number = int(r['record_line'])
        assert f'.L{number}.' in key and 1 <= number <= len(lines('results/experiment_record.md'))
        assert math.isfinite(float(r['value'])*float(r['scale'])) and float(r['scale']) != 0
    fit = json.loads((ROOT/'results/model_summaries.json').read_text())
    confusion = np.array(fit['pooled_confusion'])
    assert confusion.shape == (6,6) and np.all(confusion.sum(1) == 1000)
    recall = confusion.diagonal()/confusion.sum(1)
    table = clean(lines('results/generated/tab-recall.tex')[0]).split(' & ')[1:]
    for i,v in enumerate(recall):
        assert v == float(ledger[f'R04.L260.{i+1}']['value'])
        assert f'{100*v:.1f}' == table[i]
    assert len(fit['wald']) == 4
    for row in fit['wald']:
        z = row['coefficient']/row['se']
        assert row['sides'] in (1,2)
        p = math.erfc(abs(z)/math.sqrt(2)) if row['sides']==2 else 0.5*math.erfc(z/math.sqrt(2))
        ref = row['reference']
        assert float(ref) == float(ledger[row['id']]['value'])
        if row['precision'] == '.3f':
            assert format(p,'.3f') == ref
        else:
            assert abs(p-float(ref)) < 1e-14
    print('Checked 2,275 measurement references, six recalls and four Wald p values from archived summaries.')


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Enable Python assertions.')
    index()
    heatmaps()
    summaries()
