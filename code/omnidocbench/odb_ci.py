"""95% bootstrap intervals for official OmniDocBench metrics, per run and paired (owner 16 Nov 2026, option b).

Reads only the eval's own result files (run_eval.py run folders). It does not score anything again: each metric is
rebuilt exactly as the eval reports it, as the mean over pages of the page value (checked against the eval's numbers
before any draw; the script stops if one differs):
  text, formula, table and reading-order edit: <run>_quick_match_<element>_per_page_edit.json
  table TEDS / TEDS-S: page mean of <run>_quick_match_table_per_table_TEDS.json
  formula CDM: page mean of metric.CDM in <run>_quick_match_display_formula_result.json (official runs with CDM only)
  Overall = ((1 - text edit) + CDM + TEDS) / 3 x 100, from the parts of the same draw.
Draw unit: the page (all 1,651 input images; a page without an element does not count for that element).
Check: a draw by source-name group (file-name rule below). The names are not a reliable document id, so the
group result is a check only. Paired: the same draw for both runs, interval of a - b.

    py -3.13 -X utf8 eval/code/omnidocbench/odb_ci.py --run A=tmp/v1odb/minicpmocr/eval/A-official \
        --rofix A=tmp/v1odb/minicpmocr/eval/A-rofix --pair A,B --n 10000 --out tmp/v1odb/minicpmocr/eval/ci
"""
import argparse, collections, glob, json, re
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[3]
INPUTS = REPO / 'anchor' / 'omnidocbench' / 'aa1ee96d' / 'inputs' / 'images'
METRICS = ['overall', 'text_edit', 'formula_cdm', 'formula_edit', 'table_teds', 'table_teds_s', 'table_edit',
           'reading_order_edit', 'reading_order_edit_rofix']


def one(pattern):
    f = glob.glob(pattern)
    if len(f) != 1:
        raise SystemExit(f'expected one file: {pattern}')
    return json.loads(Path(f[0]).read_text(encoding='utf-8'))


def page_means(items):
    d = collections.defaultdict(list)
    for n, v in items:
        d[n].append(v)
    return {n: sum(v) / len(v) for n, v in d.items()}


def load(run_dir, rofix_dir=None):
    R = str(Path(run_dir) / 'result' / '*_quick_match_')
    m = one(R + 'metric_result.json')
    pv = {}
    for el, key in (('text_block', 'text_edit'), ('display_formula', 'formula_edit'), ('table', 'table_edit'),
                    ('reading_order', 'reading_order_edit')):
        pv[key] = one(R + f'{el}_per_page_edit.json')
    t = one(R + 'table_per_table_TEDS.json')
    pv['table_teds'] = page_means((k.rsplit('_[', 1)[0], v['TEDS']) for k, v in t.items())
    pv['table_teds_s'] = page_means((k.rsplit('_[', 1)[0], v['TEDS_structure_only']) for k, v in t.items())
    f = one(R + 'display_formula_result.json')
    if f and 'CDM' in (f[0].get('metric') or {}):
        pv['formula_cdm'] = page_means((x['image_name'], x['metric']['CDM']) for x in f)
    if rofix_dir:
        pv['reading_order_edit_rofix'] = one(str(Path(rofix_dir) / 'result' / '*_quick_match_reading_order_per_page_edit.json'))
    # check: the rebuilt full-set value equals the eval's own value
    official = {'text_edit': m['text_block']['all']['Edit_dist']['ALL_page_avg'],
                'formula_edit': m['display_formula']['all']['Edit_dist']['ALL_page_avg'],
                'table_edit': m['table']['all']['Edit_dist']['ALL_page_avg'],
                'reading_order_edit': m['reading_order']['all']['Edit_dist']['ALL_page_avg'],
                'table_teds': m['table']['page']['TEDS']['ALL'],
                'table_teds_s': m['table']['page']['TEDS_structure_only']['ALL']}
    if 'formula_cdm' in pv:
        official['formula_cdm'] = m['display_formula']['page']['CDM']['ALL']
    for k, v in official.items():
        mine = sum(pv[k].values()) / len(pv[k])
        if abs(mine - v) > 1e-9:
            raise SystemExit(f'{run_dir}: {k} rebuilt {mine} != eval {v}')
    return pv


def group_of(name):
    s = name.rsplit('.', 1)[0]
    for pat in (r'^(.*\.pdf)_\d+$', r'^(.*)_page_\d+$', r'^(.*)_\d+$'):
        mm = re.match(pat, s)
        if mm:
            return mm.group(1)
    return s


def arrays(pv, names):
    idx = {n: i for i, n in enumerate(names)}
    out = {}
    for k, d in pv.items():
        val = np.zeros(len(names)); has = np.zeros(len(names))
        for n, v in d.items():
            val[idx[n]] = v; has[idx[n]] = 1
        out[k] = (val, has)
    return out


def stat(arr, counts):
    """counts: (draws, pages) weights; returns per-draw metric values (x100 for scores, raw for edits)."""
    res = {}
    for k, (val, has) in arr.items():
        w = counts * has
        res[k] = (w @ val) / w.sum(axis=1)
    for k in ('formula_cdm', 'table_teds', 'table_teds_s'):
        if k in res:
            res[k] = res[k] * 100
    if all(k in res for k in ('text_edit', 'formula_cdm', 'table_teds')):
        res['overall'] = ((1 - res['text_edit']) * 100 + res['formula_cdm'] + res['table_teds']) / 3
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', action='append', required=True, help='NAME=official run dir')
    ap.add_argument('--rofix', action='append', default=[], help='NAME=rofix run dir (reading order only)')
    ap.add_argument('--pair', action='append', default=[], help='A,B: interval of A - B')
    ap.add_argument('--n', type=int, default=10000)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    names = sorted(p.name for p in INPUTS.iterdir() if p.is_file())
    rofix = dict(x.split('=', 1) for x in a.rofix)
    runs = {}
    for x in a.run:
        k, d = x.split('=', 1)
        runs[k] = arrays(load(d, rofix.get(k)), names)
    groups = sorted({group_of(n) for n in names})
    gidx = np.array([groups.index(group_of(n)) for n in names])
    rng = np.random.default_rng(a.seed)
    out = {'n_draws': a.n, 'seed': a.seed, 'pages': len(names), 'groups': len(groups), 'runs': {}, 'pairs': {}}
    for unit in ('page', 'group'):
        if unit == 'page':
            draws = rng.integers(0, len(names), size=(a.n, len(names)))
            counts = np.zeros((a.n, len(names)))
            for i in range(a.n):
                counts[i] = np.bincount(draws[i], minlength=len(names))
        else:
            gd = rng.integers(0, len(groups), size=(a.n, len(groups)))
            counts = np.zeros((a.n, len(names)))
            for i in range(a.n):
                gc = np.bincount(gd[i], minlength=len(groups))
                counts[i] = gc[gidx]
        full = np.ones((1, len(names)))
        per = {k: stat(arr, counts) for k, arr in runs.items()}
        for k, arr in runs.items():
            pt = stat(arr, full)
            r = out['runs'].setdefault(k, {})
            for mname in METRICS:
                if mname in per[k]:
                    lo, hi = np.percentile(per[k][mname], [2.5, 97.5])
                    r.setdefault(mname, {'value': float(pt[mname][0])})[f'ci_{unit}'] = [float(lo), float(hi)]
        for p in a.pair:
            x, y = p.split(',')
            r = out['pairs'].setdefault(f'{x}-{y}', {})
            ptx, pty = stat(runs[x], full), stat(runs[y], full)
            for mname in METRICS:
                if mname in per[x] and mname in per[y]:
                    d = per[x][mname] - per[y][mname]
                    lo, hi = np.percentile(d, [2.5, 97.5])
                    e = r.setdefault(mname, {'diff': float(ptx[mname][0] - pty[mname][0])})
                    e[f'ci_{unit}'] = [float(lo), float(hi)]
                    e[f'decides_{unit}'] = bool(lo > 0 or hi < 0)
    o = Path(a.out)
    o.mkdir(parents=True, exist_ok=True)
    (o / 'ci.json').write_bytes((json.dumps(out, indent=1) + '\n').encode('utf-8'))
    lines = [f'# ODB 95% intervals ({a.n} draws, seed {a.seed}; unit page = {len(names)} pages, check unit group = {len(groups)} name groups)', '']
    for k, r in out['runs'].items():
        lines += [f'## {k}', '', '| Metric | Value | 95% CI (page) | 95% CI (group, check) |', '|---|---|---|---|']
        for mname, e in r.items():
            lines.append(f"| {mname} | {e['value']:.4f} | {e['ci_page'][0]:.4f} – {e['ci_page'][1]:.4f} | {e['ci_group'][0]:.4f} – {e['ci_group'][1]:.4f} |")
        lines.append('')
    for k, r in out['pairs'].items():
        lines += [f'## Paired {k}', '', '| Metric | Difference | 95% CI (page) | Decides (page) | 95% CI (group, check) | Decides (group) |', '|---|---|---|---|---|---|']
        for mname, e in r.items():
            lines.append(f"| {mname} | {e['diff']:+.4f} | {e['ci_page'][0]:+.4f} – {e['ci_page'][1]:+.4f} | {'yes' if e['decides_page'] else 'no (tie)'} | {e['ci_group'][0]:+.4f} – {e['ci_group'][1]:+.4f} | {'yes' if e['decides_group'] else 'no (tie)'} |")
        lines.append('')
    (o / 'ci.md').write_bytes('\n'.join(lines).encode('utf-8'))
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
