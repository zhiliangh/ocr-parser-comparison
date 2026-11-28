"""Collect official OmniDocBench metrics from run_eval.py run folders and compare them with a published row.

For each run: Overall (the eval's own overall_notebook), text edit, formula CDM, formula edit, table TEDS, TEDS-S,
table edit, reading-order edit; for the full set (notebook values, as the leaderboard) and for page groups
(the eval's own `page` breakdown, e.g. 'data_source: research_report', 'language: english').
Reads only the eval's result files; computes nothing new except differences.

    py -3.13 -X utf8 eval/code/omnidocbench/odb_metrics.py --runs <dir> [<dir> ...] [--published minicpmocr] [--json out.json]
"""
import argparse, glob, json
from pathlib import Path

PUBLISHED = {  # README leaderboard "OmniDocBench (v1.6_full)" at 7ddb8df4
    'minicpmocr': {'overall': 96.44, 'text_edit': 0.0316, 'formula_cdm': 98.0814, 'table_teds': 94.3999,
                   'table_teds_s': 96.5967, 'reading_order_edit': 0.1269},
    'glmocr': {'overall': 95.22, 'text_edit': 0.044, 'formula_cdm': 97.18, 'table_teds': 92.83,
               'table_teds_s': 95.39, 'reading_order_edit': 0.133},  # row "GLM-OCR" (0.9B); fewer decimals
    'mineru25pro': {'overall': 95.75, 'text_edit': 0.036, 'formula_cdm': 97.45, 'table_teds': 93.42,
                    'table_teds_s': 95.92, 'reading_order_edit': 0.120},  # row "MinerU2.5-Pro" (1.2B, MinerU2.5-Pro-2605-1.2B)
    'oxr10': {'overall': 97.03, 'text_edit': 0.0244, 'formula_cdm': 96.93, 'table_teds': 96.61,
              'table_teds_s': 98.44, 'reading_order_edit': 0.1216},  # row "OXR-1.0" (Specialized VLMs, 1.3B), README line 542
    'teleocr': {'overall': 96.91, 'text_edit': 0.0267, 'formula_cdm': 96.5895, 'table_teds': 96.8183,
                'table_teds_s': 98.1806, 'reading_order_edit': 0.1184},  # row "TeleOCR" (Specialized VLMs, 1.2B), README line 553
    'paddleocrvl16': {'overall': 96.34, 'text_edit': 0.0326, 'formula_cdm': 97.5304, 'table_teds': 94.7619,
                      'table_teds_s': 97.1002, 'reading_order_edit': 0.1278},  # row "PaddleOCR-VL-1.6" (Specialized VLMs, 0.9B), README line 586
    'mineru-pipeline-3.4.0': {'overall': 86.47, 'text_edit': 0.055, 'formula_cdm': 83.07, 'table_teds': 81.88,
                              'table_teds_s': 88.68, 'reading_order_edit': 0.153},  # row "MinerU-Pipeline": MinerU 3.4.0, NOT 4.1.7 (information only, OD11)
}
GROUPS = ['ALL', 'data_source: research_report', 'language: english']


def g(d, *ks):
    for k in ks:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def one(run_dir):
    run_dir = Path(run_dir)
    res = run_dir / 'result'
    mr = sorted(res.glob('*_metric_result.json'))
    rs = sorted(res.glob('*_run_summary.json'))
    if not mr:
        return {'run': run_dir.name, 'error': 'no metric result'}
    r = json.loads(mr[0].read_text(encoding='utf-8'))
    s = json.loads(rs[0].read_text(encoding='utf-8')) if rs else {}
    nb = s.get('notebook_metric_summary') or {}
    out = {'run': run_dir.name, 'overall': nb.get('overall_notebook'), 'groups': {}}
    for grp in GROUPS:
        m = {
            'text_edit': g(r, 'text_block', 'all', 'Edit_dist', 'ALL_page_avg') if grp == 'ALL' else g(r, 'text_block', 'page', 'Edit_dist', grp),
            'formula_cdm': (lambda v: None if v is None else v * 100)(g(r, 'display_formula', 'page', 'CDM', grp)),
            'formula_edit': g(r, 'display_formula', 'all', 'Edit_dist', 'ALL_page_avg') if grp == 'ALL' else g(r, 'display_formula', 'page', 'Edit_dist', grp),
            'table_teds': (lambda v: None if v is None else v * 100)(g(r, 'table', 'page', 'TEDS', grp)),
            'table_teds_s': (lambda v: None if v is None else v * 100)(g(r, 'table', 'page', 'TEDS_structure_only', grp)),
            'table_edit': g(r, 'table', 'all', 'Edit_dist', 'ALL_page_avg') if grp == 'ALL' else g(r, 'table', 'page', 'Edit_dist', grp),
            'reading_order_edit': g(r, 'reading_order', 'all', 'Edit_dist', 'ALL_page_avg') if grp == 'ALL' else g(r, 'reading_order', 'page', 'Edit_dist', grp),
        }
        if grp != 'ALL' and None not in (m['text_edit'], m['formula_cdm'], m['table_teds']):
            m['overall_same_formula'] = ((1 - m['text_edit']) * 100 + m['formula_cdm'] + m['table_teds']) / 3
        out['groups'][grp] = m
    out['page_denominators'] = s.get('page_denominators')
    out['fallbacks'] = g(s, 'stage_execution', 'page_match', 'fallbacks')
    out['teds_errors'] = {k: g(s, 'stage_execution', 'metrics', 'table', 'TEDS', k) for k in ('timeout_case_count', 'error_case_count', 'exception_case_count')}
    log = run_dir / 'eval.log'
    if log.is_file():
        t = log.read_text(encoding='utf-8', errors='replace')
        out['missing_prediction_warnings'] = t.count('No prediction for')
    return out


def fmt(v, nd=4):
    return '—' if v is None else (f'{v:.{nd}f}' if isinstance(v, float) else str(v))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', nargs='+', required=True)
    ap.add_argument('--published', default='minicpmocr')
    ap.add_argument('--json')
    a = ap.parse_args()
    pub = PUBLISHED.get(a.published)
    rows = [one(d) for d in a.runs]
    if a.json:
        Path(a.json).write_bytes((json.dumps({'published': pub, 'runs': rows}, indent=1, ensure_ascii=False) + '\n').encode('utf-8'))
    keys = ['overall', 'text_edit', 'formula_cdm', 'formula_edit', 'table_teds', 'table_teds_s', 'table_edit', 'reading_order_edit']
    for grp in GROUPS:
        print(f'\n## {grp}')
        print('| Metric | ' + ' | '.join(r['run'] for r in rows) + (' | Published' if pub and grp == 'ALL' else '') + ' |')
        print('|---' * (len(rows) + 1 + (1 if pub and grp == 'ALL' else 0)) + '|')
        for k in keys:
            vals = []
            for r in rows:
                if 'error' in r:
                    vals.append('error')
                    continue
                v = r['overall'] if (k == 'overall' and grp == 'ALL') else r['groups'][grp].get('overall_same_formula' if k == 'overall' else k)
                vals.append(fmt(v, 2 if k in ('overall', 'formula_cdm', 'table_teds', 'table_teds_s') else 4))
            line = f'| {k} | ' + ' | '.join(vals)
            if pub and grp == 'ALL':
                line += f' | {fmt(pub.get(k), 4) if pub.get(k) is not None else "—"}'
            print(line + ' |')
    for r in rows:
        print(r['run'], 'missing-pred warnings', r.get('missing_prediction_warnings'), 'fallbacks',
              json.dumps({k: (v or {}).get('count') for k, v in (r.get('fallbacks') or {}).items()}), 'teds', r.get('teds_errors'))


if __name__ == '__main__':
    main()
