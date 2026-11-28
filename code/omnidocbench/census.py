"""Item 4: page census and the figure-text question, from the OmniDocBench gold only (counts, no engine output).

Figure text: a gold block lies inside a figure when at least 80% of its box area is inside the figure box
(boxes from `poly`, axis-aligned). The scored status of a category comes from the eval code at 7ddb8df4
(src/dataset/end2end_dataset.py:2164-2166 text pool, :2260 post-match ignore list).

    py -3.13 -X utf8 eval/code/omnidocbench/census.py --gold <OmniDocBench.json> --out <census.json>
"""
import argparse, json, os
from collections import Counter, defaultdict

TEXT_POOL = ['text_block', 'title', 'code_txt', 'code_txt_caption', 'reference', 'equation_caption',
             'figure_caption', 'figure_footnote', 'table_caption', 'table_footnote', 'code_algorithm',
             'code_algorithm_caption', 'header', 'footer', 'page_footnote', 'page_number']
POST_MATCH_IGNORED = {'figure_caption', 'figure_footnote', 'table_caption', 'table_footnote', 'code_algorithm',
                      'code_algorithm_caption', 'header', 'footer', 'page_footnote', 'page_number', 'equation_caption'}
SCORED_TEXT = set(TEXT_POOL) - POST_MATCH_IGNORED
FIGURE_LIKE = {'figure', 'chart_mask'}


def box(poly):
    xs, ys = poly[0::2], poly[1::2]
    return min(xs), min(ys), max(xs), max(ys)


def inside_share(a, b):
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    area = max(0, ax1 - ax0) * max(0, ay1 - ay0)
    if area <= 0:
        return 0.0
    ix = max(0, min(ax1, bx1) - max(ax0, bx0))
    iy = max(0, min(ay1, by1) - max(ay0, by0))
    return ix * iy / area


def status(cat):
    if cat in SCORED_TEXT:
        return 'scored-text'
    if cat in POST_MATCH_IGNORED:
        return 'matched-not-scored'
    if cat == 'equation_isolated':
        return 'scored-formula'
    if cat == 'table':
        return 'scored-table'
    return 'not-read'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gold', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    gold = json.load(open(a.gold, encoding='utf-8'))
    c = {'pages': len(gold)}
    cats = Counter()
    cats_pages = Counter()
    by = defaultdict(Counter)
    tables_by_source = Counter()
    pages_with_table_by_source = Counter()
    formulas_by_source = Counter()
    fig = {'figures': 0, 'figures_with_text_field': 0, 'figure_text_chars': 0, 'chart_mask': 0,
           'inner_blocks_by_category': Counter(), 'inner_blocks_by_status': Counter(),
           'pages_with_inner_text': 0, 'figures_with_inner_text': 0, 'examples': []}
    for p in gold:
        pa = p['page_info']['page_attribute']
        name = os.path.basename(p['page_info']['image_path'])
        src = pa.get('data_source')
        for k in ('data_source', 'language', 'layout', 'subset'):
            by[k][str(pa.get(k))] += 1
        si = pa.get('special_issue') or []
        if not si:
            by['special_issue']['(empty list)'] += 1
        for s in si:
            by['special_issue'][s] += 1
        by['source_x_language'][f'{src} | {pa.get("language")}'] += 1
        seen = set()
        dets = p['layout_dets']
        for d in dets:
            cats[d['category_type']] += 1
            seen.add(d['category_type'])
        for s in seen:
            cats_pages[s] += 1
        nt = sum(d['category_type'] == 'table' for d in dets)
        tables_by_source[src] += nt
        pages_with_table_by_source[src] += nt > 0
        formulas_by_source[src] += sum(d['category_type'] == 'equation_isolated' for d in dets)
        figs = [d for d in dets if d['category_type'] in FIGURE_LIKE]
        page_inner = 0
        ex_inner = []
        for f in figs:
            if f['category_type'] == 'figure':
                fig['figures'] += 1
                t = (f.get('text') or '').strip()
                if t:
                    fig['figures_with_text_field'] += 1
                    fig['figure_text_chars'] += len(t)
            else:
                fig['chart_mask'] += 1
            fb = box(f['poly'])
            inner = []
            for d in dets:
                if d is f or d['category_type'] in FIGURE_LIKE:
                    continue
                if inside_share(box(d['poly']), fb) >= 0.8:
                    inner.append(d)
            if inner:
                fig['figures_with_inner_text'] += 1
            for d in inner:
                fig['inner_blocks_by_category'][d['category_type']] += 1
                fig['inner_blocks_by_status'][status(d['category_type'])] += 1
                page_inner += 1
                ex_inner.append({'category': d['category_type'], 'status': status(d['category_type']),
                                 'text': (d.get('text') or d.get('latex') or '')[:80]})
        if page_inner:
            fig['pages_with_inner_text'] += 1
            if len(fig['examples']) < 400:
                fig['examples'].append({'page': name, 'data_source': src, 'inner_blocks': page_inner,
                                        'blocks': ex_inner[:6]})
    c['categories'] = dict(cats.most_common())
    c['category_pages'] = dict(cats_pages.most_common())
    c['category_status'] = {k: status(k) for k in cats}
    c['by'] = {k: dict(v.most_common()) for k, v in by.items()}
    c['tables_by_source'] = dict(tables_by_source.most_common())
    c['pages_with_table_by_source'] = dict(pages_with_table_by_source.most_common())
    c['formulas_by_source'] = dict(formulas_by_source.most_common())
    fig['inner_blocks_by_category'] = dict(fig['inner_blocks_by_category'].most_common())
    fig['inner_blocks_by_status'] = dict(fig['inner_blocks_by_status'].most_common())
    c['figure_text'] = fig
    json.dump(c, open(a.out, 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    short = {k: v for k, v in c.items() if k != 'figure_text'}
    short['figure_text'] = {k: v for k, v in fig.items() if k != 'examples'}
    print(json.dumps(short, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
