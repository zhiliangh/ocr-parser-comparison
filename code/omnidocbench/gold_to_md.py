"""Calibration (a): turn the OmniDocBench gold into one prediction Markdown file per page, following the
eval input contract (report section 3).

Rules, taken from the eval code at 7ddb8df4 (src/dataset/end2end_dataset.py):
- items with ignore=true are left out (get_page_elements);
- 'truncated' relations are merged by plain concatenation in `order`, placed at the first block (get_page_elements);
- blocks are sorted by `order`, a missing order counts as 0 (get_sorted_text_list), ties keep gold list order;
- text: the gold `text`; title: '# ' + text (as tools/json2md.py; clean_string drops '#' before scoring);
- table: the gold `html`; equation_isolated: the gold `latex` (already wrapped in $$...$$);
- types the eval never reads are left out: figure, abandon, *_mask, equation_semantic, equation_explanation,
  list_group (not in the text pool, not a table);
- variant `scored` also leaves out the types the eval reads for matching but drops before scoring (filtered_out_ignore):
  figure_caption, figure_footnote, table_caption, table_footnote, code_algorithm, code_algorithm_caption, header,
  footer, page_footnote, page_number, equation_caption.
File name: image name with its extension replaced by .md (_resolve_prediction_path, first rule).

    py -3.13 -X utf8 eval/code/omnidocbench/gold_to_md.py --gold <OmniDocBench.json> --out <dir> [--variant read|scored]
"""
import argparse, json, os
from pathlib import Path

TEXT_POOL = ['text_block', 'title', 'code_txt', 'code_txt_caption', 'reference', 'equation_caption',
             'figure_caption', 'figure_footnote', 'table_caption', 'table_footnote', 'code_algorithm',
             'code_algorithm_caption', 'header', 'footer', 'page_footnote', 'page_number']
POST_MATCH_IGNORED = ['figure_caption', 'figure_footnote', 'table_caption', 'table_footnote', 'code_algorithm',
                      'code_algorithm_caption', 'header', 'footer', 'page_footnote', 'page_number', 'equation_caption']
READ = set(TEXT_POOL) | {'equation_isolated', 'table'}


def page_blocks(sample):
    truncated = {}
    groups = []
    for rel in (sample.get('extra') or {}).get('relation') or []:
        if rel['relation_type'] != 'truncated':
            continue
        s, t = rel['source_anno_id'], rel['target_anno_id']
        truncated[s] = None
        truncated[t] = None
        merged = {s, t}
        rest = []
        for g in groups:
            if g & merged:
                merged |= g
            else:
                rest.append(g)
        rest.append(merged)
        groups = rest
    out = []
    for i, item in enumerate(sample['layout_dets']):
        if item['anno_id'] in truncated:
            truncated[item['anno_id']] = (i, item)
            continue
        if item.get('ignore', False):
            continue
        out.append((i, item))
    for g in groups:
        blocks = [truncated[k] for k in g if truncated.get(k)]
        if not blocks or any(b.get('ignore', False) for _, b in blocks):
            continue
        blocks.sort(key=lambda x: x[1]['order'])
        first_i, first = blocks[0]
        out.append((first_i, {'category_type': first['category_type'], 'order': first['order'],
                              'anno_id': first['anno_id'], 'text': ''.join(b['text'] for _, b in blocks)}))
    out.sort(key=lambda x: (x[1].get('order') or 0, x[0]))
    return [b for _, b in out]


def render(blocks, variant):
    parts = []
    for b in blocks:
        c = b['category_type']
        if c not in READ:
            continue
        if variant == 'scored' and c in POST_MATCH_IGNORED:
            continue
        if c == 'table':
            s = b.get('html') or ''
        elif c == 'equation_isolated':
            s = b.get('latex') or ''
        elif c == 'title':
            s = '# ' + (b.get('text') or '').strip('#').strip() if (b.get('text') or '').strip() else ''
        else:
            s = b.get('text') or ''
        if s.strip():
            parts.append(s)
    return '\n\n'.join(parts) + '\n'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gold', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--variant', default='read', choices=['read', 'scored'])
    a = ap.parse_args()
    gold = json.load(open(a.gold, encoding='utf-8'))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    for sample in gold:
        name = os.path.basename(sample['page_info']['image_path'])
        (out / (name[:-4] + '.md')).write_text(render(page_blocks(sample), a.variant), encoding='utf-8')
        n += 1
    print(f'{n} files -> {out} (variant {a.variant})')


if __name__ == '__main__':
    main()
