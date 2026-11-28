"""odb-ours: our reference forms of the OmniDocBench gold (eval/prompts/v1-odb-ours.md items 2 and 3, O2).

Per page, from anchor/omnidocbench/aa1ee96d/gold/OmniDocBench.json (read only):
  body        reference text stream (OD1): role `reference` blocks and table HTML, in gold `order`
              (gold_to_md.page_blocks: ignore skipped, truncated relations joined as the native eval does)
  furniture   header, footer and page_number text (out of the reference; output furniture is not removed)
  excluded    boxes of abandon, figure and *_mask blocks (OD3)
  blocks      every gold block with its box and our type (OD6)
  formulas    equation_isolated / equation_semantic removed (OD2), with the characters and numbers removed
  tables      each gold table converted by OD5, or the reason it is not convertible

Display math markup ($$...$$, \\[...\\]) is removed from reference text blocks too (item 1 decision, logged): the
output loses it by OD2, so the two sides stay the same.

The frozen scorers are imported, never copied: info_loss_score (normalize, tokenize) and table_score (HTML grid
reader, fixture preparation).
"""
import collections, hashlib, json, os, re, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import info_loss_score as ils  # noqa: E402
import table_score as ts  # noqa: E402
import gold_to_md as g2m  # noqa: E402

REPO = HERE.parents[2]
GOLD = REPO / 'anchor' / 'omnidocbench' / 'aa1ee96d' / 'gold' / 'OmniDocBench.json'
MAPS = HERE / 'maps'
DATASET = 'opendatalab/OmniDocBench@aa1ee96d106dbe53d0ae59474d75c6e6d9b53fec'
VERSION = 'odb-ours 0.1.0'
CONV = 'dot'  # item 4: no ODB language is in the local comma list (info_loss_score.COMMA_DECIMAL_LANGS)

# a display span never crosses a blank line (a block boundary), so the rule is the same per block (reference) and per
# page (output); item 6 found spans from a price mark '$$' or an unclosed '\[' that crossed blocks (logged)
DISPLAY = re.compile(r'\$\$(?:(?!\n[ \t]*\n).)*?\$\$|\\\[(?:(?!\n[ \t]*\n).)*?\\\]', re.S)

# the rules of OD1-OD6 as parameters; part of the config hash (OD9)
RULES = {
    'OD1': 'reference = role reference blocks + table html, gold order, truncated joined; furniture out of the '
           'reference, output furniture not removed',
    'OD2': {'gold_roles': 'formula', 'output_block_types': ['display_formula'], 'output_markup': DISPLAY.pattern,
            'reference_markup_also_removed': 'text blocks and table html'},
    'OD3': {'gold_roles': 'excluded', 'min_share_of_block_box': 0.5, 'scope': 'number and text precision only',
            'boxes_required': 'engine boxes in image space (no upright correction applied)'},
    'OD5': {'header_rows': 'leading rows before the first row with a number in a column after the first',
            'number_cell': 'cell text starts with a number after leading signs, brackets and symbols, and has at most 4 '
                           'other words (item 3 fixes 1 and 2)',
            'group_rows_above_data': 'group-heading rows directly above the first number row are row parents (item 3 fix 2)',
            'col_path': 'non-empty header cells above, consecutive repeats joined',
            'row_label': 'first column', 'group_heading': 'row whose other cells are empty or repeat the first cell',
            'empty_row_label': 'row path []',
            'not_convertible': ['no header row', 'no value cell with a number',
                                'two columns with values have the same label path',
                                'two rows with values have the same label path (item 6, logged)']},
    'OD6': {'iou_min': 0.5, 'matching': 'greedy one to one by IoU, ties by gold index then output index'},
    'number_convention': CONV,
}


def load_maps():
    roles = json.load(open(MAPS / 'gold-roles.json', encoding='utf-8'))['roles']
    gtypes = json.load(open(MAPS / 'gold-types.json', encoding='utf-8'))['map']
    etypes = json.load(open(MAPS / 'minicpmocr-types.json', encoding='utf-8'))['map']
    return roles, gtypes, etypes


def config_hash():
    roles, gtypes, etypes = load_maps()
    _, _, ih = ils.load_config()
    _, th = ts.load_config()
    blob = {'version': VERSION, 'maps': {'gold-roles': roles, 'gold-types': gtypes, 'minicpmocr-types': etypes},
            'rules': RULES, 'info_loss_config': ih, 'table_config': th, 'dataset': DATASET}
    return hashlib.sha256(ils.canon_json(blob).encode()).hexdigest()[:8], blob


def box(b):
    xs, ys = b['poly'][0::2], b['poly'][1::2]
    return [min(xs), min(ys), max(xs), max(ys)]


def nonspace(s):
    return sum(1 for c in s if not c.isspace())


def html_text(h):
    return ' '.join(' '.join(r) for g in grids(h) for r in g)


def grids(h):
    p = ts._HTMLTables()
    p.feed(h or '')
    p.close()
    return p.tables


LEAD = re.compile(r'^[^\w]*(?=\d|\.\d)')


def has_number(s):
    """OD5 'a number': the cell text, after leading signs, brackets and symbols, starts with a number (item 3 hand
    check, logged: a digit inside prose such as 'spr-1' or '1.4%' in a sentence ended the header of text tables)"""
    t = ils.normalize(s)
    if not LEAD.match(t):
        return False
    nums, words = ils.tokenize(t, CONV)
    return bool(nums) and len(words) <= NUMBER_CELL_MAX_WORDS


NUMBER_CELL_MAX_WORDS = 4  # second hand check, logged: '(1)常规模式。漫游是...' is an enumerated sentence, not a value


def group_row(row):
    return bool(row[0]) and all(not x or x == row[0] for x in row[1:])


# ---------------------------------------------------------------- OD5 tables to tuples

def convert_table(h):
    """gold table HTML -> (tuples, reason). reason is None when convertible."""
    gs = grids(h)
    if not gs:
        return None, 'no table in html'
    g = [[(c or '').strip() for c in row] for row in gs[0]]
    if not g or not any(g):
        return None, 'empty table'
    w = max(len(r) for r in g)
    g = [r + [''] * (w - len(r)) for r in g]
    first_num = next((r for r, row in enumerate(g) if any(has_number(c) for c in row[1:])), None)
    if first_num is None:
        return None, 'no value cell with a number'
    if first_num == 0:
        return None, 'no header row'
    # second hand check, logged: group-heading rows directly above the first number row are row parents, not header
    # rows ('Cl dominance sites', a full-width 'Processing speed'); at least one header row stays
    start = first_num
    while start > 1 and group_row(g[start - 1]):
        start -= 1
    hrows = g[:start]
    cpath = {}
    for c in range(1, w):
        p = []
        for row in hrows:
            x = row[c]
            if x and (not p or p[-1] != x):
                p.append(x)
        cpath[c] = p
    tuples, parent, used_cols, rpaths = [], None, set(), []
    for row in g[start:]:
        first, rest = row[0], row[1:]
        if group_row(row):
            parent = first  # group heading (a full-width span repeats the text in every slot)
            continue
        rpath = ([parent] if parent else []) + [first] if first else []
        if any(row[1:]):
            rpaths.append(tuple(rpath))
        for c in range(1, w):
            v = row[c]
            if v:
                tuples.append({'row': rpath, 'col': cpath[c], 'value': v})
                used_cols.add(c)
    if not any(has_number(t['value']) for t in tuples):
        return None, 'no value cell with a number'
    seen = {}
    for c in sorted(used_cols):
        k = tuple(cpath[c])
        if k in seen:
            return None, 'two columns with values have the same label path'
        seen[k] = c
    if len(set(rpaths)) < len(rpaths):
        return None, 'two rows with values have the same label path'
    return tuples, None


# ---------------------------------------------------------------- per page reference

def page_reference(sample, roles, gtypes):
    pi = sample['page_info']
    name = os.path.basename(pi['image_path'])
    stem = name.rsplit('.', 1)[0]
    attr = pi.get('page_attribute') or {}
    body, furniture = [], []
    chars = collections.Counter()
    formulas = {'blocks': 0, 'chars': 0, 'numbers': 0}
    markup = {'blocks': 0, 'chars': 0, 'numbers': 0}
    for b in g2m.page_blocks(sample):  # ignore skipped, truncated joined, gold order
        c = b['category_type']
        role = roles[c]
        if role == 'reference':
            t = (b.get('text') or '').strip()
            if c == 'title':
                t = t.strip('#').strip()
            m = DISPLAY.findall(t)
            if m:
                markup['blocks'] += 1
                markup['chars'] += sum(nonspace(x) for x in m)
                markup['numbers'] += sum(len(ils.tokenize(ils.normalize(x), CONV)[0]) for x in m)
                t = DISPLAY.sub(' ', t)
            if t.strip():
                body.append(t)
        elif role == 'table':
            t = b.get('html') or ''
            m = DISPLAY.findall(t)
            if m:  # the output side removes display markup inside table HTML too
                markup['blocks'] += 1
                markup['chars'] += sum(nonspace(x) for x in m)
                markup['numbers'] += sum(len(ils.tokenize(ils.normalize(x), CONV)[0]) for x in m)
                t = DISPLAY.sub(' ', t)
            if t.strip():
                body.append(t)
        elif role == 'furniture':
            t = (b.get('text') or '').strip()
            if t:
                furniture.append(t)
    excluded, blocks, tables = [], [], []
    k = 0
    for i, b in enumerate(sample['layout_dets']):
        if b.get('ignore', False):
            continue
        c = b['category_type']
        role = roles[c]
        bx = box(b)
        blocks.append({'i': i, 'anno_id': b.get('anno_id'), 'cat': c, 'type': gtypes[c], 'box': bx})
        if role == 'excluded':
            excluded.append({'i': i, 'cat': c, 'box': bx})
        if role == 'formula':
            lx = b.get('latex') or ''
            formulas['blocks'] += 1
            formulas['chars'] += nonspace(lx)
            formulas['numbers'] += len(ils.tokenize(ils.normalize(lx), CONV)[0])
        # coverage (S4): gold text characters by role (text field; table cell text; formula latex)
        if role == 'table':
            chars['table'] += nonspace(html_text(b.get('html')))
        elif role == 'formula':
            chars['formula'] += nonspace(b.get('latex') or '')
        else:
            chars[role] += nonspace(b.get('text') or '')
        if c == 'table':
            k += 1
            tup, reason = convert_table(b.get('html'))
            tables.append({'fixture_id': f'{stem}-t{k}', 'i': i, 'box': bx, 'reason': reason,
                           'tuples': len(tup) if tup else 0, '_tuples': tup})
    chars['display_markup_in_reference_removed'] = markup['chars']
    return {'schema': 'odb-ours-reference/v1', 'image': name, 'stem': stem,
            'language': attr.get('language'), 'data_source': attr.get('data_source'),
            'special_issue': attr.get('special_issue') or [], 'width': pi['width'], 'height': pi['height'],
            'body': body, 'furniture': furniture, 'excluded': excluded, 'blocks': blocks,
            'formulas_removed': formulas, 'display_markup_removed': markup, 'chars': dict(chars),
            'tables': tables}


def fixture(ref, t):
    return {'schema': 'gold-table-fixture/v1', 'fixture_id': t['fixture_id'], 'anchor_id': ref['image'], 'pages': [1],
            'page_order': int(t['fixture_id'].rsplit('-t', 1)[1]), 'status': 'gold', 'source': 'odb',
            'sample': 'odb-census', 'tags': [x for x in (ref['language'], ref['data_source']) if x],
            'caption': None, 'key_columns': [], 'aliases': {}, 'group': None, 'partial': False,
            'language': ref['language'], 'odb': {'dataset': DATASET, 'layout_index': t['i'], 'box': t['box'],
                                                 'rule': 'OD5 of eval/prompts/v1-odb-ours.md'},
            'tuples': t['_tuples']}


def build(out_root):
    roles, gtypes, _ = load_maps()
    h, blob = config_hash()
    out = Path(out_root) / h
    (out / 'pages').mkdir(parents=True, exist_ok=True)
    (out / 'tables').mkdir(parents=True, exist_ok=True)
    gold = json.load(open(GOLD, encoding='utf-8'))
    cov = collections.Counter()
    reasons = collections.Counter()
    nt = nconv = 0
    for s in sorted(gold, key=lambda s: os.path.basename(s['page_info']['image_path'])):
        r = page_reference(s, roles, gtypes)
        cov.update(r['chars'])
        for t in r['tables']:
            nt += 1
            if t['reason']:
                reasons[t['reason']] += 1
            else:
                nconv += 1
                fx = fixture(r, t)
                (out / 'tables' / f"{t['fixture_id']}.json").write_bytes(
                    (json.dumps(fx, ensure_ascii=False, indent=1) + '\n').encode('utf-8'))
        rr = dict(r, tables=[{k: v for k, v in t.items() if k != '_tuples'} for t in r['tables']])
        (out / 'pages' / f"{r['image']}.json").write_bytes(
            (json.dumps(rr, ensure_ascii=False, indent=1) + '\n').encode('utf-8'))
    allc = sum(v for k, v in cov.items() if k != 'display_markup_in_reference_removed')
    summ = {'config_hash': h, 'config': blob, 'pages': len(gold), 'gold_chars_by_role': dict(sorted(cov.items())),
            'reference_share_of_gold_chars': (cov['reference'] + cov['table'] - cov['display_markup_in_reference_removed']) / allc,
            'tables': nt, 'convertible': nconv, 'convertible_share': nconv / nt if nt else None,
            'not_convertible': dict(sorted(reasons.items()))}
    (out / 'reference-summary.json').write_bytes((json.dumps(summ, ensure_ascii=False, indent=1) + '\n').encode('utf-8'))
    return out, summ


def load_reference(ref_dir):
    pages = {}
    for f in sorted(Path(ref_dir, 'pages').glob('*.json')):
        r = json.load(open(f, encoding='utf-8'))
        pages[r['image']] = r
    fx = {}
    for f in sorted(Path(ref_dir, 'tables').glob('*.json')):
        d = json.load(open(f, encoding='utf-8'))
        fx.setdefault(d['anchor_id'], []).append(ts.prepare_fixture(d))
    return pages, fx
