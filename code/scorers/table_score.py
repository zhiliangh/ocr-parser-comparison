"""Gold-table relationship scorer (doc/scoring/info-loss-scoring.md §5, design of 2026-10-31).

usage:
  python eval/code/table_score.py --selftest               mutation and mirror-case suite (no fixtures needed)
  python eval/code/table_score.py --spike                  adapters on the spike anchors: table counts per tool and page
  python eval/code/table_score.py [--tools a,b] [--fixtures A15-p8-t1,...] [--include-provisional]

Reads gold fixtures from artifacts/gold-tables/fixtures/*.json and the trial outputs through the page adapters of
scripts/info_loss_score.py; writes artifacts/scores/gold-table/<config_hash>/{runs/<tool>/<fixture>.json, summary.json,
summary.md}. Fixtures with status other than "gold" are scored only with --include-provisional, and the summary then
says so on every line; they never feed a gate.

Mechanics (one adapter per format, not per tool):
  - tables are read from each page's text: Markdown pipe tables and HTML tables (rowspan/colspan expanded to a grid).
    A table emitted as plain text is credited only row by row, where a line is unambiguous (0.2.0, text_rows): one
    row label, then exactly that gold row's numbers in gold column order. Anything else in plain text is missing, and a
    plain-text line never counts as a contradiction.
  - a cell asserts its numbers (0.2.0, fact_key): units, currency, footnote letters, '%' and "no value" spellings are
    format; a parentheses-only negative matches the same positive number ('20.6 (1.2)' = '20.6 ± 1.2').
  - a gold tuple is (row header path, column header path, value). An output cell matches it when the cell's value
    equals the gold value after §1 normalization and §2 number canonicalization, the cell's row (outside the cell;
    0.4.0: only its label cells, in columns no gold column label names) contains the row leaf label, the cell's column (outside the cell) contains every column label, and each row parent
    label is the nearest parent of its level above the cell in the columns left of it (or is in the row itself).
    Labels match with the §3 fuzzy rule (similarity >= 0.8, also against word windows of a longer cell).
  - a cell that itself names a row label (e.g. a flattened "Regain ball possession 5") is a label cell, never a value.
  - a cell with the right labels is: correct (same fact); merged (the gold numbers plus other numbers, e.g. "55% 45%")
    or partial (some of the gold numbers only): neither credit nor contradiction; contradiction (any other non-empty
    value). Empty cells are missing.
  - locating: the output table, or the run of all tables on the fixture's pages, with the most credited tuples among
    tables on the fixture's pages; ties go to reading order. Credit is counted as a multiset (occurrences).
  - contradictions are counted over every output table on the fixture's pages, never only the located one (0.3.0, owner
    2026-11-06: before, every table of the document; weak keys then hit unrelated tables), and only for gold cells with
    a column label (a cell with no column label still counts for accuracy, never as a contradiction). Look-alike groups
    (fixtures sharing "group") are resolved by caption identity: an output table whose preceding text matches one
    member's caption best (>= threshold, strictly ahead of the other members) is that member; an unidentified table
    with the group's labels gets no credit, and a value counts as a contradiction there only if it matches no member.
    Members without captions are identified by their order on the page.
"""
import argparse, collections, functools, glob, hashlib, html.parser, json, os, random, re, statistics, sys
from datetime import datetime

from rapidfuzz import fuzz
from rapidfuzz.distance import Levenshtein

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import info_loss_score as ils  # noqa: E402  (normalization, tokenizer, run selection, page adapters)

ROOT = ils.ROOT
FIXTURES = os.path.join(ROOT, 'eval', 'results', 'gold-tables', 'fixtures')
OUT = os.path.join(ROOT, 'eval', 'results', 'scores', 'gold-table')
RES_OUT = None  # 0.7.0 --out: runs/, summary.json and summary.md go there (hybrid tools: ils.ADAPTERS covers them)
CONFIG = os.path.join(ROOT, 'eval', 'code', 'table_score_config.json')
NOW = datetime.now().astimezone().isoformat(timespec='seconds')
SPIKE_ANCHORS = {'A08': [1], 'A15': [8, 9], 'A55': [9]}


def load_config():
    cfg = json.load(open(CONFIG, encoding='utf-8'))
    return cfg, hashlib.sha256(ils.canon_json(cfg).encode()).hexdigest()[:8]


# ---------------------------------------------------------------- adapters: page text -> tables

class _HTMLTables(html.parser.HTMLParser):
    """Collects top-level <table> grids with rowspan/colspan expanded; nested tables are flattened into their cell."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.tables, self.depth, self.rows, self.row, self.cell = [], 0, None, None, None

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == 'table':
            self.depth += 1
            if self.depth == 1:
                self.rows = []
        elif self.depth == 1 and tag == 'tr':
            self.row = []
        elif self.depth == 1 and tag in ('td', 'th'):
            def span(k):
                try:
                    return max(1, min(int(a.get(k) or 1), 200))
                except ValueError:
                    return 1
            self.cell = {'text': [], 'rs': span('rowspan'), 'cs': span('colspan')}
        elif self.cell is not None and tag in ('br', 'p', 'div'):
            self.cell['text'].append(' ')

    def handle_endtag(self, tag):
        if tag == 'table':
            if self.depth == 1 and self.rows is not None:
                if self.row:
                    self.rows.append(self.row)
                self.tables.append(_expand(self.rows))
                self.rows, self.row, self.cell = None, None, None
            self.depth = max(0, self.depth - 1)
        elif self.depth == 1 and tag in ('td', 'th') and self.cell is not None and self.row is not None:
            self.row.append((''.join(self.cell['text']).strip(), self.cell['rs'], self.cell['cs']))
            self.cell = None
        elif self.depth == 1 and tag == 'tr' and self.row is not None:
            self.rows.append(self.row)
            self.row = None

    def handle_data(self, data):
        if self.cell is not None:
            self.cell['text'].append(data)


def _expand(rows):
    """[[(text, rowspan, colspan)]] -> rectangular grid of strings; a spanned cell repeats its text in every slot."""
    grid, pending = [], {}
    for r, row in enumerate(rows):
        out, c = [], 0
        cells = list(row)
        while cells or (r, c) in pending:
            if (r, c) in pending:
                out.append(pending.pop((r, c)))
                c += 1
                continue
            text, rs, cs = cells.pop(0)
            for dc in range(cs):
                out.append(text)
                for dr in range(1, rs):
                    pending[(r + dr, c + dc)] = text
            c += cs
        grid.append(out)
    for (r, c), text in sorted(pending.items()):  # rowspans past the last row
        while len(grid) <= r:
            grid.append([])
        grid[r] += [''] * (c - len(grid[r])) + [text]
    w = max((len(x) for x in grid), default=0)
    return [x + [''] * (w - len(x)) for x in grid]


HTML_TABLE = re.compile(r'<table\b.*?</table\s*>', re.S | re.I)
PIPE_SEP = re.compile(r'^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$')


def _pipe_cells(line):
    s = line.strip()
    if s.startswith('|'):
        s = s[1:]
    if s.endswith('|'):
        s = s[:-1]
    return [c.strip() for c in re.split(r'(?<!\\)\|', s)]


def tables_from_text(text):
    """Page text -> [(start_offset, end_offset, grid)] in reading order. Markdown pipe tables need a separator row;
    HTML tables may sit anywhere (including inside Markdown)."""
    found = []
    for m in HTML_TABLE.finditer(text):
        p = _HTMLTables()
        p.feed(m.group(0))
        p.close()
        for g in p.tables:
            if g and any(any(c for c in row) for row in g):
                found.append((m.start(), m.end(), g))
    masked = HTML_TABLE.sub(lambda m: '\n' * m.group(0).count('\n'), text)
    lines = masked.split('\n')
    offs, o = [], 0
    for ln in lines:
        offs.append(o)
        o += len(ln) + 1
    i = 0
    while i < len(lines) - 1:
        if '|' in lines[i] and PIPE_SEP.match(lines[i + 1]) and '|' in lines[i + 1]:
            rows = [_pipe_cells(lines[i])]
            j = i + 2
            while j < len(lines) and '|' in lines[j] and lines[j].strip():
                rows.append(_pipe_cells(lines[j]))
                j += 1
            w = max(len(r) for r in rows)
            found.append((offs[i], offs[j - 1] + len(lines[j - 1]), [r + [''] * (w - len(r)) for r in rows]))
            i = j
        else:
            i += 1
    found.sort(key=lambda x: x[0])
    return found


def _text_lines(s):
    return [ln.strip() for ln in HTML_TABLE.sub('\n|table|\n', s).split('\n') if ln.strip()]


def context_before(text, start, lines=4):
    """Up to `lines` non-empty lines before a table in the document text (across page breaks, stopping at another
    table), for caption identity."""
    out = []
    for ln in reversed(_text_lines(text[:start])):
        if ln.count('|') >= 2:
            break
        out.append(ln)
        if len(out) >= lines:
            break
    return ' '.join(reversed(out))


def context_after(text, end, lines=2):
    """Up to `lines` non-empty lines after a table (stopping at another table): captions printed below a table."""
    out = []
    for ln in _text_lines(text[end:]):
        if ln.count('|') >= 2:
            break
        out.append(ln)
        if len(out) >= lines:
            break
    return ' '.join(out)


def document_tables(pages):
    """{page: [text parts]} -> [{'page', 'index' (reading order in the document), 'grid', 'context', 'context_after'}]
    over the whole document text, so a caption at the foot of one page reaches a table at the head of the next."""
    parts, spans, o = [], [], 0
    for p in sorted(pages):
        t = '\n\n'.join(pages[p])
        parts.append(t)
        spans.append((p, o))
        o += len(t) + 2
    doc = '\n\n'.join(parts)
    out = []
    for p, base in spans:
        text = parts[[s[0] for s in spans].index(p)]
        for start, end, grid in tables_from_text(text):
            out.append({'page': p, 'index': len(out), 'grid': grid, 'context': context_before(doc, base + start),
                        'context_after': context_after(doc, base + end)})
    return out


# ---------------------------------------------------------------- values and labels

def norm_label(s):
    """§1 normalization, casefolded; TeX sub/superscript markup dropped, so 'C_C^{w1}' = 'C_Cʷ¹' (NFKC: 'C_Cw1') = 'CCw1'"""
    return re.sub(r'\s+', ' ', re.sub(r'[_^{}]', '', ils.normalize(s or ''))).strip().casefold()


def value_key(s, conv):
    """(numbers, words) after §1/§2; words are casefolded."""
    nums, words = ils.tokenize(ils.normalize(s or ''), conv)
    return tuple(nums), tuple(w.casefold() for w in words)


# 0.2.0: cells that say "no value" in different words
NO_VALUE = {(), ('n', 'a'), ('na',), ('nil',), ('none',), ('nd',), ('n', 'd')}


_SUP = str.maketrans('⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺', '0123456789-+')
_LATEX_CMD = {'cdot': '·', 'times': '×', 'pm': '±', 'mu': 'µ', 'circ': '°', 'degree': '°', 'le': '≤', 'ge': '≥',
              'leq': '≤', 'geq': '≥', 'rho': 'ρ', 'alpha': 'α', 'beta': 'β', 'Delta': 'Δ', 'delta': 'δ', '%': '%'}


def _math(x):
    """0.6.2: one $...$ math span as it renders: font commands unwrapped, commands as their symbols, spaces dropped
    (math mode does not render them), then operators spaced again for the tokenizer"""
    x = re.sub(r'\\(?:mathrm|mathsf|mathtt|mathbf|mathit|operatorname|text|textrm)\s*\{([^{}]*)\}', r'\1', x)
    x = re.sub(r'\\([A-Za-z]+|%)', lambda k: ' ' + _LATEX_CMD.get(k.group(1), '') + ' ', x)
    x = re.sub(r'([\^_])\s*\{([^{}]*)\}', lambda k: k.group(1) + k.group(2), x)
    # '{,}' is the decimal comma ('101{,}325'); a space the source puts after a plain comma is kept ('(73.2, 0.0)'
    # stays two numbers, A18; '1,2,3,4' stays as written, A59)
    x = re.sub(r'\{\s*,\s*\}', '\x00', x)
    # 0.6.4: a span with every token spaced ('7 , 3 2 0', MinerU pipeline) has no meaningful spaces at all
    x = re.sub(r'\s+' if re.search(r'\d\s+\d', x) else r'(?<!,)\s+', '', x).replace('\x00', ',')
    x = x.replace('{', '').replace('}', '')
    return re.sub(r'([·×±≤≥])', r' \1 ', x)


def _notation(s):
    """0.6.0 (owner, 2026-11-07, option a): LaTeX and Unicode spellings of one unit or formula are format
    ('$J \\cdot K^{-1}$' = 'J · K⁻¹', A84 p5)"""
    if not s:
        return s
    # Unicode superscripts -> '^' form, keeping their sign ('K⁻¹' -> 'K^-1')
    s = re.sub(r'[⁻⁺]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+', lambda m: '^' + m.group(0).translate(_SUP), s)
    # a power of ten whose superscript was flattened ('1,818 × 10-3' for '× 10⁻³', A84 p7)
    s = re.sub(r'([×x·]\s*10)\s*([-−])\s*(?=\d)', r'\1^-', s)
    # a unit exponent whose superscript was flattened: one digit after a letter and a minus ('s-2' for 's⁻²', A84 p5)
    s = re.sub(r'(?<=[A-Za-zµΩ])[-−](?=\d(?!\d))', '^-', s)
    if '$' in s or '\\' in s:
        # 0.6.2: spaces inside $...$ math are not rendered ('$2 8 . 9 6 4$' shows as 28.964, MinerU pipeline, A84 p5);
        # command names keep a boundary
        s = re.sub(r'\$([^$]*)\$', lambda m: _math(m.group(1)), s)
        s = s.replace('$', '')
        s = re.sub(r'\\(?:mathrm|text|mathit|mathbf|operatorname)\s*\{([^{}]*)\}', r'\1', s)
        s = re.sub(r'\\([A-Za-z]+|%)', lambda m: _LATEX_CMD.get(m.group(1), m.group(0)), s)
        s = re.sub(r'([\^_])\{([^{}]*)\}', r'\1\2', s)
        s = s.replace('\\,', ' ').replace('\\ ', ' ').replace('{', '').replace('}', '')
    return s


def footnote_key(s, conv):
    """0.6.0 (owner, option a): the fact key of a text cell read without footnote markers -- one digit (or superscript
    digit) right after a word of 3+ letters, when those are the cell's only digits ('Effectiveness1.' = 'Effectiveness.',
    A04). Compared only with gold text that has no number, so 'Phase2' still differs from 'Phase3'. None if no marker."""
    t = re.sub(r'(?<=[^\W\d_]{3})[\d¹²³⁴⁵⁶⁷⁸⁹](?=[\s.,;:)\]]|$)', '', s or '')
    # 0.6.4: a superscript digit stuck to any non-space character is a footnote marker too ('+²' for '+', A78)
    t = re.sub(r'(?<=\S)[¹²³⁴⁵⁶⁷⁸⁹⁰]+', '', t)
    if t == (s or '') or re.search(r'[\d¹²³⁴⁵⁶⁷⁸⁹⁰]', t):
        return None
    return fact_key(t, conv)


def fact_key(s, conv):
    """what a cell asserts (0.2.0): its numbers when it has any -- units, currency, footnote letters and other words
    around them are format ('12.5 m', '€ 1,234', '1,234 (a)' all say the gold '12.5' / '1,234'); otherwise its words,
    with every "no value" spelling ('-', '—', 'n/a', 'nil') one key."""
    # 0.5.1: a sign set apart from its number ('- 950', A84) is still its sign: the space is format
    s = re.sub(r'^\s*[-−–]\s+(?=\d)', '-', s or '')
    s = _notation(s)
    nums, words, meta = ils.tokenize_ex(ils.normalize(s), conv)
    if nums:
        return ('n', tuple(nums), tuple(i in meta['paren_at'] for i in range(len(nums))))
    words = tuple(w.casefold() for w in words)
    return ('w', () if words in NO_VALUE else words, ())


def _unparen(k):
    return tuple((x[0], 1, x[2], x[3]) if p else x for x, p in zip(k[1], k[2]))


def same_fact(a, b):
    """fact keys a and b say the same thing: equal, or a number made negative by parentheses alone stands where the
    other side has the same positive number ('20.6 (1.2)' = '20.6 ± 1.2'; '(1,234)' = '-1,234'; '-5' != '5')"""
    if a[0] != b[0] or len(a[1]) != len(b[1]):
        return False
    if a[0] == 'w':
        return a[1] == b[1]
    return all(x == y or (px and y == (x[0], 1, x[2], x[3])) or (py and x == (y[0], 1, y[2], y[3]))
               for x, y, px, py in zip(a[1], b[1], a[2], b[2]))


def find_fact(vk, keys):
    return next((w for w in keys if same_fact(vk, w)), None)


def classify(cell, gold, conv):
    """'empty' | 'correct' | 'merged' | 'partial' | 'contradiction'. Merged: the gold numbers plus others ('55% 45%');
    partial: some of the gold numbers and nothing else ('12.5' for '12.5 (3.1)'); neither is credit or a wrong fact."""
    if not norm_label(cell):
        return 'empty'
    ck, gk = fact_key(cell, conv), fact_key(gold, conv)
    if same_fact(ck, gk):
        return 'correct'
    if gk[0] == 'w' and ck[0] == 'n':
        fk = footnote_key(cell, conv)
        if fk is not None and same_fact(fk, gk):
            return 'correct'
    # 0.5.1: a cell with neither digits nor letters that is not a dash (':', '±', OCR debris, A84 and A53) asserts no
    # value: missing, not a wrong fact; a dash or 'n/a' still asserts 'no value'
    if gk[0] == 'n' and not re.search(r'[^\W_]', cell) and cell.strip() not in ('-', '–', '—', '−', '--'):
        return 'empty'
    # 0.6.0 (owner, option a): a text cell holding the gold words plus others is merged, as for numbers ('Random
    # Random ... Pre-trained (MAMP)' for 'Random', rows collapsed into one cell, A20 p7)
    if gk[0] == 'w' and gk[1]:
        cw = tuple(w.casefold() for w in ils.tokenize_ex(ils.normalize(_notation(cell)), conv)[1])
        n = len(gk[1])
        if len(cw) > n and any(cw[i:i + n] == gk[1] for i in range(len(cw) - n + 1)):
            return 'merged'
    if ck[0] == gk[0] == 'n':
        C, G = collections.Counter(_unparen(ck)), collections.Counter(_unparen(gk))
        if len(ck[1]) > len(gk[1]) and not (G - C):
            return 'merged'
        if len(ck[1]) < len(gk[1]) and not (C - G):
            return 'partial'
    return 'contradiction'


def label_sim(label, cell):
    """fuzzy containment score: whole cell (also with spaces removed: rotated text such as 'PS V'), or the best word
    window of the label's length"""
    if not label or not cell:
        return 0.0
    s = max(Levenshtein.normalized_similarity(label, cell),
            Levenshtein.normalized_similarity(label.replace(' ', ''), cell.replace(' ', '')))
    lw, cw = label.split(), cell.split()
    k = len(lw)
    if len(cw) > k:
        s = max([s] + [Levenshtein.normalized_similarity(label, ' '.join(cw[i:i + k])) for i in range(len(cw) - k + 1)])
    return s


@functools.lru_cache(maxsize=None)
def whole_label(cell, cands, thr):
    """0.5.0: the candidate this cell is as a whole (whole-cell similarity, no word window), or None"""
    if not cell:
        return None
    # ties after removing spaces go to the exact spelling: gold may tell two columns apart by a space alone
    # ('ES ±90% CL' and 'ES ± 90% CL', A40 p27)
    sc = sorted(((max(Levenshtein.normalized_similarity(c, cell),
                      Levenshtein.normalized_similarity(c.replace(' ', ''), cell.replace(' ', ''))),
                  Levenshtein.normalized_similarity(c, cell), len(c), c)
                 for c in cands), reverse=True)
    if not sc or sc[0][0] < thr or (len(sc) > 1 and sc[1][:3] == sc[0][:3]):
        return None
    return sc[0][3]


@functools.lru_cache(maxsize=None)
def best_label(cell, cands, thr):
    """the candidate label this cell names (highest score >= thr, then the longer label: 'Offensive Midfield' over
    'Offensive'; a tie on both names none), or None. Choosing the best candidate rather than any above the threshold
    keeps 'Offensive …' and 'Defensive …' (similarity 0.88) apart."""
    if not cell:
        return None
    sc = sorted(((label_sim(c, cell), len(c), c) for c in cands), reverse=True)
    if not sc or sc[0][0] < thr or (len(sc) > 1 and sc[1][:2] == sc[0][:2]):
        return None
    return sc[0][2]


class Grid:
    def __init__(self, grid):
        self.raw = grid
        self.n = [[norm_label(c) for c in row] for row in grid]
        self.h, self.w = len(grid), max((len(r) for r in grid), default=0)
        self.ctx_parent = None  # per row: {parent level: group label named by the heading above the table} (0.5.1)


def heading_parents(g, context, L, thr, cap_thr):
    """0.5.1: row groups of the levels no cell of grid g names, read from the caption context printed just above the
    table (as for look-alike captions: partial match >= cap_thr, strictly ahead of the other groups of that level).
    A84 prints 'Values in terms of geometrical altitude.' above each page's table, never inside it."""
    ctx, out = norm_label(context or ''), {}
    for level, cands in enumerate(L['parents']):
        if not ctx or not cands or any(best_label(x, cands, thr) for row in g.n for x in row if x):
            continue
        sc = sorted(((fuzz.partial_ratio(p, ctx), p) for p in cands), reverse=True)
        if sc[0][0] >= cap_thr and (len(sc) == 1 or sc[0][0] > sc[1][0]):
            out[level] = L['alias'].get(sc[0][1], sc[0][1])
    return out


def value_columns(g, L, thr):
    """0.4.0 (owner D7, 2026-11-06): the columns of grid g that some cell names with a gold column label (any level).
    A row label is read only from the other columns, the row's label cells; with no column header in the table, every
    column is a label column (as before 0.4.0). 0.4.1: the label columns (most distinct row labels, or half as many without repeats) never are."""
    # 0.4.3: only column labels that are not also row labels mark a value column; in a confusion or correlation matrix
    # (rows and columns both 'fail'/'success', A58) the stub would otherwise read as values
    cands = tuple(sorted({x for lv in L['cols'] for x in lv} - set(L['leaves'])))
    if not cands:
        return frozenset()
    # 0.4.1: the label columns are never value columns, however their cells read. A label column names many distinct
    # row labels (the most of any column; ties are all label columns); a value column only meets a row label by
    # chance (a frequency of 1). Without this, a short column label inside a row label ('Type' in 'Pass type name'),
    # a spanning header repeated over the stub, or a stub with its own gold column label ('H, m') made the stub a
    # value column and no row could be found.
    named = [[x for x in (best_label(g.n[i][j], L['leaves'], thr) for i in range(g.h) if j < len(g.n[i])) if x]
             for j in range(g.w)]
    distinct = [len(set(x)) for x in named]
    top = max(distinct, default=0)
    lvals = L.get('leaf_values', {})

    def row_backed(j):
        # share of the cells of column j naming a row label whose row holds most of that row's gold values elsewhere
        hits = tot = 0
        for i in range(g.h):
            if j >= len(g.n[i]):
                continue
            lab = best_label(g.n[i][j], L['leaves'], thr)
            if not lab:
                continue
            tot += 1
            vals = lvals.get(L['alias'].get(lab, lab), ())
            row = {g.n[i][k] for k in range(len(g.n[i])) if k != j}
            hits += bool(vals) and len(vals & row) * 2 >= len(vals)  # most of the row's gold values, not one chance '1'
        return hits / tot if tot else 0.0
    # side-by-side label/value pairs (A61: 23, 26, 26, 26 row labels) and leaves split over two columns (A56) are all
    # label columns: at least 2 distinct row labels, hardly a repeat (a label column names each row once; a frequency column repeats 1, 2, 1), and the row
    # beside each named label holds that row's gold values (a cumulative-frequency column reading 3, 7, 10 does not)
    label_cols = {j for j in range(g.w) if top and (distinct[j] == top or (
        distinct[j] >= 2 and distinct[j] >= 0.8 * len(named[j]) and row_backed(j) >= 0.5))}
    # a value column is marked by a header: a cell that is a column label as a whole, not one holding it among other
    # words (a caption row 'Criteria, sub-criteria and categories of …' spanning the stub, A56)
    def header(cell):
        return bool(cell) and any(max(Levenshtein.normalized_similarity(c, cell),
                                      Levenshtein.normalized_similarity(c.replace(' ', ''), cell.replace(' ', ''))) >= thr
                                  for c in cands)
    return frozenset(j for j in range(g.w) if j not in label_cols
                     and any(header(g.n[i][j]) for i in range(g.h) if j < len(g.n[i])))


def _last_col(g):
    if not hasattr(g, '_last'):
        g._last = max((j for row in g.n for j, x in enumerate(row) if x), default=-1)
    return g._last


def row_leaf(g, r, c, L, thr, vcols):
    """The row leaf output cell (r, c) sits in (see cell_labelled); it depends on the cell only, not on the gold tuple."""
    def nm(x, cands):
        b = best_label(x, cands, thr)
        return L['alias'].get(b, b)
    leaf = None
    # 0.6.0 (owner, option a; replaces the 0.5.1 right-to-left rule): when a table's first column holds values, a value
    # directly followed by a label cell belongs to that label: 'value | label' pairs (A61, right-to-left pages in visual
    # order), 'Rank | Team | ...' halves side by side (A23), 'No. | Name | ...' (A59)
    if 0 in vcols and c + 1 < g.w and c + 1 not in vcols:
        leaf = nm(g.n[r][c + 1], L['leaves'])
        if leaf:
            return leaf
    near_side, far_side = range(c - 1, -1, -1), range(c + 1, g.w)
    for j in near_side:
        if j in vcols:
            continue
        leaf = nm(g.n[r][j], L['leaves'])
        if leaf:
            break
    if leaf is None:
        leaf = next((x for x in (nm(g.n[r][j], L['leaves']) for j in far_side if j not in vcols) if x), None)
    return leaf


def cell_labelled(g, r, c, rpath, cpath, L, thr, vcols=frozenset(), leaf_known=False, strict=False):
    """Does output cell (r, c) carry the row path and column path? L holds the fixture's label vocabularies.
    Row leaf (0.4.0: only cells outside vcols, the value columns, can name it): the nearest such cell to the left that
    names a row leaf must name this one (a row may hold two label/value pairs side by side); with none to the left, any
    such cell of the row may. Column labels: each level must be named by
    some cell of the column. Row parents: named in the row, or by the nearest cell above (columns nearest-left first)
    that names a parent of that level; a column label may also be named by the column's cells above joined top-down (a
    header printed on two rows). Aliases name their label."""
    def nm(x, cands):
        b = best_label(x, cands, thr)
        return L['alias'].get(b, b)
    # leaf_known: the caller already checked row_leaf (scan_table precomputes it per cell)
    if not leaf_known and row_leaf(g, r, c, L, thr, vcols) != (rpath[-1] if rpath else None):
        return False  # an empty row path (a row no printed cell names): no leaf in the row
    above = ' '.join(g.n[i][c] for i in range(r) if g.n[i][c])  # a header wrapped onto two rows: 'Treadmill' / '(km/h)'
    for level, lab in enumerate(cpath):
        # 0.5.0: the nearest cell above that names a column label of this level must name this one (a tool stacking
        # several header blocks in one table, A36 p3, put 'Bola Rolando' over the 'Goleiros' block below it); with
        # none above, any cell of the column may, as before
        # headers are whole cells: a value '7 Paris' above must not read as the header 'Paris' (A21 'Season high')
        near = None
        for i in range(r - 1, -1, -1):
            x = whole_label(g.n[i][c], L['cols'][level], thr)
            # a cell holding a number its label lacks is a value ('7 Paris'), not a header
            if x and (not re.search(r'\d', g.n[i][c]) or re.search(r'\d', x)):
                x = L['alias'].get(x, x)
                if any(x == o for k, o in enumerate(cpath) if k != level):
                    continue  # a header of another level of this path (ragged depths: 'n (%)', A36)
                near = x
                block = [g.n[i][c]]  # 0.5.1: the header cells stacked directly on it, read top-down
                for k in range(i - 1, -1, -1):
                    if not g.n[k][c] or re.search(r'\d', g.n[k][c]) or all(x == g.n[k][c] for x in g.n[k]):
                        break  # a header spanning the whole row is the table's title, not half of this one (A107)
                    block.insert(0, g.n[k][c])
                break
        if near is not None:
            # a header printed on two rows whose lower half is itself a label ('Cumulative' / 'Frequency', A66 p50;
            # 'Relative Frequency' / 'Frequency', A66 p41): the stacked block is the header, read as a whole
            # only a label the lower cell is part of ('Conventional' over 'Z' is a spanning header, not 'Conventional
            # Z', A54)
            if len(block) > 1:
                joined = nm(' '.join(block), L['cols'][level])
                if joined and set(near.split()) <= set(joined.split()):
                    near = joined
            if near != lab:
                return False
        # 0.6.4: strict (contradictions): only cells above; a label only below the cell (axis labels under a figure,
        # A57) counts for accuracy, like an unlabelled cell since 0.3.0, never as a contradiction (a transposed table,
        # A22 p35, read its header 'Intervention Type' as the value of the 'Save & Retain' printed under it)
        elif not (any(nm(g.n[i][c], L['cols'][level]) == lab for i in (range(r) if strict else range(g.h)) if i != r)
                  or nm(above, L['cols'][level]) == lab):
            return False
    for level, lab in enumerate(rpath[:-1]):
        # row parents (group labels) are searched as before 0.4.0: D7 is about the row leaf, and a group label often
        # sits over a column a spanning header made a value column (A59 'Sandefjord', A90 'Left-footed players')
        if any(nm(g.n[r][j], L['parents'][level]) == lab for j in range(g.w) if j != c):
            continue
        # the veto takes only a cell that is a group label as a whole ('Into the attacking third' holds 'Attacking')
        own = {L['alias'].get(x, x) for x in (whole_label(g.n[r][j], L['parents'][level], thr) for j in range(g.w) if j != c) if x}
        if own:
            return False  # 0.5.0: the row names its own, different group ('SGT (s)'): never borrow one from above (A53)
        # 0.5.1: a table with no cell naming a group of this level takes it from the heading printed just above it
        nearest = g.ctx_parent[r].get(level) if g.ctx_parent else None
        for i in range(r - 1, -1, -1) if nearest is None else ():
            # 0.6.2: first the cell's own column, where only a cell that is a group label as a whole counts (A59
            # 'Sandefjord' over column 0, 'Rosenborg' over the second half; not a garbled 'Offensive ... 1', A55)
            x = whole_label(g.n[i][c], L['parents'][level], thr)
            if x and not re.search(r'\d', g.n[i][c]):
                nearest = L['alias'].get(x, x)
                break
            for j in range(c - 1, -1, -1):
                nearest = nm(g.n[i][j], L['parents'][level])
                if nearest:
                    break
            if nearest:
                break
        if nearest != lab:
            return False
    return True


# ---------------------------------------------------------------- fixtures

def load_fixtures(include_provisional, only=None):
    fx = []
    for f in sorted(glob.glob(os.path.join(FIXTURES, '*.json'))):
        d = json.load(open(f, encoding='utf-8'))
        if only and d['fixture_id'] not in only:
            continue
        if d.get('status') != 'gold' and not include_provisional:
            continue
        fx.append(prepare_fixture(d))
    return fx


def prepare_fixture(d):
    d = dict(d)
    d['_tuples'] = [dict(t, rn=[norm_label(x) for x in t['row']], cn=[norm_label(x) for x in t['col']]) for t in d['tuples']]
    rdepth = max((len(t['rn']) for t in d['_tuples']), default=0)
    cdepth = max((len(t['cn']) for t in d['_tuples']), default=0)
    # aliases: other names the same document prints for a label (e.g. a notation list "DTC: Decision Tree Classifier")
    alias = {norm_label(a): norm_label(k) for k, al in (d.get('aliases') or {}).items() for a in al}

    def vocab(labels):
        return tuple(sorted(set(labels) | {a for a, k in alias.items() if k in labels}))
    d['_labels'] = {'alias': alias,
                    'leaves': vocab({t['rn'][-1] for t in d['_tuples'] if t['rn']}),
                    'parents': [vocab({t['rn'][k] for t in d['_tuples'] if len(t['rn']) > k + 1}) for k in range(rdepth)],
                    'cols': [vocab({t['cn'][k] for t in d['_tuples'] if len(t['cn']) > k}) for k in range(cdepth)]}
    lv = collections.defaultdict(set)
    for t in d['_tuples']:
        if t['rn'] and norm_label(t['value']):
            lv[t['rn'][-1]].add(norm_label(t['value']))
    d['_labels']['leaf_values'] = dict(lv)  # 0.4.1: tells a second label column from a column of chance matches
    d['_caption'] = norm_label(d.get('caption') or '')
    return d


# ---------------------------------------------------------------- scoring one fixture against one output document

def group_or_header(cell, L, thr):
    """0.5.0: a cell that is, as a whole, a row group or column label and holds no number is a label, never a value (a
    section row 'Time and possession' spanning the table, A21)"""
    if not cell or re.search(r'\d', cell):
        return False
    if '_label_set' not in L:
        L['_label_set'] = tuple(sorted({x for lv in L['parents'] for x in lv} | {x for lv in L['cols'] for x in lv}))
    return whole_label(cell, L['_label_set'], thr) is not None


def scan_table(fx, g, conv, thr, keys=None, strict=False):
    """For each gold key -> list of (classification, output value) of the labelled cells in grid g."""
    hits = collections.defaultdict(list)
    vcols = value_columns(g, fx['_labels'], thr)
    # 0.5.1: a row whose cells all repeat one text is a spanning caption or group row, not a data row (a caption
    # '... TOMA 1' spread over every column read as row '1', A66 p41)
    spanning = {r for r in range(g.h) if g.w > 1 and re.search(r'[^\W\d_]', g.raw[r][0])
                and all(x == g.raw[r][0] for x in g.raw[r])}
    # 0.6.4: a header row repeated inside the table is not a data row: at least 2 and half of its cells are, as a
    # whole, column labels without numbers (A22 p12 pass matrix, A22 p35)
    L = fx['_labels']
    if '_col_set' not in L:
        L['_col_set'] = tuple(sorted({x for lv in L['cols'] for x in lv}))
    for r in range(g.h):
        cells = [x for x in g.n[r] if x]
        hdr = sum(1 for x in cells if not re.search(r'\d', x) and whole_label(x, L['_col_set'], thr))
        if hdr >= 2 and 2 * hdr >= len(cells):
            spanning.add(r)
    # candidate value cells, grouped by the row leaf they sit in (computed once per cell, not once per gold tuple)
    by_leaf = collections.defaultdict(list)
    for r in range(g.h):
        if r in spanning:
            continue
        for c in range(len(g.raw[r])):
            # a label cell is never a value; since 0.4.0 a cell in a value column is a value even when it reads
            # like a row label (a frequency of 1 in a table whose rows are numbered 1, 2, 3)
            if g.raw[r][c] and (c in vcols or not best_label(g.n[r][c], fx['_labels']['leaves'], thr)) \
                    and not group_or_header(g.n[r][c], fx['_labels'], thr):
                by_leaf[row_leaf(g, r, c, fx['_labels'], thr, vcols)].append((r, c))
    for t in fx['_tuples']:
        k = (tuple(t['rn']), tuple(t['cn']))
        if keys is not None and k not in keys:
            continue
        if k in hits:
            continue
        hits[k] = []
        for r, c in by_leaf.get(t['rn'][-1] if t['rn'] else None, ()):
            if cell_labelled(g, r, c, t['rn'], t['cn'], fx['_labels'], thr, vcols, leaf_known=True, strict=strict):
                hits[k].append((r, c, g.raw[r][c]))
    return hits


def gold_by_key(fx):
    by = collections.defaultdict(list)
    for t in fx['_tuples']:
        by[(tuple(t['rn']), tuple(t['cn']))].append(t)
    return by


def text_rows(fx, pages, conv, thr):
    """0.2.0: a table row printed as a plain-text line keeps its relationships when the line is unambiguous: it starts
    with one row label (a leaf with a single row path in the fixture) and then carries exactly the numbers of that gold
    row, in the gold column order. Returns gold key -> [fact keys] of the values it carries; a value that differs from
    gold is simply not credited (a plain-text line never makes a contradiction). Tables are masked out; look-alike
    group members are skipped, because a plain line cannot say which member it belongs to."""
    out = collections.defaultdict(list)
    if fx.get('group'):
        return out
    rows = collections.OrderedDict()
    for t in fx['_tuples']:
        if t['rn']:
            rows.setdefault((tuple(t['rn']), t.get('occ', 1)), []).append(t)
    by_leaf = collections.defaultdict(list)
    for (rn, occ), ts in rows.items():
        keys = [fact_key(t['value'], conv) for t in ts]
        if all(k[0] == 'n' for k in keys) and len({(tuple(t['rn']), tuple(t['cn'])) for t in ts}) == len(ts):
            by_leaf[rn[-1]].append((rn, ts, keys))
    alias = fx['_labels']['alias']
    leaves = tuple(sorted(set(by_leaf) | {a for a, k in alias.items() if k in by_leaf}))
    for p in fx['pages']:
        text = '\n\n'.join((pages or {}).get(p, []))
        for a, b, _ in reversed(tables_from_text(text)):
            text = text[:a] + '\n' * text[a:b].count('\n') + text[b:]
        for line in text.split('\n'):
            s = ils.normalize(line)
            starts = [m.start() for m in ils.NUM_RE.finditer(s)]
            nums, _, meta = ils.tokenize_ex(s, conv)
            flags = [i in meta['paren_at'] for i in range(len(nums))]
            for i, st in enumerate(starts):
                lab = best_label(norm_label(s[:st].rstrip(' -+(')), leaves, thr)
                if not lab:
                    continue
                lab = alias.get(lab, lab)
                cands = by_leaf[lab]
                if len({rn for rn, _, _ in cands}) != 1:
                    break  # the leaf names rows under different parents: ambiguous in plain text
                rn, ts, keys = cands[0]
                rest, rflags = nums[i:], flags[i:]
                if len(rest) != sum(len(k[1]) for k in keys):
                    break
                j = 0
                for t, k in zip(ts, keys):
                    got = ('n', tuple(rest[j:j + len(k[1])]), tuple(rflags[j:j + len(k[1])])); j += len(k[1])
                    if same_fact(got, k):
                        out[(tuple(t['rn']), tuple(t['cn']))].append(k)
                break
    return out


def credit(fx, tables, conv, thr, certain_only, text=None):
    """multiset credit of a fixture over a list of Grids: per gold key, min(gold occurrences, correct cells);
    text: text_rows() values, credited like cells (0.2.0)"""
    by = gold_by_key(fx)
    ok = merged = 0
    cells = collections.defaultdict(list)
    for g in tables:
        for k, hs in scan_table(fx, g, conv, thr).items():
            cells[k] += hs
    for k, ts in by.items():
        ts = [t for t in ts if not (certain_only and t.get('uncertain'))]
        if not ts:
            continue
        want = collections.Counter(fact_key(t['value'], conv) for t in ts)
        got = collections.Counter(vk for vk in (text or {}).get(k, []) if vk in want)
        m = 0
        for _, _, v in cells.get(k, []):
            w = find_fact(fact_key(v, conv), want)
            if w is None and fact_key(v, conv)[0] == 'n':  # 0.6.0: footnote marker on a text cell
                fk = footnote_key(v, conv)
                w = find_fact(fk, [x for x in want if x[0] == 'w']) if fk is not None else None
            if w is not None:
                got[w] += 1
            elif any(classify(v, t['value'], conv) == 'merged' for t in ts):
                m += 1
        ok += sum(min(n, got[vk]) for vk, n in want.items())
        merged += min(m, sum(want.values()) - sum(min(n, got[vk]) for vk, n in want.items()))
    return ok, merged


def identify(doc_tables, members, thr_caption):
    """look-alike group: output table index -> member fixture_id (or None when unidentified).
    1. caption in the lines before the table (across page breaks), else in the lines after it: the member whose
       caption matches best (>= threshold, strictly ahead of the other members);
    2. reading order: on a page where the still-unidentified group tables are exactly as many as the still-unclaimed
       members whose table starts there, they are paired in order (a tool that drops captions but keeps the tables in
       place keeps their identity; a reordered pair then shows as contradictions)."""
    ids = {}
    with_caps = [m for m in members if m['_caption']]

    def by_caption(ctx):
        ctx = norm_label(ctx)
        if not ctx or not with_caps:
            return None
        sc = sorted(((fuzz.partial_ratio(m['_caption'], ctx), m['fixture_id']) for m in with_caps), reverse=True)
        if sc[0][0] >= thr_caption and (len(sc) == 1 or sc[0][0] > sc[1][0]):
            return sc[0][1]
        return None
    for t in doc_tables:
        ids[t['index']] = by_caption(t['context']) or by_caption(t.get('context_after', ''))
    claimed = set(ids.values())
    order = sorted(members, key=lambda m: (m['pages'][0], m.get('page_order', 0), m['fixture_id']))
    for page in sorted({m['pages'][0] for m in members}):
        free = [m['fixture_id'] for m in order if m['pages'][0] == page and m['fixture_id'] not in claimed]
        open_t = [t['index'] for t in doc_tables if t['page'] == page and ids[t['index']] is None]
        if free and len(free) == len(open_t):
            ids.update(zip(open_t, free))
    return ids


def group_like(fx, g, conv, thr):
    hits = scan_table(fx, g, conv, thr)
    return sum(1 for v in hits.values() if v) >= max(1, len(hits) // 3)


def score_fixture(fx, doc_tables, group_members, conv, cfg, pages=None, peers=()):
    """pages: {page: [text parts]} of the output, for plain-text rows (text_rows, 0.2.0); peers: the other gold
    fixtures of the document sharing a page (0.5.0: their tables are not contradictions of this one)"""
    thr = cfg['label_similarity']
    grids = {t['index']: Grid(t['grid']) for t in doc_tables}
    if any(fx['_labels']['parents']):
        for t in doc_tables:
            if t['page'] in fx['pages']:
                g = grids[t['index']]
                hp = heading_parents(g, t.get('context'), fx['_labels'], thr, cfg['caption_similarity'])
                g.ctx_parent = [hp] * g.h if hp else None
    gold_n = sum(1 for t in fx['_tuples'])
    gold_certain = sum(1 for t in fx['_tuples'] if not t.get('uncertain'))
    rec = {'fixture_id': fx['fixture_id'], 'anchor_id': fx['anchor_id'], 'pages': fx['pages'], 'tags': fx.get('tags', []),
           'status': fx.get('status'), 'sample': fx.get('sample'), 'group': fx.get('group'),
           'gold_tuples': gold_n, 'gold_certain': gold_certain, 'output_tables_in_document': len(doc_tables)}

    # look-alike identity
    identity = None
    if fx.get('group'):
        like = [t for t in doc_tables if group_like(fx, grids[t['index']], conv, thr) or
                any(group_like(m, grids[t['index']], conv, thr) for m in group_members)]
        identity = identify(like, group_members, cfg['caption_similarity'])
        rec['identified_tables'] = sorted(i for i, v in identity.items() if v == fx['fixture_id'])
        rec['unidentified_group_tables'] = sorted(i for i, v in identity.items() if v is None)

    # locate
    on_pages = [t for t in doc_tables if t['page'] in fx['pages']]
    if identity is not None:
        on_pages = [t for t in on_pages if identity.get(t['index']) == fx['fixture_id']]
    cands = [([t['index']], [grids[t['index']]]) for t in on_pages]
    if len(fx['pages']) > 1 and len(on_pages) > 1:
        cands.append(([t['index'] for t in on_pages], [grids[t['index']] for t in on_pages]))
        # 0.5.1: the same tables stacked in reading order as one table, so a section heading printed once carries
        # over to the continuation pages (A84: six pages, two sections, each heading printed once)
        w = max(grids[t['index']].w for t in on_pages)
        st = Grid([row + [''] * (w - len(row)) for t in on_pages for row in grids[t['index']].raw])
        if any(grids[t['index']].ctx_parent for t in on_pages):
            st.ctx_parent = [p for t in on_pages for p in (grids[t['index']].ctx_parent or [{}] * grids[t['index']].h)]
        cands.append(([t['index'] for t in on_pages], [st]))
    best = None
    for idx, gs in cands:
        ok, _ = credit(fx, gs, conv, thr, certain_only=True)
        key = (ok, -len(idx), -idx[0])
        if best is None or key > best[0]:
            best = (key, idx, gs)
    tr = text_rows(fx, pages, conv, thr)
    if best is None or best[0][0] == 0:
        rec['located'] = None
        located = []
    else:
        rec['located'] = best[1]
        located = best[2]
    ok_c, merged = credit(fx, located, conv, thr, certain_only=True, text=tr)
    ok_all, _ = credit(fx, located, conv, thr, certain_only=False, text=tr)
    rec['text_row_credit'] = ok_c - credit(fx, located, conv, thr, certain_only=True)[0]
    rec['correct'] = ok_c
    rec['merged'] = merged
    rec['missing'] = gold_certain - ok_c - merged
    rec['relationship_accuracy'] = ok_c / gold_certain if gold_certain else None
    rec['relationship_accuracy_incl_uncertain'] = ok_all / gold_n if gold_n else None

    # duplicates: credited tuples in other tables on the fixture's pages
    others = [grids[t['index']] for t in on_pages if not best or t['index'] not in best[1]]
    rec['duplicate_tuples'] = sum(credit(fx, [g], conv, thr, True)[0] for g in others)

    # contradictions (0.3.0, owner decision 2026-11-06, option b): only output tables on the fixture's own pages, and
    # only gold cells with a column label. Document-wide matching let weak keys (no column label, a generic row label)
    # hit unrelated tables elsewhere in the document; such cells still count for accuracy, never as contradictions.
    by = gold_by_key(fx)
    fx_pages = set(fx['pages'])
    member_vals = {}
    if identity is not None:
        for m in group_members:
            for k, ts in gold_by_key(m).items():
                member_vals.setdefault(k, set()).update(fact_key(t['value'], conv) for t in ts)
    # 0.5.0: an output table that another gold fixture on these pages matches better is that fixture's table (scored
    # there), not a copy of this one: A36 p3 prints three tables with the same row and column labels, and each
    # contradicted the others. A second, wrong copy of this table (F01) still contradicts.
    def peer_owned(t):
        if not peers:
            return False
        own = credit(fx, [grids[t['index']]], conv, thr, certain_only=True)[0]
        return any(credit(p, [grids[t['index']]], conv, thr, certain_only=True)[0] > own
                   for p in peers if set(p['pages']) & {t['page']})
    paths = collections.defaultdict(set)
    for k in by:
        paths[k[0]].add(k[1])
    prefix_keys = {k for k in by if any(len(o) > len(k[1]) and o[:len(k[1])] == k[1] for o in paths[k[0]])}
    contra = []
    stacked = bool(best and best[0][0] and len(best[1]) > 1 and len(best[2]) == 1)
    scans = []
    for t in doc_tables:
        if t['page'] not in fx_pages:
            continue
        if not (best and best[0][0] and t['index'] in best[1]) and peer_owned(t):
            continue
        if identity is not None:
            who = identity.get(t['index'], 'not-group-like')
            if who not in (fx['fixture_id'], None):
                continue  # another member's table (or not a table of this group): scored there
        if stacked and t['index'] in best[1]:
            if t['index'] == best[1][0]:
                scans.append((t, best[2][0]))  # the located tables read as one, as for credit (0.5.1)
            continue
        scans.append((t, grids[t['index']]))
    for t, grid in scans:
        for k, hs in scan_table(fx, grid, conv, thr, strict=True).items():
            if not k[1]:
                continue  # no column label: too weak a key to call a value wrong
            if k in prefix_keys:
                continue  # 0.5.0: column path a prefix of another in the row (a '±' column under 'Without Ball', A53)
            ts = [x for x in by[k] if not x.get('uncertain')]
            if not ts:
                continue
            for r, c, v in hs:
                cls = [classify(v, x['value'], conv) for x in ts]
                if 'contradiction' not in cls or 'correct' in cls or 'merged' in cls or 'partial' in cls:
                    continue
                if identity is not None and identity.get(t['index']) is None and find_fact(fact_key(v, conv), member_vals.get(k, set())) is not None:
                    continue  # unidentified look-alike copy of another member: missing identity, not a wrong fact
                contra.append({'table': t['index'], 'page': t['page'], 'row': list(k[0]), 'col': list(k[1]),
                               'gold': ts[0]['value'], 'output': v})
    rec['contradictions'] = len(contra)
    rec['contradiction_examples'] = contra[:20]
    rec['has_contradiction'] = bool(contra)

    # unsupported numeric cells inside the located table (complete fixtures only)
    if best and best[0][0] and not fx.get('partial'):
        known = set()
        for g in best[2]:
            for k, hs in scan_table(fx, g, conv, thr).items():
                known.update((id(g), r, c) for r, c, _ in hs)
        unsup = cells_n = 0
        golds = {fact_key(t['value'], conv) for t in fx['_tuples']}
        for g in best[2]:
            for r in range(g.h):
                for c in range(g.w):
                    v = g.raw[r][c]
                    vk = fact_key(v, conv)
                    if vk[0] != 'n':
                        continue
                    cells_n += 1
                    if (id(g), r, c) not in known and find_fact(vk, golds) is None:
                        unsup += 1
        rec['numeric_cells_in_located'] = cells_n
        rec['unsupported_cells'] = unsup
    else:
        rec['numeric_cells_in_located'] = rec['unsupported_cells'] = None
    return rec


# ---------------------------------------------------------------- runs

def output_pages(tool, anchor, runs):
    if anchor not in runs:
        return None, None
    rd, man = runs[anchor]
    if man.get('status') not in ils.SCORED_STATUSES:  # 0.7.1: a partial run is read page by page; its failed pages have no output
        return {}, man
    return ils.ADAPTERS[tool](rd), man


def aggregate(recs, cfg, seed):
    def pooled(rs):
        g = sum(r['gold_certain'] for r in rs)
        return {'fixtures': len(rs), 'gold_tuples': g,
                'relationship_accuracy': sum(r['correct'] for r in rs) / g if g else None,
                'merged_share': sum(r['merged'] for r in rs) / g if g else None,
                'contradictions_per_1000': 1000 * sum(r['contradictions'] for r in rs) / g if g else None,
                'tables_with_contradiction': sum(r['has_contradiction'] for r in rs) / len(rs) if rs else None,
                'duplicate_tuples': sum(r['duplicate_tuples'] for r in rs)}
    out = pooled(recs)
    docs = collections.defaultdict(list)
    for r in recs:
        docs[r['anchor_id']].append(r)
    keys = sorted(docs)
    rnd = random.Random(seed)
    accs, shares = [], []
    if len(keys) >= cfg['bootstrap']['min_documents']:
        for _ in range(cfg['bootstrap']['iterations']):
            rs = [r for k in (rnd.choice(keys) for _ in keys) for r in docs[k]]
            p = pooled(rs)
            accs.append(p['relationship_accuracy'])
            shares.append(p['tables_with_contradiction'])
        accs.sort(); shares.sort()
        lo, hi = int(0.025 * len(accs)), int(0.975 * len(accs)) - 1
        out['relationship_accuracy_ci'] = [accs[lo], accs[hi]]
        out['tables_with_contradiction_ci'] = [shares[lo], shares[hi]]
    else:
        out['relationship_accuracy_ci'] = out['tables_with_contradiction_ci'] = None
    out['balanced_accuracy'] = balanced(recs)
    out['by_tag'] = {}
    for tag in sorted({t for r in recs for t in r['tags']}):
        rs = [r for r in recs if tag in r['tags']]
        out['by_tag'][tag] = dict(pooled(rs), balanced_accuracy=balanced(rs))
    return out


def balanced(recs):
    """relationship accuracy with every document weighted equally (the pooled figure weights by gold tuples, so one
    document with 3,000 tuples outweighs thirty small ones)"""
    docs = collections.defaultdict(lambda: [0, 0])
    for r in recs:
        docs[r['anchor_id']][0] += r['correct']
        docs[r['anchor_id']][1] += r['gold_certain']
    accs = [c / g for c, g in docs.values() if g]
    return sum(accs) / len(accs) if accs else None


def paired_diffs(all_recs, cfg, seed):
    """tool A minus tool B relationship accuracy (pooled, percentage points as a fraction) over the fixtures both were
    scored on, with a document-clustered bootstrap that draws the same documents for both tools, so shared document
    difficulty cancels. {"A|B": {fixtures, documents, diff, ci}}; ci None below the configured document minimum."""
    out = {}
    tools = list(all_recs)
    for i, a in enumerate(tools):
        for b in tools[i + 1:]:
            ra = {r['fixture_id']: r for r in all_recs[a]}
            rb = {r['fixture_id']: r for r in all_recs[b]}
            both = sorted(set(ra) & set(rb))
            docs = collections.defaultdict(list)
            for f in both:
                docs[ra[f]['anchor_id']].append(f)

            def diff(fids):
                g = sum(ra[f]['gold_certain'] for f in fids)
                return (sum(ra[f]['correct'] for f in fids) - sum(rb[f]['correct'] for f in fids)) / g if g else None
            rec = {'fixtures': len(both), 'documents': len(docs), 'diff': diff(both), 'ci': None}
            keys = sorted(docs)
            if len(keys) >= cfg['bootstrap']['min_documents']:
                rnd = random.Random(seed)
                ds = sorted(d for d in (diff([f for k in (rnd.choice(keys) for _ in keys) for f in docs[k]])
                                        for _ in range(cfg['bootstrap']['iterations'])) if d is not None)
                if ds:
                    rec['ci'] = [ds[int(0.025 * len(ds))], ds[int(0.975 * len(ds)) - 1]]
            out[f'{a}|{b}'] = rec
    return out


def run(tools, only, include_provisional):
    cfg, chash = load_config()
    decl = json.load(open(ils.DECL, encoding='utf-8'))
    fixtures = load_fixtures(include_provisional, only)
    if not fixtures:
        sys.exit('no fixtures to score (artifacts/gold-tables/fixtures/*.json with status "gold"; '
                 'use --include-provisional for spike fixtures)')
    groups = collections.defaultdict(list)
    for f in fixtures:
        if f.get('group'):
            groups[(f['anchor_id'], f['group'])].append(f)
    outdir = RES_OUT or os.path.join(OUT, chash)
    tools = ils.tool_order(tools)
    summary = {'schema': 'gold-table-summary/v1', 'config_hash': chash, 'generated_at': NOW,
               'provisional_included': include_provisional,
               'fixtures': [{'fixture_id': f['fixture_id'], 'status': f.get('status'), 'sample': f.get('sample'),
                             'tags': f.get('tags', []), 'gold_tuples': len(f['_tuples'])} for f in fixtures],
               'tools': {}}
    all_recs = {}
    for tool in tools:
        runs = ils.select_runs(tool)
        recs = []
        for fx in fixtures:
            pages, man = output_pages(tool, fx['anchor_id'], runs)
            if pages is None:
                continue
            conv = decl[fx['anchor_id']]['decimal']
            doc = document_tables(pages)
            peers = [p for p in fixtures if p['anchor_id'] == fx['anchor_id'] and p is not fx and set(p['pages']) & set(fx['pages'])]
            rec = score_fixture(fx, doc, groups.get((fx['anchor_id'], fx.get('group')), []), conv, cfg, pages, peers)
            rec.update({'tool': tool, 'run_id': man['run_id'], 'run_status': man.get('status'), 'config_hash': chash,
                        'scorer_version': cfg['scorer_version'], 'scored_at': NOW})
            os.makedirs(os.path.join(outdir, 'runs', tool), exist_ok=True)
            with open(os.path.join(outdir, 'runs', tool, f"{fx['fixture_id']}.json"), 'w', encoding='utf-8') as fh:
                json.dump(rec, fh, ensure_ascii=False, indent=1)
            recs.append(rec)
        all_recs[tool] = recs
        agg = aggregate(recs, cfg, cfg['bootstrap']['seed'])
        summary['tools'][tool] = agg
        print(f"{tool:32s} fixtures={agg['fixtures']} acc={fmt(agg['relationship_accuracy'])} "
              f"contra/1000={fmt(agg['contradictions_per_1000'], 1, False)} tables_w_contra={fmt(agg['tables_with_contradiction'])}", flush=True)
    summary["paired"] = paired_diffs(all_recs, cfg, cfg['bootstrap']['seed'])
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, 'summary.json'), 'w', encoding='utf-8') as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=1)
    with open(os.path.join(outdir, 'summary.md'), 'w', encoding='utf-8') as fh:
        fh.write(render_md(summary, all_recs, cfg))
    print('wrote', outdir)


def fmt(x, nd=1, pct=True):
    if x is None:
        return '—'
    return f'{100 * x:.{nd}f}' if pct else f'{x:.{nd}f}'


def render_md(s, all_recs, cfg):
    L = [f"# Gold-table relationship scores (config {s['config_hash']}, scorer {cfg['scorer_version']})", '',
         f"Generated {s['generated_at']}. Method: doc/info-loss-scoring.md §5 (2026-10-31 design).", '']
    if s['provisional_included']:
        L += ['**PROVISIONAL FIXTURES INCLUDED.** These are spike fixtures transcribed in one pass by the agent that also '
              'designed the scorer, not blind double transcriptions. The numbers test the mechanics; they are not a '
              'benchmark result and feed no gate or ranking.', '']
    L += [f"Fixtures: {len(s['fixtures'])} ({', '.join(f['fixture_id'] + ' [' + str(f['status']) + ']' for f in s['fixtures'])}).", '',
          '| Tool | Fixtures | Gold tuples | Rel. accuracy ↑ (95% CI) | Balanced ↑ | Merged | Contradictions /1000 ↓ | Tables with contradiction ↓ | Duplicates |',
          '|---|---|---|---|---|---|---|---|---|']
    ci = lambda c: f" ({fmt(c[0])}–{fmt(c[1])})" if c else ''
    for t, a in s['tools'].items():
        L.append(f"| {t} | {a['fixtures']} | {a['gold_tuples']} | **{fmt(a['relationship_accuracy'])}**{ci(a.get('relationship_accuracy_ci'))} | "
                 f"{fmt(a.get('balanced_accuracy'))} | {fmt(a['merged_share'])} | "
                 f"{fmt(a['contradictions_per_1000'], 1, False)} | {fmt(a['tables_with_contradiction'])} | {a['duplicate_tuples']} |")
    L += ['', 'Balanced: every document weighted equally; the headline pools gold tuples (corpus-weighted).']
    # census fixtures drop disputed cells, so hard tables lose cells: a lead that holds only on agreement-full tables
    # or only on born-digital ones shows here
    tags = [t for t in ('agreement-full', 'agreement-high', 'agreement-low', 'born-digital', 'image-or-scanned', 'english', 'non-english')
            if any(t in a['by_tag'] for a in s['tools'].values())]
    if tags:
        L += ['', '## By agreement band, source and language', '', 'Corpus-weighted accuracy (balanced) [gold tuples].', '',
              '| Tool | ' + ' | '.join(tags) + ' |', '|---|' + '---|' * len(tags)]
        for t, a in s['tools'].items():
            L.append(f'| {t} | ' + ' | '.join(f"{fmt(a['by_tag'][g]['relationship_accuracy'])} ({fmt(a['by_tag'][g].get('balanced_accuracy'))}) "
                                               f"[{a['by_tag'][g]['gold_tuples']}]" if g in a['by_tag'] else '—' for g in tags) + ' |')
    if s.get('paired'):
        order = sorted(s['tools'], key=lambda t: -(s['tools'][t]['relationship_accuracy'] or 0))
        L += ['', '## Paired differences, neighbours in accuracy order', '',
              'A minus B relationship accuracy in points, on the fixtures both were scored on, with a document-clustered '
              'bootstrap drawing the same documents for both (all pairs in summary.json).', '',
              '| A | B | Fixtures (docs) | A − B | 95% CI |', '|---|---|---|---|---|']
        for a, b in zip(order, order[1:]):
            p = s['paired'].get(f'{a}|{b}')
            sign = 1
            if p is None:
                p, sign = s['paired'][f'{b}|{a}'], -1
            d = None if p['diff'] is None else sign * p['diff']
            c = p['ci'] and sorted(sign * x for x in p['ci'])
            L.append(f"| {a} | {b} | {p['fixtures']} ({p['documents']}) | {fmt(d)} | {f'{fmt(c[0])} to {fmt(c[1])}' if c else '—'} |")
    L += ['', '## Per fixture', '', '| Tool | Fixture | Located | Correct | Merged | Missing | Contradictions | Unsupported cells |',
          '|---|---|---|---|---|---|---|---|']
    for t, recs in all_recs.items():
        for r in recs:
            L.append(f"| {t} | {r['fixture_id']} | {r['located']} | {r['correct']}/{r['gold_certain']} | {r['merged']} | {r['missing']} | "
                     f"{r['contradictions']} | {r['unsupported_cells'] if r['unsupported_cells'] is not None else '—'} |")
    L += ['', 'Measurement only: loss measures with document-clustered 95% intervals (summary.json); no pass/fail.', '']
    return '\n'.join(L) + '\n'


# ---------------------------------------------------------------- spike: adapter check on real outputs

def spike():
    print('tables per tool and page on the spike anchors (format adapters only)')
    for tool in ils.TOOLS:
        runs = ils.select_runs(tool)
        line = []
        for a, pages in SPIKE_ANCHORS.items():
            p, _ = output_pages(tool, a, runs)
            if p is None:
                line.append(f'{a}:no-run')
                continue
            doc = document_tables(p)
            line.append(f"{a}:" + ','.join(f"p{pg}={sum(1 for t in doc if t['page'] == pg)}" for pg in pages))
        print(f'  {tool:32s} ' + '  '.join(line))


# ---------------------------------------------------------------- selftest

def _fx(fid, tuples, **kw):
    d = {'fixture_id': fid, 'anchor_id': 'T', 'pages': [1], 'status': 'synthetic', 'tags': ['synthetic'], 'tuples': tuples}
    d.update(kw)
    return prepare_fixture(d)


def _md(header, rows):
    return '\n'.join(['| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header)] + ['| ' + ' | '.join(r) + ' |' for r in rows])


def selftest():
    cfg, _ = load_config()
    fails = []

    def check(name, got, want):
        ok = all(got.get(k) == v for k, v in want.items())
        print(('ok   ' if ok else 'FAIL ') + name + ('' if ok else f'  got { {k: got.get(k) for k in want} } want {want}'))
        if not ok:
            fails.append(name)

    def score(fx, text, members=()):
        doc = document_tables({1: [text]})
        return score_fixture(fx, doc, list(members), 'dot', cfg, {1: [text]})

    H = ['Model', 'Precision', 'Recall']
    T1 = [['DTC', '0.6104', '0.0757'], ['RFC', '0.6991', '0.0569']]
    T2 = [['DTC', '0.6766', '0.0815'], ['RFC', '0.7608', '0.0757']]

    def tup(rows, cols=H[1:]):
        return [{'row': [r[0]], 'col': [c], 'value': r[1 + i]} for r in rows for i, c in enumerate(cols)]
    a = _fx('t1', tup(T1))
    check('exact markdown', score(a, _md(H, T1)), {'correct': 4, 'contradictions': 0, 'missing': 0})
    html_t = '<table><tr><th>Model</th><th>Precision</th><th>Recall</th></tr>' + ''.join(
        f'<tr><td>{r[0]}</td><td>{r[1]}</td><td>{r[2]}</td></tr>' for r in T1) + '</table>'
    check('html equals markdown', score(a, html_t), {'correct': 4, 'contradictions': 0})
    sw = [['DTC', '0.0757', '0.6104'], ['RFC', '0.6991', '0.0569']]
    check('swapped values -> contradictions', score(a, _md(H, sw)), {'correct': 2, 'contradictions': 2})
    shift = [['DTC', '', '0.6104'], ['RFC', '', '0.6991']]
    check('shifted column', score(a, _md(H, shift)), {'correct': 0, 'contradictions': 2, 'missing': 4})
    check('dropped row', score(a, _md(H, T1[:1])), {'correct': 2, 'missing': 2, 'contradictions': 0})
    check('plain text -> all missing', score(a, 'Model Precision Recall DTC 0.6104 0.0757 RFC 0.6991 0.0569'),
          {'correct': 0, 'missing': 4, 'contradictions': 0, 'located': None})
    # 0.2.0: an unambiguous plain-text row keeps its relationships
    lines = 'Model Precision Recall\nDTC 0.6104 0.0757\nRFC 0.6991 0.0569'
    check('0.2.0 plain text, one row per line -> credit', score(a, lines), {'correct': 4, 'missing': 0, 'contradictions': 0, 'text_row_credit': 4})
    check('0.2.0 plain text, wrong value -> not credited, never a contradiction',
          score(a, 'DTC 0.6104 0.0999\nRFC 0.6991 0.0569'), {'correct': 3, 'contradictions': 0})
    check('0.2.0 plain text, a value missing -> the row is ambiguous, no credit',
          score(a, 'DTC 0.6104\nRFC 0.6991 0.0569'), {'correct': 2, 'contradictions': 0})
    check('0.2.0 plain text next to a table: no double credit', score(a, _md(H, T1) + '\n\n' + lines), {'correct': 4, 'duplicate_tuples': 0})
    # 0.2.0: what a cell says is its numbers; units, currency, footnote letters, '%' and "no value" spellings are format
    fm = _fx('t10', [{'row': ['A'], 'col': ['Share (%)'], 'value': '45%'}, {'row': ['A'], 'col': ['Height'], 'value': '12.5'},
                     {'row': ['A'], 'col': ['Cost'], 'value': '1,234'}, {'row': ['A'], 'col': ['Note'], 'value': '-'}])
    check('0.2.0 format-only cell differences are correct',
          score(fm, _md(['', 'Share (%)', 'Height', 'Cost', 'Note'], [['A', '45', '12.5 m', '€ 1,234 (a)', 'n/a']])),
          {'correct': 4, 'contradictions': 0})
    check('0.2.0 a different number is still a contradiction',
          score(fm, _md(['', 'Share (%)', 'Height', 'Cost', 'Note'], [['A', '54', '12.5 m', '€ 1,284', 'n/a']])),
          {'correct': 2, 'contradictions': 2})
    sd = _fx('t11', [{'row': ['Age'], 'col': ['Mean (SD)'], 'value': '20.6 (1.2)'}])
    check('0.2.0 mean without its SD -> partial: missing, not a contradiction', score(sd, _md(['', 'Mean (SD)'], [['Age', '20.6']])),
          {'correct': 0, 'contradictions': 0, 'missing': 1})
    check('0.2.0 SD written with ± -> correct', score(sd, _md(['', 'Mean (SD)'], [['Age', '20.6 ± 1.2']])), {'correct': 1, 'contradictions': 0})
    wrong = [['DTC', '0.63', '0.16'], ['RFC', '0.6991', '0.69']]
    check('F01 wrong copy first', score(a, _md(H, wrong) + '\n\n' + _md(H, T1)), {'correct': 4, 'contradictions': 3})
    check('F01 wrong copy last (mirror)', score(a, _md(H, T1) + '\n\n' + _md(H, wrong)), {'correct': 4, 'contradictions': 3})
    merged = [['DTC', '0.6104 0.0757', ''], ['RFC', '0.6991', '0.0569']]
    check('merged cell (F03) -> merged, not credit', score(a, _md(H, merged)), {'correct': 2, 'merged': 1, 'contradictions': 0})
    # flattened two-level header vs HTML colspan
    b = _fx('t2', [{'row': ['Goals'], 'col': ['First half', 'PSV'], 'value': '1'}, {'row': ['Goals'], 'col': ['First half', 'Juventus'], 'value': '0'},
                   {'row': ['Goals'], 'col': ['Second half', 'PSV'], 'value': '2'}, {'row': ['Goals'], 'col': ['Second half', 'Juventus'], 'value': '1'}])
    span = ('<table><tr><th></th><th colspan="2">First half</th><th colspan="2">Second half</th></tr>'
            '<tr><th></th><th>PSV</th><th>Juventus</th><th>PSV</th><th>Juventus</th></tr>'
            '<tr><td>Goals</td><td>1</td><td>0</td><td>2</td><td>1</td></tr></table>')
    check('colspan header', score(b, span), {'correct': 4, 'contradictions': 0})
    flat = _md(['', 'First half PSV', 'First half Juventus', 'Second half PSV', 'Second half Juventus'], [['Goals', '1', '0', '2', '1']])
    check('flattened markdown header', score(b, flat), {'correct': 4, 'contradictions': 0})
    swapped_halves = _md(['', 'First half PSV', 'First half Juventus', 'Second half PSV', 'Second half Juventus'], [['Goals', '2', '1', '1', '0']])
    check('swapped header groups -> contradictions', score(b, swapped_halves), {'correct': 0, 'contradictions': 4})
    # repeated leaf labels under row groups (nearest parent)
    c = _fx('t3', [{'row': ['Passes attempted', 'Short'], 'col': ['PSV'], 'value': '62'},
                   {'row': ['Passes completed', 'Short'], 'col': ['PSV'], 'value': '46'}])
    grp = _md(['', 'PSV'], [['Passes attempted', '282'], ['Short', '62'], ['Passes completed', '240'], ['Short', '46']])
    check('repeated leaf label, nearest parent', score(c, grp), {'correct': 2, 'contradictions': 0})
    grp_sw = _md(['', 'PSV'], [['Passes attempted', '282'], ['Short', '46'], ['Passes completed', '240'], ['Short', '62']])
    check('repeated leaf label swapped -> contradictions', score(c, grp_sw), {'correct': 0, 'contradictions': 2})
    # repeated tuples (occurrences)
    d = _fx('t4', [{'row': ['X'], 'col': ['V'], 'value': '1', 'occ': 1}, {'row': ['X'], 'col': ['V'], 'value': '1', 'occ': 2}])
    check('repeated rows both present', score(d, _md(['', 'V'], [['X', '1'], ['X', '1']])), {'correct': 2})
    check('repeated row missing', score(d, _md(['', 'V'], [['X', '1']])), {'correct': 1, 'missing': 1})
    # look-alike group with captions
    g1 = _fx('g1', tup(T1), group='G', caption='Table 1: Performance without the Kos Angle')
    g2 = _fx('g2', tup(T2), group='G', caption='Table 2: Performance when using the Kos Angle')
    good = 'Table 1: Performance without the Kos Angle\n\n' + _md(H, T1) + '\n\nText.\n\nTable 2: Performance when using the Kos Angle\n\n' + _md(H, T2)
    r1, r2 = score(g1, good, (g1, g2)), score(g2, good, (g1, g2))
    check('look-alike correct (member 1)', r1, {'correct': 4, 'contradictions': 0})
    check('look-alike correct (member 2)', r2, {'correct': 4, 'contradictions': 0})
    swap = 'Table 1: Performance without the Kos Angle\n\n' + _md(H, T2) + '\n\nText.\n\nTable 2: Performance when using the Kos Angle\n\n' + _md(H, T1)
    check('look-alike swap with captions -> contradictions', score(g1, swap, (g1, g2)), {'correct': 0, 'contradictions': 4})
    nocap = _md(H, T2) + '\n\nText.\n\n' + _md(H, T1)
    check('look-alike swap, captions lost, order decides -> contradictions', score(g1, nocap, (g1, g2)), {'correct': 0, 'contradictions': 4})
    nocap_ok = _md(H, T1) + '\n\nText.\n\n' + _md(H, T2)
    check('look-alike, captions lost, order kept -> credit', score(g2, nocap_ok, (g1, g2)), {'correct': 4, 'contradictions': 0})
    extra = _md(H, T2) + '\n\nText.\n\n' + _md(H, T1) + '\n\nMore.\n\n' + _md(H, T1)
    check('look-alike, captions lost, ambiguous count -> missing, no contradiction', score(g1, extra, (g1, g2)), {'correct': 0, 'contradictions': 0})
    below = _md(H, T1) + '\n\nTable 1: Performance without the Kos Angle\n\nLong paragraph.\n\nMore text.\n\nEven more.\n\n' \
        'Table 2: Performance when using the Kos Angle\n\n' + _md(H, T2)
    check('caption below the table', score(g1, below, (g1, g2)), {'correct': 4, 'contradictions': 0})
    g3 = _fx('g3', tup(T1), group='G', caption='Table 3: Impact of the Kos Angle', pages=[2])
    doc = document_tables({1: ['Intro.\n\nTable 3: Impact of the Kos Angle\n\n56'], 2: ['Header line\n\n' + _md(H, T1)]})
    check('caption on the previous page', score_fixture(g3, doc, [g3], 'dot', cfg), {'correct': 4})
    al = _fx('t7', tup(T1), aliases={'DTC': ['Decision Tree Classifier'], 'RFC': ['Random Forest Classifier']})
    long = [['Decision Tree Classifier', '0.63', '0.0757'], ['Random Forest Classifier', '0.6991', '0.0569']]
    check('alias printed in the document names the label', score(al, _md(H, long)), {'correct': 3, 'contradictions': 1})
    junk = 'Something else\n\n' + _md(H, wrong)
    check('unidentified look-alike with wrong values -> contradiction', score(g1, junk, (g1, g2)), {'contradictions': 3})
    other_cap = 'Table 3: Impact of the Kos Angle\n\n' + _md(H, T1)
    check('copy under another caption -> unidentified, no credit', score(g1, other_cap, (g1, g2)), {'correct': 0, 'contradictions': 0})
    # paired label/value blocks side by side (A55 Chart 2 layout) with near-identical labels
    p = _fx('t6', [{'row': ['PA', 'Offensive Midfield', 'Offensive Tactical Actions'], 'col': ['Values'], 'value': '2'},
                   {'row': ['PA', 'Offensive Midfield', 'Defensive Tactical Actions'], 'col': ['Values'], 'value': '1'},
                   {'row': ['PA', 'Defensive Midfield', 'Defensive Tactical Actions'], 'col': ['Values'], 'value': '2'},
                   {'row': ['PA', 'Defensive Midfield', 'Offensive Tactical Actions'], 'col': ['Values'], 'value': '1'}])
    paired = _md(['Components', 'Values', '', 'Values'], [['PA', '', '', ''], ['Offensive Midfield', '', 'Defensive Midfield', ''],
                 ['Offensive Tactical Actions', '2', 'Defensive Tactical Actions', '2'],
                 ['Defensive Tactical Actions', '1', 'Offensive Tactical Actions', '1']])
    check('paired blocks, near-identical labels', score(p, paired), {'correct': 4, 'contradictions': 0})
    paired_sw = _md(['Components', 'Values', '', 'Values'], [['PA', '', '', ''], ['Offensive Midfield', '', 'Defensive Midfield', ''],
                    ['Offensive Tactical Actions', '1', 'Defensive Tactical Actions', '2'],
                    ['Defensive Tactical Actions', '2', 'Offensive Tactical Actions', '1']])
    check('paired blocks, swapped values -> contradictions', score(p, paired_sw), {'correct': 2, 'contradictions': 2})
    flat55 = _md(['Components', 'Values', 'Values'], [['PA', '', ''], ['Offensive Midfield', '', 'Defensive Midfield'],
                 ['Offensive Tactical Actions', '2', 'Defensive Tactical Actions 2'],
                 ['Defensive Tactical Actions', '1', 'Offensive Tactical Actions 1']])
    check('F04 flattened right block -> right block missing', score(p, flat55), {'correct': 2, 'contradictions': 0})
    # uncertain cells excluded
    e = _fx('t5', [{'row': ['DTC'], 'col': ['Precision'], 'value': '0.6104', 'uncertain': True}, {'row': ['DTC'], 'col': ['Recall'], 'value': '0.0757'}])
    s1 = _fx('t6', [{'row': [], 'col': [c], 'value': v} for c, v in (('Age', '20.6'), ('Height', '169.6'))])
    check('empty row path (no stub column)', score(s1, _md(['Age', 'Height'], [['20.6', '169.6']])), {'correct': 2, 'contradictions': 0})
    check('empty row path, swapped -> contradictions', score(s1, _md(['Age', 'Height'], [['169.6', '20.6']])), {'correct': 0, 'contradictions': 2})
    h1 = _fx('t7', [{'row': ['3'], 'col': ['Treadmill (km/h)'], 'value': '3.1'}, {'row': ['3'], 'col': ['Shuttle (km/h)'], 'value': '4.8'}])
    two_rows = ('<table><tr><th>Running</th><th>Treadmill</th><th>Shuttle</th></tr><tr><th>velocity</th><th>(km/h)</th><th>(km/h)</th></tr>'
                '<tr><td>3</td><td>3.1</td><td>4.8</td></tr></table>')
    check('joined header label vs header on two rows', score(h1, two_rows), {'correct': 2, 'contradictions': 0})
    nc = _fx('t8', [{'row': ['Venue'], 'col': [], 'value': 'Eindhoven'}, {'row': ['Referee'], 'col': [], 'value': 'Kuipers'}])
    check('empty column path (no printed header)', score(nc, _md(['', ''], [['Venue', 'Eindhoven'], ['Referee', 'Kuipers']])), {'correct': 2, 'contradictions': 0})
    check('0.3.0 empty column path, swapped -> missing, not contradictions', score(nc, _md(['', ''], [['Venue', 'Kuipers'], ['Referee', 'Eindhoven']])), {'correct': 0, 'contradictions': 0, 'missing': 2})

    def score_pages(fx, pages):
        return score_fixture(fx, document_tables(pages), [], 'dot', cfg, pages)
    wrong = [['DTC', '0.9999', '0.0757'], ['RFC', '0.6991', '0.1111']]
    # 0.4.0 (D7): row labels only in label cells; frequency tables with numbered rows (A66)
    FH = ['Clases', 'Valores', 'Frequency', 'Relative Frequency']
    FR = [['1', '106', '2', '0,0952'], ['2', '116', '1', '0,0476'], ['3', '120', '1', '0,0476']]
    fq = _fx('t20', [{'row': [r[0]], 'col': [c], 'value': r[1 + i]} for r in FR for i, c in enumerate(FH[1:])])
    check('0.4.0 numbered rows, values equal to row numbers -> all correct, no contradictions',
          score(fq, _md(FH, FR)), {'correct': 9, 'contradictions': 0, 'missing': 0})
    FRs = [['1', '106', '2', '0,0476'], ['2', '116', '1', '0,0952'], ['3', '120', '1', '0,0476']]
    check('0.4.0 numbered rows, two values swapped -> 2 contradictions',
          score(fq, _md(FH, FRs)), {'correct': 7, 'contradictions': 2})
    check('0.4.0 a value equal to a numeric row label is credited (A09-style key)',
          score(_fx('t21', [{'row': ['1'], 'col': ['Frequency'], 'value': '5'}, {'row': ['2'], 'col': ['Frequency'], 'value': '2'}]), _md(['Clases', 'Frequency'], [['1', '5'], ['2', '2']])),
          {'correct': 2, 'contradictions': 0})
    check('0.3.0 wrong copy on another page -> no contradiction',
          score_pages(a, {1: [_md(H, T1)], 2: [_md(H, wrong)]}), {'correct': 4, 'contradictions': 0})
    check('0.3.0 wrong copy on the same page -> contradictions',
          score_pages(a, {1: [_md(H, T1) + '\n\n' + _md(H, wrong)], 2: ['text']}), {'correct': 4, 'contradictions': 2})
    a2 = _fx('t1b', tup(T1), pages=[1, 2])
    check('0.3.0 multi-page fixture: wrong copy on its second page -> contradictions',
          score_pages(a2, {1: [_md(H, T1)], 2: [_md(H, wrong)]}), {'correct': 4, 'contradictions': 2})
    check('uncertain tuple excluded', score(e, _md(H, [['DTC', '9.9', '0.0757']])), {'correct': 1, 'contradictions': 0, 'gold_certain': 1})
    tex = _fx('t9', [{'row': ['X_{11}'], 'col': ['C_C^{w1}'], 'value': '0.220'}, {'row': ['X_{12}'], 'col': ['C_C^{w1}'], 'value': '0.264'}])
    check('TeX labels meet Unicode sub/superscripts', score(tex, _md(['', 'C_Cʷ¹'], [['X₁₁', '0.220'], ['X₁₂', '0.264']])), {'correct': 2, 'contradictions': 0})
    rec = lambda fid, doc, c, g: {'fixture_id': fid, 'anchor_id': doc, 'correct': c, 'gold_certain': g}
    big = [rec('D0-t1', 'D0', 900, 1000)] + [rec(f'D{i}-t1', f'D{i}', 1, 10) for i in range(1, 10)]
    check('balanced weights documents equally', {'b': round(balanced(big), 3)}, {'b': round((0.9 + 9 * 0.1) / 10, 3)})
    worse = [dict(r, correct=r['correct'] - (90 if r['anchor_id'] == 'D0' else 1)) for r in big] + [rec('X-t1', 'X', 5, 5)]
    pr = paired_diffs({'a': big, 'b': worse}, cfg, 1)['a|b']
    check('paired: shared fixtures only, A − B with an interval above 0',
          {'fixtures': pr['fixtures'], 'diff': round(pr['diff'], 4), 'ci_pos': pr['ci'] is not None and pr['ci'][0] > 0},
          {'fixtures': 10, 'diff': round(99 / 1090, 4), 'ci_pos': True})
    print(f'{len(fails)} failure(s)')
    return not fails


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--selftest', action='store_true')
    ap.add_argument('--spike', action='store_true')
    ap.add_argument('--tools')
    ap.add_argument('--fixtures')
    ap.add_argument('--include-provisional', action='store_true')
    ap.add_argument('--out', default='', help='0.7.0: write runs/<tool>/<fixture>.json, summary.json and summary.md '
                    'to <out>/gold-table/ instead of eval/results/scores/gold-table/<config_hash>/')
    a = ap.parse_args()
    if a.out:  # its own subfolder, so info_loss_score.py --out <same dir> never overwrites summary.json
        RES_OUT = os.path.join(os.path.abspath(a.out), 'gold-table')
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    if a.spike:
        spike()
        sys.exit(0)
    run(a.tools.split(',') if a.tools else ils.TOOLS, set(a.fixtures.split(',')) if a.fixtures else None, a.include_provisional)
