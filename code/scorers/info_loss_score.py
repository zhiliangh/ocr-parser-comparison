"""Information-loss scorer for parse trials (doc/scoring/info-loss-scoring.md, option H).

usage:
  python eval/code/info_loss_score.py --init-declarations     write scripts/info_loss_artifacts.json once
  python eval/code/info_loss_score.py --selftest              tokenizer anchors + mutation suite
  python eval/code/info_loss_score.py [--tools a,b] [--anchors A01,A08]

Reads trials/<tool>/*/ and the source PDFs; writes
artifacts/scores/info-loss/<config_hash>/{runs/<tool>/<anchor>.json, summary.json, summary.md}.
Reference text is cached per source sha256 + reference config under artifacts/scores/info-loss/reference/.

OCR (§0, §3): with ocr_check=true, reads the caches scripts/info_loss_ocr.py writes for every engine in
config ocr.engines. Engines must agree: a spurious number is verified-from-image only if it is among the
image-only numbers of every engine on that page, and a page's text layer disagrees with OCR only if every
engine misses more than ocr.suspect_missing_share of its reference numbers.

Not implemented in this version (reported as such in every record; the benchmark drops off the list once gold exists):
  - gold-table relationship benchmark (§5): each record states `structure: measured (n gold tuples)` or `unmeasured`
    (gold fixtures with status "gold"; scored by scripts/table_score.py)
  - table inventory (§6 diagnostic)
"""
import argparse, collections, csv, functools, glob, hashlib, html, json, os, random, re, statistics, subprocess, sys, unicodedata
from decimal import Decimal, InvalidOperation, Overflow
from datetime import datetime

import numpy as np
import pymupdf
from rapidfuzz import process
from rapidfuzz.distance import Levenshtein

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TRIALS = os.path.join(ROOT, 'trials')
OUT = os.path.join(ROOT, 'eval', 'results', 'scores', 'info-loss')
CONFIG = os.path.join(ROOT, 'eval', 'code', 'info_loss_config.json')
DECL = os.path.join(ROOT, 'eval', 'code', 'info_loss_artifacts.json')
ANCHOR_CSV = os.path.join(ROOT, 'anchor', 'cloud-anchor-v8.csv')
COLLECTION = os.path.join(os.path.dirname(ROOT), 'Collection')
TOOLS = ['liteparse', 'llamaparse', 'reducto', 'paddle-text', 'paddle-structure', 'paddle-vl', 'paddle-consolidated',
         'lightonocr-0.8B-plain', 'lightonocr-0.8B-grounding', 'lightonocr-0.8B-consolidated', 'lightonocr-0.8B-consolidated-v2',
         'lightonocr-1B-plain', 'lightonocr-1B-grounding', 'lightonocr-1B-consolidated', 'lightonocr-1B-consolidated-v2',
         'docling-textlayer', 'docling-forceocr',
         'mineru-pipeline-auto', 'mineru-pipeline-ocr', 'mineru-vlm', 'mineru-hybrid',
         'unlimited-ocr-2-single', 'deepseek-ocr-2-grounding', 'oxr-keephf', 'oxr-nohf', 'teleocr-detection',
         'ovisocr3-structured', 'ovisocr3-markdown', 'glmocr-vendor', 'glmocr-keepall', 'glmocr-keepall-noref',
         'minicpmocr-vendor', 'minicpmocr-keepall',
         'minicpmocr-vendor-nochart', 'minicpmocr-keepall-nochart',
         'minicpmocr105-keepall', 'minicpmocr105-keepall-nochart']


def tool_order(tools):
    """report order: by tool, then model, then mode (the TOOLS order); tools not listed go last by name"""
    return sorted(tools, key=lambda t: (TOOLS.index(t) if t in TOOLS else len(TOOLS), t))
NOW = datetime.now().astimezone().isoformat(timespec='seconds')
RES_OUT = None  # 1.7.0 --out: runs/ and summary go there instead of eval/results/scores/info-loss/<config_hash>/

COMMA_DECIMAL_LANGS = ('Portuguese', 'Serbian', 'Latvian', 'Danish', 'French', 'German', 'Spanish', 'Turkish', 'Greek')


def canon_json(o):
    return json.dumps(o, sort_keys=True, ensure_ascii=False, separators=(',', ':'))


def load_config():
    cfg = json.load(open(CONFIG, encoding='utf-8'))
    decl = json.load(open(DECL, encoding='utf-8'))
    h = hashlib.sha256((canon_json(cfg) + canon_json(decl)).encode()).hexdigest()[:8]
    return cfg, decl, h


# ---------------------------------------------------------------- §1 normalization

DASHES = {'−': '-', '–': '-', '—': '-', '‒': '-', '‐': '-', '‑': '-', ' ': ' ', ' ': ' ', ' ': ' '}
MD_IMAGE = re.compile(r'!\[[^\]]*\]\([^)]*\)')
MD_LINK = re.compile(r'\[([^\]]*)\]\([^)]*\)')
# norm-v2: a tag needs a name right after '<' and, if it has anything more, an attribute with '=' (or a comment), so
# 'p < 0.05 and n > 30' and 'a<b and c>d' are text, not tags
HTML_TAG = re.compile(r'<(?:/?[A-Za-z][A-Za-z0-9:-]*\s*/?|[A-Za-z][A-Za-z0-9:-]*\s+[^<>\n]{0,400}?=[^<>\n]{0,400}|!--[^>\n]{0,400}?--)>')
SPACED = re.compile(r'(?<![^\W\d_])(?:[^\W\d_] ){2,}[^\W\d_](?![^\W\d_])')
SUPSUB = re.compile(r'[⁰¹²³⁴-⁹₀-₉]+')
SUPSUB_MAP = str.maketrans('⁰¹²³⁴⁵⁶⁷⁸⁹₀₁₂₃₄₅₆₇₈₉', '01234567890123456789')
# thousands separators that are never a word gap: NBSP, thin, narrow NBSP, apostrophes, TeX '\,' (before NFKC folds them)
THOUSANDS_GAP = re.compile(r"(?<=\d)(?:[   '’]|\\,)(?=\d{3}(?!\d))")
EXP_E = re.compile(r'(?<=\d)([eE])(?=[-+]?\d)')
DIGIT_LETTER = re.compile(r'(?<=\d)(?=[^\W\d_])|(?<=[^\W\d_])(?=\d)')


def ascii_digits(s):
    out = []
    for c in s:
        if c.isdigit() and not ('0' <= c <= '9') and unicodedata.category(c) == 'Nd':
            out.append(str(unicodedata.digit(c)))
        else:
            out.append(c)
    return ''.join(out)


def normalize(s):
    # norm-v2 (1.3.0): format differences that lose no information -- a superscript or subscript is its own token
    # ('12.5¹' is 12.5 and footnote 1, not 12.51), typographic thousands gaps join, TeX '\%' is '%'
    s = SUPSUB.sub(lambda m: ' ' + m.group(0).translate(SUPSUB_MAP) + ' ', s)
    s = THOUSANDS_GAP.sub('', s)
    s = s.replace('\\%', '%')
    s = unicodedata.normalize('NFKC', s)
    s = s.translate(str.maketrans(DASHES))
    s = ascii_digits(s)
    s = html.unescape(s)
    s = MD_IMAGE.sub(' ', s)
    s = MD_LINK.sub(r' \1 ', s)
    s = HTML_TAG.sub(' ', s)
    s = re.sub(r'^\s{0,3}#{1,6}\s', ' ', s, flags=re.M)
    s = re.sub(r'[|*`~#]', ' ', s)
    s = re.sub(r':?-{3,}:?', ' ', s)
    s = re.sub(r'\${1,2}', ' ', s)
    s = s.replace('­', '')
    s = re.sub(r'([^\W\d_])-[ \t]*\r?\n\s*([^\W\d_])', r'\1\2', s)
    s = re.sub(r'\s+', ' ', s)
    s = SPACED.sub(lambda m: m.group(0).replace(' ', ''), s)
    # norm-v2: digits and letters split ('80ms' = '80 ms', 'FY2023' = 'FY 2023'), so a number glued to its unit is a
    # number and the space between them is free; an exponent ('1.2e6') stays whole
    s = DIGIT_LETTER.sub(' ', EXP_E.sub('', s)).replace('', 'e')
    return s.strip()


# ---------------------------------------------------------------- §2 tokenizer

ALNUM = r'0-9A-Za-zÀ-ɏͰ-ϿЀ-ӿ֐-׿؀-ۿ'
NUM_RE = re.compile(
    rf'(?<![{ALNUM}.,])(?P<body>(?:\d(?:[\d.,]*\d)?|\.\d+)(?:[eE][-+]?\d+)?)(?P<pct>\s?%)?(?![{ALNUM}]|[.,]\d)')
CJK_CHAR = re.compile(r'[぀-ヿ㐀-䶿一-鿿豈-﫿]')
WORD_RE = re.compile(r'[^\W_]+')


def canon_number(body, conv):
    m = re.fullmatch(r'(.*?)([eE][-+]?\d+)?', body)
    mant, exp = m.group(1), m.group(2)
    t, d = (',', '.') if conv == 'dot' else ('.', ',')
    te, de = re.escape(t), re.escape(d)
    if not re.fullmatch(rf'\d{{1,3}}(?:{te}\d{{3}})+(?:{de}\d+)?|\d+(?:{de}\d+)?|{de}\d+', mant):
        return None
    if exp and abs(int(exp[1:])) > 30:  # OCR noise such as "1e999999999": compared as a raw string
        return None
    try:
        v = Decimal(mant.replace(t, '').replace(d, '.') + (exp or ''))
    except (InvalidOperation, Overflow):
        return None
    v = v.normalize()
    s = format(v, 'f')
    if '.' in s:
        s = s.rstrip('0').rstrip('.')
    return s


SPACE_GROUP = re.compile(r'(?<![\d.,])\d{1,3}(?: \d{3})+(?:[.,]\d+)?(?![\d.,]*\d)')


def tokenize(text, conv='dot'):
    """normalized text -> (numbers: list of hashable keys, words: list of str)"""
    nums, words, _ = tokenize_ex(text, conv)
    return nums, words


def tokenize_ex(text, conv='dot'):
    """tokenize, plus the format alternatives reconcile() may use (num-v2, 1.3.0):
    'paren': multiset of keys made negative by parentheses alone ('(3.1)' may be a standard deviation, '(2019)' a year);
    'groups': (joined key, component keys) for plain-space digit runs ('1 234 567' may be one number or three)."""
    nums, spans, paren, paren_at = [], [], collections.Counter(), []
    for m in NUM_RE.finditer(text):
        a, b = m.start(), m.end()
        sign = 1
        if a >= 1 and text[a - 1] in '-+' and (a < 2 or not re.match(rf'[{ALNUM})\]]', text[a - 2])):
            sign = -1 if text[a - 1] == '-' else 1
            a -= 1
        by_paren = m.start() >= 1 and text[m.start() - 1] == '(' and b < len(text) and text[b] == ')'
        if by_paren:
            sign = -sign
        # num-v2: '%' is format, not value ('45' under a '(%)' header is the same fact as '45%')
        c = canon_number(m.group('body'), conv)
        if c is None:  # num-v2: a tool that rewrote the decimal style ('1,234.56' in a comma document) is not wrong
            c = canon_number(m.group('body'), 'comma' if conv == 'dot' else 'dot')
        if c is None:
            key = ('raw', sign, m.group('body'), False)
        else:
            if c == '0':
                sign = 1
            key = ('num', sign, c, False)
        nums.append(key)
        spans.append((a, b))
        if by_paren and sign < 0:
            paren[key] += 1
            paren_at.append(len(nums) - 1)
    groups = []
    for g in SPACE_GROUP.finditer(text):
        comps = [k for k, (a, b) in zip(nums, spans) if g.start() <= a and b <= g.end()]
        jc = canon_number(g.group(0).replace(' ', ''), conv)
        if jc is not None and len(comps) >= 2:
            groups.append((('num', 1, jc, False), comps))
    rest, last = [], 0
    for a, b in spans:
        rest.append(text[last:a]); rest.append(' '); last = b
    rest.append(text[last:])
    words = []
    for w in WORD_RE.findall(''.join(rest).casefold()):
        if CJK_CHAR.search(w):
            for part in re.findall(r'[぀-ヿ㐀-䶿一-鿿豈-﫿]|[^぀-ヿ㐀-䶿一-鿿豈-﫿]+', w):
                words.append(part)
        else:
            words.append(w)
    return nums, words, {'paren': paren, 'paren_at': paren_at, 'groups': groups}


def merge_meta(metas):
    out = {'paren': collections.Counter(), 'groups': []}
    for m in metas:
        if m:
            out['paren'] += m['paren']; out['groups'] += m['groups']
    return out


def reconcile(ref_nums, out_nums, rmeta, ometa):
    """num-v2 (1.3.0): after exact matching, let a format alternative pair a missed number with a spurious one.
    A plain-space run counts as one number when the other side has that number unmatched and the run's parts are
    unmatched ('1 234' = '1,234'); a number made negative by parentheses alone pairs with the same positive number
    left unmatched on the other side ('12.5 (3.1)' = '12.5 ± 3.1'). Explicit signs never pair ('-5' != '5')."""
    R, O = collections.Counter(ref_nums), collections.Counter(out_nums)

    def swap(side, other, meta, lst):
        for joined, comps in (meta or {}).get('groups', []):
            need = collections.Counter(comps)
            if other[joined] > side[joined] and all(side[c] - other[c] >= n for c, n in need.items()):
                side.subtract(need); side[joined] += 1
                for c in comps:
                    lst.remove(c)
                lst.append(joined)
        for k, n in (meta or {}).get('paren', {}).items():
            pos = (k[0], 1, k[2], k[3])
            for _ in range(min(n, side[k] - other[k], other[pos] - side[pos])):
                side[k] -= 1; side[pos] += 1
                lst.remove(k); lst.append(pos)
    ref_nums, out_nums = list(ref_nums), list(out_nums)
    swap(R, O, rmeta, ref_nums)
    swap(O, R, ometa, out_nums)
    return ref_nums, out_nums


def key_str(k):
    kind, sign, v, pct = k
    return ('-' if sign < 0 else '') + v + ('%' if pct else '') + (' (raw)' if kind == 'raw' else '')


# ---------------------------------------------------------------- §0 reference

def pdftotext_version():
    p = subprocess.run(['pdftotext', '-v'], capture_output=True, text=True)
    m = re.search(r'version (\S+)', p.stdout + p.stderr)
    return m.group(1) if m else None


def font_used_names(page):
    names = set()
    for b in page.get_text('dict')['blocks']:
        for l in b.get('lines', []):
            for s in l['spans']:
                if s['text'].strip():
                    names.add(s['font'])
    return names


def _vis_key(w):
    return unicodedata.normalize('NFKC', w).casefold()


def page_visibility(pg, off_layers):
    """1.6.0 (parsing-design decisions 9, 11): the four visibility checks per text-trace span: outside the CropBox,
    render mode 3 or 7, opacity 0, on a layer that is off by default. Returns visible and hidden word multisets
    (NFKC-casefolded, whitespace-split span text) and hidden characters per reason."""
    crop = pg.cropbox
    vis, hid, chars = collections.Counter(), collections.Counter(), collections.Counter()
    for sp in pg.get_texttrace():
        text = ''.join(chr(c[0]) for c in sp['chars'])
        n = sum(1 for c in text if not c.isspace())
        if not n:
            continue
        chars['all'] += n
        if not pymupdf.Rect(sp['bbox']).intersects(crop):
            reason = 'outside_cropbox'
        elif sp.get('type') in (3, 7):
            reason = 'invisible_render_mode'
        elif sp.get('opacity', 1) == 0:
            reason = 'opacity_0'
        elif sp.get('layer') and sp['layer'] in off_layers:
            reason = 'layer_off'
        else:
            reason = None
        words = [_vis_key(w) for w in text.split()]
        if reason:
            chars[reason] += n
            hid.update(words)
        else:
            vis.update(words)
    return vis, hid, chars


def apply_visibility(text, vis, hid):
    """drop hidden words from the extractor's page text: a word that occurs hidden is kept only up to its visible
    count (later occurrences go). Words split differently by the two libraries stay (conservative). Returns the new
    text (whitespace runs kept, so line structure survives) and the number of words removed."""
    seen, removed, out = collections.Counter(), 0, []
    for part in re.split(r'(\s+)', text):
        if not part or part.isspace():
            out.append(part)
            continue
        k = _vis_key(part)
        if k in hid and seen[k] >= vis[k]:
            removed += 1
            continue
        seen[k] += 1
        out.append(part)
    return ''.join(out), removed


def build_reference(pdf, sha, cfg):
    """Per-page reference text, furniture lines, suspect flags and image share. Cached."""
    rcfg = {k: cfg[k] for k in ('reference_extractor', 'furniture', 'suspect_text_layer', 'image_dominant_share', 'normalizer_version')}
    rhash = hashlib.sha256(canon_json(rcfg).encode()).hexdigest()[:8]
    cache = os.path.join(OUT, 'reference', f'{sha}-{rhash}.json')
    if os.path.exists(cache):
        return json.load(open(cache, encoding='utf-8'))
    ex = cfg['reference_extractor']
    p = subprocess.run(['pdftotext', *ex['options'], pdf, '-'], capture_output=True)
    if p.returncode != 0:
        raise RuntimeError(f'pdftotext failed on {pdf}: {p.stderr[:300]}')
    chunks = p.stdout.decode('utf-8', errors='replace').split('\f')
    doc = pymupdf.open(pdf)
    n = doc.page_count
    texts = (chunks + [''] * n)[:n]
    fcfg, scfg = cfg['furniture'], cfg['suspect_text_layer']
    vcfg = ex.get('visibility')
    off_layers = set()
    if vcfg:
        try:
            off_layers = {o.get('name') for o in (doc.get_ocgs() or {}).values() if not o.get('on', True)}
        except Exception:
            off_layers = set()
    band_lines, pages = [], []
    vis_info = []
    for i, pg in enumerate(doc):
        if vcfg:
            vis, hid, vchars = page_visibility(pg, off_layers)
            inv = vchars['invisible_render_mode'] / vchars['all'] if vchars['all'] else 0.0
            if vchars['all'] >= vcfg['ocr_layer_min_chars'] and inv >= vcfg['ocr_layer_page_share']:
                # D1 (owner 2026-11-06): a page whose text is mostly an invisible OCR layer has no trusted text layer
                # (parsing-design decision 6): its reference is empty, so it scores as a scanned page
                texts[i], removed, ocr_only = '', None, True
            else:
                texts[i], removed = apply_visibility(texts[i], vis, hid) if hid else (texts[i], 0)
                ocr_only = False
            vis_info.append({'hidden_chars': {k: v for k, v in vchars.items() if k != 'all'}, 'chars': vchars['all'],
                             'words_removed': removed, 'ocr_layer_only': ocr_only})
        else:
            vis_info.append(None)
    for i, pg in enumerate(doc):
        h = pg.rect.height or 1
        lines = []
        for b in pg.get_text('dict')['blocks']:
            for l in b.get('lines', []):
                t = ''.join(s['text'] for s in l['spans']).strip()
                y0, y1 = l['bbox'][1], l['bbox'][3]
                if t and (y1 < fcfg['band_share'] * h or y0 > (1 - fcfg['band_share']) * h):
                    lines.append(t)
        band_lines.append(lines)
        flags = []
        used = font_used_names(pg)
        if any(sub in f.lower() for f in used for sub in scfg['symbol_font_name_substrings']):
            flags.append('symbol-font')
        t = texts[i]
        if scfg['private_use_area'] and any(0xE000 <= ord(c) <= 0xF8FF for c in t):
            flags.append('private-use-area')
        if scfg['unmapped_glyphs'] and any(c == '�' or (unicodedata.category(c) == 'Cc' and c not in '\n\r\t\f') for c in t):
            flags.append('unmapped-glyph')
        area = pg.rect.width * pg.rect.height or 1
        img = 0.0
        for im in pg.get_image_info():
            r = pymupdf.Rect(im['bbox']) & pg.rect
            if not r.is_empty:
                img += r.width * r.height
        pages.append({'page': i + 1, 'text': t, 'suspect_flags': flags, 'image_share': round(min(1.0, img / area), 4),
                      'has_images': bool(pg.get_image_info())})
        if vis_info[i] is not None:
            pages[-1]['visibility'] = vis_info[i]
    # furniture: band lines repeated (digits masked) on enough pages; exact strings removed per page
    if n >= fcfg['min_pages']:
        cnt = collections.Counter()
        for lines in band_lines:
            for k in {re.sub(r'\d+', '#', normalize(t)) for t in lines}:
                cnt[k] += 1
        need = max(fcfg['min_pages'], fcfg['min_page_share'] * n)
        rep = {k for k, c in cnt.items() if c >= need}
        for pgd, lines in zip(pages, band_lines):
            pgd['furniture'] = [t for t in lines if re.sub(r'\d+', '#', normalize(t)) in rep]
    else:
        for pgd in pages:
            pgd['furniture'] = []
    ref = {'schema': 'info-loss-reference/v1', 'source_sha256': sha, 'source_path': pdf, 'reference_config_hash': rhash,
           'extractor': {**ex, 'version_observed': pdftotext_version()},
           'layout_probe': {'tool': 'pymupdf', 'version': pymupdf.VersionBind}, 'pages': pages}
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    tmp = f'{cache}.{os.getpid()}.tmp'  # 1.7.0: atomic write (several hybrid runs may score at once)
    with open(tmp, 'w', encoding='utf-8') as fh:
        json.dump(ref, fh, ensure_ascii=False)
    os.replace(tmp, cache)
    return ref


# ---------------------------------------------------------------- output adapters (per tool format)

ALT_LINE = re.compile(r'(^|\|)\s*(?:\*\*)?(?:logo|photo|drawing|icon|image|map|screenshot|illustration|signature|seal|flow_chart|chart|diagram)\s*:[^\n|]*', re.I | re.M)
VERBOSE = re.compile(r'<verbose>(.*?)</verbose>', re.S)


def manifest(run_dir):
    return json.load(open(os.path.join(run_dir, 'manifest.json'), encoding='utf-8'))


def pages_liteparse(run_dir):
    r = json.load(open(os.path.join(run_dir, 'raw', 'markdown', 'parse-result.json'), encoding='utf-8'))
    out = collections.defaultdict(list)
    for p in r['pages']:
        out[p['pageNum']].append(p.get('markdown') or '')
    return out


def pages_llamaparse(run_dir):
    r = json.load(open(os.path.join(run_dir, 'raw', 'items.json'), encoding='utf-8'))
    out = collections.defaultdict(list)
    for p in r['pages']:
        for it in p.get('items', []):
            md = it.get('md') or it.get('value') or ''
            out[p['page_number']].append(ALT_LINE.sub(r'\1 ', md))
    return out


def pages_reducto(run_dir):
    r = json.load(open(os.path.join(run_dir, 'raw', 'response.json'), encoding='utf-8'))
    out = collections.defaultdict(list)
    for ch in r['result']['chunks']:
        for b in ch['blocks']:
            c = b.get('content') or ''
            if b.get('type') == 'Figure':
                c = '\n'.join(VERBOSE.findall(c))
            bb = b.get('bbox') or {}
            out[bb.get('original_page') or bb.get('page') or 0].append(c)
    return out


PADDLE_TOOLS = {'paddle-text': 'text', 'paddle-structure': 'structure', 'paddle-vl': 'vl'}
PADDLE_NOTE = ('paddle-* rows: the image check (verified-from-image, OCR disagreement) uses PaddleOCR PP-OCR text mode as one of its '
               'two engines, so these outputs are checked partly by the same OCR family; EasyOCR must agree in every case.')
PANEL_NOTE = ('Image numbers (1.5.0, panel-v1): an output number the text layer lacks is checked against the OCR panel '
              '(PP-OCR = paddle family, EasyOCR, LightOnOCR 0.8B-grounding raw output = lighton family). It counts as verified, and '
              'enters the INR pool, only when at least 2 families other than the tool\'s own read it on that page; the tool\'s own '
              'family never supports it. So a paddle-* or docling-* tool is checked by EasyOCR and LightOn, a lightonocr-* tool by '
              'PP-OCR and EasyOCR, and an unmapped tool (liteparse, llamaparse, reducto) needs 2 of the 3. INR pools differ per '
              'family (column "INR pool" below). Unsupported (1.5.1) counts every number no other family confirms, so a tool that is '
              'itself a panel engine (lightonocr-0.8B-grounding, paddle-text against the PP-OCR cache) cannot vouch for its own numbers.')


def pages_paddle(mode):
    """One PaddleOCR reader over a run chain (oldest first); a re-read page supersedes the same page of an earlier run."""
    def read(run_dirs):
        out = {}
        for rd in run_dirs:
            for p in manifest(rd)['pages']:
                if p['readers'].get(mode, {}).get('status') != 'ok':
                    continue
                d = os.path.join(rd, 'raw', mode, f"p{p['page']:04d}")
                if mode == 'text':
                    js = sorted(glob.glob(os.path.join(d, '*.json')))
                    r = json.load(open(js[0], encoding='utf-8')) if js else {}
                    out[p['page']] = ['\n'.join(r.get('res', r).get('rec_texts', []))]
                else:
                    out[p['page']] = [open(f, encoding='utf-8').read() for f in sorted(glob.glob(os.path.join(d, '*.md')))]
        return out
    return read


def pages_paddle_consolidated(run_dir):
    """scripts/paddleocr_consolidate.py output: document.json pages[].markdown (furniture already left out)."""
    r = json.load(open(os.path.join(run_dir, 'document.json'), encoding='utf-8'))
    return {p['page']: [p['markdown']] for p in r['pages']}


# frozen LightOnOCR trial (artifacts/trials/lightonocr/, doc/market/lightonocr-a01-a107-summary.md): one config hash per tool
LIGHTONOCR_TOOLS = {'lightonocr-0.8B-plain': '5504eb4b', 'lightonocr-0.8B-grounding': '61517248',
                    'lightonocr-1B-plain': '180dc999', 'lightonocr-1B-grounding': '355ab692'}


def pages_lightonocr(run_dir):
    """lightonocr-adapter-v1 output: derived/v1/document.json pages[].markdown by physical page (plain: the content as
    returned; grounding: LightOn's to_markdown of the parsed blocks, nothing dropped)."""
    r = json.load(open(os.path.join(run_dir, 'derived', 'v1', 'document.json'), encoding='utf-8'))
    return {p['physical_page']: [p['markdown'] or ''] for p in r['pages'] if p['status'] == 'succeeded'}


# frozen Docling trial (artifacts/trials/docling/, doc/market/docling-a01-a107-summary.md): one manifest configuration per
# tool (config hashes vary per OCR script class, so select by configuration name)
DOCLING_TOOLS = {'docling-textlayer': 'standard-textlayer', 'docling-forceocr': 'standard-forceocr'}


def pages_docling(run_dir):
    """docling-adapter-v1 output: derived/v1/document.json pages[].markdown by physical page (Docling's
    export_to_markdown(page_no=N) with every content layer, pictures as image links)."""
    r = json.load(open(os.path.join(run_dir, 'derived', 'v1', 'document.json'), encoding='utf-8'))
    return {p['physical_page']: [p['markdown'] or ''] for p in r['pages'] if p['status'] == 'succeeded'}


# frozen MinerU 4.1.7 trial (trials/mineru/, doc/trials/mineru/summary.md): tool -> (manifest configuration, frozen
# config_hash); MinerU 4.1.7 has one config hash per configuration (OCR language hard-wired)
MINERU_TOOLS = {'mineru-pipeline-auto': ('A', 'ff9547d8'), 'mineru-pipeline-ocr': ('C', '69e790a9'),
                'mineru-vlm': ('B', 'c50b0326'), 'mineru-hybrid': ('D', 'cc53e939')}
_MINERU_DETAILS = re.compile(r'\n*<details>\s*<summary>[^<]*</summary>.*?</details>', re.S)


def pages_mineru(run_dir):
    """mineru-adapter-v1 output: derived/v1/document.json pages[].markdown by physical page (MinerU's content-list
    Markdown per page, tables as HTML, discarded furniture blocks kept). §1 rule 2 (figure alt-text and descriptions
    are left out): on blocks labelled mineru.image_analysis (the VLM's text for an image/chart crop, tier advanced)
    the <details> element MinerU renders it in is removed; the image link, captions and footnotes stay."""
    r = json.load(open(os.path.join(run_dir, 'derived', 'v1', 'document.json'), encoding='utf-8'))
    out = {}
    for p in r['pages']:
        if p['status'] != 'succeeded':
            continue
        md = p['markdown'] or ''
        for b in p.get('blocks') or []:
            if (b.get('mineru') or {}).get('image_analysis') and b.get('markdown'):
                stripped = _MINERU_DETAILS.sub('', b['markdown'])
                if stripped == b['markdown'] or b['markdown'] not in md:
                    raise RuntimeError(f"{run_dir}: page {p['physical_page']} block {b['id']}: image-analysis text not removable")
                md = md.replace(b['markdown'], stripped, 1)
        out[p['physical_page']] = [md]
    return out


# 1.7.1: frozen Unlimited OCR 2 trial (trials/unlimited-ocr-2/, doc/trials/unlimited-ocr-2/summary.md): tool ->
# (manifest configuration key, accepted config hashes). B single only (A skipped at the pilot gate); B has completed runs
# under extract_version 1 (02d0031b, 48 accepted) and 2 (99e4b025); superseded ev1 runs are predecessors, so not heads.
UOCR2_TOOLS = {'unlimited-ocr-2-single': ('B', ('02d0031b', '99e4b025'))}


def pages_uocr2(run_dir):
    """uocr2-adapter-v1 output: derived/v1/document.json pages[].markdown by physical page (the model's blocks in its
    order; titles as headings, tables as the model's HTML, image/chart blocks as crop links with no description text)."""
    r = json.load(open(os.path.join(run_dir, 'derived', 'v1', 'document.json'), encoding='utf-8'))
    return {p['physical_page']: [p['markdown'] or ''] for p in r['pages'] if p['status'] == 'succeeded'}


# 1.7.2: frozen DeepSeek-OCR-2 trial (trials/deepseek-ocr-2/, doc/trials/deepseek-ocr-2/summary.md): tool -> frozen
# config hash. One configuration (A grounding); its manifests carry no configuration key, so runs are selected by hash.
DSOCR2_TOOLS = {'deepseek-ocr-2-grounding': '099005b8'}


def pages_dsocr2(run_dir):
    """dsocr2-adapter-v1 output: derived/v1/document.json pages[].markdown by physical page (the model's grounding blocks
    in its order; tables as the model's HTML, image blocks as crop links with no description text)."""
    r = json.load(open(os.path.join(run_dir, 'derived', 'v1', 'document.json'), encoding='utf-8'))
    return {p['physical_page']: [p['markdown'] or ''] for p in r['pages'] if p['status'] == 'succeeded'}


# 1.7.3: frozen OXR-1.0 trial (trials/oxr/, doc/trials/oxr/summary.md): tool -> frozen config hash. One configuration
# (A keep-hf: keep_header_footer true); its manifests carry no configuration key, so runs are selected by hash.
# oxr-keephf scores the page Markdown as returned; oxr-nohf is the vendor-default view (keep_header_footer false) rebuilt
# by removing every Page-header / Page-footer block's own segment from the page Markdown.
OXR_TOOLS = {'oxr-keephf': 'b46b9a9c', 'oxr-nohf': 'b46b9a9c'}
OXR_HF = ('Page-header', 'Page-footer')


def _oxr_drop_hf(page):
    segs = (page['markdown'] or '').strip('\n').split('\n\n')
    i = 0
    for b in page.get('blocks') or []:
        m = b.get('markdown') or ''
        if b['type'] not in OXR_HF or not m.strip():
            continue
        forms = (f'*{m}*', m)
        j = next((k for k in range(i, len(segs)) if segs[k] in forms), None)
        if j is None:
            j = next((k for k in range(len(segs)) if segs[k] in forms), None)
        if j is None:
            raise RuntimeError(f"oxr page {page['physical_page']} block {b['id']}: header/footer segment not found")
        del segs[j]
        i = j
    return '\n\n'.join(segs)


def pages_oxr(drop_hf):
    def f(run_dir):
        """oxr-adapter-v1 output: derived/v1/document.json pages[].markdown by physical page (OXR's own page Markdown: blocks
        in model reading order, tables as HTML, Picture blocks as crop links with no description text); pages that failed
        for good are absent (scored as failed)."""
        r = json.load(open(os.path.join(run_dir, 'derived', 'v1', 'document.json'), encoding='utf-8'))
        return {p['physical_page']: [_oxr_drop_hf(p) if drop_hf else (p['markdown'] or '')]
                for p in r['pages'] if p['status'] == 'succeeded'}
    return f


# 1.7.4: frozen TeleOCR trial (trials/teleocr/, doc/trials/teleocr/summary.md): tool -> frozen config hash. One
# configuration (A, LAYOUT_MODE Detection); its manifests carry no configuration key, so runs are selected by hash.
TELEOCR_TOOLS = {'teleocr-detection': '10aadd19'}


def pages_teleocr(run_dir):
    """teleocr-adapter-v1 output: derived/v1/document.json pages[].markdown by physical page (TeleOCR's own union_make
    page Markdown, header/footer/page-number blocks included as TeleOCR emits them; tables as HTML; image blocks as crop
    links plus their printed captions and footnotes, no description text)."""
    r = json.load(open(os.path.join(run_dir, 'derived', 'v1', 'document.json'), encoding='utf-8'))
    return {p['physical_page']: [p['markdown'] or ''] for p in r['pages'] if p['status'] == 'succeeded'}


# 1.7.5: frozen OvisOCR3 trial (trials/ovisocr3/, doc/trials/ovisocr3/summary.md): tool -> frozen config hash. Two
# configurations: A structured (JSON array of bbox/category/content per page) and B markdown; runs are selected by the
# frozen hash, as for the other single-model trials.
OVISOCR3_TOOLS = {'ovisocr3-structured': '5213662f', 'ovisocr3-markdown': '5d0395a2'}


def pages_ovisocr3(run_dir):
    """ovisocr3-adapter-v1 output: derived/v1/document.json pages[].markdown by physical page. A: the vendor's
    structured_to_markdown projection (every element's content in emitted order, every category kept, header/footer
    included); B: the model's Markdown as returned. Tables as HTML; image tags rewritten to crop links with no
    description text."""
    r = json.load(open(os.path.join(run_dir, 'derived', 'v1', 'document.json'), encoding='utf-8'))
    return {p['physical_page']: [p['markdown'] or ''] for p in r['pages'] if p['status'] == 'succeeded'}


# 1.7.6: frozen GLM-OCR trial (trials/glmocr/, doc/trials/glmocr/summary.md): tool -> frozen config hash. Two
# configurations of the SDK pipeline (PP-DocLayoutV3 layout + GLM-OCR 0.9B region recognition): A vendor (the SDK's own
# label mapping, header/footer/page-number classes abandoned) and B keep-all (abandon classes and chart read as text).
# 1.7.7 (owner, 2026-11-11): glmocr-keepall-noref is configuration B read without the layout model's `reference`
# container regions. A `reference` region spans a whole reference list whose entries are also detected as
# `reference_content` regions, so B (which reads every class) prints each list twice; the vendor mapping abandons the
# container. The view removes each `reference` block's own segment from the page Markdown, as oxr-nohf does for
# headers and footers; every other abandon class B reads (header, footer, number, footnote, aside, images) stays in.
GLMOCR_TOOLS = {'glmocr-vendor': '07a38acc', 'glmocr-keepall': '13b5341a', 'glmocr-keepall-noref': '13b5341a'}
GLMOCR_CONTAINERS = ('reference',)


def _glmocr_drop_containers(page, types=GLMOCR_CONTAINERS):
    md = (page['markdown'] or '').strip('\n')
    pos = 0
    for b in page.get('blocks') or []:
        m = (b.get('markdown') or '').strip('\n')
        if b['type'] not in types or not m.strip():
            continue
        j, k = md.find(m, pos), None
        while j >= 0:  # a whole segment: bounded by the page edges or the formatter's blank-line separator
            k = j + len(m)
            if (j == 0 or md[:j].endswith('\n\n')) and (k == len(md) or md[k:].startswith('\n\n')):
                break
            j = md.find(m, j + 1)
        if j < 0:
            raise RuntimeError(f"glmocr page {page['physical_page']} block {b['id']}: container segment not found")
        md = (md[:j] + md[k:]).replace('\n\n\n\n', '\n\n').strip('\n')
        pos = max(0, j - 2)
    return md


def pages_glmocr(drop_containers):
    def f(run_dir):
        """glmocr-adapter-v1 output: derived/v1/document.json pages[].markdown by physical page = the SDK's own page
        Markdown (ResultFormatter), image links rewritten to crop links; chart crops the formatter leaves out (B) added
        as crop links; tables as HTML; no description text. drop_containers: without `reference` container segments."""
        r = json.load(open(os.path.join(run_dir, 'derived', 'v1', 'document.json'), encoding='utf-8'))
        return {p['physical_page']: [_glmocr_drop_containers(p) if drop_containers else (p['markdown'] or '')]
                for p in r['pages'] if p['status'] == 'succeeded'}
    return f


# 1.7.8: frozen MiniCPM-OCR 1.0 trial (trials/minicpmocr/, doc/trials/minicpmocr/summary.md): tool -> frozen config
# hash. Two configurations of the SDK staged pipeline (PP upright/deskew + PP-DocLayoutV3 layout + MiniCPM-OCR 1.0 region
# recognition through vLLM with DSpark): A vendor (the SDK's own label mapping: header/footer images not read; header,
# footer, page number, footnote and aside text read but left out of the page Markdown) and B keep-all (header/footer
# images read as text, nothing left out of the page Markdown; `image` stays a crop). The SDK itself drops the
# `reference` container region, so B does not print reference lists twice.
# 1.7.9 (owner, 2026-11-14): the -nochart views are the same runs with each `chart` block's own segment (the vendor's
# `Chart to Table:` reading, an HTML table of estimated series values) removed from the page Markdown; the chart's crop
# link stays, so the chart is a cut-out as in v0 scope. 1.7.8 put 94% of both configurations' unsupported numbers on the
# 274 pages with chart regions.
MINICPMOCR_TOOLS = {'minicpmocr-vendor': '76139b88', 'minicpmocr-keepall': 'cb59632b',
                    'minicpmocr-vendor-nochart': '76139b88', 'minicpmocr-keepall-nochart': 'cb59632b'}
# 1.7.10 (owner, 2026-11-22, step 2 pilot Q1 b; step4/prompts/minicpmocr-105-rerun.md): the same engine on SDK 1.0.5
# (trials/minicpmocr105/, configuration B keep-all, config hash bfd2d481), scored exactly as 1.7.8 / 1.7.9 score B: the full
# view and the -nochart view (chart blocks' own segments removed, crop link kept). Local A was not run (no decision uses it).
MINICPMOCR105_TOOLS = {'minicpmocr105-keepall': 'bfd2d481', 'minicpmocr105-keepall-nochart': 'bfd2d481'}


def pages_minicpmocr(drop_charts):
    def f(run_dir):
        """minicpmocr-adapter-v1 output: derived/v1/document.json pages[].markdown by physical page = the SDK's own
        page Markdown, image links rewritten to crop links, chart/seal crop links added by the adapter; tables as HTML;
        no description text. drop_charts: without the chart blocks' own segments (crop links kept)."""
        r = json.load(open(os.path.join(run_dir, 'derived', 'v1', 'document.json'), encoding='utf-8'))
        return {p['physical_page']: [_glmocr_drop_containers(p, ('chart',)) if drop_charts else (p['markdown'] or '')]
                for p in r['pages'] if p['status'] == 'succeeded'}
    return f


def failed_pages(run_dir):
    """1.7.3: physical pages a partial run lists as failed for good (derived/v1/document.json page status)"""
    r = json.load(open(os.path.join(run_dir, 'derived', 'v1', 'document.json'), encoding='utf-8'))
    return {p['physical_page'] for p in r['pages'] if p['status'] != 'succeeded'}


# 1.7.3: a partial run (a frozen trial whose run finished with some pages failed for good) is scored page by page: its
# failed pages are 'failed' (all their content lost) and the run stays in the common set. Any other status fails the run.
SCORED_STATUSES = ('completed', 'partial')


# 1.7.0: hybrid iterations (step4/prompts/hybrid-a01-a107.md), tool name hybrid-<run>-iNN, packages in
# trials/<tool name>/<anchor>-<rules_hash>/ in the paddle-consolidated layout; scored as unmapped tools (family null)
HYBRID_TOOL = re.compile(r'hybrid-[a-z0-9]{1,12}-i\d\d(?:-[a-z0-9]{1,24})?$')  # optional suffix: ablation builds


def is_hybrid(tool):
    return bool(HYBRID_TOOL.match(tool))


class _Adapters(dict):
    def __missing__(self, tool):
        if is_hybrid(tool):
            return pages_paddle_consolidated
        raise KeyError(tool)


ADAPTERS = {'liteparse': pages_liteparse, 'llamaparse': pages_llamaparse, 'reducto': pages_reducto,
            **{t: pages_paddle(m) for t, m in PADDLE_TOOLS.items()}, 'paddle-consolidated': pages_paddle_consolidated,
            **{t: pages_lightonocr for t in LIGHTONOCR_TOOLS},
            **{f'lightonocr-{m}-consolidated{v}': pages_paddle_consolidated for m in ('0.8B', '1B') for v in ('', '-v2')},
            **{t: pages_docling for t in DOCLING_TOOLS},
            **{t: pages_mineru for t in MINERU_TOOLS},
            **{t: pages_uocr2 for t in UOCR2_TOOLS},
            **{t: pages_dsocr2 for t in DSOCR2_TOOLS},
            'oxr-keephf': pages_oxr(False), 'oxr-nohf': pages_oxr(True),
            **{t: pages_teleocr for t in TELEOCR_TOOLS},
            **{t: pages_ovisocr3 for t in OVISOCR3_TOOLS},
            'glmocr-vendor': pages_glmocr(False), 'glmocr-keepall': pages_glmocr(False),
            'glmocr-keepall-noref': pages_glmocr(True),
            **{t: pages_minicpmocr(t.endswith('-nochart')) for t in MINICPMOCR_TOOLS},
            **{t: pages_minicpmocr(t.endswith('-nochart')) for t in MINICPMOCR105_TOOLS}}
ADAPTERS = _Adapters(ADAPTERS)


def select_paddle_runs():
    """Per anchor: the newest complete paddle-ocr run with its predecessor chain back to the full run, scored as one run."""
    runs = {}
    for m in glob.glob(os.path.join(TRIALS, 'paddle-ocr', '*', 'manifest.json')):
        d = json.load(open(m, encoding='utf-8'))
        if d.get('status') == 'complete':
            runs[d['run_id']] = (os.path.dirname(m), d)
    preds = {d.get('predecessor_run_id') for _, d in runs.values()}
    sel = {}
    for rid, (rd, d) in runs.items():
        if rid in preds:
            continue
        chain = [(rd, d)]
        while chain[0][1].get('predecessor_run_id'):
            prev = runs.get(chain[0][1]['predecessor_run_id'])
            if prev is None:
                raise RuntimeError(f"{rid}: predecessor {chain[0][1]['predecessor_run_id']} is not a complete run")
            chain.insert(0, prev)
        if chain[0][1]['source']['submitted_pages'] != 'all':
            raise RuntimeError(f'{rid}: run chain does not start with a full run')
        if d['anchor_id'] in sel:
            raise RuntimeError(f"{d['anchor_id']}: more than one current paddle-ocr run chain")
        sel[d['anchor_id']] = ([x[0] for x in chain], {'run_id': '+'.join(x[1]['run_id'] for x in chain), 'status': 'completed',
                                                     'source': chain[0][1]['source'], 'anchor_id': d['anchor_id']})
    return sel


def select_runs(tool):
    """Latest run per anchor: the one no other run names as predecessor (completed preferred)."""
    if tool in PADDLE_TOOLS:
        return select_paddle_runs()
    runs = collections.defaultdict(list)
    service = ('lightonocr' if tool in LIGHTONOCR_TOOLS else 'docling' if tool in DOCLING_TOOLS
               else 'mineru' if tool in MINERU_TOOLS else 'unlimited-ocr-2' if tool in UOCR2_TOOLS
               else 'deepseek-ocr-2' if tool in DSOCR2_TOOLS else 'oxr' if tool in OXR_TOOLS
               else 'teleocr' if tool in TELEOCR_TOOLS else 'ovisocr3' if tool in OVISOCR3_TOOLS
               else 'glmocr' if tool in GLMOCR_TOOLS else 'minicpmocr' if tool in MINICPMOCR_TOOLS
               else 'minicpmocr105' if tool in MINICPMOCR105_TOOLS else tool)
    for m in glob.glob(os.path.join(TRIALS, service, '*', 'manifest.json')):
        d = json.load(open(m, encoding='utf-8'))
        if tool in LIGHTONOCR_TOOLS and d.get('config_hash') != LIGHTONOCR_TOOLS[tool]:
            continue
        if tool in DOCLING_TOOLS and d.get('configuration') != DOCLING_TOOLS[tool]:
            continue
        if tool in MINERU_TOOLS and (d.get('configuration'), d.get('config_hash')) != MINERU_TOOLS[tool]:
            continue
        if tool in UOCR2_TOOLS and ((d.get('configuration') or {}).get('key') != UOCR2_TOOLS[tool][0]
                                    or d.get('config_hash') not in UOCR2_TOOLS[tool][1]):
            continue
        if tool in DSOCR2_TOOLS and d.get('config_hash') != DSOCR2_TOOLS[tool]:
            continue
        if tool in OXR_TOOLS and d.get('config_hash') != OXR_TOOLS[tool]:
            continue
        if tool in TELEOCR_TOOLS and d.get('config_hash') != TELEOCR_TOOLS[tool]:
            continue
        if tool in OVISOCR3_TOOLS and d.get('config_hash') != OVISOCR3_TOOLS[tool]:
            continue
        if tool in GLMOCR_TOOLS and d.get('config_hash') != GLMOCR_TOOLS[tool]:
            continue
        if tool in MINICPMOCR_TOOLS and d.get('config_hash') != MINICPMOCR_TOOLS[tool]:
            continue
        if tool in MINICPMOCR105_TOOLS and d.get('config_hash') != MINICPMOCR105_TOOLS[tool]:
            continue
        runs[d['anchor_id']].append((os.path.dirname(m), d))
    if is_hybrid(tool):  # 1.7.0: one package per anchor, so the scored rules are never ambiguous
        many = sorted(a for a, rs in runs.items() if len(rs) > 1)
        if many:
            sys.exit(f'{tool}: more than one package for {many} in trials/{tool}/ (keep one rules hash per anchor)')
    sel = {}
    for a, rs in runs.items():
        preds = {d.get('predecessor_run_id') for _, d in rs}
        heads = [x for x in rs if x[1]['run_id'] not in preds] or rs
        heads.sort(key=lambda x: (x[1].get('status') == 'completed', str(x[1].get('completed_at') or x[1].get('created_at')), x[1]['run_id']))
        sel[a] = heads[-1]
    return sel


# ---------------------------------------------------------------- §3 matching

def subtract(counter, items):
    for k in items:
        if counter.get(k, 0) > 0:
            counter[k] -= 1


def fuzzy_text_match(ref_words, out_words, threshold):
    """Greedy: each ref word (stable order) takes its most similar unused output word; ties -> lowest output index."""
    pos = collections.defaultdict(collections.deque)
    for i, w in enumerate(out_words):
        pos[w].append(i)
    vocab = list(pos)
    cache = {}
    cost = total = 0.0
    matched_out = 0
    for r in ref_words:
        L = len(r)
        total += L
        q = pos.get(r)
        if q:
            q.popleft(); matched_out += 1
            continue
        if r not in cache:
            cache[r] = [(s, w) for w, s, _ in process.extract(r, vocab, scorer=Levenshtein.normalized_similarity,
                                                                score_cutoff=threshold, limit=None) if w != r]
        best = None
        for s, w in cache[r]:
            q = pos[w]
            if q and (best is None or s > best[0] or (s == best[0] and q[0] < pos[best[1]][0])):
                best = (s, w)
        if best:
            pos[best[1]].popleft(); matched_out += 1
            cost += (1 - best[0]) * L
        else:
            cost += L
    return {'ref_chars': total, 'cost': cost, 'matched_out_words': matched_out}


def score_streams(ref_nums, ref_words, out_nums, out_words, cfg, verified_pool=None, unverified_pool=None,
                  supported_pool=None, seen_pool=None, image_only=None, image_hits=None, ref_meta=None, out_meta=None):
    """verified_pool: spurious candidates confirmed by the OCR image-only numbers (§3), page-scoped by the caller.
    unverified_pool: spurious candidates on image-dominant pages (§4); only what OCR did not verify counts there.
    supported_pool: spurious candidates an OCR engine of a different family than the tool reads (neutral, 1.1.0).
    seen_pool: candidates any engine reads; what is spurious and outside it is unsupported (1.1.0).
    image_only / image_hits: numbers every engine reads but the text layer lacks, and the output's share of them.
    ref_meta / out_meta: tokenize_ex format alternatives, applied by reconcile() before matching (1.3.0)."""
    if ref_meta or out_meta:
        ref_nums, out_nums = reconcile(ref_nums, out_nums, ref_meta, out_meta)
    R, O = collections.Counter(ref_nums), collections.Counter(out_nums)
    inter = R & O
    matched = sum(inter.values())
    spurious = O - R
    missed = R - O
    V = spurious & (verified_pool or collections.Counter())
    S = (spurious - V) & (supported_pool or collections.Counter())
    U = (spurious - V - S) & (unverified_pool or collections.Counter())
    verified, supported, unverified = sum(V.values()), sum(S.values()), sum(U.values())
    spurious = spurious - V - S - U
    seen = spurious & (seen_pool or collections.Counter())
    unsupported = spurious - seen
    # 1.5.1 (owner, 2026-11-02): unsupported = confirmed by no family other than the tool's own; same-family-only is a
    # reported subset, so a tool that is itself a panel engine cannot vouch for its own numbers here either
    if cfg.get('image_numbers', {}).get('unsupported_includes_same_family'):
        unsupported = spurious
    n_out = len(out_nums)
    prec_den = n_out - verified - supported - unverified
    nr = matched / len(ref_nums) if ref_nums else None
    np_ = matched / prec_den if prec_den > 0 else None
    n_img, n_hit = sum((image_only or collections.Counter()).values()), sum((image_hits or collections.Counter()).values())
    t = fuzzy_text_match(ref_words, out_words, cfg['text_similarity']['threshold'])
    RW, OW = collections.Counter(ref_words), collections.Counter(out_words)
    dup = sum(max(0, OW[w] - RW[w]) for w in OW if RW[w] > 0)
    return {
        'ref_numbers': len(ref_nums), 'out_numbers': n_out, 'matched_numbers': matched,
        'missed_numbers': sum(missed.values()), 'spurious_numbers': sum(spurious.values()),
        'verified_from_image': verified, 'image_supported': supported, 'unverified_image_dominant': unverified,
        'same_family_only': sum(seen.values()), 'unsupported_numbers': sum(unsupported.values()),
        'unsupported_rate': sum(unsupported.values()) / n_out if n_out else None,
        'image_numbers': n_img, 'image_numbers_reproduced': n_hit,
        'image_number_recall': n_hit / n_img if n_img else None,
        'number_recall': nr,
        'number_precision': np_,
        'number_f1': 2 * nr * np_ / (nr + np_) if nr is not None and np_ is not None and nr + np_ > 0 else None,
        'unsupported_examples': [key_str(k) for k, _ in unsupported.most_common(15)],
        'unique_number_recall': sum(1 for k in R if O[k]) / len(R) if R else None,
        'verified_from_image_share': verified / n_out if n_out else None,
        'verified_examples': [key_str(k) for k, _ in V.most_common(10)],
        'ref_words': len(ref_words), 'out_words': len(out_words), 'ref_chars': t['ref_chars'], 'text_cost': t['cost'],
        'text_matched_out_words': t['matched_out_words'], 'duplicated_words': dup,
        'text_recall': 1 - t['cost'] / t['ref_chars'] if t['ref_chars'] else None,
        'text_precision': t['matched_out_words'] / len(out_words) if out_words else None,
        'duplication_rate': dup / len(out_words) if out_words else None,
        'missed_examples': [key_str(k) for k, _ in missed.most_common(15)],
        'spurious_examples': [key_str(k) for k, _ in spurious.most_common(15)],
    }


# ---------------------------------------------------------------- per-artifact scoring

# per-page counts (1.2.0): raw counts only, so a page class, region or document cell is a sum (ratios come from sums)
COUNT_KEYS = ['ref_numbers', 'out_numbers', 'matched_numbers', 'verified_from_image', 'image_supported',
              'unverified_image_dominant', 'same_family_only', 'unsupported_numbers', 'image_numbers', 'image_numbers_reproduced',
              'ref_words', 'out_words', 'ref_chars', 'text_cost', 'text_matched_out_words', 'duplicated_words']
PAGE_CLASSES = ['native-trusted', 'native-suspect', 'image-dominant', 'scanned', 'blank']


def page_class(pg, o, cfg):
    """routing class from pre-parse signals only (C2): text-layer size, image share, font/Unicode flags, two-engine OCR
    disagreement. The judge's verdict is never read, so a production router can compute the same class. Separate from
    the scoring status."""
    pc = cfg['page_class']
    sig = {'text_chars': sum(1 for c in pg['text'] if not c.isspace()), 'has_images': pg['has_images'],
           'image_share': pg['image_share'], 'font_flags': bool(pg['suspect_flags']), 'ocr_disagree': bool(o and o['disagree'])}
    if sig['text_chars'] < pc['min_text_chars']:
        cls = 'scanned' if sig['has_images'] else 'blank'
    elif sig['image_share'] >= pc['image_dominant_share']:
        cls = 'image-dominant'
    elif sig['font_flags'] or sig['ocr_disagree']:
        cls = 'native-suspect'
    else:
        cls = 'native-trusted'
    return cls, sig


def suspect(pg, o, cfg):
    font = bool(pg['suspect_flags'])
    if not cfg['ocr_check'] or o is None:
        return font
    rule = cfg['ocr']['suspect_rule']
    if rule == 'ocr_judge':
        if o.get('judge'):  # a verdict is about the page: it decides whenever one exists (1.3.0: even when a later
            return o['judge']['unreliable']  # tokenizer no longer fires the signal; 1.4.0: also on both-signal pages)
        if font and o['disagree']:
            return True
        if font != o['disagree']:  # exactly one signal: OCR disagreement decides until a verdict exists
            return o['disagree']
        return False
    return (font and o['disagree']) if rule == 'font_and_ocr' else (font or o['disagree'])


def numbers_trusted(o, cfg):
    """1.4.0: a page the judge found unreliable whose judged numbers all match the image (at least min_items of them).
    Its words are wrong, its numbers are not, so the numbers stay scored and only the text is left out"""
    j = (o or {}).get('judge')
    return bool(j and j['unreliable'] and j.get('number_bad_share') == 0
                and (j.get('numbers_judged') or 0) >= cfg['judge']['min_items'])


def panel_family(cfg, tool):
    """the tool's image-number panel family, or None (1.5.0: image_number_panel.families is the one source)"""
    if is_hybrid(tool):  # 1.7.0: hybrid tools are unmapped
        return None
    return (cfg.get('image_number_panel') or {}).get('families', {}).get(tool)


def load_panel(anchor, sha, cfg, ocr_recs):
    """engine -> {page: text} for every image_number_panel engine (1.5.0). An OCR-cache engine reuses its cache; a
    frozen tool output is read through the tool's adapter (raw OCR output only, never a consolidated package).
    Also returns a fingerprint per tool-output engine (sha256 of the file read), so the summary names what voted."""
    import info_loss_ocr
    texts, prints = {}, {}
    for e, ec in cfg['image_number_panel']['engines'].items():
        src = ec['source']
        if 'ocr_cache' in src:
            rec = ocr_recs.get(src['ocr_cache'])
            if rec is None:
                p = os.path.join(OUT, 'ocr', f'{src["ocr_cache"]}-{info_loss_ocr.ocr_hash(cfg, src["ocr_cache"])}', f'{sha}.json')
                rec = json.load(open(p, encoding='utf-8'))
            texts[e] = {i + 1: '\n'.join(l[0] for l in pg['lines']) for i, pg in enumerate(rec['pages'])}
            continue
        tool = src['tool_output']
        if LIGHTONOCR_TOOLS.get(tool) != src['config_hash']:
            raise RuntimeError(f'panel engine {e}: {tool} is not config {src["config_hash"]}')
        runs = select_runs(tool)
        if anchor not in runs:  # e.g. llamaparse-only anchors past the frozen trial: no vote, reported in the summary
            texts[e], prints[e] = {}, None
            continue
        rd, man = runs[anchor]
        if (man['source'].get('sha256') or man['source'].get('input_hash')) != sha or man.get('status') != 'completed':
            raise RuntimeError(f'panel engine {e}: {tool} run {man["run_id"]} is not a completed run of source {sha}')
        texts[e] = {n: '\n\n'.join(parts) for n, parts in ADAPTERS[tool](rd).items()}
        doc = os.path.join(rd, 'derived', 'v1', 'document.json')
        prints[e] = hashlib.sha256(open(doc, 'rb').read()).hexdigest()
    return texts, prints


def family_votes(engine_counts, cfg):
    """family -> multiset union of its engines' counters: engines of one family give one vote"""
    out = collections.defaultdict(collections.Counter)
    for e, E in engine_counts.items():
        out[cfg['image_number_panel']['engines'][e]['family']] |= E
    return dict(out)


def panel_bands(votes, family, k):
    """1.5.0 copy bands over the families other than `family`: the k-th highest count (read by >= k other families:
    the pool), the copies above it up to the highest (exactly one other family reads them), and the copies above that
    up to the highest of every family (only the tool's own family reads them). Disjoint, so a copy is in one band."""
    others = [C for f, C in votes.items() if f != family]
    keys = set().union(*votes.values()) if votes else set()
    pool, one, any_ = collections.Counter(), collections.Counter(), collections.Counter()
    for v in keys:
        cs = sorted((C[v] for C in others), reverse=True)
        pool[v] = cs[k - 1] if len(cs) >= k else 0
        one[v] = cs[0] if cs else 0
        any_[v] = max(C[v] for C in votes.values())
    return +pool, +(one - pool), +(any_ - one)


def ocr_pages(ref, conv, cfg, ocr_recs, panel=None):
    """page -> agreed OCR numbers (multiset common to every engine) and the two-engine disagreement flag (§0).
    panel (1.5.0): load_panel texts; adds per-family image-number votes under 'votes'. The suspect signal ('agreed',
    'disagree') reads cfg['ocr']['engines'] only, so the panel never moves it (nor the judge hash)."""
    oc = cfg['ocr']
    per = {}
    for pg in ref['pages']:
        n = pg['page']
        rn, _ = tokenize(normalize(pg['text']), conv)
        fn = [k for f in pg['furniture'] for k in tokenize(normalize(f), conv)[0]]
        R = collections.Counter(rn)
        subtract(R, fn)
        R = +R
        engs, agreed, missing = {}, None, {}
        for e, rec in ocr_recs.items():
            lines = rec['pages'][n - 1]['lines'] if n - 1 < len(rec['pages']) else []
            E = collections.Counter(tokenize(normalize('\n'.join(l[0] for l in lines)), conv)[0])
            engs[e] = E
            agreed = E if agreed is None else agreed & E
            missing[e] = sum((R - E).values()) / sum(R.values()) if R else None
        nref = sum(R.values())
        disagree = nref >= oc['suspect_min_ref_numbers'] and all(m is not None and m > oc['suspect_missing_share'] for m in missing.values())
        per[n] = {'agreed': agreed or collections.Counter(), 'engines': engs, 'disagree': disagree,
                  'summary': {'ref_numbers_missing_share': {e: (round(m, 3) if m is not None else None) for e, m in missing.items()},
                              'agreed_numbers': sum((agreed or collections.Counter()).values()), 'disagree': disagree}}
        if panel is not None:
            votes = family_votes({e: collections.Counter(tokenize(normalize(t.get(n, '')), conv)[0]) for e, t in panel.items()}, cfg)
            per[n]['votes'] = votes
            per[n]['summary']['panel_numbers'] = {f: sum(C.values()) for f, C in sorted(votes.items())}
    return per


def load_ocr(sha, cfg):
    """the cached OCR record of every configured engine for this source; raises if any is missing"""
    import info_loss_ocr
    out = {}
    for e in cfg['ocr']['engines']:
        p = os.path.join(OUT, 'ocr', f'{e}-{info_loss_ocr.ocr_hash(cfg, e)}', f'{sha}.json')
        if not os.path.exists(p):
            raise FileNotFoundError(f'OCR cache missing for engine {e}: {p} (run scripts/info_loss_ocr.py --engine {e})')
        out[e] = json.load(open(p, encoding='utf-8'))
    return out


@functools.lru_cache(maxsize=1)
def gold_tuples_by_anchor():
    """{anchor: gold tuples} from artifacts/gold-tables/fixtures/*.json with status "gold" (spike and census-merged
    fixtures do not count): the relationship coverage each artifact's record states (§5)"""
    n = collections.Counter()
    for f in glob.glob(os.path.join(ROOT, 'eval', 'results', 'gold-tables', 'fixtures', '*.json')):
        d = json.load(open(f, encoding='utf-8'))
        if d.get('status') == 'gold':
            n[d['anchor_id']] += len(d['tuples'])
    return n


def structure_status(anchor):
    n = gold_tuples_by_anchor()[anchor]
    return f'measured ({n} gold tuples)' if n else 'unmeasured'


def score_run(tool, anchor, run_dir, man, ref, conv, cfg, ocrp=None):
    rec = {'schema': 'info-loss-score/v1', 'tool': tool, 'anchor_id': anchor, 'run_id': man['run_id'],
           'run_status': man.get('status'), 'source_sha256': ref['source_sha256'],
           'reference_config_hash': ref['reference_config_hash'], 'decimal_convention': conv,
           'structure': structure_status(anchor), 'ocr_check': cfg['ocr_check']}
    failed = man.get('status') not in SCORED_STATUSES
    if failed:
        rec['error'] = man.get('error')
    out_pages = {} if failed else ADAPTERS[tool](run_dir)
    page_failed = failed_pages(run_dir) if man.get('status') == 'partial' else set()
    out_tok, out_meta, ref_meta = {}, {}, {}
    for p, parts in out_pages.items():
        *out_tok[p], out_meta[p] = tokenize_ex(normalize('\n\n'.join(parts)), conv)
        out_tok[p] = tuple(out_tok[p])
    pages, H, ref_nums, ref_words = [], set(), [], []
    excluded, page_ref, text_off_out = set(), {}, 0
    for pg in ref['pages']:
        n = pg['page']
        rn, rw, ref_meta[n] = tokenize_ex(normalize(pg['text']), conv)
        rn_c, rw_c = collections.Counter(rn), collections.Counter(rw)
        fn, fw = [], []
        for f in pg['furniture']:
            a, b = tokenize(normalize(f), conv); fn += a; fw += b
        subtract(rn_c, fn); subtract(rw_c, fw)
        rn = _ordered_remaining(rn, rn_c)
        rw = _ordered_remaining(rw, rw_c)
        on, ow = out_tok.get(n, ([], []))
        if n in out_tok and (fn or fw):
            oc_n, oc_w = collections.Counter(on), collections.Counter(ow)
            subtract(oc_n, fn); subtract(oc_w, fw)
            on = _ordered_remaining(on, oc_n)
            ow = _ordered_remaining(ow, oc_w)
            out_tok[n] = (on, ow)
        if failed or n in page_failed:
            st = 'failed'
        elif not rn and not rw:
            st = 'reference-empty'
        elif suspect(pg, ocrp.get(n) if ocrp else None, cfg) and not numbers_trusted(ocrp.get(n) if ocrp else None, cfg):
            st = 'reference-unresolved'
        elif not on and not ow:
            st = 'output-empty'
        elif pg['image_share'] >= cfg['image_dominant_share']:
            st = 'image-dominant'
        else:
            st = 'scored'
        reason = None
        if st == 'reference-empty':
            reason = 'no text layer (needs transcript fixture)' if pg['has_images'] and not pg['text'].strip() else 'empty after furniture removal'
        elif st == 'reference-unresolved':
            o = ocrp.get(n) if ocrp else None
            reason = ','.join(pg['suspect_flags'] + (['ocr-number-disagreement'] if o and o['disagree'] else [])
                              + (['judge-confirmed'] if o and o.get('judge') and o['judge']['unreliable'] else []))
        text_off = st != 'reference-unresolved' and numbers_trusted(ocrp.get(n) if ocrp else None, cfg)
        if text_off:  # 1.4.0: numbers scored, words left out on both sides
            rw = []
            out_tok[n] = (on, [])
            text_off_out += len(ow)
        if st in ('scored', 'output-empty', 'image-dominant', 'failed'):
            H.add(n); ref_nums += rn; ref_words += rw
        else:
            excluded.add(n)
        page_ref[n] = (rn, rw)
        R1, O1 = collections.Counter(rn), collections.Counter(on)
        cls, signals = page_class(pg, ocrp.get(n) if ocrp else None, cfg)
        pages.append({'page': n, 'status': st, 'reason': reason, 'text_unresolved': text_off, 'page_class': cls, 'class_signals': signals,
                      'image_share': pg['image_share'],
                      'font_flags': pg['suspect_flags'], 'ocr': ocrp.get(n, {}).get('summary') if ocrp else None,
                      'judge': ocrp.get(n, {}).get('judge') if ocrp else None,
                      'ref_numbers': len(rn), 'out_numbers': len(on), 'ref_words': len(rw), 'out_words': len(ow),
                      'page_number_recall': round(sum((R1 & O1).values()) / len(rn), 4) if rn else None})
    out_nums, out_words = [], []
    vpool, upool, spool, seen = collections.Counter(), collections.Counter(), collections.Counter(), collections.Counter()
    image_only, image_hits = collections.Counter(), collections.Counter()
    family = panel_family(cfg, tool)
    k_other = (cfg.get('image_number_panel') or {}).get('min_other_families', 2)
    excluded_out = 0
    ref_by_page = {p['page']: p for p in pages}
    ref_full = {p['page']: collections.Counter(tokenize(normalize(p['text']), conv)[0]) for p in ref['pages']}

    def page_pools(n):
        """page n's OCR pools (§3): verified, unverified on image-dominant pages, other-family supported, own family
        only; then the page's image-only numbers and the output's hits on them. 1.5.0: from the panel votes, as disjoint
        copy bands above the reference (the k-th copy of v is verified when >= k_other other families read >= k copies)"""
        on = out_tok.get(n, ([], []))[0]
        rf = ref_full.get(n, collections.Counter())
        extra = collections.Counter(on) - rf
        vp, up, sp, se, img, hits = (collections.Counter() for _ in range(6))
        if ocrp and n in ocrp and 'votes' in ocrp[n]:
            pool, one, own = panel_bands(ocrp[n]['votes'], family, k_other)
            pool_x = pool - rf
            one_x = (pool + one) - rf - pool_x  # bands above the reference: copies the text layer does not have
            own_x = (pool + one + own) - rf - pool_x - one_x
            vp, sp, se = extra & pool_x, extra & one_x, extra & own_x
            if not failed:
                img = pool_x
                hits = (collections.Counter(on) - rf) & img
        elif ocrp and n in ocrp:  # no panel configured: the 1.4.0 rule
            vp = extra & (ocrp[n]['agreed'] - rf)
            engs = ocrp[n].get('engines', {})
            sp = extra & (union_counts(E for e, E in engs.items() if e != family) - rf)
            se = extra & (union_counts(engs.values()) - rf)
            if not failed:
                img = ocrp[n]['agreed'] - rf
                hits = (collections.Counter(on) - rf) & img
        if ref_by_page.get(n, {}).get('status') == 'image-dominant':
            up = extra
        return vp, up, sp, se, img, hits
    P = {n: page_pools(n) for n in set(out_tok) | set(ref_by_page)}
    for n in sorted(out_tok):
        on, ow = out_tok[n]
        if n in excluded:
            excluded_out += len(on) + len(ow)
            continue
        out_nums += on; out_words += ow
        vp, up, sp, se, _, _ = P[n]
        vpool += vp; upool += up; spool += sp; seen += se
    for n in sorted(H):
        image_only += P[n][4]; image_hits += P[n][5]
    rec['metrics'] = score_streams(ref_nums, ref_words, out_nums, out_words, cfg, vpool, upool, spool, seen, image_only, image_hits,
                                   merge_meta(ref_meta[n] for n in H), merge_meta(out_meta[n] for n in out_tok if n not in excluded and n in out_meta))  # 1.7.3: a failed page of a partial run has no output
    # 1.2.0 per-page counts (C1): the same matching scoped to one page, so any grouping of pages is a sum. Page-scoped
    # matching is stricter than the document-level headline: a number the tool put on the wrong page is missed here.
    for p in pages:
        n = p['page']
        on, ow = out_tok.get(n, ([], []))
        m = score_streams(*page_ref[n], on, ow, cfg, *P[n], ref_meta.get(n), out_meta.get(n))
        p['counts'] = {k: m[k] for k in COUNT_KEYS}
    if failed:
        for k in ('number_recall', 'number_precision', 'number_f1', 'image_number_recall', 'unique_number_recall', 'text_recall', 'text_precision'):
            rec['metrics'][k] = 0.0
    sc = collections.Counter(p['status'] for p in pages)
    rec['coverage'] = {'total_pages': len(pages), 'scored_pages': sc['scored'] + sc['image-dominant'],
                       'reference_covered_pages': len(pages) - sc['reference-empty'] - sc['reference-unresolved'],
                       'status_counts': dict(sc), 'output_tokens_on_excluded_pages': excluded_out,
                       'text_unresolved_pages': sum(p['text_unresolved'] for p in pages), 'output_words_on_text_unresolved_pages': text_off_out,
                       'output_pages_without_reference_page': sorted(n for n in out_tok if n not in ref_by_page)}
    rec['pages'] = pages
    return rec


def union_counts(counters):
    """multiset union: the most any one counter has of each key"""
    out = collections.Counter()
    for c in counters:
        out |= c
    return out


def _ordered_remaining(words, remaining):
    """keep word order, taking at most remaining[w] of each (furniture removed from the front)"""
    drop = collections.Counter(words) - remaining
    out = []
    for w in words:
        if drop[w] > 0:
            drop[w] -= 1
        else:
            out.append(w)
    return out


# ---------------------------------------------------------------- §7 aggregation

METRICS = ['number_recall', 'number_precision', 'number_f1', 'image_number_recall', 'unsupported_rate',
           'unique_number_recall', 'text_recall', 'text_precision', 'duplication_rate']


def pct(xs, q):
    xs = sorted(xs)
    if not xs:
        return None
    i = (len(xs) - 1) * q
    lo, hi = int(i), min(int(i) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (i - lo)


def summarize(recs):
    s = {'artifacts': len(recs), 'failed_runs': sum(1 for r in recs if r['run_status'] not in SCORED_STATUSES),
         'partial_runs': sum(1 for r in recs if r['run_status'] == 'partial')}
    m = [r['metrics'] for r in recs]
    tot = lambda k: sum(x[k] for x in m)
    den_p = sum(x['out_numbers'] - x['verified_from_image'] - x['image_supported'] - x['unverified_image_dominant'] for x in m)
    ref_chars = tot('ref_chars')
    n_out = tot('out_numbers')
    share = lambda k: tot(k) / n_out if n_out else None
    nr = tot('matched_numbers') / tot('ref_numbers') if tot('ref_numbers') else None
    np_ = tot('matched_numbers') / den_p if den_p else None
    s['pooled'] = {
        'number_recall': nr,
        'number_precision': np_,
        'number_f1': 2 * nr * np_ / (nr + np_) if nr is not None and np_ is not None and nr + np_ > 0 else None,
        'image_number_recall': tot('image_numbers_reproduced') / tot('image_numbers') if tot('image_numbers') else None,
        'image_numbers': tot('image_numbers'), 'same_family_only': tot('same_family_only'),
        'unsupported_rate': share('unsupported_numbers'),
        'same_family_only_share': share('same_family_only'),
        'image_supported_share': share('image_supported'),
        'text_recall': 1 - tot('text_cost') / ref_chars if ref_chars else None,
        'verified_from_image_share': share('verified_from_image'),
        'unverified_image_dominant': tot('unverified_image_dominant'),
    }
    s['macro'] = {}
    for k in METRICS:
        xs = [x[k] for x in m if x[k] is not None]
        s['macro'][k] = {'n': len(xs), 'mean': statistics.fmean(xs) if xs else None, 'median': pct(xs, .5),
                         'p10': pct(xs, .1), 'min': min(xs) if xs else None}
    st = collections.Counter()
    for r in recs:
        st.update(r['coverage']['status_counts'])
    s['page_status'] = dict(st)
    s['pages_total'] = sum(r['coverage']['total_pages'] for r in recs)
    return s


def bootstrap(a, b, cfg):
    """paired bootstrap of mean(a - b) over artifacts"""
    bc = cfg['bootstrap']
    d = [x - y for x, y in zip(a, b)]
    if len(d) < 2:
        return None
    rng = random.Random(bc['seed'])
    n = len(d)
    means = sorted(statistics.fmean(d[rng.randrange(n)] for _ in range(n)) for _ in range(bc['resamples']))
    lo = means[int((1 - bc['interval']) / 2 * len(means))]
    hi = means[int((1 + bc['interval']) / 2 * len(means)) - 1]
    return {'n': n, 'mean_diff': statistics.fmean(d), 'ci_low': lo, 'ci_high': hi, 'excludes_zero': lo > 0 or hi < 0}


def categories(features):
    f = features.split(';')
    cats = []
    if any('table' in x for x in f): cats.append('tables')
    if any(x in ('scan', 'image_only', 'historical_scan', 'page_images', 'mixed_native_raster') for x in f): cats.append('scans')
    if any('chart' in x or 'plot' in x or x == 'heatmap' for x in f): cats.append('charts')
    if any(x in ('two_columns', 'multi_columns') for x in f): cats.append('multi-column')
    if any(x in ('formula', 'equations') for x in f): cats.append('formulas')
    return cats


# ---------------------------------------------------------------- main

def init_declarations():
    decl = {}
    lite = select_runs('liteparse')
    anchors = {a for t in TOOLS for a in select_runs(t)}
    for a in sorted(anchors, key=lambda a: int(a[1:])):
        m = lite[a][1] if a in lite else {}
        lang = (m.get('ocr_language_reason') or {}).get('document_language') or 'unknown'
        comma = any(l in lang for l in COMMA_DECIMAL_LANGS) and not lang.startswith('English and French')
        if lang.startswith('English and French'):
            comma = True  # ISO standard: comma decimal sign in both languages
        decl[a] = {'language': lang, 'decimal': 'comma' if comma else 'dot',
                   'basis': 'language default from liteparse manifest; not hand-reviewed'}
    json.dump(decl, open(DECL, 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    print(f'wrote {DECL} ({len(decl)} artifacts)')


def run(tools, anchors_filter):
    tools = tool_order(tools)
    cfg, decl, chash = load_config()
    v = pdftotext_version()
    if v != cfg['reference_extractor']['version']:
        sys.exit(f'pdftotext version {v} != pinned {cfg["reference_extractor"]["version"]}')
    feats = {r['id']: r['features'] for r in csv.DictReader(open(ANCHOR_CSV, encoding='utf-8'))}
    outdir = RES_OUT or os.path.join(OUT, chash)
    runs = {t: select_runs(t) for t in tools}
    anchors = sorted({a for t in tools for a in runs[t]}, key=lambda a: int(a[1:]))
    if anchors_filter:
        anchors = [a for a in anchors if a in anchors_filter]
    all_recs = collections.defaultdict(list)
    suspect_rules = collections.Counter()  # (font signal, OCR disagreement) -> pages, to compare the OR and AND rules
    judged = None
    if cfg['ocr_check'] and cfg['ocr']['suspect_rule'] == 'ocr_judge':
        import info_loss_judge
        judged = info_loss_judge.load_decisions(cfg)
        if judged is None:
            print(f'WARNING: no judge decisions in {info_loss_judge.judge_dir(cfg)}; OCR disagreement decides disputed pages', flush=True)
        judged = judged or {}
    jcount = collections.Counter()
    jother = collections.Counter()  # verdicts on pages with neither signal (audit) or both (1.4.0: the verdict decides)
    text_only = 0
    panel_prints = collections.defaultdict(dict)  # tool-output panel engine -> anchor -> sha256 of the file it voted from
    if cfg.get('image_number_panel'):
        unmapped = [t for t in tools if t not in cfg['image_number_panel']['families'] and not is_hybrid(t)]
        if unmapped:
            sys.exit(f'image_number_panel.families has no entry for {unmapped} (map each tool to a family or null)')
    for a in anchors:
        src = None
        for t in tools:
            if a in runs[t]:
                s = runs[t][a][1]['source']
                src = (os.path.join(COLLECTION, s['collection_relative_path']), s.get('sha256') or s.get('input_hash'))
                break
        ref = build_reference(src[0], src[1], cfg)
        conv = decl[a]['decimal']
        ocrp = None
        if cfg['ocr_check']:
            recs = load_ocr(src[1], cfg)
            panel = None
            if cfg.get('image_number_panel'):
                panel, prints = load_panel(a, src[1], cfg, recs)
                for e, h in prints.items():
                    panel_prints[e][a] = h
            ocrp = ocr_pages(ref, conv, cfg, recs, panel)
        if ocrp:
            for pg in ref['pages']:
                o = ocrp[pg['page']]
                suspect_rules[(bool(pg['suspect_flags']), o['disagree'])] += 1
                if judged is not None:
                    j = judged.get(src[1], {}).get(pg['page'])
                    o['judge'] = j
                    if bool(pg['suspect_flags']) != o['disagree']:
                        jcount['unreliable' if j and j['unreliable'] else 'reliable' if j else 'no verdict'] += 1
                    elif j:
                        jother[('both' if o['disagree'] else 'neither', 'unreliable' if j['unreliable'] else 'reliable')] += 1
                    text_only += numbers_trusted(o, cfg)
        line = [a]
        for t in tools:
            if a not in runs[t]:
                line.append(f'{t}=not-run'); continue
            rd, man = runs[t][a]
            rec = score_run(t, a, rd, man, ref, conv, cfg, ocrp)
            rec.update({'config_hash': chash, 'scorer_version': cfg['scorer_version'], 'scored_at': NOW,
                        'language': decl[a]['language'], 'categories': categories(feats.get(a, ''))})
            os.makedirs(os.path.join(outdir, 'runs', t), exist_ok=True)
            json.dump(rec, open(os.path.join(outdir, 'runs', t, f'{a}.json'), 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
            all_recs[t].append(rec)
            mm = rec['metrics']
            f = lambda x: '  -  ' if x is None else f'{x:.3f}'
            line.append(f'{t}: NR={f(mm["number_recall"])} NP={f(mm["number_precision"])} TR={f(mm["text_recall"])}')
        print('  '.join(line), flush=True)
    sr = {'font_only': suspect_rules[(True, False)], 'ocr_only': suspect_rules[(False, True)], 'both': suspect_rules[(True, True)],
          'neither': suspect_rules[(False, False)]}
    if judged is not None:
        sr['judge_on_disputed'] = dict(jcount)
        sr['judge_on_other'] = {sig: {v: jother[(sig, v)] for v in ('unreliable', 'reliable')} for sig in ('neither', 'both')}
        sr['text_only_unreliable'] = text_only
    panel = None
    if cfg['ocr_check'] and cfg.get('image_number_panel'):
        pc = cfg['image_number_panel']
        panel = {'version': pc['version'], 'min_other_families': pc['min_other_families'], 'engines': pc['engines'],
                 'families': {t: pc['families'].get(t) for t in tools},
                 'tool_output_fingerprints': {e: {'anchors': sum(h is not None for h in v.values()),
                                                  'anchors_without_output': sorted((a for a, h in v.items() if h is None), key=lambda a: int(a[1:])),
                                                  'sha256_of_sorted_anchor_hashes': hashlib.sha256(
                     canon_json({a: h for a, h in sorted(v.items()) if h is not None}).encode()).hexdigest()} for e, v in panel_prints.items()}}
    write_summary(all_recs, tools, cfg, chash, outdir, sr if cfg['ocr_check'] else None, panel)


def write_summary(all_recs, tools, cfg, chash, outdir, suspect_rules=None, panel=None):
    missing = (['gold-table relationship benchmark (§5)'] if not gold_tuples_by_anchor() else []) + ['table inventory']
    if not cfg['ocr_check']:
        missing.insert(0, 'pinned OCR pass (verified-from-image, OCR disagreement flag)')
    summ = {'schema': 'info-loss-summary/v1', 'config_hash': chash, 'scorer_version': cfg['scorer_version'], 'generated_at': NOW,
            'ocr_check': cfg['ocr_check'], 'suspect_rule': cfg['ocr'].get('suspect_rule') if cfg['ocr_check'] else 'font only',
            'suspect_rule_comparison': suspect_rules, 'image_number_panel': panel,
            'not_implemented': missing, 'notes': [PANEL_NOTE if panel else PADDLE_NOTE] if panel or any(t in PADDLE_TOOLS for t in tools) else [],
            'tools': {},'common': {}, 'by_category': {}, 'by_language': {}, 'paired': []}
    for t in tools:
        summ['tools'][t] = summarize(all_recs[t])
    # common set: artifacts every tool completed
    done = {t: {r['anchor_id']: r for r in all_recs[t] if r['run_status'] in SCORED_STATUSES} for t in tools}
    common = sorted(set.intersection(*(set(d) for d in done.values())), key=lambda a: int(a[1:]))
    summ['common_artifacts'] = common
    for t in tools:
        summ['common'][t] = summarize([done[t][a] for a in common])
        cats = collections.defaultdict(list); langs = collections.defaultdict(list)
        for a in common:
            r = done[t][a]
            for c in r['categories'] or ['other']:
                cats[c].append(r)
            langs['English' if r['language'] == 'English' else 'non-English'].append(r)
        summ['by_category'][t] = {c: summarize(v) for c, v in sorted(cats.items())}
        summ['by_language'][t] = {c: summarize(v) for c, v in sorted(langs.items())}
    for i, x in enumerate(tools):
        for y in tools[i + 1:]:
            for k in ('number_f1', 'number_recall', 'number_precision', 'image_number_recall', 'unsupported_rate', 'text_recall'):
                pairs =[(done[x][a]['metrics'][k], done[y][a]['metrics'][k]) for a in common
                         if done[x][a]['metrics'][k] is not None and done[y][a]['metrics'][k] is not None]
                b = bootstrap([p[0] for p in pairs], [p[1] for p in pairs], cfg)
                summ['paired'].append({'a': x, 'b': y, 'metric': k, **(b or {})})
    if common:
        S, pv = class_counts(done, common, tools, cfg)
        summ['page_classes'] = page_class_cells(S, pv, tools, cfg)
        summ['routing'] = routing_lines(S, pv, tools, cfg)
        summ['page_class_audit'] = page_class_audit(done, common, tools, cfg)
    # per-artifact table
    summ['per_artifact'] = {}
    for t in tools:
        for r in all_recs[t]:
            summ['per_artifact'].setdefault(r['anchor_id'], {})[t] = {
                **{k: r['metrics'][k] for k in ('number_recall', 'number_precision', 'number_f1', 'text_recall', 'ref_numbers')},
                'status': r['run_status'], 'scored_pages': r['coverage']['scored_pages'], 'total_pages': r['coverage']['total_pages']}
    summ['speed'] = speed_summary(summ, tools)
    os.makedirs(outdir, exist_ok=True)
    json.dump(summ, open(os.path.join(outdir, 'summary.json'), 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    # the latest official run's readable summary; 1.7.0: with --out it is written inside the --out folder instead
    md = os.path.join(outdir, 'info-loss-summary.md') if RES_OUT else os.path.join(os.path.dirname(OUT), 'info-loss-summary.md')
    open(md, 'w', encoding='utf-8').write(render_md(summ, tools, cfg))
    print(f'\nwrote {outdir} and {md}')


# ---------------------------------------------------------------- page-class cells and routing lines (1.2.0)

def count_ratios(v):
    """metrics from summed counts; v has COUNT_KEYS on its last axis (NaN where a denominator is 0)"""
    c = {k: v[..., i] for i, k in enumerate(COUNT_KEYS)}
    with np.errstate(divide='ignore', invalid='ignore'):
        nr = c['matched_numbers'] / c['ref_numbers']
        np_ = c['matched_numbers'] / (c['out_numbers'] - c['verified_from_image'] - c['image_supported'] - c['unverified_image_dominant'])
        return {'number_f1': 2 * nr * np_ / (nr + np_), 'number_recall': nr, 'number_precision': np_,
                'unsupported_rate': c['unsupported_numbers'] / c['out_numbers'],
                'image_number_recall': c['image_numbers_reproduced'] / c['image_numbers'],
                'text_recall': 1 - c['text_cost'] / c['ref_chars']}


def _num(x):
    x = float(x)
    return None if x != x else x


def boot_idx(n, cfg):
    bc = cfg['bootstrap']
    return np.random.default_rng(bc['seed']).integers(0, n, size=(bc['resamples'], n))


def boot_ci(per_doc, idx, cfg, other=None, metric='number_f1'):
    """document-clustered bootstrap of a pooled metric (or of its difference to `other`, the same documents drawn)"""
    q = cfg['bootstrap']['interval']
    v = count_ratios(per_doc[idx].sum(axis=1))[metric]
    if other is not None:
        v = v - count_ratios(other[idx].sum(axis=1))[metric]
    v = v[~np.isnan(v)]
    if not len(v):
        return None
    return [float(np.quantile(v, (1 - q) / 2)), float(np.quantile(v, (1 + q) / 2))]


def argbest(vals, cand, fallback=None):
    """the candidate with the highest value (NaN never wins); ties go to the candidate listed first"""
    ok = [(t, vals[t]) for t in cand if vals[t] == vals[t]]
    return max(ok, key=lambda x: x[1])[0] if ok else fallback


def class_counts(done, common, tools, cfg):
    """per tool: (documents x page classes x COUNT_KEYS) sums over counted pages; page vectors for the page oracle"""
    counted = set(cfg['cells']['counted_statuses'])
    S = {t: np.zeros((len(common), len(PAGE_CLASSES), len(COUNT_KEYS))) for t in tools}
    pages = {t: {} for t in tools}
    for t in tools:
        for ai, a in enumerate(common):
            for p in done[t][a]['pages']:
                if p['status'] in counted and 'counts' in p:
                    v = np.array([p['counts'][k] for k in COUNT_KEYS], dtype=float)
                    S[t][ai, PAGE_CLASSES.index(p['page_class'])] += v
                    pages[t][(ai, p['page'])] = (PAGE_CLASSES.index(p['page_class']), v)
    return S, pages


def class_presence(page_vecs, A, C):
    """documents x classes: whether the document has a counted page of that class"""
    has = np.zeros((A, C), dtype=bool)
    for (ai, _), (c, _) in page_vecs.items():
        has[ai, c] = True
    return has


def candidates(tools, cfg):
    """tools a cell may name as leader or a routing line may pick; reference-only tools are reported, never chosen"""
    return [t for t in tools if t not in cfg['routing']['reference_only']]


def metric_sign(cfg):
    """capability -> +1 (higher is better) or -1 (lower is better)"""
    return {k: 1 if d == 'higher' else -1 for k, d in cfg['routing']['metrics'].items()}


def page_class_cells(S, pages, tools, cfg):
    """per page class: every tool's pooled metrics, and per capability the leader among the candidates with the
    candidates whose paired document-clustered difference to it includes zero"""
    idx = boot_idx(next(iter(S.values())).shape[0], cfg)
    min_docs = cfg['cells']['min_documents']
    cand = candidates(tools, cfg)
    t0 = tools[0]
    has = class_presence(pages[t0], *S[t0].shape[:2])
    out = {}
    for ci, cls in enumerate(PAGE_CLASSES):
        docs = int(has[:, ci].sum())
        cell = {'documents': docs, 'pages': sum(1 for c, _ in pages[t0].values() if c == ci), 'tools': {}, 'capabilities': {}}
        for t in tools:
            cell['tools'][t] = {k: _num(v) for k, v in count_ratios(S[t][:, ci].sum(axis=0)).items()}
        for metric, sign in metric_sign(cfg).items():
            vals = {t: sign * (cell['tools'][t][metric] if cell['tools'][t][metric] is not None else float('nan')) for t in cand}
            lead = argbest(vals, cand)
            if lead is None:
                cell['capabilities'][metric] = {'verdict': 'no reference'}
                continue
            tied = []
            for t in cand:
                if t != lead and vals[t] == vals[t]:
                    d = boot_ci(S[lead][:, ci], idx, cfg, other=S[t][:, ci], metric=metric)
                    if d is None or (d[0] <= 0 if sign > 0 else d[1] >= 0):
                        tied.append(t)
            cell['capabilities'][metric] = {
                'leader': lead, 'value': cell['tools'][lead][metric], 'ci': boot_ci(S[lead][:, ci], idx, cfg, metric=metric),
                'tied_with_leader': tied,
                'verdict': f'insufficient evidence ({docs} < {min_docs} documents)' if docs < min_docs else 'tie' if tied else 'leads alone'}
        out[cls] = cell
    return out


def routing_lines(S, pages, tools, cfg):
    """per capability, over the candidates only: best single tool, class oracle, leave-one-document-out feature router,
    page oracle (page-level counts)"""
    A, C = next(iter(S.values())).shape[:2]
    min_docs = cfg['cells']['min_documents']
    idx = boot_idx(A, cfg)
    cand = candidates(tools, cfg)
    has = class_presence(pages[tools[0]], A, C)
    total = {t: S[t].sum(axis=(0, 1)) for t in cand}
    out = {'candidates': cand, 'reference_only': [t for t in tools if t not in cand], 'capabilities': {}}
    for metric, sign in metric_sign(cfg).items():
        val = lambda v: sign * float(count_ratios(v)[metric])  # noqa: E731
        best = argbest({t: val(total[t]) for t in cand}, cand)
        if best is None:
            out['capabilities'][metric] = {'verdict': 'no reference'}
            continue
        lines = {'best single': S[best].sum(axis=1)}
        # class oracle: in-sample best per class
        choice = {}
        routed = np.zeros_like(lines['best single'])
        for c in range(C):
            choice[PAGE_CLASSES[c]] = argbest({t: val(S[t][:, c].sum(axis=0)) for t in cand}, cand, best)
            routed += S[choice[PAGE_CLASSES[c]]][:, c]
        lines['class oracle'] = routed
        # feature router: each document routed by choices made without it
        routed = np.zeros_like(routed)
        picks = collections.defaultdict(collections.Counter)
        for ai in range(A):
            loo_best = argbest({t: val(total[t] - S[t][ai].sum(axis=0)) for t in cand}, cand)
            for c in range(C):
                if not has[ai, c]:
                    continue
                train = int(has[:, c].sum() - 1)
                t_c = loo_best if train < min_docs else argbest({t: val(S[t][:, c].sum(axis=0) - S[t][ai, c]) for t in cand}, cand, loo_best)
                picks[PAGE_CLASSES[c]][t_c] += 1
                routed[ai] += S[t_c][ai, c]
        lines['feature router'] = routed
        # page oracle: best tool per page after the fact (pages where the metric is undefined keep the best single tool)
        routed = np.zeros_like(routed)
        for key in pages[best]:
            vals = {t: val(pages[t][key][1]) if key in pages[t] else float('nan') for t in cand}
            t_p = argbest(vals, cand, best)
            routed[key[0]] += pages[t_p][key][1]
        lines['page oracle'] = routed
        base = count_ratios(lines['best single'].sum(axis=0))[metric]
        res = {'best_single': best, 'class_oracle_choice': choice, 'router_choices': {k: dict(v) for k, v in picks.items()}, 'lines': {}}
        for ln, m in lines.items():
            v = count_ratios(m.sum(axis=0))[metric]
            res['lines'][ln] = {'value': _num(v), 'ci': boot_ci(m, idx, cfg, metric=metric),
                                'gain_vs_best_single': None if ln == 'best single' else
                                {'diff': _num(v - base), 'ci': boot_ci(m, idx, cfg, other=lines['best single'], metric=metric)}}
        out['capabilities'][metric] = res
    return out


def page_class_audit(done, common, tools, cfg):
    """class x scoring status, the judge on one-signal pages, and page-scoped vs document-level matching per tool"""
    counted = set(cfg['cells']['counted_statuses'])
    xt = collections.defaultdict(collections.Counter)
    judge = collections.Counter()
    for a in common:
        for p in done[tools[0]][a]['pages']:
            xt[p['page_class']][p['status']] += 1
            s = p['class_signals']
            if p['page_class'] == 'native-suspect' and s['font_flags'] != s['ocr_disagree']:
                j = p.get('judge')
                judge['judge unreliable' if j and j['unreliable'] else 'judge reliable' if j else 'no verdict'] += 1
    align = {}
    for t in tools:
        doc = sum(done[t][a]['metrics']['matched_numbers'] for a in common)
        pg = sum(p['counts']['matched_numbers'] for a in common for p in done[t][a]['pages'] if p['status'] in counted)
        align[t] = {'document_matched': doc, 'page_matched': pg, 'page_share': pg / doc if doc else None}
    return {'class_x_status': {k: dict(v) for k, v in xt.items()}, 'judge_on_one_signal_pages': dict(judge), 'page_alignment': align}


def structure_line():
    g = gold_tuples_by_anchor()
    if not g:
        return 'Every artifact is `structure: unmeasured` (no gold tables yet).'
    return (f'Structure measured on {len(g)} artifacts ({sum(g.values())} gold tuples, eval/code/table_score.py; '
            'results under "Table relationships"); every other artifact is `structure: unmeasured`.')


# ---------------------------------------------------------------- speed (speed-v1, 2026-11-09)
# Read from the frozen run manifests, never from the scored output, so it sits outside the config hash and never changes
# a score. Metric: processing seconds per page = the tool's per-document processing time with the model already loaded,
# summed and divided by pages (pooled); one-time model load is reported apart, because a resident server pays it once.

SPEED_VERSION = 'speed-v1'
SPEED_BASIS = {'local-gpu': 'local GPU (RTX 4070 Laptop, 8 GB; one document, one request at a time)',
               'local-cpu': 'local CPU (no model load)',
               'cloud-client': 'cloud API, client wall time (upload + queue + parse + download)',
               'cloud-vendor': 'cloud API, vendor-reported processing time (upload and queue not included)'}


def _get(m, *path):
    for k in path:
        m = m.get(k) if isinstance(m, dict) else None
    return m


def _paddle_seconds(mode, run_dirs):
    """latest reading of every page (as the adapter scores it) plus the full run's rendering; load of that run"""
    sec, render, load = {}, None, None
    for rd in run_dirs:
        m = manifest(rd)
        if render is None:
            render = _get(m, 'latency', 'render_seconds') or 0
            load = (_get(m, 'readers', mode, 'processes') or [{}])[0].get('load_seconds')
        for p in m['pages']:
            r = p['readers'].get(mode, {})
            if r.get('status') == 'ok' and r.get('seconds') is not None:
                sec[p['page']] = r['seconds']
    return (sum(sec.values()) + render if sec else None), load


def base_seconds(tool, run_dirs):
    """(processing seconds, model load seconds or None, basis) of one run of a tool that ran a model itself"""
    if tool in PADDLE_TOOLS:
        s, load = _paddle_seconds(PADDLE_TOOLS[tool], run_dirs)
        return s, load, 'local-gpu'
    m = manifest(run_dirs[-1])
    if m.get('status') not in SCORED_STATUSES:
        return None, None, None
    if tool == 'liteparse':
        return _get(m, 'latency_ms', 'wall_clock_total') / 1000, None, 'local-cpu'
    if tool == 'llamaparse':
        return m['latency_ms'] / 1000, None, 'cloud-client'
    if tool == 'reducto':  # the client wall time was captured for one run only; the vendor's duration for all
        d = json.load(open(os.path.join(run_dirs[-1], 'raw', 'response.json'), encoding='utf-8')).get('duration')
        return d, None, 'cloud-vendor'
    if tool == 'lightonocr-native':  # text-layer extraction, no model
        return _get(m, 'timing', 'extraction_seconds'), None, 'local-cpu'
    if tool in LIGHTONOCR_TOOLS:
        t = m['timing']
        return t['inference_seconds_sum'] + (t.get('rendering_seconds_sum') or 0), (t.get('setup_load') or [{}])[0].get('load_seconds'), 'local-gpu'
    if tool in DOCLING_TOOLS:
        return _get(m, 'timing', 'conversion_seconds'), _get(m, 'timing', 'model_load_seconds'), 'local-gpu'
    if tool in MINERU_TOOLS:
        return _get(m, 'timing', 'conversion_s'), _get(m, 'timing', 'model_load_s'), 'local-gpu'
    if tool in UOCR2_TOOLS:
        t = m.get('timing') or {}
        c = t.get('conversion_seconds')
        return (c + (t.get('rendering_seconds') or 0) if c is not None else None), t.get('model_load_seconds'), 'local-gpu'
    if tool in DSOCR2_TOOLS:
        t = m.get('timing') or {}
        c = t.get('conversion_seconds')
        return (c + (t.get('rendering_seconds') or 0) if c is not None else None), t.get('server_start_seconds'), 'local-gpu'
    if tool in OXR_TOOLS:  # oxr-nohf is the same run read differently, so it carries the same time
        t = m.get('timing') or {}
        c = t.get('conversion_s')
        starts = t.get('container_start_s') or [{}]
        return (c + (t.get('rendering_s') or 0) if c is not None else None), starts[0].get('start_s'), 'local-gpu'
    if tool in TELEOCR_TOOLS:  # conversion = per-page worker wall time (render + inference + output); load per container
        t = m.get('timing') or {}
        loads = [v for v in (t.get('model_load_seconds') or {}).values() if v is not None]
        return t.get('conversion_seconds'), (loads[0] if loads else None), 'local-gpu'
    if tool in OVISOCR3_TOOLS:  # conversion = sum of per-page generate wall time; rendering = host render of the run's pages
        t = m.get('timing') or {}
        c = t.get('conversion_s')
        loads = t.get('model_load_s') or [None]
        return (c + (t.get('rendering_s') or 0) if c is not None else None), loads[0], 'local-gpu'
    if tool in GLMOCR_TOOLS:  # conversion = sum of per-page SDK Pipeline.process wall time; load = vLLM start + layout
        t = m.get('timing') or {}
        c = (t.get('conversion_s') or {}).get('total')
        ld = t.get('model_load') or {}
        lk = 'layout_s_' + ('A' if tool == 'glmocr-vendor' else 'B')  # noref is the B run read differently: same time
        load = ld['vllm_s'] + (ld.get(lk) or 0) if ld.get('vllm_s') is not None else None
        rend = t.get('rendering_s')
        if rend is None:  # pages were rendered once in prepare; per-page render_s sits in the trial's page index
            ix = os.path.join(ROOT, 'tmp', 'glmocr', 'pages', m['source']['sha256'], 'index.json')
            if os.path.isfile(ix):
                rend = sum(v.get('render_s') or 0 for v in json.load(open(ix, encoding='utf-8'))['pages'].values())
        return (c + (rend or 0) if c is not None else None), load, 'local-gpu'
    if tool in MINICPMOCR_TOOLS or tool in MINICPMOCR105_TOOLS:  # conversion = sum of per-page SDK staged wall time (upright+layout+prepare+recognition);
        t = m.get('timing') or {}  # pages rendered once in prepare, render time not recorded per page (not added)
        c = (t.get('conversion_sec') or {}).get('total')
        ld = t.get('model_load_sec') or {}
        load = sum(ld.get(k) or 0 for k in ('vllm', 'layout', 'upright')) if ld.get('vllm') is not None else None
        return c, load, 'local-gpu'
    return None, None, None


_RUN_INDEX = {}


def run_by_id(run_id):
    """run directory for a run id from any frozen base-tool trial (paddle chains are 'a+b')"""
    if not _RUN_INDEX:
        for s in ('paddle-ocr', 'lightonocr', 'docling', 'mineru', 'unlimited-ocr-2', 'deepseek-ocr-2', 'oxr', 'teleocr', 'ovisocr3', 'glmocr', 'minicpmocr', 'liteparse', 'llamaparse', 'reducto'):
            for f in glob.glob(os.path.join(TRIALS, s, '*', 'manifest.json')):
                _RUN_INDEX[os.path.basename(os.path.dirname(f))] = os.path.dirname(f)
    dirs = [_RUN_INDEX.get(r) for r in run_id.split('+')]
    return None if None in dirs else dirs


def composite_inputs(tool, man):
    """{base tool: [run dirs]} a consolidated or hybrid package was built from, or None when the manifest does not say"""
    if tool == 'paddle-consolidated':
        dirs = [run_by_id(r) for r in man.get('chain') or []]
        if not dirs or None in dirs:
            return None
        chain = [d[0] for d in dirs]
        return {t: chain for t in PADDLE_TOOLS}
    if tool.startswith('lightonocr-') and '-consolidated' in tool:
        size = tool.split('-')[1]
        names = {'native': 'lightonocr-native', 'grounding': f'lightonocr-{size}-grounding', 'plain': f'lightonocr-{size}-plain'}
        ins = man.get('input_runs') or {}
        out = {names[k]: run_by_id(v) for k, v in ins.items() if k in names}
        return out if out and None not in out.values() else None
    if is_hybrid(tool):
        ins = man.get('inputs') or {}
        if not ins or 'digest' in ins:  # only a digest of the input files: engines not named
            return None
        out = {t: run_by_id(r) for t, r in ins.items()}
        return out if None not in out.values() else None
    return None


def tool_seconds(tool, run_dirs, man):
    """(seconds, load seconds, basis, inputs) for one selected run; a consolidated or hybrid package costs the sum of the
    engines it was built from (its own merge runs no model and is not timed), each counted as run on its own"""
    if tool in ADAPTERS and not (tool == 'paddle-consolidated' or '-consolidated' in tool or is_hybrid(tool)):
        s, load, basis = base_seconds(tool, run_dirs)
        return s, load, basis, None
    ins = composite_inputs(tool, man)
    if not ins:
        return None, None, None, None
    parts = {t: base_seconds(t, d) for t, d in ins.items()}
    if any(p[0] is None for p in parts.values()):
        return None, None, None, sorted(ins)
    bases = {p[2] for p in parts.values()} - {'local-cpu'}
    basis = 'local-gpu' if bases == {'local-gpu'} else 'mixed' if bases else 'local-cpu'
    loads = [p[1] for p in parts.values() if p[1] is not None]
    return sum(p[0] for p in parts.values()), (sum(loads) if loads else None), basis, sorted(ins)


def speed_summary(s, tools):
    """per tool, over the common set and over every completed run: pooled s/page, per-artifact median and p90, median
    model load. Pages = the document's physical pages (the scored record's total_pages)."""
    common = set(s.get('common_artifacts') or [])
    out = {'version': SPEED_VERSION, 'basis_legend': SPEED_BASIS, 'tools': {}}
    for t in tools:
        try:
            runs = select_runs(t)
        except Exception as e:  # noqa: BLE001 -- a tool whose trial folder is gone keeps its scores, loses its speed
            out['tools'][t] = {'error': str(e)}
            continue
        rows, missing, bases, inputs = [], [], set(), set()
        for a, rec in (s.get('per_artifact') or {}).items():
            x = rec.get(t)
            if not x or x.get('status') not in SCORED_STATUSES or a not in runs:
                continue
            rd, man = runs[a]
            dirs = rd if isinstance(rd, list) else [rd]
            sec, load, basis, ins = tool_seconds(t, dirs, man)
            if sec is None:
                missing.append(a); continue
            bases.add(basis); inputs.update(ins or [])
            rows.append({'anchor': a, 'pages': x['total_pages'], 'seconds': sec, 'load_seconds': load})
        r = {'basis': '/'.join(sorted(bases)) or None, 'inputs': sorted(inputs) or None,
             'untimed_artifacts': sorted(missing, key=lambda a: int(a[1:]))}
        for scope, sel in (('common', [x for x in rows if x['anchor'] in common]), ('all', rows)):
            pages, secs = sum(x['pages'] for x in sel), sum(x['seconds'] for x in sel)
            per = [x['seconds'] / x['pages'] for x in sel if x['pages']]
            loads = [x['load_seconds'] for x in sel if x['load_seconds'] is not None]
            r[scope] = {'artifacts': len(sel), 'pages': pages, 'seconds': round(secs, 3),
                        'seconds_per_page': secs / pages if pages else None,
                        'seconds_per_page_median': pct(per, .5), 'seconds_per_page_p90': pct(per, .9),
                        'load_seconds_median': pct(loads, .5)}
        out['tools'][t] = r
    return out


def speed_section(s, tools):
    sp = s.get('speed') or speed_summary(s, tools)
    g = lambda x, d=2: '–' if x is None else f'{x:.{d}f}'
    n = len(s.get('common_artifacts') or [])
    L = [f'## Speed ({sp["version"]}): processing seconds per page', '',
         'Read from the run manifests (frozen trials), not from the output, so it never changes a score. **s/page** = the '
         'tool\'s processing time with the model already loaded, summed over documents and divided by their pages (pooled, so '
         'long documents weigh more); median and p90 are over artifacts. Model load is a one-time cost a resident server pays '
         'once, so it is shown apart. A consolidated tool costs the sum of the engines it was built from, each run on its own '
         '(its merge runs no model); run in parallel on more GPUs it would be faster. Basis matters: local rows ran on one '
         'RTX 4070 Laptop GPU (8 GB), one document and one request at a time; cloud rows ran on vendor hardware, and '
         'llamaparse includes upload and queueing while reducto is the vendor\'s own processing time only. Compare within a '
         'basis; across bases treat the numbers as indicative.', '',
         f'| Tool | Basis | Artifacts timed (common {n}) | Pages | **s/page** ↓ | pages/min ↑ | s/page median | s/page p90 | Model load s (median) | Built from |',
         '|---|---|---|---|---|---|---|---|---|---|']
    for t in tools:
        r = sp['tools'].get(t) or {}
        c = r.get('common')
        if not c:
            L.append(f'| {t} | – | 0 | – | – | – | – | – | – | {r.get("error", "")} |'); continue
        spp = c['seconds_per_page']
        L.append(f'| {t} | {r["basis"] or "–"} | {c["artifacts"]} | {c["pages"]} | **{g(spp)}** | {g(60 / spp if spp else None, 1)} | '
                 f'{g(c["seconds_per_page_median"])} | {g(c["seconds_per_page_p90"])} | {g(c["load_seconds_median"], 1)} | '
                 f'{", ".join(r["inputs"]) if r.get("inputs") else ""} |')
    L += ['', 'Basis: ' + '; '.join(f'{k} = {v}' for k, v in sp['basis_legend'].items()) + '; mixed = local GPU and cloud inputs.', '']
    gaps = [f'{t}: {", ".join(r["untimed_artifacts"])}' for t in tools if (r := sp['tools'].get(t) or {}).get('untimed_artifacts')]
    if gaps:
        L += ['Completed runs with no recorded time (left out of the speed rows): ' + '; '.join(gaps) + '.', '']
    return L


def table_section(tools):
    """Table relationships (§5) from the gold-table run of the current table-scorer config (eval/code/table_score.py),
    so the summary shows structure next to tokens. Empty when that run does not exist yet."""
    try:
        import table_score
        tcfg, thash = table_score.load_config()
        ts = json.load(open(os.path.join(ROOT, 'eval', 'results', 'scores', 'gold-table', thash, 'summary.json'), encoding='utf-8'))
    except (ImportError, OSError, ValueError):
        return []
    f = lambda x: '–' if x is None else f'{x * 100:.1f}'
    T = ts['tools']
    L = [f'## Table relationships (gold tables, table scorer {tcfg["scorer_version"]}, config {thash})', '',
         f'Run {ts["generated_at"]}; {next(iter(T.values()))["fixtures"]} gold tables, {next(iter(T.values()))["gold_tuples"]} gold cells '
         '(2-of-3 transcriber majority). Method: doc/scoring/info-loss-scoring.md §5. A cell counts as correct only with its row '
         'and column labels; format (units, notation, footnote markers) is free. Full breakdown: '
         f'eval/results/scores/gold-table/{thash}/summary.md.', '',
         '| Metric | What it measures | Better |', '|---|---|---|',
         '| **Accuracy** | Gold cells found with the right value under the right row and column labels (pooled over cells; 95% interval clustered by document). | higher |',
         '| Balanced | Accuracy with every document weighted equally. | higher |',
         '| **Contradictions /1000** | Output cells under a gold cell\'s labels holding a different value: a wrong fact, not a missing one. | lower |',
         '| Tables with contradiction | Share of gold tables with at least one contradiction. | lower |', '',
         '| Tool | Accuracy ↑ (95% CI) | Balanced ↑ | Contradictions /1000 ↓ | Tables with contradiction ↓ |', '|---|---|---|---|---|']
    for t in tools:
        x = T.get(t)
        if not x:
            continue
        lo, hi = x['relationship_accuracy_ci']
        L.append(f'| {t} | **{f(x["relationship_accuracy"])}** ({f(lo)}–{f(hi)}) | {f(x["balanced_accuracy"])} | '
                 f'{x["contradictions_per_1000"]:.1f} | {f(x["tables_with_contradiction"])} |')
    return L + ['']


def render_md(s, tools, cfg):
    f = lambda x: '–' if x is None else f'{x * 100:.1f}'
    L = [f'# Information-loss scores (config {s["config_hash"]}, scorer {s["scorer_version"]})', '',
         f'Generated {s["generated_at"]}. Method: doc/info-loss-scoring.md option H. Not implemented: ' + '; '.join(s['not_implemented']) +
         '. ' + structure_line() + ' Measurement only (owner, 2026-10-31): no gates or pass/fail.',
         f'OCR check: {"on (two engines must agree)" if s["ocr_check"] else "off"}; suspect-page rule: {s["suspect_rule"]}.'
         + (f' Image-number panel {s["image_number_panel"]["version"]}: {s["image_number_panel"]["min_other_families"]} families other than the tool\'s own must read a number.' if s.get('image_number_panel') else ''), '',
         '## How to read the scores', '',
         'The reference is the PDF text layer (`pdftotext -raw`), minus page furniture. Numbers drive most metrics because they are what an agent must not get wrong. All values are %.', '',
         '| Metric | What it measures | Better |',
         '|---|---|---|',
         '| **F1** (number F1) | Balance of NR and NP: 2·NR·NP / (NR + NP). The headline, because NR alone rewards dumping everything and NP alone rewards leaving things out. | higher |',
         '| **NR** (number recall) | Share of the reference numbers that appear in the output. | higher |',
         '| **NP** (number precision) | Share of the output numbers that are in the reference. Numbers the page image shows by the OCR panel (read by a family other than the tool\'s own) are neutral (not counted). | higher |',
         '| **Unsupported** | Share of output numbers not in the text layer and not read by any OCR panel family other than the tool\'s own (1.5.1: a tool\'s own family never vouches for it, so same-family-only numbers are included). The closest measure of invented or garbled numbers. | lower |',
         '| **INR** (image-number recall) | Of the numbers at least 2 OCR panel families other than the tool\'s own read on the page image but the text layer lacks (figure, chart and scanned text), the share the output reproduces. Credits reading figures; skipping them scores low. | higher |',
         '| **TR** (text recall) | Share of reference text characters recovered (fuzzy word match). | higher |',
         '| TP (text precision) | Share of output words that match reference words. | higher |',
         '| Uniq NR | NR counting each distinct number once. | higher |',
         '| Dup | Share of output words that repeat reference words more often than the reference does. | lower |',
         '| Verified / Img-supported / Same-family | Shares of output numbers absent from the text layer but read on the page image by at least 2 OCR panel families other than the tool\'s own / by exactly 1 other family / only by the tool\'s own family. Same-family numbers count against NP and, since 1.5.1, are part of Unsupported, so a tool cannot vouch for itself. | context |',
         '', 'Pooled = summed over all scored pages; median, p10 and min are over artifacts (p10: 10% of artifacts score lower). '
         'Page statuses: scored pages count; image-dominant pages count, but output numbers on them that OCR does not confirm are neutral; '
         'reference-empty (no text layer) and reference-unresolved (text layer judged unreliable) pages are left out.', '']
    L += [n for x in s.get('notes', []) for n in (x, '')]
    if s.get('suspect_rule_comparison'):
        c = s['suspect_rule_comparison']
        L += [f'Suspect-page signals over all reference pages: font/Unicode only {c["font_only"]}, OCR disagreement only {c["ocr_only"]}, '
              f'both {c["both"]}, neither {c["neither"]}. The OR rule flags {c["font_only"] + c["ocr_only"] + c["both"]}; the AND rule would flag {c["both"]}.', '']
        if 'judge_on_disputed' in c:
            j = c['judge_on_disputed']
            L += [f'Judge on the {c["font_only"] + c["ocr_only"]} pages with exactly one signal: unreliable {j.get("unreliable", 0)}, '
                  f'reliable {j.get("reliable", 0)}, no verdict yet {j.get("no verdict", 0)} (OCR disagreement decides those).', '']
        if 'judge_on_other' in c:
            o = c['judge_on_other']
            nj = o['neither']['unreliable'] + o['neither']['reliable']
            L += [f'Pages with neither signal that have a verdict (the seeded audit, plus pages judged when an older tokenizer fired one signal): '
                  f'{nj}, {o["neither"]["unreliable"]} unreliable. '
                  f'Both-signal pages with a verdict: unreliable {o["both"]["unreliable"]}, reliable {o["both"]["reliable"]} '
                  f'(1.4.0: the verdict decides; without one a both-signal page is unreliable).', '']
        if 'text_only_unreliable' in c:
            L += [f'Of the unreliable pages, {c["text_only_unreliable"]} have wrong words but every judged number matching the image (1.4.0): '
                  'their numbers are scored, their words are left out of text metrics on both sides. Judge corrections jc-v1 '
                  '(scripts/info_loss_judge_corrections.json): a bullet glyph stored as another character counts as a match.', '']
    for title, block in ((f'Headline: common set, {len(s["common_artifacts"])} artifacts all tools completed (pooled)', s['common']), ('All runs, pooled (failed runs score 0)', s['tools'])):
        L += [f'## {title}', '', '| Tool | Artifacts | Failed | Scored pages | F1 ↑ | NR ↑ | NP ↑ | Unsupported ↓ | INR ↑ | INR pool | TR ↑ |', '|---|---|---|---|---|---|---|---|---|---|---|']
        for t in tools:
            x = block[t]; P = x['pooled']; ps = x['page_status']
            L.append(f'| {t} | {x["artifacts"]} | {x["failed_runs"]} | {ps.get("scored", 0) + ps.get("image-dominant", 0)} | **{f(P["number_f1"])}** | {f(P["number_recall"])} | '
                     f'{f(P["number_precision"])} | {f(P["unsupported_rate"])} | {f(P["image_number_recall"])} | {P["image_numbers"]} | {f(P["text_recall"])} |')
        L.append('')
    L += speed_section(s, tools)
    L += table_section(tools)
    L += ['## Detail: common set (artifact distributions; pooled image-number shares)', '',
          '| Tool | F1 median | F1 p10 | NR median | NR p10 | NR min | NP median | NP p10 | Uniq NR median | TR median | TR p10 | TP median | Dup median | Verified | Img-supported | Same-family |',
          '|---' * 16 + '|']
    for t in tools:
        x = s['common'][t]; M = x['macro']; P = x['pooled']
        L.append(f'| {t} | {f(M["number_f1"]["median"])} | {f(M["number_f1"]["p10"])} | {f(M["number_recall"]["median"])} | {f(M["number_recall"]["p10"])} | {f(M["number_recall"]["min"])} | '
                 f'{f(M["number_precision"]["median"])} | {f(M["number_precision"]["p10"])} | {f(M["unique_number_recall"]["median"])} | {f(M["text_recall"]["median"])} | '
                 f'{f(M["text_recall"]["p10"])} | {f(M["text_precision"]["median"])} | {f(M["duplication_rate"]["median"])} | '
                 f'{f(P["verified_from_image_share"])} | {f(P["image_supported_share"])} | {f(P["same_family_only_share"])} |')
    L.append('')
    L += ['## Page statuses (all runs)', '', '| Tool | ' + ' | '.join(['scored', 'image-dominant', 'output-empty', 'reference-unresolved', 'reference-empty', 'failed']) + ' |', '|---' * 7 + '|']
    for t in tools:
        ps = s['tools'][t]['page_status']
        L.append(f'| {t} | ' + ' | '.join(str(ps.get(k, 0)) for k in ['scored', 'image-dominant', 'output-empty', 'reference-unresolved', 'reference-empty', 'failed']) + ' |')
    if s.get('page_classes'):
        L += render_page_classes(s, tools, cfg, f)
    L += ['', '## Paired bootstrap on the common set (mean of per-artifact differences, a − b, 95% CI)', '',
          'Positive diff: a scores higher. For unsupported_rate lower is better, so a positive diff favours b. "yes" = the CI excludes zero.', '',
          '| a | b | metric | n | diff (pts) | CI | decides? |', '|---|---|---|---|---|---|---|']
    for p in s['paired']:
        if 'n' in p:
            L.append(f'| {p["a"]} | {p["b"]} | {p["metric"]} | {p["n"]} | {p["mean_diff"] * 100:+.2f} | [{p["ci_low"] * 100:+.2f}, {p["ci_high"] * 100:+.2f}] | {"yes" if p["excludes_zero"] else "no (tie)"} |')
    for name, key in (('category', 'by_category'), ('language', 'by_language')):
        L += ['', f'## By {name} (common set, artifact medians: F1 / NR / NP / TR)', '', '| ' + name + ' | n | ' + ' | '.join(tools) + ' |', '|---' * (2 + len(tools)) + '|']
        for c in s[key][tools[0]]:
            row = [c, str(s[key][tools[0]][c]['artifacts'])]
            for t in tools:
                M = s[key][t][c]['macro']
                row.append(f'{f(M["number_f1"]["median"])} / {f(M["number_recall"]["median"])} / {f(M["number_precision"]["median"])} / {f(M["text_recall"]["median"])}')
            L.append('| ' + ' | '.join(row) + ' |')
    L += ['', '## Per artifact (F1 / NR / NP / TR, %; scored/total pages)', '', '| Artifact | ref nums | ' + ' | '.join(tools) + ' |', '|---' * (2 + len(tools)) + '|']
    for a in sorted(s['per_artifact'], key=lambda a: int(a[1:])):
        row = [a]
        refn = next((v['ref_numbers'] for v in s['per_artifact'][a].values()), '')
        row.append(str(refn))
        for t in tools:
            v = s['per_artifact'][a].get(t)
            if not v:
                row.append('not run')
            elif v['status'] not in SCORED_STATUSES:
                row.append('FAILED')
            else:
                row.append(f'{f(v["number_f1"])} / {f(v["number_recall"])} / {f(v["number_precision"])} / {f(v["text_recall"])} ({v["scored_pages"]}/{v["total_pages"]})'
                           + (' partial' if v['status'] == 'partial' else ''))
        L.append('| ' + ' | '.join(row) + ' |')
    return '\n'.join(L) + '\n'


CAP_LABEL = {'number_recall': 'NR', 'number_precision': 'NP', 'unsupported_rate': 'Unsupported ↓', 'text_recall': 'TR',
             'image_number_recall': 'INR', 'number_f1': 'F1'}


def render_page_classes(s, tools, cfg, f):
    ci = lambda c: '' if not c else f' [{c[0] * 100:.1f}, {c[1] * 100:.1f}]'  # noqa: E731
    pc, au, r = cfg['page_class'], s['page_class_audit'], s['routing']
    caps = list(cfg['routing']['metrics'])
    ref = ', '.join(r['reference_only'])
    L = ['', '## Page class × capability (1.2.0, page-scoped counts, common set)', '',
         f'Page class ({pc["version"]}) uses pre-parse signals only: text layer under {pc["min_text_chars"]} characters → scanned (with images) or blank; '
         f'image share ≥ {pc["image_dominant_share"]} → image-dominant; font/Unicode flag or two-engine OCR disagreement → native-suspect; else native-trusted. '
         'Only pages whose scoring status counts are pooled, so scanned pages (no text-layer reference) and judge-confirmed suspect pages mostly drop out: '
         'the documents and pages columns are what is actually measured. Matching here is per page, stricter than the document-level headline '
         '(a number placed on the wrong page is missed).', '',
         f'Each capability is scored on its own; no blended score picks a tool. Leaders and routing choices come from the {len(r["candidates"])} local configs. '
         f'{ref} are cloud services and appear only as reference rows ({cfg["routing"]["reference_only_reason"]}). '
         'A cell shows leader, value [document-clustered 95% CI] and how many candidates tie with it (paired CI includes 0). '
         f'Cells below {cfg["cells"]["min_documents"]} documents report insufficient evidence ({cfg["cells"]["min_documents_status"]}).', '',
         '| Class | Documents | Pages | ' + ' | '.join(CAP_LABEL[c] for c in caps) + ' |', '|---' * (3 + len(caps)) + '|']
    for cls, c in s['page_classes'].items():
        row = [cls, str(c['documents']), str(c['pages'])]
        for m in caps:
            x = c['capabilities'][m]
            if 'leader' not in x:
                row.append('no reference'); continue
            v = 'insufficient: ' if x['verdict'].startswith('insufficient') else ''
            row.append(f'{v}{x["leader"]} {f(x["value"])}{ci(x["ci"])}, ties {len(x["tied_with_leader"])}')
        L.append('| ' + ' | '.join(row) + ' |')
    L += ['', 'Every tool per class (NR / NP / Unsupported / TR / INR; F1 for context only):', '',
          '| Tool | ' + ' | '.join(s['page_classes']) + ' |', '|---' * (1 + len(s['page_classes'])) + '|']
    for t in tools:
        row = [t + (' (reference)' if t in r['reference_only'] else '')]
        for c in s['page_classes'].values():
            x = c['tools'][t]
            row.append(f'{f(x["number_recall"])} / {f(x["number_precision"])} / {f(x["unsupported_rate"])} / {f(x["text_recall"])} / {f(x["image_number_recall"])} (F1 {f(x["number_f1"])})')
        L.append('| ' + ' | '.join(row) + ' |')
    L += ['', '## Routing lines per capability (local candidates, page level)', '',
          'Best single: the candidate best on that capability overall. Class oracle: the best candidate per page class, chosen after the fact. '
          'Feature router: per class, the candidate best on the other documents (leave one document out), falling back to the best single tool '
          f'where the class has fewer than {cfg["cells"]["min_documents"]} training documents. Page oracle: the best candidate for each page after the fact, '
          'an unreachable ceiling (inflated: the maximum over many tools on a small page rewards luck). Gains are in points of that capability; for Unsupported '
          'a negative gain is better. Intervals: document-clustered paired bootstrap with the choices held fixed.', '',
          '| Capability | Best single | Value [95% CI] | Class oracle gain [CI] | Feature router gain [CI] | Page oracle gain [CI] |', '|---|---|---|---|---|---|']
    g = lambda x: '–' if not x or x['diff'] is None else f'{x["diff"] * 100:+.2f}' + ('' if not x['ci'] else f' [{x["ci"][0] * 100:+.2f}, {x["ci"][1] * 100:+.2f}]')  # noqa: E731
    for m, x in r['capabilities'].items():
        if 'lines' not in x:
            L.append(f'| {CAP_LABEL[m]} | no reference | | | | |'); continue
        Ln = x['lines']
        L.append(f'| {CAP_LABEL[m]} | {x["best_single"]} | {f(Ln["best single"]["value"])}{ci(Ln["best single"]["ci"])} | '
                 f'{g(Ln["class oracle"]["gain_vs_best_single"])} | {g(Ln["feature router"]["gain_vs_best_single"])} | {g(Ln["page oracle"]["gain_vs_best_single"])} |')
    L += ['', 'Class oracle picks per capability:', '']
    for m, x in r['capabilities'].items():
        if 'class_oracle_choice' in x:
            L.append(f'- {CAP_LABEL[m]}: ' + '; '.join(f'{k} → {v}' for k, v in x['class_oracle_choice'].items()))
    statuses = sorted({st for v in au['class_x_status'].values() for st in v})
    L += ['', '### Page class against scoring status (all pages of the common set)', '', '| Class | ' + ' | '.join(statuses) + ' |', '|---' * (1 + len(statuses)) + '|']
    for cls in PAGE_CLASSES:
        if cls in au['class_x_status']:
            L.append(f'| {cls} | ' + ' | '.join(str(au['class_x_status'][cls].get(st, 0)) for st in statuses) + ' |')
    j = au['judge_on_one_signal_pages']
    L += ['', f'Native-suspect pages with exactly one signal, checked against the judge (evaluation only, never a class input): '
              f'judge unreliable {j.get("judge unreliable", 0)}, judge reliable {j.get("judge reliable", 0)} (the class over-flags these), no verdict {j.get("no verdict", 0)}.', '',
          'Page-scoped matching vs the document-level headline (matched numbers over counted pages; a low share means page numbering in the output drifts, so its page cells understate the tool):', '',
          '| Tool | Document-level matched | Page-scoped matched | Share |', '|---|---|---|---|']
    for t in tools:
        x = au['page_alignment'][t]
        L.append(f'| {t} | {x["document_matched"]} | {x["page_matched"]} | {f(x["page_share"])} |')
    return L


# ---------------------------------------------------------------- §8 self-test

def selftest():
    cfg, _, _ = load_config()
    fails = []

    def check(name, cond):
        print(('PASS ' if cond else 'FAIL ') + name)
        if not cond: fails.append(name)

    N = lambda s, c='dot': [key_str(k) for k in tokenize(normalize(s), c)[0]]
    check('1,234.00 = 1234', N('1,234.00') == N('1234') == ['1234'])
    check('3.14159 != 314159', N('3.14159') != N('314159'))
    check('2023-2024 -> two positives', N('2023-2024') == ['2023', '2024'])
    check('(1,234) -> -1234', N('(1,234)') == ['-1234'])
    # 1.6.0 visibility (vis-ref-v1)
    V, H = collections.Counter, collections.Counter
    check('1.6.0 hidden-only word removed', apply_visibility('Revenue 120\nSECRET draft', V(['revenue', '120']), H(['secret', 'draft'])) == ('Revenue 120\n ', 2))
    check('1.6.0 word both visible and hidden keeps its visible count',
          apply_visibility('Total 5 Total 5', V(['total', '5']), H(['total', '5'])) == ('Total 5  ', 2))
    check('1.6.0 no hidden words -> text unchanged', apply_visibility('a 1  b\n2', V(['a', '1', 'b', '2']), H()) == ('a 1  b\n2', 0))
    check('1.6.0 a word split differently stays (conservative)', apply_visibility('12,5%', V(), H(['12,5', '%']))[1] == 0)
    check('absurd exponent 1e999999999 kept raw, no overflow',
          tokenize('1e999999999 and 2.5e3')[0] == [('raw', 1, '1e999999999', False), ('num', 1, '2500', False)])
    check('trailing punctuation 1,234. -> 1234', N('total 1,234.') == ['1234'])
    check('.5 and 1.2e6 single numbers', N('.5 and 1.2e6') == ['0.5', '1200000'])
    check('1.3.0 digits split from letters: H1N1 B2B v1.2', N('H1N1 B2B v1.2') == ['1', '1', '2', '1.2'] and 'h' in tokenize(normalize('H1N1'))[1])
    check('1.3.0 percent is format: 45 % = 45% = 45', N('45 %') == N('45%') == N('45') == ['45'])
    check('negative with unicode minus', N('y = −0.012') == ['-0.012'])
    check('date splits', N('2025/02/19') == ['2025', '2', '19'])
    check('comma convention 1.234,56', N('1.234,56', 'comma') == ['1234.56'])
    check('1.3.0 other decimal style read when the declared one fails', N('1,23') == ['1.23'] and N('1,234.56', 'comma') == ['1234.56'])
    check('ambiguous under both styles compared raw', N('1,2,3') == ['1,2,3 (raw)'])
    check('1.3.0 12.5km = 12.5 km', N('12.5km') == N('12.5 km') == ['12.5'] and tokenize(normalize('12.5km'))[1] == ['km'])

    def same(ref_s, out_s, conv='dot'):
        rn_, rw_, rm_ = tokenize_ex(normalize(ref_s), conv)
        on_, ow_, om_ = tokenize_ex(normalize(out_s), conv)
        m_ = score_streams(rn_, rw_, on_, ow_, cfg, ref_meta=rm_, out_meta=om_)
        return m_['missed_numbers'] == 0 and m_['spurious_numbers'] == 0 and m_['text_cost'] == 0
    check('1.3.0 format: FY2023 = FY 2023, 80ms = 80 ms', same('FY2023 took 80ms', 'FY 2023 took 80 ms'))
    check('1.3.0 format: superscript footnote 12.5¹ = 12.5<sup>1</sup>', same('Revenue 12.5¹ total', 'Revenue 12.5<sup>1</sup> total'))
    check('1.3.0 format: 10⁶ is 10 and 6, never 106', N('10⁶') == ['10', '6'])
    check('1.3.0 format: TeX 12.5\\% = 12.5%', same('margin 12.5%', 'margin $12.5\\%$'))
    check('1.3.0 format: thousands gaps 1 234 = 1 234 = 1\'234 = 1,234', N('1 234') == N('1 234') == N("1'234") == N('1,234') == ['1234'])
    check('1.3.0 format: plain-space run 1 234 567 = 1,234,567 (both directions)', same('1 234 567 EUR', '1,234,567 EUR') and same('1,234,567 EUR', '1 234 567 EUR'))
    check('1.3.0 format: a list 80 160 320 stays three numbers', same('80 160 320', '80 160 320') and N('80 160 320') == ['80', '160', '320'] and not same('80 160 320', '80 160'))
    check('1.3.0 format: parentheses-only negative pairs with its positive', same('12.5 (3.1)', '12.5 ± 3.1') and same('in (2019)', 'in 2019'))
    check('1.3.0 format: explicit signs still differ', not same('change -5', 'change 5') and same('(1,234)', '-1,234'))
    check('1.3.0 format: p < 0.05 and n > 30 is text, not a tag', N('p < 0.05 and n > 30') == ['0.05', '30'] and N('a<b and c>d') == [])
    check('1.3.0 format: real tags still stripped', N('<td class="x">7</td><br/><!-- c -->') == ['7'])
    check('1.3.0 a different number is still wrong', not same('1,234', '1,284') and not same('12.5¹', '12.51'))
    check('CJK digits next to han', N('2025年') == ['2025'] and tokenize('東京')[1] == ['東', '京'])
    check('fullwidth digits', N('１２３') == ['123'])
    check('markdown vs html table equal', sorted(N('| a | 1 |\n|---|---|\n| b | 2 |')) == sorted(N('<table><tr><td>a</td><td>1</td></tr><tr><td>b</td><td>2</td></tr></table>')))

    ref = ('Table 1. Goals 1,234 and 56.7% for PSV in 2024. Juventus scored 3 goals.\n'
           '| row | 10 | 20 |\n| rowb | 30 | 40 |\nThe second paragraph mentions Barcelona and 99 spectators.')
    rn, rw = tokenize(normalize(ref))

    def sc(out):
        on, ow = tokenize(normalize(out))
        return score_streams(rn, rw, on, ow, cfg)
    base = sc(ref)
    check('self: full recall and precision', base['number_recall'] == 1 and base['number_precision'] == 1 and abs(base['text_recall'] - 1) < 1e-9)
    e = sc('')
    check('empty output -> 0', e['number_recall'] == 0 and e['text_recall'] == 0)
    m = sc(ref.replace('1,234', '1,284'))
    check('1,234 -> 1,284: one missed, one spurious', m['missed_numbers'] == 1 and m['spurious_numbers'] == 1)
    m = sc(ref.replace(' 99 ', ' '))
    check('drop a unique number lowers recall only', m['number_recall'] < 1 and m['number_precision'] == 1)
    m = sc(ref.replace('56.7%', '-56.7%'))
    check('flip a sign', m['missed_numbers'] == 1 and m['spurious_numbers'] == 1)
    m = sc(ref.replace('| rowb | 30 | 40 |\n', ''))
    check('drop a table row lowers NR by its count', m['missed_numbers'] == 2)
    m = sc(ref + ' 987654')
    check('invented number stays spurious', m['spurious_numbers'] == 1 and m['number_recall'] == 1)
    m = sc(ref + ' 1,234')
    check('duplicated number stays spurious', m['spurious_numbers'] == 1)
    m = sc(ref + '\n' + ref)
    check('duplicate page: precision and dup rate move', m['number_precision'] == .5 and m['duplication_rate'] > .4)
    m = sc(ref.split('The second paragraph')[0])
    check('delete a paragraph lowers NR and TR', m['number_recall'] < 1 and m['text_recall'] < 1)
    m = sc(ref.replace('Barcelona', 'Barcelna'))
    check('garbled word gets partial credit', 0.95 < m['text_recall'] < 1)
    m = sc(ref.replace('| row | 10 | 20 |\n| rowb | 30 | 40 |', '| rowb | 30 | 40 |\n| row | 10 | 20 |'))
    check('reordering rows changes nothing', m['number_recall'] == 1 and m['number_precision'] == 1 and abs(m['text_recall'] - 1) < 1e-9)
    m = sc(ref.replace('| row | 10 | 20 |\n| rowb | 30 | 40 |', '<table><tr><td>row</td><td>10</td><td>20</td></tr><tr><td>rowb</td><td>30</td><td>40</td></tr></table>'))
    check('markdown -> html changes nothing', m['number_recall'] == 1 and m['number_precision'] == 1 and abs(m['text_recall'] - 1) < 1e-9)
    on, ow = tokenize(normalize(ref + ' 4242 1,234'))
    pixels = collections.Counter(tokenize(normalize('4242 1,234'))[0])  # image-only pool: 4242 is a pixel number
    m = score_streams(rn, rw, on, ow, cfg, verified_pool=pixels - collections.Counter(rn))
    check('pixel-only number -> verified-from-image, precision unchanged; duplicate text-layer number stays spurious',
          m['verified_from_image'] == 1 and m['spurious_numbers'] == 1 and m['number_precision'] == len(rn) / (len(on) - 1))
    on, ow = tokenize(normalize(ref + ' 4242 5151 6161'))
    k = lambda s: collections.Counter(tokenize(normalize(s))[0])  # noqa: E731
    m = score_streams(rn, rw, on, ow, cfg, supported_pool=k('4242'), seen_pool=k('4242 5151'))
    m0 = score_streams(rn, rw, on, ow, {**cfg, 'image_numbers': {**cfg['image_numbers'], 'unsupported_includes_same_family': False}},
                       supported_pool=k('4242'), seen_pool=k('4242 5151'))
    check('1.1.0: other-family image number neutral, same-family-only counted, unseen number unsupported',
          m0['image_supported'] == 1 and m0['same_family_only'] == 1 and m0['unsupported_numbers'] == 1
          and m0['number_precision'] == len(rn) / (len(on) - 1) and m0['unsupported_rate'] == 1 / len(on))
    check('1.5.1: unsupported includes same-family-only (2 of the output), same-family still reported; NP unchanged',
          m['same_family_only'] == 1 and m['unsupported_numbers'] == 2 and m['unsupported_rate'] == 2 / len(on)
          and m['number_precision'] == m0['number_precision'])
    check('1.1.0: number F1 is the harmonic mean of NR and NP',
          abs(m['number_f1'] - 2 * m['number_recall'] * m['number_precision'] / (m['number_recall'] + m['number_precision'])) < 1e-12)
    m = score_streams(rn, rw, rn, rw, cfg, image_only=k('4242 5151'), image_hits=k('4242'))
    check('1.1.0: image-number recall counts reproduced image-only numbers', m['image_number_recall'] == .5 and m['number_precision'] == 1)
    jc ={**cfg, 'ocr_check': True, 'ocr': {**cfg['ocr'], 'suspect_rule': 'ocr_judge'}}
    F, C = {'suspect_flags': ['symbol-font']}, {'suspect_flags': []}
    bad, ok = {'unreliable': True}, {'unreliable': False}
    check('ocr_judge: a verdict decides whatever the signals (1.4.0); without one both -> unreliable, neither -> reliable',
          not suspect(F, {'disagree': True, 'judge': ok}, jc) and suspect(F, {'disagree': True, 'judge': bad}, jc)
          and suspect(F, {'disagree': True}, jc) and not suspect(C, {'disagree': False}, jc)
          and suspect(C, {'disagree': False, 'judge': bad}, jc) and not suspect(C, {'disagree': False, 'judge': ok}, jc))
    check('ocr_judge: one signal -> verdict decides; no verdict -> OCR disagreement decides',
          suspect(F, {'disagree': False, 'judge': bad}, jc) and not suspect(C, {'disagree': True, 'judge': ok}, jc)
          and not suspect(F, {'disagree': False, 'judge': None}, jc) and suspect(C, {'disagree': True}, jc))
    # 1.2.0: page class (pre-parse signals only) and per-page counts
    pgd = lambda text='Revenue 1,234 and 56 more words here.', share=0.0, imgs=False, flags=(): {  # noqa: E731
        'page': 1, 'text': text, 'furniture': [], 'suspect_flags': list(flags), 'image_share': share, 'has_images': imgs}
    pcls = lambda pg, o=None: page_class(pg, o, cfg)[0]  # noqa: E731
    check('1.2.0 page class: no text layer + image -> scanned; no text, no image -> blank',
          pcls(pgd('', 1.0, True)) == 'scanned' and pcls(pgd(' 3 ', 0.0, False)) == 'blank')
    check('1.2.0 page class: image share at threshold -> image-dominant, ahead of suspect signals',
          pcls(pgd(share=cfg['page_class']['image_dominant_share'], imgs=True, flags=['symbol-font'])) == 'image-dominant')
    check('1.2.0 page class: font flag or OCR disagreement -> native-suspect; judge verdict ignored; else native-trusted',
          pcls(pgd(flags=['private-use-area'])) == 'native-suspect' and pcls(pgd(), {'disagree': True, 'judge': {'unreliable': False}}) == 'native-suspect'
          and pcls(pgd(), {'disagree': False, 'judge': {'unreliable': True}}) == 'native-trusted')
    p1 = 'Goals 1,234 and 56.7% for PSV in 2024. Juventus scored 3 goals.'
    p2 = '| row | 10 | 20 |\n| rowb | 30 | 40 |\nThe figure shows 77 and 88 spectators.'
    sref = {'source_sha256': 'selftest', 'reference_config_hash': 'selftest',
            'pages': [{**pgd(p1), 'page': 1}, {**pgd(p2), 'page': 2}]}

    def run_fake(o1, o2):
        ADAPTERS['selftest'] = lambda rd: {1: [o1], 2: [o2]}
        return score_run('selftest', 'Z00', None, {'run_id': 'selftest', 'status': 'completed'}, sref, 'dot', {**cfg, 'ocr_check': False})
    r = run_fake(p1, p2)
    pc = lambda r, k: [p['counts'][k] for p in r['pages']]  # noqa: E731
    check('1.2.0 per-page counts sum to the document counts when every number is on its page',
          all(sum(pc(r, k)) == r['metrics'][k] for k in ('ref_numbers', 'out_numbers', 'matched_numbers', 'ref_words', 'out_words', 'ref_chars')))
    # 1.4.0: a judge-unreliable page whose judged numbers all match keeps its numbers and loses only its words
    ojc = {**cfg, 'ocr_check': True, 'ocr': {**cfg['ocr'], 'suspect_rule': 'ocr_judge'}}
    oc = lambda j=None: {'disagree': False, 'agreed': collections.Counter(), 'engines': {}, 'summary': None, 'judge': j}  # noqa: E731
    jw = {'unreliable': True, 'number_bad_share': 0.0, 'numbers_judged': 4, 'line_bad_share': 0.6, 'lines_judged': 5}
    ADAPTERS['selftest'] = lambda rd: {1: [p1], 2: [p2]}
    rj = lambda j: score_run('selftest', 'Z00', None, {'run_id': 'selftest', 'status': 'completed'}, sref, 'dot', ojc, {1: oc(), 2: oc(j)})  # noqa: E731
    r_ok, r_txt, r_bad = rj(None), rj(jw), rj({**jw, 'number_bad_share': 0.25})
    check('1.4.0: words-only unreliable page -> numbers scored, words out on both sides; a wrong number -> whole page out',
          r_txt['pages'][1]['status'] == 'scored' and r_txt['pages'][1]['text_unresolved']
          and r_txt['metrics']['ref_numbers'] == r_ok['metrics']['ref_numbers'] and r_txt['metrics']['matched_numbers'] == r_ok['metrics']['matched_numbers']
          and r_txt['metrics']['ref_words'] == r_ok['pages'][0]['counts']['ref_words'] and r_txt['pages'][1]['counts']['out_words'] == 0
          and r_bad['pages'][1]['status'] == 'reference-unresolved' and not r_bad['pages'][1]['text_unresolved']
          and not numbers_trusted({'judge': {**jw, 'numbers_judged': 2}}, cfg))
    r2 = run_fake(p1, p2.replace('| rowb | 30 | 40 |\n', ''))
    check('1.2.0 mutation: drop a page-2 table row -> only page 2 counts move',
          r2['pages'][0]['counts'] == r['pages'][0]['counts'] and pc(r2, 'matched_numbers')[1] == pc(r, 'matched_numbers')[1] - 2)
    r3 = run_fake(p1.replace(' 3 goals', ' goals'), p2 + ' 3')
    check('1.2.0 mutation: a number moved to the wrong page keeps document NR, loses one page-scoped match',
          r3['metrics']['number_recall'] == r['metrics']['number_recall'] and sum(pc(r3, 'matched_numbers')) == sum(pc(r, 'matched_numbers')) - 1)
    # 1.5.0 image-number panel: families other than the tool's own, k-th copy, one vote per family
    K = lambda **f: {fam: collections.Counter({('num', 1, '4242', False): c}) for fam, c in f.items()}  # noqa: E731
    v42 = ('num', 1, '4242', False)
    b = lambda votes, fam: tuple(x[v42] for x in panel_bands(votes, fam, 2))  # noqa: E731
    check('1.5.0 panel: the own family never supports itself (paddle-only number for a paddle tool -> own band only)',
          b(K(paddle=1, easyocr=0, lighton=0), 'paddle') == (0, 0, 1) and b(K(paddle=1, easyocr=1, lighton=0), 'paddle') == (0, 1, 0))
    check('1.5.0 panel: an unmapped tool needs 2 of 3 families; a paddle tool with paddle + lighton has only 1 other',
          b(K(paddle=1, easyocr=0, lighton=1), None) == (1, 0, 0) and b(K(paddle=1, easyocr=0, lighton=1), 'paddle') == (0, 1, 0)
          and b(K(paddle=0, easyocr=0, lighton=1), None) == (0, 1, 0))
    check('1.5.0 panel: k-th copy rule (3/2/1 copies: unmapped pool 2 + 1 one-family copy; easyocr tool pool 1 + 2)',
          b(K(paddle=3, easyocr=2, lighton=1), None) == (2, 1, 0) and b(K(paddle=3, easyocr=2, lighton=1), 'easyocr') == (1, 2, 0)
          and b(K(paddle=1, easyocr=1, lighton=3), 'lighton') == (1, 0, 2))
    pcfg = {**cfg, 'image_number_panel': {**cfg['image_number_panel'], 'engines': {
        **cfg['image_number_panel']['engines'], 'paddle2': {'family': 'paddle', 'source': {'ocr_cache': 'paddle'}}}}}
    fv = family_votes({'paddle': K(x=1)['x'], 'paddle2': K(x=1)['x'], 'easyocr': collections.Counter(), 'lighton': collections.Counter()}, pcfg)
    check('1.5.0 panel: two engines of one family count once (union, one vote)',
          fv['paddle'][v42] == 1 and b(fv, None) == (0, 1, 0))
    oref = {'pages': [{'page': 1, 'text': 'Revenue 1,234 and 56 and 78 here.', 'furniture': []}]}
    orec = lambda t: {'pages': [{'lines': [[t]]}]}  # noqa: E731
    recs = {'paddle': orec('Revenue 1,234 and 56 4242'), 'easyocr': orec('1,234 56 4242')}
    o0 = ocr_pages(oref, 'dot', cfg, recs)
    o1 = ocr_pages(oref, 'dot', cfg, recs, {'paddle': {1: 'Revenue 1,234 and 56 4242'}, 'easyocr': {1: '1,234 56 4242'}, 'lighton': {1: '4242 99'}})
    import info_loss_judge
    nopanel = {k: x for k, x in cfg.items() if k != 'image_number_panel'}
    check('1.5.0 panel: suspect signal (agreed, disagree) and judge hash unchanged by the panel',
          o0[1]['agreed'] == o1[1]['agreed'] and o0[1]['disagree'] == o1[1]['disagree'] and 'votes' in o1[1]
          and info_loss_judge.judge_hash(cfg) == info_loss_judge.judge_hash(nopanel))
    vo = lambda **f: {'disagree': False, 'agreed': collections.Counter(), 'engines': {}, 'summary': None, 'judge': None,  # noqa: E731
                      'votes': {fam: collections.Counter(tokenize(normalize(t))[0]) for fam, t in f.items()}}
    ADAPTERS['selftest'] = lambda rd: {1: [p1 + ' 4242 5151 6161 9090'], 2: [p2]}
    fcfg = lambda fam: {**ojc, 'image_number_panel': {**cfg['image_number_panel'], 'families': {'selftest': fam}}}  # noqa: E731
    ob = {1: vo(paddle='4242 5151', easyocr='4242', lighton='5151 9090'), 2: vo(paddle='', easyocr='', lighton='')}
    rp = lambda fam: score_run('selftest', 'Z00', None, {'run_id': 'selftest', 'status': 'completed'}, sref, 'dot', fcfg(fam), ob)['metrics']  # noqa: E731
    mp, mn, ml = rp('paddle'), rp(None), rp('lighton')
    check('1.5.0 panel end to end: paddle tool -> 4242, 5151, 9090 one other family (neutral), 6161 unsupported; INR pool empty',
          (mp['verified_from_image'], mp['image_supported'], mp['same_family_only'], mp['unsupported_numbers'], mp['image_numbers']) == (0, 3, 0, 1, 0))
    check('1.5.0 panel end to end: unmapped tool -> 4242 and 5151 verified (2 of 3); 9090 (lighton only) one-family, not in the pool: INR 2/2',
          (mn['verified_from_image'], mn['image_supported'], mn['unsupported_numbers'], mn['image_numbers'], mn['image_numbers_reproduced']) == (2, 1, 1, 2, 2))
    check('1.5.0 panel end to end: lighton tool -> 4242 verified (paddle + easyocr), 5151 one family, 9090 own family only (counted against NP)',
          (ml['verified_from_image'], ml['image_supported'], ml['same_family_only'], ml['unsupported_numbers']) == (1, 1, 1, 2) and ml['number_precision'] < mp['number_precision'])
    del ADAPTERS['selftest']
    # routing lines on a toy corpus: tool a is perfect on class 0, tool b on class 1; reference tool c is perfect on both
    vec = lambda matched: np.array([{'ref_numbers': 10, 'out_numbers': 10, 'matched_numbers': matched, 'ref_chars': 10}.get(k, 0) for k in COUNT_KEYS], float)  # noqa: E731
    toy = {'a': (10, 5), 'b': (5, 10), 'c': (10, 10)}
    S = {t: np.zeros((4, len(PAGE_CLASSES), len(COUNT_KEYS))) for t in toy}
    pv = {t: {} for t in toy}
    for t, (m0, m1) in toy.items():
        for ai in range(4):
            for c, m in ((0, m0), (1, m1)):
                S[t][ai, c] = vec(m); pv[t][(ai, c + 1)] = (c, vec(m))
    rcfg = {**cfg, 'cells': {**cfg['cells'], 'min_documents': 1}, 'routing': {**cfg['routing'], 'reference_only': ['c']}}
    R = routing_lines(S, pv, ['a', 'b', 'c'], rcfg)['capabilities']['number_recall']
    L = {k: v['value'] for k, v in R['lines'].items()}
    check('1.2.0 routing: class oracle and router reach the per-class winners; best single does not',
          L['class oracle'] == 1 and L['feature router'] == 1 and L['best single'] < 1 and L['page oracle'] == 1)
    cells = page_class_cells(S, pv, ['a', 'b', 'c'], rcfg)
    check('1.2.0 routing: a reference-only tool is reported but never leads a cell or gets picked',
          R['best_single'] != 'c' and 'c' not in R['class_oracle_choice'].values()
          and cells['native-trusted']['capabilities']['number_recall']['leader'] == 'a' and cells['native-trusted']['tools']['c']['number_recall'] == 1)
    rcfg['cells']['min_documents'] = 99
    R = routing_lines(S, pv, ['a', 'b', 'c'], rcfg)['capabilities']['number_recall']
    check('1.2.0 routing: below min documents the router falls back to the best single tool',
          R['lines']['feature router']['value'] == R['lines']['best single']['value'])
    print(f'\n{len(fails)} failed')
    return not fails


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--init-declarations', action='store_true')
    ap.add_argument('--selftest', action='store_true')
    ap.add_argument('--tools', default=','.join(TOOLS))
    ap.add_argument('--anchors', default='')
    ap.add_argument('--out', default='', help='1.7.0: write runs/<tool>/<anchor>.json, summary.json and '
                    'info-loss-summary.md to <out>/info-loss/; official results stay untouched (caches are shared)')
    ap.add_argument('--render-only', action='store_true',
                    help='rebuild info-loss-summary.md from the current config\'s saved summary.json (no rescoring), '
                         'e.g. after a table-scorer run')
    a = ap.parse_args()
    if a.out:  # its own subfolder, so table_score.py --out <same dir> never overwrites summary.json
        RES_OUT = os.path.join(os.path.abspath(a.out), 'info-loss')
    if a.init_declarations:
        init_declarations()
    elif a.render_only:
        cfg, _, chash = load_config()
        sp = os.path.join(OUT, chash, 'summary.json')
        summ = json.load(open(sp, encoding='utf-8'))
        if summ.get('speed', {}).get('version') != SPEED_VERSION:  # speed reads manifests only, so no rescoring is needed
            summ['speed'] = speed_summary(summ, list(summ['tools']))
            json.dump(summ, open(sp, 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
        md =os.path.join(os.path.dirname(OUT), 'info-loss-summary.md')
        open(md, 'w', encoding='utf-8').write(render_md(summ, list(summ['tools']), cfg))
        print(f'wrote {md} from {chash}/summary.json')
    elif a.selftest:
        sys.exit(0 if selftest() else 1)
    else:
        run(a.tools.split(','), set(x for x in a.anchors.split(',') if x))
