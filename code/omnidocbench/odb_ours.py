"""odb-ours 0.1.0: our measures on the OmniDocBench gold (eval/prompts/v1-odb-ours.md).

Only the reference changes: locally it is the PDF text layer, here it is the ODB gold (odb_ours_ref.py). The frozen
scorers are imported and called, never copied or edited: info_loss_score 1.7.9 (4688aef8: normalize, tokenize_ex,
score_streams, _glmocr_drop_containers) and table_score 0.7.1 (eea8a827: document_tables, score_fixture).

Subcommands:
  reference                     build tmp/v1odb/ours/reference/<hash>/ (pages, tables, reference-summary.json)
  selftest                      fixed cases: numbers, tuples, layout boxes
  calib                         gold as prediction and damage tests -> tmp/v1odb/ours/calib/<hash>/
  score [--views A,B,B-nochart] MiniCPM-OCR views -> tmp/v1odb/ours/scores/<hash>/runs/<view>/<image>.json, summary
  ci                            page bootstrap (OD8) -> scores/<hash>/ci.json, added to summary.md

Per page and view the record holds counts only (never only ratios), so a group or a bootstrap draw is a sum:
  recall side   ref_numbers, matched_numbers, ref_chars, text_cost          (output after OD2)
  precision     out_numbers_p, matched_numbers_p, out_words_p, matched_out_words_p   (output after OD2 and OD3)
  tables        gold_certain, correct, merged, contradictions, tables_with_contradiction   (blocked if < 50% convert)
  layout        gold_blocks, pairs, same_type, per gold type: gold, matched_same_type
TR = 1 - text_cost/ref_chars; NR = matched/ref_numbers; NP = matched_p/out_numbers_p; TP = matched_out_words_p/out_words_p.

    py -3.13 -X utf8 eval/code/omnidocbench/odb_ours.py <subcommand> [--jobs 6]
"""
import argparse, collections, hashlib, json, os, random, re, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import odb_ours_ref as R  # noqa: E402
import gold_to_md as g2m  # noqa: E402

ils, ts = R.ils, R.ts
REPO = R.REPO
TMP = REPO / 'tmp' / 'v1odb' / 'ours'
TRIAL = REPO / 'trials' / 'v1-odb' / 'minicpmocr'
PREP_PREDS = REPO / 'tmp' / 'v1omnidocbench' / 'calib' / 'preds'
VIEWS = {'A': ('A', False), 'B': ('B', False), 'B-nochart': ('B', True)}
GROUPS = {'full': lambda r: True, 'research_report': lambda r: r['data_source'] == 'research_report',
          'english': lambda r: r['language'] == 'english'}
TYPES = ['text', 'heading', 'list', 'table', 'figure', 'caption', 'equation', 'furniture']
TABLE_MIN_SHARE = 0.5  # stop rule (§6): fewer convertible tables -> table measures blocked

ICFG, _, IHASH = ils.load_config()
TCFG, THASH = ts.load_config()
_, GTYPES, ETYPES = R.load_maps()


# ---------------------------------------------------------------- output side

def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    i = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


def share_inside(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    i = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    A = (a[2] - a[0]) * (a[3] - a[1])
    return i / A if A > 0 else 0.0


def drop_segments(md, blocks):
    """remove each block's own Markdown segment, through the frozen local function (one block per call, so a
    segment that is not found is counted and kept, and the others are still removed)"""
    removed = missing = 0
    for b in blocks:
        if not (b.get('markdown') or '').strip():
            continue
        try:
            md = ils._glmocr_drop_containers({'markdown': md, 'physical_page': 1,
                                               'blocks': [dict(b, type='__odb_drop__')]}, ('__odb_drop__',))
            removed += 1
        except RuntimeError:
            missing += 1
    return md, removed, missing


def engine_page(view, name):
    cfgdir, nochart = VIEWS[view]
    d = TRIAL / cfgdir / 'pages' / name
    b = json.load(open(d / 'blocks.json', encoding='utf-8'))
    page = b['page']
    md = ils._glmocr_drop_containers(page, ('chart',)) if nochart else (page['markdown'] or '')
    meta = json.load(open(d / 'raw' / 'pages' / 'page_0001.meta.json', encoding='utf-8'))
    boxes_ok = list(meta['image_size']) == list(meta['processed_size'])
    blocks = [x for x in page['blocks'] if not (nochart and x['type'] == 'chart')]
    return md, blocks, boxes_ok


def output_streams(md, blocks, boxes_ok, excluded):
    """OD2 then OD3. returns recall-side Markdown, precision-side Markdown and counts"""
    info = {}
    md_r, n, miss = drop_segments(md, [b for b in blocks if b['type'] == 'display_formula'])
    info['formula_blocks_removed'], info['formula_blocks_not_found'] = n, miss
    excl = []
    if boxes_ok and excluded:
        for b in blocks:
            if b['type'] == 'display_formula':
                continue
            bx = b['bbox']['sdk']
            if max(share_inside(bx, e['box']) for e in excluded) >= R.RULES['OD3']['min_share_of_block_box']:
                excl.append(b)
    md_p, n, miss = drop_segments(md_r, excl)
    info['excluded_blocks'], info['excluded_blocks_removed'], info['excluded_blocks_not_found'] = len(excl), n, miss
    info['excluded_blocks_with_text'] = sum(1 for b in excl if (b.get('markdown') or '').strip())
    disp = R.DISPLAY.findall(md_r)
    info['display_markup_chars'] = sum(R.nonspace(x) for x in disp)
    md_r, md_p = R.DISPLAY.sub(' ', md_r), R.DISPLAY.sub(' ', md_p)
    info['boxes_ok'] = boxes_ok
    return md_r, md_p, info


# ---------------------------------------------------------------- per page scoring

def ref_tokens(ref):
    return ils.tokenize_ex(ils.normalize('\n\n'.join(ref['body'])), R.CONV)


def text_counts(ref, md_r, md_p):
    rn, rw, rmeta = ref_tokens(ref)
    on, ow, ometa = ils.tokenize_ex(ils.normalize(md_r), R.CONV)
    mr = ils.score_streams(rn, rw, on, ow, ICFG, ref_meta=rmeta, out_meta=ometa)
    pn, pw, pmeta = ils.tokenize_ex(ils.normalize(md_p), R.CONV)
    mp = ils.score_streams(rn, rw, pn, pw, ICFG, ref_meta=rmeta, out_meta=pmeta)
    return {'ref_numbers': mr['ref_numbers'], 'matched_numbers': mr['matched_numbers'],
            'ref_words': mr['ref_words'], 'ref_chars': mr['ref_chars'], 'text_cost': mr['text_cost'],
            'out_numbers_r': mr['out_numbers'], 'out_words_r': mr['out_words'],
            'out_numbers_p': mp['out_numbers'], 'matched_numbers_p': mp['matched_numbers'],
            'out_words_p': mp['out_words'], 'matched_out_words_p': mp['text_matched_out_words'],
            'missed_examples': mr['missed_examples'][:8], 'spurious_examples': mp['spurious_examples'][:8]}


def table_counts(name, md, fixtures):
    if not fixtures:
        return None
    pages = {1: [md]}
    doc = ts.document_tables(pages)
    out = {'fixtures': 0, 'gold_certain': 0, 'correct': 0, 'merged': 0, 'contradictions': 0,
           'tables_with_contradiction': 0, 'per_fixture': {}}
    for fx in fixtures:
        peers = [p for p in fixtures if p is not fx]
        r = ts.score_fixture(fx, doc, [], R.CONV, TCFG, pages, peers)
        out['fixtures'] += 1
        out['gold_certain'] += r['gold_certain']
        out['correct'] += r['correct']
        out['merged'] += r['merged']
        out['contradictions'] += r['contradictions']
        out['tables_with_contradiction'] += int(r['has_contradiction'])
        out['per_fixture'][fx['fixture_id']] = {'gold': r['gold_certain'], 'correct': r['correct'],
                                                'merged': r['merged'], 'contradictions': r['contradictions'],
                                                'examples': r['contradiction_examples'][:3]}
    return out


def layout_counts(gold_blocks, out_blocks):
    """OD6: greedy one-to-one by IoU >= 0.5; ties by gold index then output index"""
    pairs = []
    for i, g in enumerate(gold_blocks):
        for j, o in enumerate(out_blocks):
            v = iou(g['box'], o['box'])
            if v >= R.RULES['OD6']['iou_min']:
                pairs.append((-v, i, j))
    pairs.sort()
    ug, uo, match = set(), set(), []
    for v, i, j in pairs:
        if i in ug or j in uo:
            continue
        ug.add(i); uo.add(j); match.append((i, j))
    per = {t: [0, 0] for t in TYPES}
    conf = collections.Counter()
    same = 0
    for g in gold_blocks:
        per[g['type']][0] += 1
    for i, j in match:
        gt, ot = gold_blocks[i]['type'], out_blocks[j]['type']
        conf[f'{gt}>{ot}'] += 1
        if gt == ot:
            same += 1
            per[gt][1] += 1
    return {'gold_blocks': len(gold_blocks), 'out_blocks': len(out_blocks), 'pairs': len(match), 'same_type': same,
            'per_type': per, 'confusion': dict(sorted(conf.items()))}


def score_page(job):
    """job: dict(name, ref, md, blocks, boxes_ok, layout_out, fixtures_ok)"""
    ref = job['ref']
    md_r, md_p, info = output_streams(job['md'], job['blocks'], job['boxes_ok'], ref['excluded'])
    rec = {'image': ref['image'], 'language': ref['language'], 'data_source': ref['data_source'], 'output': info}
    rec['text'] = text_counts(ref, md_r, md_p)
    rec['tables'] = table_counts(ref['image'], job['md'], job.get('fixtures')) if job.get('fixtures') else None
    if job.get('layout_out') is not None and job['boxes_ok']:
        rec['layout'] = layout_counts(ref['blocks'], job['layout_out'])
    else:
        rec['layout'] = None
    return rec


_REF = {}


def _worker_init(ref_dir):
    pages, fx = R.load_reference(ref_dir)
    _REF['pages'], _REF['fx'] = pages, fx


def _run_one(spec):
    """spec: (kind, name, arg). Builds the job in the worker (keeps the main process light)."""
    kind, name, arg = spec
    ref = _REF['pages'][name]
    fixtures = _REF['fx'].get(name)
    if kind == 'view':
        md, blocks, boxes_ok = engine_page(arg, name)
        lay = [{'type': ETYPES[b['type']], 'box': b['bbox']['sdk'], 'label': b['type']} for b in blocks]
        # B-nochart keeps the chart block for layout: the view removes its text, not the region
        if arg == 'B-nochart':
            _, allb, _ = engine_page('B', name)
            lay = [{'type': ETYPES[b['type']], 'box': b['bbox']['sdk'], 'label': b['type']} for b in allb]
        job = dict(ref=ref, md=md, blocks=blocks, boxes_ok=boxes_ok, layout_out=lay, fixtures=fixtures)
    else:  # calibration prediction: arg = dict(md=..., layout=...)
        job = dict(ref=ref, md=arg['md'], blocks=[], boxes_ok=True, layout_out=arg.get('layout'), fixtures=fixtures)
    return name, score_page(job)


# ---------------------------------------------------------------- pooling

def pool(recs, tables_blocked):
    S = collections.Counter()
    per = {t: [0, 0] for t in TYPES}
    n = collections.Counter()
    for r in recs:
        n['pages'] += 1
        t = r['text']
        for k in ('ref_numbers', 'matched_numbers', 'ref_chars', 'text_cost', 'out_numbers_p', 'matched_numbers_p',
                  'out_words_p', 'matched_out_words_p', 'ref_words'):
            S[k] += t[k]
        o = r['output']
        for k in ('excluded_blocks', 'excluded_blocks_with_text', 'excluded_blocks_not_found', 'formula_blocks_removed',
                  'formula_blocks_not_found', 'display_markup_chars'):
            S['out_' + k] += o.get(k, 0)
        if r['tables']:
            for k in ('fixtures', 'gold_certain', 'correct', 'merged', 'contradictions', 'tables_with_contradiction'):
                S['tab_' + k] += r['tables'][k]
        if r['layout']:
            n['layout_pages'] += 1
            for k in ('gold_blocks', 'pairs', 'same_type'):
                S['lay_' + k] += r['layout'][k]
            for ty, (a, b) in r['layout']['per_type'].items():
                per[ty][0] += a; per[ty][1] += b
    v = {}
    v['TR'] = 100 * (1 - S['text_cost'] / S['ref_chars']) if S['ref_chars'] else None
    v['NR'] = 100 * S['matched_numbers'] / S['ref_numbers'] if S['ref_numbers'] else None
    v['NP'] = 100 * S['matched_numbers_p'] / S['out_numbers_p'] if S['out_numbers_p'] else None
    v['TP'] = 100 * S['matched_out_words_p'] / S['out_words_p'] if S['out_words_p'] else None
    if tables_blocked:
        v['table_accuracy'] = v['contradictions_per_1000'] = 'blocked'
    else:
        v['table_accuracy'] = 100 * S['tab_correct'] / S['tab_gold_certain'] if S['tab_gold_certain'] else None
        v['contradictions_per_1000'] = 1000 * S['tab_contradictions'] / S['tab_gold_certain'] if S['tab_gold_certain'] else None
    v['layout_type_agreement'] = 100 * S['lay_same_type'] / S['lay_pairs'] if S['lay_pairs'] else None
    v['layout_recall_by_type'] = {t: (100 * b / a if a else None) for t, (a, b) in per.items()}
    v['layout_gold_by_type'] = {t: a for t, (a, b) in per.items()}
    return {'values': v, 'counts': dict(sorted(S.items())), 'pages': n['pages'], 'layout_pages': n['layout_pages']}


def r4(x):
    if isinstance(x, float):
        return round(x, 4)
    if isinstance(x, dict):
        return {k: r4(v) for k, v in x.items()}
    return x


# ---------------------------------------------------------------- runs

def ref_dir():
    h, _ = R.config_hash()
    d = TMP / 'reference' / h
    if not (d / 'reference-summary.json').exists():
        sys.exit(f'reference {h} missing: run the reference subcommand first')
    return h, d


def tables_blocked(rd):
    s = json.load(open(rd / 'reference-summary.json', encoding='utf-8'))
    return s['convertible_share'] < TABLE_MIN_SHARE, s


def run_specs(specs, rd, jobs):
    out = {}
    with ProcessPoolExecutor(max_workers=jobs, initializer=_worker_init, initargs=(str(rd),)) as ex:
        for name, rec in ex.map(_run_one, specs, chunksize=8):
            out[name] = rec
    return dict(sorted(out.items()))


def write_json(p, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes((json.dumps(obj, ensure_ascii=False, indent=1, sort_keys=True) + '\n').encode('utf-8'))


def summarize(views_recs, blocked, h):
    s = {'scorer': R.VERSION, 'config_hash': h, 'info_loss_config': IHASH, 'table_config': THASH,
         'dataset': R.DATASET, 'tables_blocked': blocked, 'views': {}}
    for view, recs in views_recs.items():
        s['views'][view] = {}
        for g, f in GROUPS.items():
            s['views'][view][g] = r4(pool([r for r in recs.values() if f(r)], blocked))
    return s


def cmd_score(a):
    h, rd = ref_dir()
    blocked, _ = tables_blocked(rd)
    names = sorted(json.load(open(f, encoding='utf-8'))['image'] for f in (rd / 'pages').glob('*.json'))
    out = TMP / 'scores' / h
    views = a.views.split(',')
    allv = {}
    t0 = time.time()
    for v in views:
        t1 = time.time()
        recs = run_specs([('view', n, v) for n in names], rd, a.jobs)
        if blocked:
            for r in recs.values():
                r['tables'] = None  # stop rule: table measures blocked, not scored on the engine
        for n, r in recs.items():
            write_json(out / 'runs' / v / f'{n}.json', r)
        allv[v] = recs
        print(f'{v}: {len(recs)} pages, {time.time() - t1:.0f} s', flush=True)
    s = summarize(allv, blocked, h)
    tag = a.tag or 'summary'
    write_json(out / f'{tag}.json', s)
    (out / f'{tag}.md').write_bytes(render_md(s).encode('utf-8'))
    write_json(out / f'{tag}-runinfo.json', {'seconds': round(time.time() - t0, 1), 'jobs': a.jobs, 'views': views})
    print(render_md(s))


def fmt(x, nd=2):
    return '—' if x is None else (x if isinstance(x, str) else f'{x:.{nd}f}')


def render_md(s, ci=None):
    L = [f"# odb-ours scores ({s['scorer']}, config {s['config_hash']}; info-loss {s['info_loss_config']}, "
         f"tables {s['table_config']})", '',
         'Pooled over pages (sums of page counts). Tables: ' + ('**blocked** (fewer than 50% of gold tables convert)'
                                                                if s['tables_blocked'] else 'scored on convertible tables'), '']
    for view, gs in s['views'].items():
        L += [f'## {view}', '', '| Group | Pages | TR | NR | NP | TP (diag.) | Table acc. | Contra./1000 | Layout type agr. | Layout pages |',
              '|---|---|---|---|---|---|---|---|---|---|']
        for g, p in gs.items():
            v = p['values']
            row = [g, str(p['pages'])]
            for k in ('TR', 'NR', 'NP', 'TP', 'table_accuracy', 'contradictions_per_1000', 'layout_type_agreement'):
                cell = fmt(v[k])
                if ci and g in ci.get('runs', {}).get(view, {}) and k in ci['runs'][view][g]:
                    lo, hi = ci['runs'][view][g][k]['ci_page']
                    cell += f' ({lo:.2f}–{hi:.2f})'
                row.append(cell)
            row.append(str(p['layout_pages']))
            L.append('| ' + ' | '.join(row) + ' |')
        full = gs['full']['values']
        L += ['', 'Layout gold-block recall by type (full set): ' + ', '.join(
            f"{t} {fmt(full['layout_recall_by_type'][t], 1)} (n={full['layout_gold_by_type'][t]})" for t in TYPES), '']
    if ci and ci.get('pairs'):
        L += ['## Paired differences (page bootstrap)', '', '| Pair | Group | Measure | Difference | 95% CI | Decides |',
              '|---|---|---|---|---|---|']
        for pk, gs in ci['pairs'].items():
            for g, ms in gs.items():
                for m, e in ms.items():
                    lo, hi = e['ci_page']
                    L.append(f"| {pk} | {g} | {m} | {e['diff']:+.3f} | {lo:+.3f} – {hi:+.3f} | {'yes' if e['decides_page'] else 'no (tie)'} |")
        L.append('')
    return '\n'.join(L) + '\n'


# ---------------------------------------------------------------- calibration

def gold_pages():
    gold = json.load(open(R.GOLD, encoding='utf-8'))
    return {os.path.basename(s['page_info']['image_path']): s for s in gold}


def md_folder(folder, names):
    out = {}
    for n in names:
        p = Path(folder) / (n[:-4] + '.md')
        out[n] = p.read_text(encoding='utf-8') if p.exists() else ''
    return out


ROLES = R.load_maps()[0]


def render_nofurniture(sample):
    """the gold as prediction with every reference, table and formula role and no furniture (gold-read follows the
    native eval's read list, which leaves out equation_explanation, a reference role here)"""
    parts = []
    for b in g2m.page_blocks(sample):
        role = ROLES[b['category_type']]
        if role == 'table':
            s = b.get('html') or ''
        elif role == 'formula':
            s = b.get('latex') or ''
        elif role == 'reference':
            s = b.get('text') or ''
        else:
            continue
        if s.strip():
            parts.append(s)
    return '\n\n'.join(parts) + '\n'


NUM_IN_MD = re.compile(r'<[^>]*>|\$\$.*?\$\$|\\\[.*?\\\]|(?<![\w.])\d+(?:[.,]\d+)*(?![\w])', re.S)


def damage_digits(md, every=10):
    """every 10th number (outside tags and display math) gets its last digit changed by one"""
    k = [0]

    def f(m):
        s = m.group(0)
        if not s[:1].isdigit():
            return s
        k[0] += 1
        if k[0] % every:
            return s
        return s[:-1] + str((int(s[-1]) + 1) % 10)
    return NUM_IN_MD.sub(f, md), k[0]


WORD_IN_MD = re.compile(r'<table\b.*?</table\s*>|<[^>]*>|\$\$.*?\$\$|\\\[.*?\\\]|\$[^$\n]*\$|(?<![^\W\d_])[^\W\d_]+(?![^\W\d_])', re.S)


def damage_words(md, name, rate=0.05, seed=20261116):
    """characters changed in 5% of words: one letter of every chosen letter word (outside tags and math) is
    replaced with another letter of the same class; CJK characters count as one-character words; tables are left
    untouched (as in the preparation's chars5 damage), so the table measures do not move"""
    rng = random.Random(int(hashlib.sha256(f'{seed}:{name}'.encode()).hexdigest()[:16], 16))
    st = collections.Counter()

    def f(m):
        s = m.group(0)
        if not s[:1].isalpha():
            return s
        parts = re.findall(r'[一-鿿]|[^一-鿿]+', s)
        out = []
        for p in parts:
            st['words'] += 1
            if rng.random() >= rate:
                out.append(p); continue
            st['changed'] += 1
            i = rng.randrange(len(p))
            ch = p[i]
            if '一' <= ch <= '鿿':
                c = chr(0x4e00 + (ord(ch) - 0x4e00 + 1 + rng.randrange(1000)) % 0x5200)
            else:
                pool = 'abcdefghijklmnopqrstuvwxyz'
                c = rng.choice([x for x in pool if x != ch.lower()])
            out.append(p[:i] + c + p[i + 1:])
        return ''.join(out)
    return WORD_IN_MD.sub(f, md), st


def gold_layout(ref, retype_every=None):
    out = []
    for k, b in enumerate(ref['blocks']):
        t = b['type']
        if retype_every and (k + 1) % retype_every == 0:
            t = 'text'
        out.append({'type': t, 'box': b['box'], 'label': b['cat']})
    return out


def cmd_calib(a):
    h, rd = ref_dir()
    blocked, rs = tables_blocked(rd)
    pages, _ = R.load_reference(rd)
    names = sorted(pages)
    gp = gold_pages()
    gold_read = md_folder(PREP_PREDS / 'gold-read', names)
    preds = {}
    stats = {}
    preds['gold-read'] = {n: dict(md=gold_read[n], layout=gold_layout(pages[n])) for n in names}
    preds['gold-read-nofurniture'] = {n: dict(md=render_nofurniture(gp[n]), layout=gold_layout(pages[n])) for n in names}
    for f in ('dmg-no-tables', 'dmg-shuffle', 'dmg-chars5'):
        m = md_folder(PREP_PREDS / f, names)
        preds[f] = {n: dict(md=m[n], layout=gold_layout(pages[n])) for n in names}
    st = collections.Counter()
    d = {}
    for n in names:
        md, k = damage_digits(gold_read[n]); st['numbers_seen'] += k; st['changed'] += k // 10
        d[n] = dict(md=md, layout=gold_layout(pages[n]))
    preds['dmg-digits10'] = d; stats['dmg-digits10'] = dict(st)
    st = collections.Counter()
    d = {}
    for n in names:
        md, s1 = damage_words(gold_read[n], n); st.update(s1)
        d[n] = dict(md=md, layout=gold_layout(pages[n]))
    preds['dmg-words5'] = d; stats['dmg-words5'] = dict(st)
    preds['dmg-retype5'] = {n: dict(md=gold_read[n], layout=gold_layout(pages[n], 5)) for n in names}
    out = TMP / 'calib' / h
    res = {}
    for k, p in preds.items():
        t1 = time.time()
        recs = run_specs([('pred', n, p[n]) for n in names], rd, a.jobs)
        for n, r in recs.items():
            write_json(out / 'runs' / k / f'{n}.json', r)
        res[k] = recs
        print(f'{k}: {time.time() - t1:.0f} s', flush=True)
    # calibration scores tables on gold-derived predictions even when the engine table measures are blocked: it
    # tests the conversion and the scorer path, not an engine
    s = summarize(res, False, h)
    s['damage_stats'] = stats
    s['tables_blocked_for_engine'] = blocked
    write_json(out / 'calib-summary.json', s)
    (out / 'calib-summary.md').write_bytes(render_md(s).encode('utf-8'))
    print(render_md(s))


# ---------------------------------------------------------------- intervals (OD8)

CI_MEASURES = {
    'TR': (lambda S: 100 * (1 - S['text_cost'] / S['ref_chars']), ('text_cost', 'ref_chars')),
    'NR': (lambda S: 100 * S['matched_numbers'] / S['ref_numbers'], ('matched_numbers', 'ref_numbers')),
    'NP': (lambda S: 100 * S['matched_numbers_p'] / S['out_numbers_p'], ('matched_numbers_p', 'out_numbers_p')),
    'TP': (lambda S: 100 * S['matched_out_words_p'] / S['out_words_p'], ('matched_out_words_p', 'out_words_p')),
    'layout_type_agreement': (lambda S: 100 * S['lay_same_type'] / S['lay_pairs'], ('lay_same_type', 'lay_pairs')),
}


def page_vectors(recs, names):
    import numpy as np
    V = {}
    keys = {k for _, ks in CI_MEASURES.values() for k in ks}
    for k in keys:
        V[k] = np.zeros(len(names))
    for i, n in enumerate(names):
        r = recs[n]
        for k in ('text_cost', 'ref_chars', 'matched_numbers', 'ref_numbers', 'matched_numbers_p', 'out_numbers_p',
                  'matched_out_words_p', 'out_words_p'):
            V[k][i] = r['text'][k]
        if r['layout']:
            V['lay_same_type'][i] = r['layout']['same_type']
            V['lay_pairs'][i] = r['layout']['pairs']
    return V


def cmd_ci(a):
    import numpy as np
    import odb_ci
    h, rd = ref_dir()
    out = TMP / 'scores' / h
    names = sorted(json.load(open(f, encoding='utf-8'))['image'] for f in (rd / 'pages').glob('*.json'))
    views = a.views.split(',')
    recs = {v: {n: json.load(open(out / 'runs' / v / f'{n}.json', encoding='utf-8')) for n in names} for v in views}
    gmask = {g: np.array([1.0 if f(recs[views[0]][n]) else 0.0 for n in names]) for g, f in GROUPS.items()}
    vec = {v: page_vectors(recs[v], names) for v in views}
    rng = np.random.default_rng(a.seed)
    groups = sorted({odb_ci.group_of(n) for n in names})
    gidx = np.array([groups.index(odb_ci.group_of(n)) for n in names])
    res = {'n_draws': a.n, 'seed': a.seed, 'pages': len(names), 'name_groups': len(groups), 'runs': {}, 'pairs': {}}
    pairs = [p.split(',') for p in a.pairs.split(';') if p]
    for unit in ('page', 'group'):
        counts = np.zeros((a.n, len(names)))
        if unit == 'page':
            draws = rng.integers(0, len(names), size=(a.n, len(names)))
            for i in range(a.n):
                counts[i] = np.bincount(draws[i], minlength=len(names))
        else:
            gd = rng.integers(0, len(groups), size=(a.n, len(groups)))
            for i in range(a.n):
                counts[i] = np.bincount(gd[i], minlength=len(groups))[gidx]
        per = {}
        for v in views:
            for g, m in gmask.items():
                w = counts * m
                S = {k: w @ x for k, x in vec[v].items()}
                per[(v, g)] = {}
                for mname, (fn, ks) in CI_MEASURES.items():
                    with np.errstate(invalid='ignore', divide='ignore'):
                        per[(v, g)][mname] = fn(S)
                for mname, x in per[(v, g)].items():
                    lo, hi = np.nanpercentile(x, [2.5, 97.5])
                    full = {k: float((vec[v][k] * m).sum()) for k in vec[v]}
                    val = CI_MEASURES[mname][0](full) if all(full[k] for k in CI_MEASURES[mname][1][1:]) else None
                    e = res['runs'].setdefault(v, {}).setdefault(g, {}).setdefault(mname, {'value': val})
                    e[f'ci_{unit}'] = [round(float(lo), 4), round(float(hi), 4)]
        for x, y in pairs:
            for g in gmask:
                for mname in CI_MEASURES:
                    d = per[(x, g)][mname] - per[(y, g)][mname]
                    lo, hi = np.nanpercentile(d, [2.5, 97.5])
                    vx, vy = res['runs'][x][g][mname]['value'], res['runs'][y][g][mname]['value']
                    e = res['pairs'].setdefault(f'{x} - {y}', {}).setdefault(g, {}).setdefault(
                        mname, {'diff': None if vx is None or vy is None else round(vx - vy, 4)})
                    e[f'ci_{unit}'] = [round(float(lo), 4), round(float(hi), 4)]
                    e[f'decides_{unit}'] = bool(lo > 0 or hi < 0)
    write_json(out / 'ci.json', res)
    s = json.load(open(out / 'summary.json', encoding='utf-8'))
    (out / 'summary.md').write_bytes(render_md(s, res).encode('utf-8'))
    print(render_md(s, res))


# ---------------------------------------------------------------- selftest

def cmd_selftest(a):
    ok = True

    def check(c, msg):
        nonlocal ok
        print(('PASS ' if c else 'FAIL ') + msg)
        ok = ok and c
    # 1. numbers: a page with a known number list
    ref = {'image': 't.png', 'language': 'english', 'data_source': 'x', 'body': ['Sales were 1,234 and 56.7% in 2023.'],
           'excluded': [{'i': 9, 'cat': 'figure', 'box': [0, 0, 100, 100]}], 'blocks': []}
    t = text_counts(ref, 'Sales were 1234 and 56.7 in 2023. Page 4', 'Sales were 1234 and 56.7 in 2023. Page 4')
    check(t['ref_numbers'] == 3 and t['matched_numbers'] == 3, 'numbers: 3 reference numbers, all matched (format free)')
    check(t['out_numbers_p'] == 4 and t['matched_numbers_p'] == 3, 'numbers: furniture "4" stays in the output (OD1)')
    blocks = [{'id': 'a', 'type': 'text', 'markdown': 'Sales were 1234 and 56.7 in 2023.', 'bbox': {'sdk': [200, 200, 400, 300]}},
              {'id': 'b', 'type': 'text', 'markdown': 'Axis 10 20 30', 'bbox': {'sdk': [10, 10, 60, 60]}},
              {'id': 'c', 'type': 'display_formula', 'markdown': '$$x = 99$$', 'bbox': {'sdk': [200, 400, 300, 450]}}]
    md = '\n\n'.join(b['markdown'] for b in blocks)
    md_r, md_p, info = output_streams(md, blocks, True, ref['excluded'])
    check('99' not in md_r and info['formula_blocks_removed'] == 1, 'OD2: display formula block removed')
    check('Axis' in md_r and 'Axis' not in md_p and info['excluded_blocks'] == 1, 'OD3: block inside a figure leaves precision only')
    t = text_counts(ref, md_r, md_p)
    check(t['out_numbers_p'] == 3 and t['matched_numbers_p'] == 3 and t['out_numbers_r'] == 6, 'OD3 counts')
    _, md_p2, info2 = output_streams(md, blocks, False, ref['excluded'])
    check('Axis' in md_p2 and info2['excluded_blocks'] == 0, 'OD3 off when boxes are not in image space')
    # 2. table with known tuples
    h = ('<table><tr><td></td><td colspan="2">Revenue</td></tr><tr><td></td><td>Actual</td><td>Forecast</td></tr>'
         '<tr><td>World</td><td>9</td><td>9</td></tr><tr><td>Asia</td><td></td><td></td></tr><tr><td>China</td><td>1.5</td><td>2.0</td></tr>'
         '<tr><td>Japan</td><td>3</td><td>4</td></tr></table>')
    tup, reason = R.convert_table(h)
    want = [{'row': ['World'], 'col': ['Revenue', 'Actual'], 'value': '9'},
            {'row': ['World'], 'col': ['Revenue', 'Forecast'], 'value': '9'},
            {'row': ['Asia', 'China'], 'col': ['Revenue', 'Actual'], 'value': '1.5'},
            {'row': ['Asia', 'China'], 'col': ['Revenue', 'Forecast'], 'value': '2.0'},
            {'row': ['Asia', 'Japan'], 'col': ['Revenue', 'Actual'], 'value': '3'},
            {'row': ['Asia', 'Japan'], 'col': ['Revenue', 'Forecast'], 'value': '4'}]
    check(reason is None and tup == want, f'OD5: tuples {tup}')
    check(R.convert_table('<table><tr><td>a</td><td>1</td></tr></table>')[1] == 'no header row', 'OD5: no header row')
    check(R.convert_table('<table><tr><td>a</td><td>b</td></tr><tr><td>c</td><td>d</td></tr></table>')[1]
          == 'no value cell with a number', 'OD5: no number')
    check(R.convert_table('<table><tr><td>x</td><td>v</td><td>v</td></tr><tr><td>r</td><td>1</td><td>2</td></tr></table>')[1]
          == 'two columns with values have the same label path', 'OD5: same label path')
    fx = ts.prepare_fixture({'fixture_id': 't-t1', 'anchor_id': 't', 'pages': [1], 'status': 'gold', 'tags': [], 'tuples': tup})
    tc = table_counts('t', h, [fx])
    check(tc['correct'] == 6 and tc['contradictions'] == 0, f'tables: gold html scores 6/6 ({tc["correct"]})')
    tc = table_counts('t', h.replace('>3<', '>8<'), [fx])
    check(tc['correct'] == 5 and tc['contradictions'] == 1, 'tables: one changed value = one contradiction')
    # 3. layout with known boxes
    gb = [{'type': 'text', 'box': [0, 0, 100, 100]}, {'type': 'heading', 'box': [0, 200, 100, 220]},
          {'type': 'table', 'box': [0, 300, 100, 400]}]
    ob = [{'type': 'text', 'box': [0, 0, 100, 90]}, {'type': 'text', 'box': [0, 200, 100, 221]},
          {'type': 'table', 'box': [500, 500, 600, 600]}]
    lc = layout_counts(gb, ob)
    check(lc['pairs'] == 2 and lc['same_type'] == 1 and lc['per_type']['table'] == [1, 0], f'layout: {lc}')
    check(layout_counts(gb, gb)['same_type'] == 3, 'layout: gold against itself')
    print('selftest', 'PASS' if ok else 'FAIL')
    sys.exit(0 if ok else 1)


def cmd_reference(a):
    out, s = R.build(TMP / 'reference')
    s = {k: v for k, v in s.items() if k != 'config'}
    print(out)
    print(json.dumps(s, ensure_ascii=False, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['reference', 'selftest', 'calib', 'score', 'ci'])
    ap.add_argument('--jobs', type=int, default=6)
    ap.add_argument('--views', default='A,B,B-nochart')
    ap.add_argument('--tag', default=None)
    ap.add_argument('--n', type=int, default=10000)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--pairs', default='A,B;B,B-nochart')
    a = ap.parse_args()
    {'reference': cmd_reference, 'selftest': cmd_selftest, 'calib': cmd_calib, 'score': cmd_score, 'ci': cmd_ci}[a.cmd](a)


if __name__ == '__main__':
    main()
