"""Judge pass for pages whose text-layer signals disagree (doc/scoring/info-loss-scoring.md §0, suspect rule "ocr_judge").

The font/Unicode signals and the two-engine OCR disagreement flag sometimes fire on different pages. A page
where exactly one fires is decided by a vision-capable sub-agent: it looks at the rendered page and says, for a
sample of the text layer's numbers and lines, whether each appears in the image as written. Pages where both
fire are unreliable without a judge; pages where neither fires are reliable, and a seeded sample of them is
judged only to estimate how many bad pages both signals miss.

This script never calls a model. It prepares tasks, prints the brief a sub-agent needs for one batch, and
validates the verdicts sub-agents write back. Which agent judged is deliberately not recorded.

usage:
  python eval/code/info_loss_judge.py prepare          # select pages, render images, write tasks and batches
  python eval/code/info_loss_judge.py brief <batch>    # print the instructions for one batch (e.g. b01)
  python eval/code/info_loss_judge.py status           # which batches have all their verdicts
  python eval/code/info_loss_judge.py collect          # validate verdicts, write decisions.json
  python eval/code/info_loss_judge.py backfill         # one-off: add task_sha to tasks and verdicts made before it existed
  python eval/code/info_loss_judge.py selftest         # incremental prepare and task_sha checks on a toy folder
"""
import argparse, collections, hashlib, json, math, os, random, re, shutil, sys, tempfile, unicodedata

import pymupdf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import info_loss_score as S  # noqa: E402
import info_loss_ocr  # noqa: E402

NUM_LABELS = ('match', 'different', 'absent', 'illegible')
LINE_LABELS = ('match', 'garbled', 'absent', 'illegible')

PROMPT = """You are checking whether a PDF's embedded text layer matches what is printed on the page.

For each task file listed below:
1. Read the task JSON. It names a page image (`image`), the page's language, and two lists taken from the
   text layer: `numbers` (each with the number as the text layer has it, plus surrounding context, the number
   marked with [[ ]]) and `lines` (text-layer lines).
2. Read the page image and find each item on the page.
3. Label every number:
   - "match": the image shows this number in that place with the same digits, decimal and thousands marks
     and sign. Differences in spacing, a different dash character or a superscript rendering still count as match.
   - "different": the image shows something else in that place (other digits, a missing or extra minus, a
     symbol such as ± or × that the text layer turned into a digit, digits split or merged). Put what the
     image shows in "seen".
   - "absent": nothing corresponding appears anywhere on the page.
   - "illegible": the image is too small or blurry to tell. Use this only when you genuinely cannot read it.
4. Label every line: "match" (the words and symbols read the same, ignoring spacing, line breaks and
   hyphenation), "garbled" (wrong characters, e.g. Greek letters or math symbols turned into Latin letters
   or junk, words run together or out of order), "absent", or "illegible". For "garbled", put the image's
   reading in "seen".
5. Write one verdict file per task, at the task's `verdict_path`, exactly in this shape:
   {"task": "<task id>", "numbers": {"n1": {"label": "match", "seen": ""}, ...},
    "lines": {"l1": {"label": "garbled", "seen": "α = 0.5"}, ...}, "note": "<one short sentence, optional>"}
   Every number id and line id from the task must appear once. Do not skip items.

Judge only what is printed. Do not guess what the author meant, and do not correct the image. Do not
open any other files and do not edit anything except the verdict files."""

# kept out of PROMPT: PROMPT is part of judge_config, so changing it would move the judge to a new folder
SHA_NOTE = """Each task JSON also has a `task_sha`. Copy it unchanged into its verdict as "task_sha": "<value>", next to
"task". A verdict without the task's exact task_sha is rejected."""

# Audit extension (owner, 2026-11-02): audit pages beyond cfg['judge']['audit_sample'], drawn with their own seed from the
# pages with neither signal that have no task yet. Kept out of cfg['judge'] (hashed: would orphan every verdict) and out
# of info_loss_config.json (the whole file is in the scorer's config hash); recorded in batches.json instead.
AUDIT_EXTENSION = {'size': 100, 'seed': 20261102}


def judge_config(cfg):
    """everything that determines which pages are judged and what the judge sees (its hash names the folder)"""
    # a verdict is about the page (is its text layer readable?), so a later normalizer or tokenizer keeps the verdicts
    # made under the versions pinned in judge_reference_versions (1.3.0)
    pinned = cfg.get('judge_reference_versions') or {}
    return {'judge': cfg['judge'], 'prompt': PROMPT, 'reference': {k: pinned.get(k, cfg[k]) for k in (
        'reference_extractor', 'furniture', 'suspect_text_layer', 'image_dominant_share', 'normalizer_version', 'tokenizer_version')},
        'ocr': {'rule': {k: cfg['ocr'][k] for k in ('suspect_min_ref_numbers', 'suspect_missing_share')},
                'engines': {e: info_loss_ocr.ocr_hash(cfg, e) for e in cfg['ocr']['engines']}}}


def judge_hash(cfg):
    return hashlib.sha256(S.canon_json(judge_config(cfg)).encode()).hexdigest()[:8]


def judge_dir(cfg):
    return os.path.join(S.OUT, 'judge', judge_hash(cfg))


def sources():
    """anchor -> (pdf, sha256), the same source selection the scorer uses"""
    out = {}
    for t in S.TOOLS:
        for a, (rd, man) in S.select_runs(t).items():
            if a not in out:
                s = man['source']
                out[a] = (os.path.join(S.COLLECTION, s['collection_relative_path']), s.get('sha256') or s.get('input_hash'))
    return dict(sorted(out.items(), key=lambda kv: int(kv[0][1:])))


def ref_items(pg, conv):
    """the page's reference numbers (furniture removed) with their text and context, and its non-furniture lines"""
    norm = S.normalize(pg['text'])
    fn = collections.Counter(k for f in pg['furniture'] for k in S.tokenize(S.normalize(f), conv)[0])
    keys = S.tokenize(norm, conv)[0]
    nums = []
    for k, m in zip(keys, S.NUM_RE.finditer(norm)):  # tokenize emits one key per NUM_RE match, in order
        if fn[k] > 0:
            fn[k] -= 1
            continue
        a, b = m.start(), m.end()
        if k[1] < 0 and a and norm[a - 1] == '-':
            a -= 1
        nums.append({'text': norm[a:b], 'context': norm[max(0, a - 40):a] + '[[' + norm[a:b] + ']]' + norm[b:b + 40]})
    furn = {f.strip() for f in pg['furniture']}
    lines = [l.strip() for l in pg['text'].splitlines() if len(l.strip()) >= 3 and l.strip() not in furn
             and any(unicodedata.category(c).startswith('L') for c in l)]
    return nums, lines


def odd(line):
    return any(0xE000 <= ord(c) <= 0xF8FF or c == '�' or unicodedata.category(c) == 'Cc' for c in line)


def task_sha(task):
    """fingerprint of what the judge labelled: a verdict addresses items by position (n1, l1), so it is only valid
    for the exact numbers and lines it was made against"""
    return hashlib.sha256(S.canon_json({'numbers': task['numbers'], 'lines': task['lines']}).encode()).hexdigest()


def candidates(cfg, decl):
    """every page with reference items, as (anchor, sha, pdf, page, decimal convention, language, signal, numbers, lines)"""
    out = []
    for a, (pdf, sha) in sources().items():
        ref = S.build_reference(pdf, sha, cfg)
        conv = decl[a]['decimal']
        ocrp = S.ocr_pages(ref, conv, cfg, S.load_ocr(sha, cfg))
        for pg in ref['pages']:
            nums, lines = ref_items(pg, conv)
            if not nums and not lines:
                continue  # reference-empty: nothing to judge
            font, ocr = bool(pg['suspect_flags']), ocrp[pg['page']]['disagree']
            signal = 'both' if font and ocr else 'font_only' if font else 'ocr_only' if ocr else 'neither'
            out.append((a, sha, pdf, pg, conv, decl[a]['language'], signal, nums, lines))
    return out


def make_task(jd, jc, kind, cand):
    a, sha, pdf, pg, conv, lang, signal, nums, lines = cand
    n = pg['page']
    tid = f'{a}-p{n}'
    prng = random.Random(f'{jc["seed"]}:{tid}')
    total = len(nums)
    if len(nums) > jc['max_numbers']:
        nums = [nums[i] for i in sorted(prng.sample(range(len(nums)), jc['max_numbers']))]
    flagged = [l for l in lines if odd(l)]
    rest = [l for l in lines if not odd(l)]
    pick = flagged[:jc['max_lines']]
    if len(pick) < jc['max_lines'] and rest:
        pick += [rest[i] for i in sorted(prng.sample(range(len(rest)), min(len(rest), jc['max_lines'] - len(pick))))]
    strata = {'flagged': len(flagged), 'rest': len(rest)}  # lines with odd characters are oversampled; collect reweights
    task = {'schema': 'info-loss-judge-task/v1', 'task': tid, 'kind': kind, 'signal': signal, 'anchor_id': a,
            'source_sha256': sha, 'page': n, 'language': lang, 'decimal_convention': conv,
            'font_flags': pg['suspect_flags'], 'image': os.path.join(jd, 'images', f'{tid}.png').replace('\\', '/'),
            'verdict_path': os.path.join(jd, 'verdicts', f'{tid}.json').replace('\\', '/'),
            'numbers_total': total, 'lines_total': len(lines), 'line_strata_total': strata,
            'numbers': [{'id': f'n{i + 1}', **x} for i, x in enumerate(nums)],
            'lines': [{'id': f'l{i + 1}', 'text': l[:200], 'stratum': 'flagged' if odd(l) else 'rest'}
                      for i, l in enumerate(pick)]}
    return {'schema': task['schema'], 'task': tid, 'task_sha': task_sha(task), **task}


def render(jc, pdf, n, img):
    if not os.path.exists(img):
        with pymupdf.open(pdf) as doc:
            p = doc[n - 1]
            zoom = jc['render']['max_side_px'] / max(p.rect.width, p.rect.height)
            p.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), colorspace=pymupdf.csRGB, alpha=False).save(img)


def plan(jd, cfg, cands, extension):
    """incremental: an existing task file is never rewritten and existing batches keep their ids and order; pages
    without a task get new tasks, appended as new batches. Returns counts for the report."""
    jc = cfg['judge']
    for sub in ('tasks', 'images', 'verdicts'):
        os.makedirs(os.path.join(jd, sub), exist_ok=True)
    bp = os.path.join(jd, 'batches.json')
    old = json.load(open(bp, encoding='utf-8')) if os.path.exists(bp) else None
    batches = dict(old['batches']) if old else {}
    have = {t: json.load(open(os.path.join(jd, 'tasks', f'{t}.json'), encoding='utf-8')) for ids in batches.values() for t in ids}
    key = lambda c: (int(c[0][1:]), c[3]['page'])  # noqa: E731
    tid_of = lambda c: f'{c[0]}-p{c[3]["page"]}'  # noqa: E731
    cands = sorted(cands, key=key)
    changed, new = [], []  # changed: pages whose current reference items differ from the stored task (reported, never remapped)
    for c in cands:
        if tid_of(c) in have:
            if make_task(jd, jc, have[tid_of(c)]['kind'], c)['task_sha'] != task_sha(have[tid_of(c)]):
                changed.append(tid_of(c))
        elif c[6] in ('font_only', 'ocr_only'):
            new.append(('disputed', None, c))
        elif c[6] == 'both':
            new.append(('confirm', None, c))  # judged for the record; the scorer still excludes both-signal pages
    neither = [c for c in cands if c[6] == 'neither' and tid_of(c) not in have]
    if not old:  # first prepare: the base audit, sampled exactly as before the extension existed
        base = random.Random(jc['seed']).sample(neither, min(jc['audit_sample'], len(neither)))
        new += [('audit', 'base', c) for c in sorted(base, key=key)]
        neither = [c for c in neither if tid_of(c) not in {tid_of(b) for b in base}]
    n_audit = sum(t['kind'] == 'audit' for t in have.values()) + sum(k == 'audit' for k, _, _ in new)
    need = jc['audit_sample'] + extension['size'] - n_audit  # a target total, so a re-run adds nothing
    if need > 0 and neither:
        ext = random.Random(extension['seed']).sample(neither, min(need, len(neither)))
        new += [('audit', 'extension', c) for c in sorted(ext, key=key)]
    tids = []
    for kind, aset, c in new:
        task = make_task(jd, jc, kind, c)
        if aset:
            task['audit_set'] = aset
        render(jc, c[2], c[3]['page'], task['image'])
        p = os.path.join(jd, 'tasks', f'{task["task"]}.json')
        if not os.path.exists(p):  # a stray task file outside batches.json is left alone too
            json.dump(task, open(p, 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
        tids.append(task['task'])
    size, start = jc['batch_size'], max((int(b[1:]) for b in batches), default=0)
    added = {f'b{start + i // size + 1:02d}': tids[i:i + size] for i in range(0, len(tids), size)}
    if added or not old:
        batches.update(added)
        json.dump({'judge_hash': judge_hash(cfg), 'judge_config': judge_config(cfg), 'audit_extension': extension,
                   'batches': batches}, open(bp, 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    return {'existing_tasks': len(have), 'changed_items': changed, 'new_tasks': collections.Counter(k for k, _, _ in new),
            'new_batches': sorted(added)}


def prepare():
    cfg, decl, _ = S.load_config()
    jd = judge_dir(cfg)
    cands = candidates(cfg, decl)
    r = plan(jd, cfg, cands, AUDIT_EXTENSION)
    c = collections.Counter(x[6] for x in cands)
    print(f'judge {judge_hash(cfg)}: pages with items: font only {c["font_only"]}, OCR only {c["ocr_only"]}, both {c["both"]}, '
          f'neither {c["neither"]}')
    print(f'{r["existing_tasks"]} existing tasks kept unchanged; {len(r["changed_items"])} of them have different reference '
          f'items now (old task and verdict kept): {r["changed_items"][:20]}')
    print(f'new tasks {dict(r["new_tasks"])} in new batches {r["new_batches"] or "none"} -> {jd}')


def backfill():
    """one-off: add task_sha to tasks judged before it existed, and to their verdicts when the verdict's ids still
    equal its task's ids (tasks were never rewritten after judging, so this records what was judged)"""
    cfg = S.load_config()[0]
    jd = judge_dir(cfg)
    done, skipped = 0, []
    for ids in load_batches(cfg).values():
        for tid in ids:
            tp, vp = os.path.join(jd, 'tasks', f'{tid}.json'), os.path.join(jd, 'verdicts', f'{tid}.json')
            task = json.load(open(tp, encoding='utf-8'))
            if 'task_sha' in task:
                continue
            v = json.load(open(vp, encoding='utf-8')) if os.path.exists(vp) else None
            if v is None or any(set(v.get(f) or {}) != {x['id'] for x in task[f]} for f in ('numbers', 'lines')):
                skipped.append(tid); continue
            h = task_sha(task)
            json.dump({'schema': task['schema'], 'task': tid, 'task_sha': h, **task}, open(tp, 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
            json.dump({'task': v['task'], 'task_sha': h, **v}, open(vp, 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
            done += 1
    print(f'task_sha backfilled into {done} tasks and verdicts; skipped (no verdict or ids differ): {skipped}')


def load_batches(cfg):
    return json.load(open(os.path.join(judge_dir(cfg), 'batches.json'), encoding='utf-8'))['batches']


def brief(batch):
    cfg = S.load_config()[0]
    jd = judge_dir(cfg)
    ids = load_batches(cfg)[batch]
    paths = '\n'.join(os.path.join(jd, 'tasks', f'{t}.json').replace('\\', '/') for t in ids)
    print(f'{PROMPT}\n\n{SHA_NOTE}\n\nTask files ({len(ids)}):\n{paths}\n\nWhen done, reply with one line per task: task id, and counts of each label.')


def validate(task, v):
    """problems with one verdict, or [] if it is well-formed and complete"""
    errs = []
    if v.get('task') != task['task']:
        errs.append(f'task id {v.get("task")!r}')
    if task.get('task_sha') != task_sha(task):
        errs.append('task file changed after its task_sha was taken')
    if not v.get('task_sha') or v.get('task_sha') != task.get('task_sha'):
        errs.append(f'task_sha {v.get("task_sha")!r} is not the task\'s')
    for field, labels in (('numbers', NUM_LABELS), ('lines', LINE_LABELS)):
        want = {x['id'] for x in task[field]}
        got = v.get(field) or {}
        if set(got) != want:
            errs.append(f'{field}: missing {sorted(want - set(got))[:5]} extra {sorted(set(got) - want)[:5]}')
        bad = [k for k, x in got.items() if not isinstance(x, dict) or x.get('label') not in labels]
        if bad:
            errs.append(f'{field}: bad labels on {bad[:5]}')
    return errs


CORRECTIONS = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'info_loss_judge_corrections.json')


def load_corrections():
    return json.load(open(CORRECTIONS, encoding='utf-8')) if os.path.exists(CORRECTIONS) else {'version': None, 'rules': []}


def correct(task, v, corr):
    """the verdict with owner-approved format corrections applied (2026-11-02), and the relabelled item ids;
    the verdict file itself is never edited"""
    squash = lambda s: ' '.join(s.split())
    lines, fixed = dict(v['lines']), []
    text = {x['id']: x['text'] for x in task['lines']}
    for r in corr['rules']:
        if r['id'] != 'leading-bullet-glyph':
            raise ValueError(f'unknown correction rule {r["id"]}')
        for k, x in lines.items():
            seen = squash(x.get('seen') or '')
            if (x['label'] == 'garbled' and seen[:1] in r['bullets'] and len(seen) > 1
                    and squash(text[k])[1:].strip() == seen[1:].strip()):
                lines[k] = {**x, 'label': 'match', 'corrected_by': r['id']}
                fixed.append(k)
    return {**v, 'lines': lines}, fixed


def decide(task, v, jc):
    def share(field, bad_labels):
        labs = [x['label'] for x in v[field].values() if x['label'] != 'illegible']
        return (sum(l in bad_labels for l in labs) / len(labs) if labs else None), len(labs)
    ns, nn = share('numbers', ('different', 'absent'))
    # lines: each stratum's bad share weighted by its size on the page, so oversampled odd-character lines don't dominate
    ls, nl, weight = 0.0, 0, 0
    for st, total in task['line_strata_total'].items():
        labs = [v['lines'][x['id']]['label'] for x in task['lines'] if x['stratum'] == st]
        labs = [l for l in labs if l != 'illegible']
        if labs:
            ls += total * sum(l in ('garbled', 'absent') for l in labs) / len(labs)
            nl += len(labs); weight += total
    ls = ls / weight if weight else None
    t, m = jc['unreliable_share'], jc['min_items']
    unreliable = (nn >= m and ns > t) or (nl >= m and ls > t)
    return {'unreliable': unreliable, 'kind': task['kind'], 'signal': task['signal'],
            **({'audit_set': task.get('audit_set', 'base')} if task['kind'] == 'audit' else {}),
            'number_bad_share': None if ns is None else round(ns, 3), 'numbers_judged': nn,
            'line_bad_share': None if ls is None else round(ls, 3), 'lines_judged': nl}


def cp_upper(k, n, alpha=0.05):
    """one-sided exact (Clopper-Pearson) upper bound on a binomial share: the p at which k or fewer bad pages in n has
    probability alpha"""
    if not n:
        return None
    if k >= n:
        return 1.0
    cdf = lambda p: sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k + 1))  # noqa: E731
    lo, hi = k / n, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if cdf(mid) > alpha else (lo, mid)
    return round(hi, 4)


def collect(quiet=False):
    cfg = S.load_config()[0]
    jc, jd = cfg['judge'], judge_dir(cfg)
    decisions, missing, invalid = {}, [], {}
    corr = load_corrections()
    for b, ids in load_batches(cfg).items():
        for tid in ids:
            task = json.load(open(os.path.join(jd, 'tasks', f'{tid}.json'), encoding='utf-8'))
            vp = os.path.join(jd, 'verdicts', f'{tid}.json')
            if not os.path.exists(vp):
                missing.append(tid); continue
            try:
                v = json.load(open(vp, encoding='utf-8'))
            except ValueError as e:
                invalid[tid] = [f'not JSON: {e}']; continue
            errs = validate(task, v)
            if errs:
                invalid[tid] = errs; continue
            v, fixed = correct(task, v, corr)
            d = {'task': tid, **decide(task, v, jc)}
            if fixed:
                d['corrected_lines'] = fixed
            decisions.setdefault(task['source_sha256'], {})[str(task['page'])] = d
    flat = [d for pages in decisions.values() for d in pages.values()]
    tally = collections.Counter((d['kind'], d['signal'], d['unreliable']) for d in flat)
    aud = collections.Counter((d['audit_set'], d['unreliable']) for d in flat if d['kind'] == 'audit')
    au, ar = tally[('audit', 'neither', True)], tally[('audit', 'neither', False)]
    summary = {'disputed_font_only': {'unreliable': tally[('disputed', 'font_only', True)], 'reliable': tally[('disputed', 'font_only', False)]},
               'disputed_ocr_only': {'unreliable': tally[('disputed', 'ocr_only', True)], 'reliable': tally[('disputed', 'ocr_only', False)]},
               'audit_neither': {'unreliable': au, 'reliable': ar, 'miss_rate_upper_95': cp_upper(au, au + ar),
                                 'by_set': {k: {'unreliable': aud[(k, True)], 'reliable': aud[(k, False)]} for k in sorted({k for k, _ in aud})}},
               'confirm_both': {'unreliable': tally[('confirm', 'both', True)], 'reliable': tally[('confirm', 'both', False)]},
               'corrections': {'version': corr['version'], 'pages': sum('corrected_lines' in d for d in flat),
                               'lines': sum(len(d.get('corrected_lines', ())) for d in flat)},
               'missing': len(missing), 'invalid': len(invalid)}
    json.dump({'schema': 'info-loss-judge-decisions/v1', 'judge_hash': judge_hash(cfg), 'summary': summary,
               'missing': missing, 'invalid': invalid, 'decisions': decisions},
              open(os.path.join(jd, 'decisions.json'), 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    if not quiet:
        print(json.dumps(summary, indent=1))
        for tid, e in list(invalid.items())[:20]:
            print(f'INVALID {tid}: {"; ".join(e)}')
    return summary


def status():
    cfg = S.load_config()[0]
    jd = judge_dir(cfg)
    for b, ids in load_batches(cfg).items():
        done = sum(os.path.exists(os.path.join(jd, 'verdicts', f'{t}.json')) for t in ids)
        print(f'{b}: {done}/{len(ids)}{"" if done == len(ids) else "  <- pending"}')


def load_decisions(cfg):
    """sha -> page(int) -> decision, or None when no decisions file exists for this judge config"""
    p = os.path.join(judge_dir(cfg), 'decisions.json')
    if not os.path.exists(p):
        return None
    d = json.load(open(p, encoding='utf-8'))
    return {sha: {int(n): x for n, x in pages.items()} for sha, pages in d['decisions'].items()}


def selftest():
    """incremental prepare and task_sha checks on a toy judge folder (no PDFs, no model)"""
    cfg = S.load_config()[0]
    cfg = {**cfg, 'judge': {**cfg['judge'], 'audit_sample': 2, 'batch_size': 3}}
    ext = {'size': 2, 'seed': 1}
    fails = []

    def check(name, cond):
        print(('PASS ' if cond else 'FAIL ') + name)
        if not cond: fails.append(name)

    def cand(a, n, signal, nums=('12', '3.5', '-7'), lines=('alpha beta', 'gamma delta')):
        pg = {'page': n, 'suspect_flags': ['symbol-font'] if signal in ('font_only', 'both') else []}
        return (a, 'sha-' + a, None, pg, 'dot', 'English', signal,
                [{'text': x, 'context': f'value [[{x}]] here'} for x in nums], list(lines))

    def snap(jd):
        return {f: open(os.path.join(jd, 'tasks', f), 'rb').read() for f in os.listdir(os.path.join(jd, 'tasks'))} | \
               {'batches.json': open(os.path.join(jd, 'batches.json'), 'rb').read()}

    def ok_verdict(task):
        return {'task': task['task'], 'task_sha': task['task_sha'],
                'numbers': {x['id']: {'label': 'match', 'seen': ''} for x in task['numbers']},
                'lines': {x['id']: {'label': 'match', 'seen': ''} for x in task['lines']}}

    cands = [cand('A1', 1, 'font_only'), cand('A1', 2, 'ocr_only'), cand('A2', 1, 'both')] + \
            [cand('A3', n, 'neither') for n in range(1, 7)]
    jd = tempfile.mkdtemp(prefix='judge-selftest-')
    try:
        os.makedirs(os.path.join(jd, 'images'))
        for c in cands + [cand('A4', 1, 'ocr_only')]:  # images exist, so nothing is rendered
            open(os.path.join(jd, 'images', f'{c[0]}-p{c[3]["page"]}.png'), 'wb').close()
        r = plan(jd, cfg, cands, ext)
        tasks = {f[:-5]: json.load(open(os.path.join(jd, 'tasks', f), encoding='utf-8')) for f in os.listdir(os.path.join(jd, 'tasks'))}
        kinds = collections.Counter((t['kind'], t.get('audit_set')) for t in tasks.values())
        check('first prepare: 2 disputed, both-signal page as confirm, base audit + extension',
              kinds == {('disputed', None): 2, ('confirm', None): 1, ('audit', 'base'): 2, ('audit', 'extension'): 2}
              and r['new_batches'] == ['b01', 'b02', 'b03'])
        check('every task carries its task_sha', all(t['task_sha'] == task_sha(t) for t in tasks.values()))
        before = snap(jd)
        r = plan(jd, cfg, cands, ext)
        check('re-prepare: tasks and batches.json byte-identical, no new batch', snap(jd) == before and not r['new_batches'])
        moved = [cand('A1', 1, 'font_only', nums=('-7', '3.5', '12'))] + cands[1:]  # same count, new order (a tokenizer change)
        r = plan(jd, cfg, moved, ext)
        check('re-prepare after a same-count renumbering: reported, nothing rewritten',
              snap(jd) == before and r['changed_items'] == ['A1-p1'] and not r['new_batches'])
        r = plan(jd, cfg, cands + [cand('A4', 1, 'ocr_only')], ext)
        after = snap(jd)
        b = json.load(open(os.path.join(jd, 'batches.json'), encoding='utf-8'))['batches']
        check('a new disputed page is appended as the next batch; existing tasks and batches untouched',
              r['new_batches'] == ['b04'] and b['b04'] == ['A4-p1'] and all(after[f] == before[f] for f in before if f != 'batches.json')
              and all(b[k] == v for k, v in json.loads(before['batches.json'])['batches'].items()))
        t = tasks['A1-p1']
        check('a complete verdict with the task_sha is valid', validate(t, ok_verdict(t)) == [])
        check('a verdict with a wrong or missing task_sha is invalid',
              validate(t, {**ok_verdict(t), 'task_sha': '0' * 64}) != [] and validate(t, {k: x for k, x in ok_verdict(t).items() if k != 'task_sha'}) != [])
        renum = make_task(jd, cfg['judge'], 'disputed', moved[0])
        check('same-count renumbering is caught: same ids, old verdict rejected',
              {x['id'] for x in renum['numbers']} == {x['id'] for x in t['numbers']} and validate(renum, ok_verdict(t)) != [])
        check('a task edited in place without a new task_sha is rejected', validate({**renum, 'task_sha': t['task_sha']}, ok_verdict(t)) != [])
    finally:
        shutil.rmtree(jd, ignore_errors=True)
    # owner format corrections (2026-11-02)
    bt = {'lines': [{'id': 'l1', 'text': 'Î Mesas.'}, {'id': 'l2', 'text': 'Îx Mesas.'}, {'id': 'l3', 'text': 'Torsch¨ ussen'}]}
    bv = {'lines': {'l1': {'label': 'garbled', 'seen': '→ Mesas.'}, 'l2': {'label': 'garbled', 'seen': '→ Mesas.'},
                    'l3': {'label': 'garbled', 'seen': 'Torschüssen'}}}
    cv, fixed = correct(bt, bv, load_corrections())
    check('jc-v1: a bullet glyph stored as another character is relabelled match; other garbling is not',
          fixed == ['l1'] and cv['lines']['l2']['label'] == 'garbled' and cv['lines']['l3']['label'] == 'garbled'
          and bv['lines']['l1']['label'] == 'garbled')
    check('Clopper-Pearson: 0 of 50 -> 5.8%, 0 of 150 -> 2.0%', cp_upper(0, 50) == 0.0582 and cp_upper(0, 150) == 0.0198)
    panel_selftest(check)
    print(f'{len(fails)} failed' if fails else 'all passed')
    return not fails


# ---------------------------------------------------------------- image-number panel audit (scorer 1.5.0)
# Its own prompt, config and folder: PROMPT above is part of judge e17d2e74 and is never edited for this.

PANEL_PROMPT = """You are checking whether numbers that OCR engines read on a PDF page are really printed on it.

For each task file listed below:
1. Read the task JSON. It names the full page image (`image`) and a list of `items`. Each item has a `number`, how
   often it must appear (`min_count`, usually 1), what the engines or tool read around it (`seen_as`), and, when
   the number could be located, a zoomed `crop` image of that area plus its approximate place (`where`).
2. Read the page image, and each item's crop when it has one. Look for the number at that place first, then anywhere
   on the page (chart axes, labels, table cells, figure text, scanned text all count).
3. Label every item:
   - "printed": the page shows this number (same digits, decimal point and sign; thousands separators, spacing,
     a percent sign or a unit next to it do not matter) at least `min_count` times.
   - "not_printed": the page does not show it. This includes a value that would only be estimated from a chart
     (a bar height or a point position with no printed label), digits that are really letters or symbols, two numbers
     merged into one or one number split, and a number printed fewer than `min_count` times. Put what the page shows
     there, if anything, in "seen".
   - "illegible": the image is too small or blurry to tell. Use this only when you genuinely cannot read it.
4. Write one verdict file per task, at the task's `verdict_path`, exactly in this shape:
   {"task": "<task id>", "items": {"n1": {"label": "printed", "seen": ""}, ...}, "note": "<one short sentence, optional>"}
   Every item id from the task must appear once. Do not skip items.

Judge only what is printed. Do not guess what the author meant, and do not correct the image. Do not
open any other files and do not edit anything except the verdict files."""

PANEL_LABELS = ('printed', 'not_printed', 'illegible')
PANEL_JUDGE = {'render': {'tool': 'pymupdf', 'max_side_px': 1568, 'colorspace': 'RGB', 'format': 'png'},
               'crop': {'margin_share': 0.08, 'min_side_share': 0.25, 'max_side_px': 1200, 'max_zoom': 6},
               'engine_kind': {'paddle': 'classical', 'easyocr': 'classical', 'lighton': 'vision'},
               'pool_audit': {'per_stratum': 25, 'seed': 20261102, 'page_statuses': ['scored', 'image-dominant', 'output-empty']},
               'referee': {'tools': ['paddle-consolidated', 'lightonocr-0.8B-consolidated'], 'per_side': 45, 'seed': 20261103,
                           'pages': 'counted status and the page has images'},
               'unit': 'one per (page, number): its first copy above the reference (a copy the text layer lacks)',
               'max_min_count': 3,  # a judge cannot count more copies reliably; units above it are reported as not audited
               'batch_size': 15, 'status_source_tool': 'lightonocr-0.8B-grounding'}


def panel_judge_config(cfg):
    return {'panel': cfg['image_number_panel'], 'prompt': PANEL_PROMPT, 'judge': PANEL_JUDGE,
            'reference': {k: cfg[k] for k in ('reference_extractor', 'furniture', 'normalizer_version', 'tokenizer_version')}}


def panel_judge_hash(cfg):
    return hashlib.sha256(S.canon_json(panel_judge_config(cfg)).encode()).hexdigest()[:8]


def panel_dir(cfg):
    return os.path.join(S.OUT, 'judge-panel', panel_judge_hash(cfg))


def digits(key):
    return sum(c.isdigit() for c in key[2])


def pool_stratum(fams, kind):
    """support (2 or 3 families) x pair type x digits; the population and the sample use the same function"""
    if len(fams) >= 3:
        pair = 'three'
    else:
        ks = sorted(kind[f] for f in fams)
        pair = 'vision+vision' if ks == ['vision', 'vision'] else 'classical+classical' if ks == ['classical', 'classical'] else 'classical+vision'
    return pair


def pool_items(votes, rf):
    """(key, copy j, families reading >= j copies) for every pool copy above the reference: read by >= 2 families"""
    out = []
    for v in set().union(*votes.values()):
        cs = sorted((C[v] for C in votes.values()), reverse=True)
        for j in range(rf[v] + 1, (cs[1] if len(cs) > 1 else 0) + 1):
            out.append((v, j, sorted(f for f, C in votes.items() if C[v] >= j)))
    return sorted(out, key=lambda x: (S.key_str(x[0]), x[1]))


def _locate(key, conv, n, recs, lighton_doc, page_rect):
    """a PDF-point rectangle where an engine read `key` on page n (smallest classical line first, then a LightOn block)"""
    best = None
    for e, rec in recs.items():
        pg = rec['pages'][n - 1] if n - 1 < len(rec['pages']) else None
        if not pg:
            continue
        z = pg['zoom']
        for text, _, bb in pg['lines']:
            if key in S.tokenize(S.normalize(text), conv)[0]:
                r = pymupdf.Rect(bb[0] / z, bb[1] / z, bb[2] / z, bb[3] / z)
                if best is None or r.width * r.height < best[1].width * best[1].height:
                    best = (e, r, text)
    if best or not lighton_doc:
        return best
    for p in lighton_doc['pages']:
        if p['physical_page'] != n:
            continue
        for b in p.get('blocks') or []:
            if b.get('bbox') and key in S.tokenize(S.normalize(b.get('markdown') or ''), conv)[0]:
                c = b['bbox']['coords']
                r = pymupdf.Rect(c[0] / 1000 * page_rect.width, c[1] / 1000 * page_rect.height, c[2] / 1000 * page_rect.width, c[3] / 1000 * page_rect.height)
                if best is None or r.width * r.height < best[1].width * best[1].height:
                    best = ('lighton', r, (b.get('markdown') or '')[:200])
    return best


def _crop(pdf, n, rect, path):
    cc = PANEL_JUDGE['crop']
    with pymupdf.open(pdf) as doc:
        p = doc[n - 1]
        W, H = p.rect.width, p.rect.height
        m = cc['margin_share']
        r = pymupdf.Rect(rect.x0 - m * W, rect.y0 - m * H, rect.x1 + m * W, rect.y1 + m * H)
        cx, cy = (r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2
        w, h = max(r.width, cc['min_side_share'] * W), max(r.height, cc['min_side_share'] * H)
        r = pymupdf.Rect(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2) & p.rect
        zoom = min(cc['max_zoom'], cc['max_side_px'] / max(r.width, r.height))
        if not os.path.exists(path):
            p.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), clip=r, colorspace=pymupdf.csRGB, alpha=False).save(path)
        return f'x {100 * rect.x0 / W:.0f}-{100 * rect.x1 / W:.0f}%, y {100 * rect.y0 / H:.0f}-{100 * rect.y1 / H:.0f}% of the page (from the top left)'


def _context(text, key, conv, j=1):
    """the j-th occurrence of key in normalized text with 40 characters each side, the number marked [[ ]]"""
    norm = S.normalize(text)
    seen = 0
    for k, m in zip(S.tokenize(norm, conv)[0], S.NUM_RE.finditer(norm)):
        if k == key:
            seen += 1
            if seen == j:
                a, b = m.start(), m.end()
                return norm[max(0, a - 40):a] + '[[' + norm[a:b] + ']]' + norm[b:b + 40]
    return None


def panel_population(cfg, decl, chash):
    """pool copies (stratified) and referee copies over every anchor, with what is needed to build tasks"""
    pj = PANEL_JUDGE
    runs_dir = os.path.join(S.OUT, chash, 'runs', pj['status_source_tool'])
    if not os.path.isdir(runs_dir):
        sys.exit(f'no scored runs in {runs_dir}: rescore under {chash} first')
    ref_tools = pj['referee']['tools']
    tool_runs = {t: S.select_runs(t) for t in ref_tools}
    lt_runs = S.select_runs(cfg['image_number_panel']['engines']['lighton']['source']['tool_output'])
    pool, referee, ctx = [], {t: [] for t in ref_tools}, {}
    for a, (pdf, sha) in sources().items():
        if not os.path.exists(os.path.join(runs_dir, f'{a}.json')):
            continue  # anchors past the panel's frozen trial (llamaparse-only A108-A110): not in the common set
        conv = decl[a]['decimal']
        ref = S.build_reference(pdf, sha, cfg)
        recs = S.load_ocr(sha, cfg)
        texts, _ = S.load_panel(a, sha, cfg, recs)
        ocrp = S.ocr_pages(ref, conv, cfg, recs, texts)
        st = {p['page']: p['status'] for p in json.load(open(os.path.join(runs_dir, f'{a}.json'), encoding='utf-8'))['pages']}
        outs = {t: S.ADAPTERS[t](tool_runs[t][a][0]) for t in ref_tools if a in tool_runs[t] and tool_runs[t][a][1].get('status') == 'completed'}
        ctx[a] = (pdf, sha, conv, os.path.join(lt_runs[a][0], 'derived', 'v1', 'document.json') if a in lt_runs else None, texts)
        for pg in ref['pages']:
            n = pg['page']
            if st.get(n) not in pj['pool_audit']['page_statuses']:
                continue
            rf = collections.Counter(S.tokenize(S.normalize(pg['text']), conv)[0])
            for key, j, fams in pool_items(ocrp[n]['votes'], rf):
                if j != rf[key] + 1:
                    continue  # unit: the first copy above the reference
                pool.append({'anchor': a, 'page': n, 'key': key, 'copy': j, 'families': fams,
                             'stratum': f'{len(fams) if len(fams) < 3 else 3}-support/{pool_stratum(fams, pj["engine_kind"])}/digits{"<=2" if digits(key) <= 2 else ">=3"}'})
            if not pg['has_images'] or len(outs) < 2:
                continue
            on = {t: collections.Counter(S.tokenize(S.normalize('\n\n'.join(outs[t].get(n, []))), conv)[0]) for t in ref_tools}
            for t in ref_tools:
                other = next(x for x in ref_tools if x != t)
                for key in on[t] - (on[other] | rf):
                    # unit: the tool's first extra copy; the page must show this many copies for it to be real
                    referee[t].append({'anchor': a, 'page': n, 'key': key, 'copy': max(on[other][key], rf[key]) + 1, 'tool': t})
    return pool, referee, ctx


def panel_prepare():
    cfg, decl, chash = S.load_config()
    pd = panel_dir(cfg)
    for sub in ('tasks', 'images', 'verdicts'):
        os.makedirs(os.path.join(pd, sub), exist_ok=True)
    bp = os.path.join(pd, 'batches.json')
    if os.path.exists(bp):  # sampling is done once per panel judge hash; a re-run never redraws
        print(f'panel judge {panel_judge_hash(cfg)} already prepared: {bp}')
        return
    pool, referee, ctx = panel_population(cfg, decl, chash)
    pj = PANEL_JUDGE
    unaudited = {'pool': dict(collections.Counter(x['stratum'] for x in pool if x['copy'] > pj['max_min_count'])),
                 'referee': dict(collections.Counter(x['tool'] for xs in referee.values() for x in xs if x['copy'] > pj['max_min_count']))}
    pop_all = {'pool': dict(collections.Counter(x['stratum'] for x in pool)), 'referee': {t: len(v) for t, v in referee.items()}}
    pool = [x for x in pool if x['copy'] <= pj['max_min_count']]
    referee = {t: [x for x in v if x['copy'] <= pj['max_min_count']] for t, v in referee.items()}
    strata = collections.defaultdict(list)
    for x in pool:
        strata[x['stratum']].append(x)
    rng = random.Random(pj['pool_audit']['seed'])
    sample = []
    for s in sorted(strata):
        xs = strata[s]
        sample += [{**x, 'kind': 'pool'} for x in rng.sample(xs, min(pj['pool_audit']['per_stratum'], len(xs)))]
    rng = random.Random(pj['referee']['seed'])
    for t in pj['referee']['tools']:
        xs = referee[t]
        sample += [{**x, 'kind': 'referee', 'stratum': t} for x in rng.sample(xs, min(pj['referee']['per_side'], len(xs)))]
    by_task = collections.defaultdict(list)
    for x in sample:
        by_task[(x['kind'], x['anchor'], x['page'])].append(x)
    tids = []
    lt_docs, tool_runs = {}, {}
    for (kind, a, n), xs in sorted(by_task.items(), key=lambda kv: (kv[0][0], int(kv[0][1][1:]), kv[0][2])):
        pdf, sha, conv, ltp, texts = ctx[a]
        if ltp and ltp not in lt_docs:
            lt_docs.clear(); lt_docs[ltp] = json.load(open(ltp, encoding='utf-8'))
        recs = S.load_ocr(sha, cfg)
        tid = f'{kind}-{a}-p{n}'
        img = os.path.join(pd, 'images', f'{a}-p{n}.png').replace('\\', '/')
        render(pj, pdf, n, img)
        with pymupdf.open(pdf) as doc:
            prect = doc[n - 1].rect
        items = []
        for i, x in enumerate(sorted(xs, key=lambda x: (S.key_str(x['key']), x['copy']))):
            iid = f'n{i + 1}'
            if kind == 'pool':
                seen = [{'engine': e, 'text': c} for e in sorted(texts) for c in [_context(texts[e].get(n, ''), x['key'], conv)] if c]
            else:
                if x['tool'] not in tool_runs:
                    tool_runs[x['tool']] = S.select_runs(x['tool'])
                c = _context('\n\n'.join(S.ADAPTERS[x['tool']](tool_runs[x['tool']][a][0]).get(n, [])), x['key'], conv)
                seen = [{'engine': 'tool output', 'text': c}] if c else []
            loc = _locate(x['key'], conv, n, recs, lt_docs.get(ltp), prect)
            it = {'id': iid, 'number': S.key_str(x['key']), 'min_count': x['copy'], 'seen_as': seen[:3]}
            if loc:
                cp = os.path.join(pd, 'images', f'{tid}-{iid}.png').replace('\\', '/')
                it['where'] = _crop(pdf, n, loc[1], cp)
                it['crop'] = cp
            meta = {'stratum': x['stratum'], 'families': x.get('families'), 'tool': x.get('tool'), 'key': list(x['key'])}
            items.append((it, meta))
        task = {'schema': 'info-loss-panel-task/v1', 'task': tid, 'kind': kind, 'anchor_id': a, 'source_sha256': sha, 'page': n,
                'decimal_convention': conv, 'image': img, 'verdict_path': os.path.join(pd, 'verdicts', f'{tid}.json').replace('\\', '/'),
                'items': [it for it, _ in items], 'item_meta': {it['id']: m for it, m in items}}
        task = {'schema': task['schema'], 'task': tid, 'task_sha': panel_task_sha(task), **task}
        json.dump(task, open(os.path.join(pd, 'tasks', f'{tid}.json'), 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
        tids.append(tid)
    size = pj['batch_size']
    batches = {f'p{i // size + 1:02d}': tids[i:i + size] for i in range(0, len(tids), size)}
    population = {'pool': dict(collections.Counter(x['stratum'] for x in pool)), 'referee': {t: len(v) for t, v in referee.items()},
                  'all_units': pop_all, 'not_audited_min_count_above_max': unaudited}
    json.dump({'panel_judge_hash': panel_judge_hash(cfg), 'scorer_config_hash': chash, 'panel_judge_config': panel_judge_config(cfg),
               'population': population, 'batches': batches}, open(bp, 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    print(f'panel judge {panel_judge_hash(cfg)}: population {json.dumps(population)}')
    print(f'{len(sample)} items in {len(tids)} tasks, batches {sorted(batches)} -> {pd}')


def panel_task_sha(task):
    return hashlib.sha256(S.canon_json({'items': task['items']}).encode()).hexdigest()


def panel_batches(cfg):
    return json.load(open(os.path.join(panel_dir(cfg), 'batches.json'), encoding='utf-8'))['batches']


def panel_brief(batch):
    cfg = S.load_config()[0]
    pd = panel_dir(cfg)
    ids = panel_batches(cfg)[batch]
    paths = '\n'.join(os.path.join(pd, 'tasks', f'{t}.json').replace('\\', '/') for t in ids)
    print(f'{PANEL_PROMPT}\n\n{SHA_NOTE}\n\nTask files ({len(ids)}):\n{paths}\n\nWhen done, reply with one line per task: task id, and counts of each label.')


def panel_status():
    cfg = S.load_config()[0]
    pd = panel_dir(cfg)
    for b, ids in panel_batches(cfg).items():
        done = sum(os.path.exists(os.path.join(pd, 'verdicts', f'{t}.json')) for t in ids)
        print(f'{b}: {done}/{len(ids)}{"" if done == len(ids) else "  <- pending"}')


def panel_validate(task, v):
    errs = []
    if v.get('task') != task['task']:
        errs.append(f'task id {v.get("task")!r}')
    if task.get('task_sha') != panel_task_sha(task):
        errs.append('task file changed after its task_sha was taken')
    if not v.get('task_sha') or v.get('task_sha') != task.get('task_sha'):
        errs.append(f'task_sha {v.get("task_sha")!r} is not the task\'s')
    want, got = {x['id'] for x in task['items']}, v.get('items') or {}
    if set(got) != want:
        errs.append(f'items: missing {sorted(want - set(got))[:5]} extra {sorted(set(got) - want)[:5]}')
    bad = [k for k, x in got.items() if not isinstance(x, dict) or x.get('label') not in PANEL_LABELS]
    if bad:
        errs.append(f'items: bad labels on {bad[:5]}')
    return errs


def cp_interval(k, n, alpha=0.05):
    """two-sided exact (Clopper-Pearson) interval on a binomial share"""
    if not n:
        return None
    cdf = lambda p, kk: sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(kk + 1))  # noqa: E731
    def solve(f):
        lo, hi = 0.0, 1.0
        for _ in range(60):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if f(mid) else (lo, mid)
        return round((lo + hi) / 2, 4)
    lower = 0.0 if k == 0 else solve(lambda p: 1 - cdf(p, k - 1) < alpha / 2)
    upper = 1.0 if k >= n else solve(lambda p: cdf(p, k) > alpha / 2)
    return [lower, upper]


def panel_collect():
    cfg = S.load_config()[0]
    pd = panel_dir(cfg)
    meta = json.load(open(os.path.join(pd, 'batches.json'), encoding='utf-8'))
    tally, missing, invalid, rows = collections.defaultdict(collections.Counter), [], {}, []
    for ids in meta['batches'].values():
        for tid in ids:
            task = json.load(open(os.path.join(pd, 'tasks', f'{tid}.json'), encoding='utf-8'))
            vp = os.path.join(pd, 'verdicts', f'{tid}.json')
            if not os.path.exists(vp):
                missing.append(tid); continue
            try:
                v = json.load(open(vp, encoding='utf-8'))
            except ValueError as e:
                invalid[tid] = [f'not JSON: {e}']; continue
            errs = panel_validate(task, v)
            if errs:
                invalid[tid] = errs; continue
            for it in task['items']:
                m, raw = task['item_meta'][it['id']], v['items'][it['id']]['label']
                seen = v['items'][it['id']].get('seen', '') or ''
                lab = 'printed' if raw == 'not_printed' and paren_negative(it['number'], seen) else raw
                for key in ((task['kind'], m['stratum']), (task['kind'] + '-by-count', f'{m["stratum"]}/min_count{"1" if it["min_count"] == 1 else "2-3"}')):
                    tally[key][lab] += 1
                    tally[key]['raw_' + raw] += 1
                rows.append({'task': tid, 'item': it['id'], 'kind': task['kind'], 'stratum': m['stratum'], 'number': it['number'],
                             'min_count': it['min_count'], 'families': m.get('families'), 'tool': m.get('tool'), 'label': lab,
                             'raw_label': raw, 'seen': seen})
    out = {'pool': {}, 'referee': {}, 'pool-by-count': {}, 'referee-by-count': {}}
    for (kind, s), c in sorted(tally.items()):
        n = c['printed'] + c['not_printed']
        nr = c['raw_printed'] + c['raw_not_printed']
        if kind.startswith('pool'):
            out[kind][s] = {**dict(c), 'population': meta['population']['pool'].get(s), 'false_pair_rate': c['not_printed'] / n if n else None,
                            'ci95': cp_interval(c['not_printed'], n), 'raw_false_pair_rate': c['raw_not_printed'] / nr if nr else None}
        else:
            out[kind][s] = {**dict(c), 'population': meta['population']['referee'].get(s), 'printed_share': c['printed'] / n if n else None,
                            'ci95': cp_interval(c['printed'], n), 'raw_printed_share': c['raw_printed'] / nr if nr else None}
    pop = meta['population']['pool']
    w = [(pop[s], x['false_pair_rate']) for s, x in out['pool'].items() if x['false_pair_rate'] is not None]
    out['pool_weighted_false_pair_rate'] = sum(a * b for a, b in w) / sum(a for a, _ in w) if w else None
    out['missing'], out['invalid'] = len(missing), len(invalid)
    json.dump({'schema': 'info-loss-panel-decisions/v1', 'panel_judge_hash': panel_judge_hash(cfg), 'summary': out,
               'missing': missing, 'invalid': invalid, 'items': rows}, open(os.path.join(pd, 'decisions.json'), 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    print(json.dumps(out, indent=1))
    for tid, e in list(invalid.items())[:20]:
        print(f'INVALID {tid}: {"; ".join(e)}')


def paren_negative(number, seen):
    """the item is -N and the judge saw (N): the scorer's own num-v2 rule reads a parentheses-only number as negative
    (1.3.0 format equivalence), so engines and page agree and this is not a false pair"""
    return number.startswith('-') and bool(re.search(r'\(\s*' + re.escape(number[1:]) + r'\s*\)', seen))


def panel_selftest(check):
    v = lambda k: ('num', 1, k, False)  # noqa: E731
    C = collections.Counter
    items = pool_items({'paddle': C({v('7'): 2, v('12'): 1}), 'easyocr': C({v('7'): 1, v('12'): 1}), 'lighton': C({v('7'): 2, v('99'): 1})}, C({v('12'): 1}))
    check('panel audit: pool copies above the reference, read by >= 2 families, with their supporting families',
          [(k[2], j, f) for k, j, f in items] == [('7', 1, ['easyocr', 'lighton', 'paddle']), ('7', 2, ['lighton', 'paddle'])])
    kind = PANEL_JUDGE['engine_kind']
    check('panel audit: pair types', pool_stratum(['easyocr', 'paddle'], kind) == 'classical+classical'
          and pool_stratum(['lighton', 'paddle'], kind) == 'classical+vision' and pool_stratum(['easyocr', 'lighton', 'paddle'], kind) == 'three')
    t = {'task': 't', 'items': [{'id': 'n1', 'number': '7'}]}
    t['task_sha'] = panel_task_sha(t)
    check('panel audit: verdict validation (task_sha, ids, labels)',
          panel_validate(t, {'task': 't', 'task_sha': t['task_sha'], 'items': {'n1': {'label': 'printed'}}}) == []
          and panel_validate(t, {'task': 't', 'task_sha': 'x', 'items': {'n1': {'label': 'printed'}}}) != []
          and panel_validate(t, {'task': 't', 'task_sha': t['task_sha'], 'items': {'n1': {'label': 'match'}}}) != [])
    check('panel audit: (18) seen for -18 is the parentheses format, not a false pair; 18 alone or -18 vs (19) is',
          paren_negative('-18', '(18)') and not paren_negative('-18', '18') and not paren_negative('-18', '(19)') and not paren_negative('18', '(18)'))
    ci = cp_interval(0, 25)
    check('panel audit: two-sided Clopper-Pearson 0/25 -> [0, 13.7%], 5/25 -> [6.8%, 40.7%]',
          ci == [0.0, 0.1372] and cp_interval(5, 25) == [0.0683, 0.407])


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['prepare', 'brief', 'status', 'collect', 'backfill', 'selftest',
                                    'panel-prepare', 'panel-brief', 'panel-status', 'panel-collect'])
    ap.add_argument('batch', nargs='?')
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    if a.cmd == 'selftest':
        sys.exit(0 if selftest() else 1)
    {'prepare': prepare, 'status': status, 'collect': collect, 'backfill': backfill, 'panel-prepare': panel_prepare,
     'panel-status': panel_status, 'panel-collect': panel_collect,
     'panel-brief': lambda: panel_brief(a.batch)}.get(a.cmd, lambda: brief(a.batch))()
