"""Calibration (b): the calibration (a) predictions with exactly one fault each, fixed seed.

Faults (each on every page):
  no-tables     remove every table block
  shuffle       shuffle the block order (fixed seed per page)
  chars5        replace 5% of the word characters in text blocks with another character of the same class
                (ASCII letter -> ASCII letter, digit -> digit, CJK -> CJK, other word char -> ASCII letter);
                characters inside $...$ inline formulas are left alone; tables and formulas are untouched
  no-formulas   remove every display formula block (equation_isolated)

The blocks come from gold_to_md.page_blocks/render, the same code that makes (a), so the only difference from
(a) is the fault.

    py -3.13 -X utf8 eval/code/omnidocbench/damage.py --gold <OmniDocBench.json> --out <dir> --fault <name> [--seed 20261113]
"""
import argparse, hashlib, json, os, random, re
from pathlib import Path

import gold_to_md as g2m

INLINE = re.compile(r'\$\$.*?\$\$|\$.*?\$|\\\(.*?\\\)', re.S)


def page_rng(seed, name):
    return random.Random(int(hashlib.sha256(f'{seed}:{name}'.encode()).hexdigest()[:16], 16))


def other_char(ch, rng):
    if 'a' <= ch.lower() <= 'z' and ch.isascii():
        pool = 'abcdefghijklmnopqrstuvwxyz'
    elif ch.isdigit() and ch.isascii():
        pool = '0123456789'
    elif '一' <= ch <= '鿿':
        while True:
            c = chr(rng.randint(0x4e00, 0x9fff))
            if c != ch:
                return c
    else:
        pool = 'abcdefghijklmnopqrstuvwxyz'
    while True:
        c = rng.choice(pool)
        if c != ch:
            return c


def damage_text(text, rng, rate, stats):
    protected = set()
    for m in INLINE.finditer(text):
        protected.update(range(m.start(), m.end()))
    idx = [i for i, ch in enumerate(text) if i not in protected and re.match(r'\w', ch)]
    k = round(len(idx) * rate)
    if k == 0 and idx and rng.random() < len(idx) * rate:
        k = 1  # keep the expected rate on short blocks
    chosen = set(rng.sample(idx, k)) if k else set()
    stats['word_chars'] += len(idx)
    stats['replaced'] += len(chosen)
    return ''.join(other_char(ch, rng) if i in chosen else ch for i, ch in enumerate(text))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gold', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--fault', required=True, choices=['no-tables', 'shuffle', 'chars5', 'no-formulas'])
    ap.add_argument('--seed', type=int, default=20261113)
    ap.add_argument('--variant', default='read', choices=['read', 'scored'])
    a = ap.parse_args()
    gold = json.load(open(a.gold, encoding='utf-8'))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    stats = {'pages': 0, 'tables_removed': 0, 'formulas_removed': 0, 'word_chars': 0, 'replaced': 0,
             'pages_shuffled': 0}
    for sample in gold:
        name = os.path.basename(sample['page_info']['image_path'])
        rng = page_rng(a.seed, name)
        blocks = g2m.page_blocks(sample)
        if a.fault == 'no-tables':
            stats['tables_removed'] += sum(b['category_type'] == 'table' for b in blocks)
            blocks = [b for b in blocks if b['category_type'] != 'table']
        elif a.fault == 'no-formulas':
            stats['formulas_removed'] += sum(b['category_type'] == 'equation_isolated' for b in blocks)
            blocks = [b for b in blocks if b['category_type'] != 'equation_isolated']
        elif a.fault == 'chars5':
            nb = []
            for b in blocks:
                if b['category_type'] in g2m.TEXT_POOL and b.get('text'):
                    b = dict(b)
                    b['text'] = damage_text(b['text'], rng, 0.05, stats)
                nb.append(b)
            blocks = nb
        elif a.fault == 'shuffle':
            kept = [b for b in blocks if b['category_type'] in g2m.READ]
            before = [b['anno_id'] for b in kept]
            rng.shuffle(kept)
            if [b['anno_id'] for b in kept] != before:
                stats['pages_shuffled'] += 1
            blocks = kept
        (out / (name[:-4] + '.md')).write_text(g2m.render(blocks, a.variant), encoding='utf-8')
        stats['pages'] += 1
    (out.parent / f'damage-{a.fault}.json').write_text(json.dumps({'fault': a.fault, 'seed': a.seed, **stats},
                                                                   indent=1), encoding='utf-8')
    print(json.dumps({'fault': a.fault, 'seed': a.seed, **stats}))


if __name__ == '__main__':
    main()
