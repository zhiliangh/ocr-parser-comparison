"""Export one engine run to an OmniDocBench predictions folder (input contract, doc/trials/v1-omnidocbench/report.md §3.2).

Source: trials/v1-odb/minicpmocr/<config>/pages/<image name>/raw/pages/page_0001.md, the SDK's own Markdown
(output/<id>.md), exactly as the SDK wrote it. Target: <out>/<image name[:-4]>.md, the first rule of the eval's
_resolve_prediction_path (src/dataset/end2end_dataset.py:2000-2018). The content is copied byte for byte: no edit,
no re-encode (the SDK writes UTF-8; this is checked). A page without SDK output gets no file (the eval scores it
as an empty page and warns). The folder holds nothing else. Image names come from the input folder listing only.

    py -3.13 -X utf8 eval/code/omnidocbench/export_md.py --config A [--out tmp/v1odb/minicpmocr/pred/A] [--limit N]
"""
import argparse, hashlib, json, os
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
INPUTS = REPO / 'anchor' / 'omnidocbench' / 'aa1ee96d' / 'inputs' / 'images'
TRIALO = REPO / 'trials' / 'v1-odb' / 'minicpmocr'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--out')
    ap.add_argument('--limit', type=int)
    a = ap.parse_args()
    out = Path(a.out) if a.out else REPO / 'tmp' / 'v1odb' / 'minicpmocr' / 'pred' / a.config
    out.mkdir(parents=True, exist_ok=True)
    names = sorted(p.name for p in INPUTS.iterdir() if p.is_file())
    if a.limit:
        names = names[:a.limit]
    want = {n[:-4] + '.md' for n in names}
    if len(want) != len(names):
        raise SystemExit('two images map to one prediction file name')
    stale = [p.name for p in out.iterdir() if p.name not in want]
    for s in stale:
        (out / s).unlink()
    rec = {'config': a.config, 'pages': len(names), 'written': 0, 'missing': [], 'removed_stale': stale, 'files': {}}
    for n in names:
        src = TRIALO / a.config / 'pages' / n / 'raw' / 'pages' / 'page_0001.md'
        dst = out / (n[:-4] + '.md')
        if not src.is_file():
            if dst.exists():
                dst.unlink()
            rec['missing'].append(n)
            continue
        data = src.read_bytes()
        data.decode('utf-8')  # must be UTF-8 already; raises otherwise
        tmp = dst.with_name(dst.name + '.partial')
        with open(tmp, 'wb') as f:
            f.write(data)
        os.replace(tmp, dst)
        rec['written'] += 1
        rec['files'][dst.name] = hashlib.sha256(data).hexdigest()
    folder_hash = hashlib.sha256(json.dumps(rec['files'], sort_keys=True).encode()).hexdigest()
    rec['folder_sha256'] = folder_hash
    log = out.parent / f'export-{a.config}.json'
    log.write_bytes((json.dumps(rec, indent=1, ensure_ascii=False) + '\n').encode('utf-8'))
    print(json.dumps({k: rec[k] for k in ('config', 'pages', 'written', 'removed_stale', 'folder_sha256')} | {'missing': len(rec['missing'])}))


if __name__ == '__main__':
    main()
