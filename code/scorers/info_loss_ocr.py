"""Pinned OCR pass for the information-loss scorer (doc/scoring/info-loss-scoring.md §0, §3).

Runs inside an engine's own venv; the scorer never imports an engine.
usage:
  <paddle venv python> scripts/info_loss_ocr.py --engine paddle  [--anchors A01,A08]
  <easyocr venv python> scripts/info_loss_ocr.py --engine easyocr [--anchors A01,A08]

Renders each page with PyMuPDF at the configured DPI (longest side capped), runs text OCR, and
writes artifacts/scores/info-loss/ocr/<engine>-<ocr_config_hash>/<source_sha256>.json with every
line, its confidence and box. Number extraction happens in the scorer, with the versioned tokenizer.
OCR output is never part of the reference: it only flags suspect text layers and checks spurious numbers.
"""
import argparse, gc, glob, hashlib, json, os, sys, time
from datetime import datetime

import numpy as np
import pymupdf

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CONFIG = os.path.join(ROOT, 'eval', 'code', 'info_loss_config.json')
DECL = os.path.join(ROOT, 'eval', 'code', 'info_loss_artifacts.json')
TRIALS = os.path.join(ROOT, 'trials')
OUT = os.path.join(ROOT, 'eval', 'results', 'scores', 'info-loss', 'ocr')
COLLECTION = os.path.join(os.path.dirname(ROOT), 'Collection')


def canon_json(o):
    return json.dumps(o, sort_keys=True, ensure_ascii=False, separators=(',', ':'))


def ocr_config(cfg, engine):
    """The part of the config that determines this engine's output (its hash names the cache)."""
    e = cfg['ocr']['engines'][engine]
    return {'render': cfg['ocr']['render'], 'engine': engine, **e}


def ocr_hash(cfg, engine):
    return hashlib.sha256(canon_json(ocr_config(cfg, engine)).encode()).hexdigest()[:8]


def sources(anchors):
    """anchor -> (pdf path, sha256), from any tool's manifest (all tools share one source per anchor)."""
    out = {}
    for m in glob.glob(os.path.join(TRIALS, '*', '*', 'manifest.json')):
        d = json.load(open(m, encoding='utf-8'))
        a = d['anchor_id']
        if a in out or (anchors and a not in anchors):
            continue
        s = d['source']
        out[a] = (os.path.join(COLLECTION, s['collection_relative_path']), s.get('sha256') or s.get('input_hash'))
    return out


def render(page, rcfg):
    zoom = rcfg['dpi'] / 72
    side = max(page.rect.width, page.rect.height) * zoom
    if side > rcfg['max_side_px']:
        zoom *= rcfg['max_side_px'] / side
    pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), colorspace=pymupdf.csRGB, alpha=False)
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)
    return np.ascontiguousarray(img[:, :, ::-1]), zoom  # BGR, as both engines expect from ndarrays


class Paddle:
    def __init__(self, ecfg):
        import paddle, paddleocr
        self.versions = {'paddlepaddle': paddle.__version__, 'paddleocr': paddleocr.__version__}
        self.ecfg, self.pipes = ecfg, {}
        self.device = 'gpu:0' if paddle.device.is_compiled_with_cuda() and paddle.device.cuda.device_count() else 'cpu'

    def models(self, lang):
        return self.ecfg['lang_models'].get(lang) or self.ecfg['lang_models']['default']

    def pipe(self, lang):
        from paddleocr import PaddleOCR
        if lang not in self.pipes:
            m = self.models(lang)
            kw = {'use_doc_orientation_classify': False, 'use_doc_unwarping': False, 'use_textline_orientation': False,
                  'device': self.device}
            if self.device == 'cpu':
                kw['enable_mkldnn'] = False
            if 'det' in m:
                kw['text_detection_model_name'] = m['det']
                kw['text_recognition_model_name'] = m['rec']
            else:
                kw['lang'] = m['lang']
            self.pipes[lang] = PaddleOCR(**kw)
        return self.pipes[lang]

    def release(self, keep_lang=None):
        """drop pipelines for other languages and return cached GPU memory to the driver"""
        import paddle
        for lang in [l for l in self.pipes if l != keep_lang]:
            del self.pipes[lang]
        gc.collect()
        if self.device.startswith('gpu'):
            paddle.device.cuda.empty_cache()

    def read(self, img, lang):
        lines = []
        for res in self.pipe(lang).predict(img):
            d = res.json['res'] if 'res' in res.json else res.json
            for t, s, box in zip(d['rec_texts'], d['rec_scores'], d.get('rec_boxes') or [None] * len(d['rec_texts'])):
                lines.append([t, round(float(s), 4), [int(v) for v in box] if box is not None else None])
        return lines


class Easy:
    def __init__(self, ecfg):
        import easyocr, torch
        self.versions = {'easyocr': easyocr.__version__, 'torch': torch.__version__}
        self.ecfg, self.readers = ecfg, {}
        self.gpu = torch.cuda.is_available()

    def models(self, lang):
        return self.ecfg['lang_models'].get(lang) or self.ecfg['lang_models']['default']

    def reader(self, lang):
        import easyocr
        langs = tuple(self.models(lang)['langs'])
        if langs not in self.readers:
            mdir = os.path.join(ROOT, self.ecfg['model_dir'])  # inside the project: the home folder may not be writable
            self.readers[langs] = easyocr.Reader(list(langs), gpu=self.gpu, model_storage_directory=mdir,
                                                 user_network_directory=os.path.join(mdir, 'user_network'),
                                                 download_enabled=True, verbose=False)
        return self.readers[langs]

    def release(self, keep_lang=None):
        import torch
        keep = tuple(self.models(keep_lang)['langs']) if keep_lang else None
        for langs in [l for l in self.readers if l != keep]:
            del self.readers[langs]
        gc.collect()
        if self.gpu:
            torch.cuda.empty_cache()

    def read(self, img, lang):
        out = []
        for box, t, s in self.reader(lang).readtext(img, **self.ecfg.get('readtext', {})):
            xs, ys = [p[0] for p in box], [p[1] for p in box]
            out.append([t, round(float(s), 4), [int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))]])
        return out


def model_hashes(engine, ecfg):
    """sha256 of every model file the engine has on disk (recorded, so a silent model change is visible)."""
    roots = {'paddle': os.path.join(os.path.expanduser('~'), '.paddlex', 'official_models'),
             'easyocr': os.path.join(ROOT, ecfg.get('model_dir', ''))}[engine]
    out = {}
    for p in sorted(glob.glob(os.path.join(roots, '**', '*'), recursive=True)):
        if os.path.isfile(p) and os.path.splitext(p)[1] in ('.pdiparams', '.json', '.yml', '.pth', '.safetensors', '.onnx') \
                and os.path.getsize(p) > 1024:
            h = hashlib.sha256()
            with open(p, 'rb') as f:
                for c in iter(lambda: f.read(1 << 20), b''):
                    h.update(c)
            out[os.path.relpath(p, roots).replace('\\', '/')] = h.hexdigest()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--engine', required=True, choices=['paddle', 'easyocr'])
    ap.add_argument('--anchors', default='')
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    cfg = json.load(open(CONFIG, encoding='utf-8'))
    decl = json.load(open(DECL, encoding='utf-8'))
    ecfg = cfg['ocr']['engines'][a.engine]
    h = ocr_hash(cfg, a.engine)
    outdir = os.path.join(OUT, f'{a.engine}-{h}')
    os.makedirs(outdir, exist_ok=True)
    eng = Paddle(ecfg) if a.engine == 'paddle' else Easy(ecfg)
    srcs = sources({x for x in a.anchors.split(',') if x})
    todo = sorted(srcs.items(), key=lambda kv: (decl[kv[0]]['language'], int(kv[0][1:])))  # group by language
    t0 = time.time()
    for anchor, (pdf, sha) in todo:
        path = os.path.join(outdir, f'{sha}.json')
        if os.path.exists(path):
            continue
        lang = decl[anchor]['language']
        pages, t1 = [], time.time()
        try:
            with pymupdf.open(pdf) as doc:
                for pg in doc:
                    img, zoom = render(pg, cfg['ocr']['render'])
                    pages.append({'page': pg.number + 1, 'zoom': round(zoom, 4), 'size': [img.shape[1], img.shape[0]],
                                  'lines': eng.read(img, lang)})
                    del img
        except Exception as exc:  # one artifact's failure must not stop the pass; the scorer reports it missing
            print(f'{anchor} FAILED ({lang}): {type(exc).__name__}: {exc}', flush=True)
            continue
        finally:
            eng.release(keep_lang=lang)  # free memory after every artifact; models for other languages are dropped
        rec = {'schema': 'info-loss-ocr/v1', 'engine': a.engine, 'ocr_config_hash': h, 'ocr_config': ocr_config(cfg, a.engine),
               'versions': eng.versions, 'models_used': eng.models(lang), 'language': lang, 'anchor_id': anchor,
               'source_sha256': sha, 'source_path': pdf, 'pymupdf': pymupdf.VersionBind,
               'generated_at': datetime.now().astimezone().isoformat(timespec='seconds'), 'pages': pages}
        json.dump(rec, open(path + '.tmp', 'w', encoding='utf-8'), ensure_ascii=False)
        os.replace(path + '.tmp', path)
        print(f'{anchor} {len(pages)}p {time.time() - t1:.1f}s ({lang})', flush=True)
    json.dump({'engine': a.engine, 'ocr_config_hash': h, 'versions': eng.versions, 'model_files_sha256': model_hashes(a.engine, ecfg)},
              open(os.path.join(outdir, 'models.json'), 'w', encoding='utf-8'), indent=1)
    print(f'done in {time.time() - t0:.0f}s -> {outdir}')


if __name__ == '__main__':
    main()
