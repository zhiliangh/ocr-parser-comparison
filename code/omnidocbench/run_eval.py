"""Run the official OmniDocBench end2end eval (Docker image nomi-omnidocbench-eval:<commit8>) on one predictions folder.

Our config lives here (config template below), never in the cloned repository. The gold file is mounted read-only.
Each run writes into <run dir>: config.yaml, command.json, eval.log, result/ (the eval's own files), summary.json.

    py -3.13 -X utf8 eval/code/omnidocbench/run_eval.py --name gold-read --pred <dir> [--cdm/--no-cdm] [--workers 6] [--image TAG] [--out DIR]
"""
import argparse, json, subprocess, time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
REV8 = 'aa1ee96d'
COMMIT8 = '7ddb8df4'
IMAGE = f'nomi-omnidocbench-eval:{COMMIT8}'
IMAGE_CDM = f'nomi-omnidocbench-eval:{COMMIT8}-cdm'  # target cdm of eval.Dockerfile (built 14 Nov 2026, third try)
GOLD = REPO / 'anchor' / 'omnidocbench' / REV8 / 'gold' / 'OmniDocBench.json'
CALIB = REPO / 'tmp' / 'v1omnidocbench' / 'calib'

CONFIG = """end2end_eval:
  metrics:
    text_block:
      metric:
      - Edit_dist
    display_formula:
      metric:
      - Edit_dist
{cdm}      cdm_workers: {w}
    table:
      metric:
      - TEDS
      - Edit_dist
      teds_workers: {w}
    reading_order:
      metric:
      - Edit_dist
  dataset:
    dataset_name: end2end_dataset
    ground_truth:
      data_path: /workspace/gt/OmniDocBench.json
    prediction:
      data_path: /workspace/pred/{name}
    match_method: quick_match
    match_workers: {w}
    quick_match_truncated_timeout_sec: {qt}
    match_timeout_sec: {mt}
    timeout_fallback_max_chunk_span: 10
    timeout_fallback_order_penalty: 0.10
"""


def dpath(p):
    return str(Path(p).resolve()).replace('\\', '/')


def summarize(result_dir):
    files = sorted(Path(result_dir).glob('*_metric_result.json'))
    if not files:
        return None
    r = json.loads(files[0].read_text(encoding='utf-8'))
    out = {'file': files[0].name, 'all': {}, 'page_ALL': {}}
    for el in ('text_block', 'display_formula', 'table', 'reading_order'):
        if el in r:
            out['all'][el] = r[el].get('all')
            out['page_ALL'][el] = {m: (v.get('ALL') if isinstance(v, dict) else v)
                                   for m, v in (r[el].get('page') or {}).items()}
    rs = sorted(Path(result_dir).glob('*_run_summary.json'))
    if rs:
        s = json.loads(rs[0].read_text(encoding='utf-8'))
        nb = s.get('notebook_metric_summary') or s.get('notebook_summary') or {}
        out['run_summary_keys'] = list(s.keys())
        out['notebook'] = nb
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', required=True)
    ap.add_argument('--pred', required=True)
    ap.add_argument('--cdm', action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--image', default=None, help='eval image tag; default: the -cdm image with --cdm, else the base image')
    ap.add_argument('--quick-timeout', type=int, default=300, help='quick_match_truncated_timeout_sec (eval default 300; change only for an information test)')
    ap.add_argument('--match-timeout', type=int, default=420, help='match_timeout_sec (eval default 420; change only for an information test)')
    ap.add_argument('--out', default=None, help='parent folder of the run dir; default: the calibration folder')
    a = ap.parse_args()
    image = a.image or (IMAGE_CDM if a.cdm else IMAGE)
    run = (Path(a.out).resolve() if a.out else CALIB) / a.name
    (run / 'result').mkdir(parents=True, exist_ok=True)
    pred = Path(a.pred).resolve()
    cfg = CONFIG.format(cdm='      - CDM\n' if a.cdm else '', w=a.workers, name=pred.name, qt=a.quick_timeout, mt=a.match_timeout)
    (run / 'config.yaml').write_text(cfg, encoding='utf-8')
    cmd = ['docker', 'run', '--rm', '--cpus', '16',
           '-v', f'{dpath(GOLD)}:/workspace/gt/OmniDocBench.json:ro',
           '-v', f'{dpath(pred)}:/workspace/pred/{pred.name}:ro',
           '-v', f'{dpath(run / "result")}:/workspace/result',
           '-v', f'{dpath(run / "config.yaml")}:/workspace/configs/nomi.yaml:ro',
           image, '--config', 'configs/nomi.yaml']
    (run / 'command.json').write_text(json.dumps(cmd, indent=1), encoding='utf-8')
    t0 = time.time()
    with open(run / 'eval.log', 'w', encoding='utf-8') as log:
        p = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
    secs = round(time.time() - t0, 1)
    s = {'name': a.name, 'pred': str(pred), 'rc': p.returncode, 'seconds': secs, 'cdm': a.cdm,
         'workers': a.workers, 'image': image, 'gold': str(GOLD), 'metrics': summarize(run / 'result')}
    (run / 'summary.json').write_text(json.dumps(s, indent=1, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(s, indent=1, ensure_ascii=False)[:4000])


if __name__ == '__main__':
    main()
