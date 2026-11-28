"""PaddleOCR-VL-1.6 (frozen A01-A107 trial engine, reader `vl`, base config e15c304b) on OmniDocBench: batch driver.

Prompt: eval/prompts/v1-odb-paddlevl.md. Uses the frozen trial's scripts in step4/code/ unchanged: paddleocr_common
(load_wrapper, base_config, model_hashes, gpu_used_mib, stop_gpu_leftovers, environment) and paddleocr_batch
(cuda_cleanup, build_logged, GPU_ERROR, EXIT_GPU, EXIT_LOAD, ensure_render). Nothing here changes a quality setting.

Run-time path redirects (record paths only; no quality setting): paddleocr_common resolves Collection as <nomi>/../Collection,
which since the move of nomi to E: (11 Nov) is <collection-root-copy>, a folder without the PaddleOCR tool. The trial's
Collection (venv, wrapper, agents file) is <collection-root>, as the trial manifests record.
C.COLLECTION, C.VENV_PY, C.WRAPPER and C.AGENTS_MD are set to it here. C.TMP is set to tmp/v1odb/paddlevl so that the
model-hash cache of this run does not change the trial's record tmp/paddle-ocr/model-hash-cache.json. C.RENDERS stays
tmp/paddle-ocr/renders (the trial's scratch folder; OD12 probe renders only).

Per page (prompt §2): pipeline.predict(<absolute ODB image path>) with no other argument; then, for each result, the
trial's save_to_json and save_to_markdown(save_path=<page>) (pretty=True, record only), plus the one addition
save_to_markdown(save_path=<page>/plain, pretty=False) (the step 2 form, OD2; the eval input `vl`). See predict_odb().

Supervisor: system Python 3.13 (`py -3.13 -X utf8 -B`); child: the Collection venv interpreter with -B and
PYTHONDONTWRITEBYTECODE=1. The GPU leftover check (C.stop_gpu_leftovers needs psutil, which the system Python lacks)
runs in a short venv subprocess (`_gpucheck`); it also stops orphaned children of this driver (paddlevl_odb.py
_child), which the trial's check does not see because its name rule is `paddleocr_*.py`.

    py -3.13 -X utf8 -B eval/code/omnidocbench/paddlevl_odb.py <command> [--limit N] [--names FILE] [--tag T]
commands: engine-check probe inputmap pilot-names run launch wait status progress export compare census outcheck
          manifest local-counts chain launch-chain wait-chain evals timeouts timeouts-list gold-scan
"""
from __future__ import annotations

import argparse
import ctypes
import datetime as _dt
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import traceback
from collections import Counter
from pathlib import Path
from zoneinfo import ZoneInfo

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[3]
CODE4 = REPO / "step4" / "code"
EV = REPO / "eval" / "code" / "omnidocbench"
sys.path.insert(0, str(CODE4))
import paddleocr_common as C  # noqa: E402
import paddleocr_batch as B  # noqa: E402

COLLECTION = Path(r"<collection-root>")
C.COLLECTION = COLLECTION
C.VENV_PY = COLLECTION / "tools" / "paddle_ocr" / ".venv" / "Scripts" / "python.exe"
C.WRAPPER = COLLECTION / "tools" / "paddle_ocr" / "paddle_ocr.py"
C.AGENTS_MD = COLLECTION / ".agents" / "paddle_ocr.md"

INPUTS = REPO / "anchor" / "omnidocbench" / "aa1ee96d" / "inputs" / "images"
TMPO = REPO / "tmp" / "v1odb" / "paddlevl"
C.TMP = TMPO
STATE = TMPO / "state"
LOGS = TMPO / "logs"
INPUT_MAP = TMPO / "input-map.json"
LOCAL = TMPO / "local-check"
PILOT = TMPO / "pilot"
TRIALO = REPO / "trials" / "v1-odb" / "paddlevl" / "vl"
PAGES = TRIALO / "pages"
DOCO = REPO / "doc" / "trials" / "v1-odb-paddlevl"
PROGRESS = DOCO / "progress.md"
LOCK = TMPO / "lock.json"
CHAIN_LOCK = TMPO / "chain-lock.json"

AGENT = "claude-code/claude-opus-5-5"
SYD = ZoneInfo("Australia/Sydney")
FROZEN_BASE = "e15c304b"
TRIAL_RUNS = ("20261028-A15-c39879bb-a01", "20261028-A13-c39879bb-a01")  # OD10: A15 run and one other run of e15c304b
MODELS = ["PP-DocLayoutV3", "PaddleOCR-VL-1.6-0.9B"]
FROZEN_VERSIONS = {"python": "3.13.6", "paddleocr": "3.7.0", "paddlex": "3.7.2", "paddlepaddle-gpu": "3.3.1", "numpy": "2.3.5",
                   "opencv-contrib-python": "4.10.0.84", "pymupdf": "1.28.2", "cuda": "12.6", "cudnn": "9.9.0"}
FROZEN_SETTINGS = {"use_doc_preprocessor": False, "use_layout_detection": True, "use_chart_recognition": False,
                   "use_seal_recognition": False, "use_ocr_for_image_block": False, "format_block_content": False,
                   "merge_layout_blocks": True, "markdown_ignore_labels": ["number", "footnote", "header", "header_image", "footer",
                                                                           "footer_image", "aside_text"],
                   "return_layout_polygon_points": True}
PROBE = [("A15", 3), ("A15", 5), ("A13", 1), ("A61", 1)]  # OD12
PUBLISHED_OVERALL = 96.34
STD_LIMITS = (300, 420)
LONG_LIMITS = (900, 1260)  # OD14: three times the standard limits
ROFIX = "nomi-omnidocbench-eval:7ddb8df4-rofix"
STALL_S = 1800
SHARED_NOTE_MIB = 2048
LOCAL_RUN = {"pages": 2075, "failed": 0, "gpu_errors": 0, "empty_trial_rule": 28, "s_per_page": 24.54, "median_s": 18.87, "p95_s": 63.36,
             "gpu_after_cleanup": "about 2.9 GB allocated, 3.2 GB reserved", "load_s": "about 10",
             "peak_vram": "not recorded", "peak_shared": "not recorded", "peak_process_ram": "not recorded"}
CHILD_ENV = {"PYTHONDONTWRITEBYTECODE": "1", "PYTHONIOENCODING": "utf-8", "PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK": "True"}
NO_WINDOW = 0x08000000
DETACHED = 0x00000200 | 0x08000000  # CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW (owner 16 Nov: no pop-up windows)


# ------------------------------------------------------------------ basics
def now() -> _dt.datetime:
    return _dt.datetime.now(SYD)


def iso() -> str:
    return now().isoformat(timespec="seconds")


def log(msg: str) -> None:
    PROGRESS.parent.mkdir(parents=True, exist_ok=True)
    with open(PROGRESS, "ab") as fh:
        fh.write(f"- {now().strftime('%Y-%m-%d %H:%M %z')} [{AGENT}] {msg}\n".encode("utf-8"))


def say(*a) -> None:
    print(*a, flush=True)


def rj(p: Path):
    return C.read_json(p) if Path(p).is_file() else None


def pid_alive(pid: int) -> bool:
    if not pid:
        return False
    k = ctypes.windll.kernel32
    h = k.OpenProcess(0x1000, False, int(pid))
    if not h:
        return False
    try:
        code = ctypes.c_ulong()
        return bool(k.GetExitCodeProcess(h, ctypes.byref(code))) and code.value == 259
    finally:
        k.CloseHandle(h)


def code_hashes() -> dict:
    h = {f"step4/code/{k}": v for k, v in C.script_hashes().items()}
    h[Path(__file__).resolve().relative_to(REPO).as_posix()] = C.sha256_file(Path(__file__).resolve())
    return h


def venv(args: list, timeout: int | None = None, env_extra: dict | None = None) -> subprocess.CompletedProcess:
    env = dict(os.environ, **CHILD_ENV, **(env_extra or {}))
    return subprocess.run([str(C.VENV_PY), "-B", *args], capture_output=True, env=env, timeout=timeout, creationflags=NO_WINDOW, cwd=str(REPO))


# ------------------------------------------------------------------ the per-page call (prompt §2; the trial's predict_page + one addition)
PREDICT_ADDITION = ("res.save_to_markdown(save_path=str(out / 'plain'), pretty=False)  # after the trial's "
                    "res.save_to_json(save_path=str(out)) and res.save_to_markdown(save_path=str(out)), same result object")


def predict_odb(pipeline, image: Path, out: Path) -> None:
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    results = list(pipeline.predict(str(image)))
    for res in results:
        res.save_to_json(save_path=str(out))
        res.save_to_markdown(save_path=str(out))
        res.save_to_markdown(save_path=str(out / "plain"), pretty=False)
    del results


def predict_source() -> str:
    import inspect
    return inspect.getsource(predict_odb)


# ------------------------------------------------------------------ page state
def stem(name: str) -> str:
    return Path(name).stem


def page_dir(name: str) -> Path:
    return PAGES / stem(name)


def page_state(name: str) -> str:
    if (page_dir(name) / "page.json").is_file():
        return "done"
    if (STATE / "failed" / f"{stem(name)}.json").is_file():
        return "failed"
    return "pending"


_IMAP = None


def imap() -> dict:
    global _IMAP
    if _IMAP is None:
        _IMAP = C.read_json(INPUT_MAP)["images"]
    return _IMAP


def all_names() -> list:
    return sorted(imap())


def select_names(limit=None, names_file=None) -> list:
    names = all_names()
    if names_file:
        want = [ln.strip() for ln in Path(names_file).read_text(encoding="utf-8").splitlines() if ln.strip()]
        have = set(names)
        names = [n for n in want if n in have]
    if limit:
        names = names[:limit]
    return names


def status(names: list | None = None) -> dict:
    names = names or all_names()
    st = Counter(page_state(n) for n in names)
    return {"pages": len(names), "done": st["done"], "failed": st["failed"], "pending": st["pending"]}


# ------------------------------------------------------------------ child side (venv interpreter)
def _child(names_file: Path, fail_file: Path, current_file: Path) -> int:
    import signal
    import psutil
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    base = C.base_config()
    wrapper = C.load_wrapper(base["wrapper_sha256"])
    names = [ln.strip() for ln in names_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    im = imap()
    me = psutil.Process()
    pipeline = None
    say(f"[child {os.getpid()}] start {iso()} pages={len(names)} gpu_used_mib={C.gpu_used_mib()}")
    try:
        build_log = LOGS / f"build-vl-{os.getpid()}.log"
        t0 = time.time()
        try:
            pipeline = B.build_logged(wrapper, "vl", "en", wrapper.pick_device("gpu"), build_log)
        except Exception as exc:  # noqa: BLE001
            C.write_json(fail_file, {"kind": "load", "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()})
            traceback.print_exc()
            return B.EXIT_LOAD
        load_s = round(time.time() - t0, 3)
        txt = build_log.read_bytes().decode("utf-8", "replace")
        models = list(dict.fromkeys(B.MODEL_LINE.findall(txt)))
        dl = [ln.strip()[:300] for ln in txt.splitlines() if re.search(r"download", ln, re.I) and "Using cached files" not in ln and "ccache" not in ln]
        C.write_json(STATE / "process" / f"{os.getpid()}.json", {"pid": os.getpid(), "started": iso(), "load_seconds": load_s, "models": models,
                                                                 "download_lines": dl, "build_log": build_log.name,
                                                                 "load_warnings": sorted({ln.strip()[:300] for ln in txt.splitlines() if re.search(r"warn", ln, re.I)}),
                                                                 "after_load": B.cuda_cleanup()})
        if models != MODELS or dl:
            C.write_json(fail_file, {"kind": "load", "error": f"STOP: models {models} (expected {MODELS}); download lines {dl}"})
            return B.EXIT_LOAD
        say(f"[child] loaded in {load_s}s models={models}")
        for name in names:
            if page_state(name) != "pending":
                continue
            e = im[name]
            final = page_dir(name)
            tmp = final.with_name(final.name + ".partial")
            C.write_json(current_file, {"pid": os.getpid(), "name": name, "started": time.time(), "at": iso()})
            img = INPUTS / name
            s = time.time()
            try:
                if C.sha256_file(img) != e["image_sha256"]:
                    raise RuntimeError(f"{name}: image SHA-256 differs from input-map")
                predict_odb(pipeline, img, tmp)
                res_json = sorted(tmp.glob("*_res.json"))
                md_pretty = sorted(tmp.glob("*.md"))
                md_plain = sorted((tmp / "plain").glob("*.md"))
                if len(res_json) != 1 or len(md_pretty) != 1 or len(md_plain) != 1:
                    raise RuntimeError(f"{name}: outputs not complete: res {len(res_json)}, md {len(md_pretty)}, plain {len(md_plain)}")
            except BaseException as exc:  # noqa: BLE001
                err = f"{type(exc).__name__}: {exc}"[:2000]
                shutil.rmtree(tmp, ignore_errors=True)
                gpu = bool(B.GPU_ERROR.search(err) or B.GPU_ERROR.search(type(exc).__name__))
                C.write_json(fail_file, {"kind": "gpu" if gpu else ("interrupt" if isinstance(exc, KeyboardInterrupt) else "other"),
                                         "name": name, "error": err, "traceback": traceback.format_exc()[-4000:], "at": iso()})
                traceback.print_exc()
                return B.EXIT_GPU if gpu else 1
            wall = round(time.time() - s, 3)
            mem = B.cuda_cleanup()
            mi = me.memory_info()
            prev = rj(STATE / "attempts" / f"{stem(name)}.json") or []
            C.write_json(tmp / "page.json", {
                "image_name": name, "input_path": e["source"], "image_sha256": e["image_sha256"], "format": e["format"],
                "size_px": e["size_px"], "exif_orientation": e["exif_orientation"], "wall_s": wall, "gpu_after_cleanup": mem,
                "process_rss_mib": round(mi.rss / 2**20, 1), "process_peak_wset_mib": round(getattr(mi, "peak_wset", 0) / 2**20, 1),
                "child_pid": os.getpid(), "finished_at": iso(), "attempts": len(prev) + 1, "previous_errors": prev})
            if final.exists():
                raise RuntimeError(f"{final} exists; refusing to overwrite evidence")
            os.replace(tmp, final)
            say(f"[child] {name} {wall:8.2f}s {mem}")
        return 0
    finally:
        del pipeline
        mem = B.cuda_cleanup()
        say(f"[child {os.getpid()}] end {iso()} after-cleanup {mem} gpu_used_mib={C.gpu_used_mib()}")


def _gpucheck(context: str) -> int:
    """Venv side (psutil): the trial's stop_gpu_leftovers, then orphaned children of this driver (parent dead)."""
    import psutil
    out = {"context": context, "at": iso()}
    try:
        out["trial_check_stopped"] = C.stop_gpu_leftovers(context)
    except RuntimeError as exc:
        out["trial_check_error"] = str(exc)
    mine = []
    for pid in C.gpu_compute_pids():
        try:
            p = psutil.Process(pid)
            cmd = " ".join(p.cmdline())
            par = p.parent()
        except Exception:  # noqa: BLE001
            continue
        if "paddlevl_odb.py" in cmd and "_child" in cmd:
            orphan = par is None or not par.is_running()
            mine.append({"pid": pid, "orphan": orphan})
            if orphan:
                subprocess.run(["taskkill", "/PID", str(pid), "/F"], capture_output=True)
    out["driver_children_on_gpu"] = mine
    print(json.dumps(out))
    return 0 if "trial_check_error" not in out and not [m for m in mine if not m["orphan"]] else 3


def gpu_check(context: str) -> dict:
    r = venv([str(Path(__file__).resolve()), "_gpucheck", context], timeout=300)
    try:
        d = json.loads(r.stdout.decode("utf-8", "replace").strip().splitlines()[-1])
    except Exception:  # noqa: BLE001
        d = {"error": r.stdout.decode("utf-8", "replace")[-500:] + r.stderr.decode("utf-8", "replace")[-500:]}
    d["rc"] = r.returncode
    return d


# ------------------------------------------------------------------ engine check (item 1, S1, OD10)
def _venv_info() -> int:
    import importlib.metadata as md
    out = {"python": sys.version.split()[0], "executable": sys.executable, "packages": {}}
    for p in ("paddleocr", "paddlex", "paddlepaddle-gpu", "numpy", "opencv-contrib-python", "pymupdf", "pillow", "psutil"):
        try:
            out["packages"][p] = md.version(p)
        except md.PackageNotFoundError:
            out["packages"][p] = None
    import paddle
    out["cuda"] = paddle.version.cuda()
    out["cudnn"] = paddle.version.cudnn()
    out["compiled_with_cuda"] = paddle.device.is_compiled_with_cuda()
    out["model_hashes"] = C.model_hashes(MODELS)
    out["environment"] = C.environment()
    print(json.dumps(out, default=str))
    return 0


def cmd_engine_check() -> dict:
    TMPO.mkdir(parents=True, exist_ok=True)
    res = {"at": iso(), "problems": [], "notes": []}
    for d in ("C:\\", str(REPO)):
        res.setdefault("free_gb", {})[d] = round(shutil.disk_usage(d).free / 1e9, 1)
        if shutil.disk_usage(d).free < 20e9:
            res["problems"].append(f"disk {d} below 20 GB")
    res["gpu_baseline_mib"] = C.gpu_used_mib()
    r = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"], capture_output=True)
    res["gpu_processes"] = r.stdout.decode("utf-8", "replace").strip().splitlines()
    if (res["gpu_baseline_mib"] or 0) > 600:
        res["notes"].append(f"GPU baseline {res['gpu_baseline_mib']} MiB above 600 MiB with no engine running (deviation; desktop processes listed)")
    res["paths"] = {"venv_python": str(C.VENV_PY), "wrapper": str(C.WRAPPER), "agents_md": str(C.AGENTS_MD), "models": str(C.MODELS),
                    "note": "paddleocr_common resolves Collection as <nomi>/../Collection = <collection-root-copy> (no PaddleOCR tool there since the "
                            "move of nomi to E:); redirected at run time to the trial's Collection on C:, as the trial manifests record"}
    base = C.base_config()
    res["base_config_hash"] = C.config_hash(base)
    if res["base_config_hash"] != FROZEN_BASE:
        res["problems"].append(f"base config hash {res['base_config_hash']}")
    res["wrapper_sha256"] = C.sha256_file(C.WRAPPER)
    res["agents_md_sha256"] = C.sha256_file(C.AGENTS_MD)
    mans = {r_: C.load_manifest(C.TRIALS / r_) for r_ in TRIAL_RUNS}
    for r_, m in mans.items():
        if m["wrapper"]["sha256"] != res["wrapper_sha256"] or res["wrapper_sha256"] != base["wrapper_sha256"]:
            res["problems"].append(f"wrapper SHA-256 differs from {r_}")
        if m["agents_md"]["sha256"] != res["agents_md_sha256"]:
            res["problems"].append(f"agents file SHA-256 differs from {r_}")
        if m["base_config_hash"] != FROZEN_BASE:
            res["problems"].append(f"{r_} base config {m['base_config_hash']}")
    vi = venv([str(Path(__file__).resolve()), "_venvinfo"], timeout=1800)
    if vi.returncode != 0:
        res["problems"].append("venv info failed: " + vi.stderr.decode("utf-8", "replace")[-800:])
        C.write_json(TMPO / "engine-check.json", res)
        return res
    info = json.loads(vi.stdout.decode("utf-8", "replace").strip().splitlines()[-1])
    res["venv"] = {k: v for k, v in info.items() if k != "model_hashes"}
    now_v = {"python": info["python"], **{k: info["packages"].get(k) for k in ("paddleocr", "paddlex", "paddlepaddle-gpu", "numpy", "opencv-contrib-python", "pymupdf")},
             "cuda": info["cuda"], "cudnn": info["cudnn"]}
    res["versions"] = {k: {"now": now_v[k], "frozen": v, "equal": str(now_v[k]) == v} for k, v in FROZEN_VERSIONS.items()}
    for k, v in res["versions"].items():
        if not v["equal"]:
            res["problems"].append(f"version {k}: {v['now']} != {v['frozen']}")
    for r_, m in mans.items():
        env = m["environment"]
        for k in ("paddleocr", "paddlex", "paddlepaddle-gpu", "pymupdf", "numpy"):
            if env["packages"].get(k) != now_v[k]:
                res["problems"].append(f"{k} {now_v[k]} != {r_} {env['packages'].get(k)}")
        for k in ("python", "cuda", "cudnn"):
            if env[k] != now_v[k]:
                res["problems"].append(f"{k} {now_v[k]} != {r_} {env[k]}")
    mh = info["model_hashes"]
    res["models"] = {}
    for n in MODELS:
        files = mh[n]["files"]
        one = {"path": mh[n]["path"], "files": len(files), "bytes": sum(f["bytes"] for f in files.values())}
        for r_, m in mans.items():
            fz = m["readers"]["vl"]["models"][n]["files"]
            one[f"equal_{r_}"] = fz == files
            if fz != files:
                diff = sorted(set(fz) ^ set(files)) + sorted(k for k in set(fz) & set(files) if fz[k] != files[k])
                res["problems"].append(f"model {n} files differ from {r_}: {diff[:10]}")
        res["models"][n] = one
    card = Path(mh["PaddleOCR-VL-1.6-0.9B"]["path"]) / "README.md"
    res["card"] = {"path": str(card), "sha256": C.sha256_file(card) if card.is_file() else None}
    trees = sorted((Path(mh["PaddleOCR-VL-1.6-0.9B"]["path"]) / ".cache" / "huggingface").rglob("trees/*.json")) if card.is_file() else []
    res["card"]["hf_tree_files"] = [t.name for t in trees]
    # model_settings of the frozen trial (one raw/vl result per trial run)
    fs = []
    for r_ in TRIAL_RUNS:
        j = sorted((C.TRIALS / r_ / "raw" / "vl").glob("*/*_res.json"))[0]
        fs.append(C.read_json(j)["model_settings"])
    res["frozen_model_settings_equal"] = all(x == FROZEN_SETTINGS for x in fs)
    if not res["frozen_model_settings_equal"]:
        res["problems"].append("frozen model_settings differ from the prompt's list")
    # doctor and pip freeze (read only)
    d = venv([str(C.WRAPPER), "--doctor"], timeout=900)
    res["doctor"] = {"rc": d.returncode, "out": d.stdout.decode("utf-8", "replace").strip().splitlines()}
    f = venv(["-m", "pip", "freeze"], timeout=600)
    C.atomic_write(TMPO / "collection-venv-freeze.txt", f.stdout)
    res["pip_freeze"] = {"rc": f.returncode, "file": "tmp/v1odb/paddlevl/collection-venv-freeze.txt", "sha256": C.sha256_file(TMPO / "collection-venv-freeze.txt"),
                         "lines": len(f.stdout.decode().splitlines())}
    res["paddlex_home_listing"] = paddlex_home_listing()
    res["code_sha256"] = code_hashes()
    C.write_json(TMPO / "engine-check.json", res)
    return res


def paddlex_home_listing() -> dict:
    """Files under %USERPROFILE%\\.paddlex outside official_models (to see writes by PaddleX during the run)."""
    root = Path.home() / ".paddlex"
    out = {}
    for f in root.rglob("*"):
        rel = f.relative_to(root).as_posix()
        if f.is_file() and not rel.startswith("official_models/"):
            st = f.stat()
            out[rel] = [st.st_size, int(st.st_mtime)]
    om = root / "official_models"
    out["_official_models_dirs"] = sorted(p.name for p in om.iterdir() if p.is_dir())
    out["_official_models_max_mtime"] = max(int(f.stat().st_mtime) for f in om.rglob("*") if f.is_file())
    return out


# ------------------------------------------------------------------ probe (item 1, OD12) -- venv side
def _probe() -> int:
    import psutil  # noqa: F401
    base = C.base_config()
    wrapper = C.load_wrapper(base["wrapper_sha256"])
    LOCAL.mkdir(parents=True, exist_ok=True)
    build_log = LOCAL / f"build-vl-{os.getpid()}.log"
    t0 = time.time()
    gpu0 = C.gpu_used_mib()
    pipeline = B.build_logged(wrapper, "vl", "en", wrapper.pick_device("gpu"), build_log)
    load_s = round(time.time() - t0, 3)
    txt = build_log.read_bytes().decode("utf-8", "replace")
    models = list(dict.fromkeys(B.MODEL_LINE.findall(txt)))
    dl = [ln.strip()[:300] for ln in txt.splitlines() if re.search(r"download", ln, re.I) and "Using cached files" not in ln and "ccache" not in ln]
    res = {"at": iso(), "pid": os.getpid(), "gpu_before_mib": gpu0, "load_seconds": load_s, "models": models, "download_lines": dl,
           "load_warnings": sorted({ln.strip()[:300] for ln in txt.splitlines() if re.search(r"warn", ln, re.I)}),
           "after_load": B.cuda_cleanup(), "build_log": build_log.name, "pages": []}
    if models != MODELS or dl:
        res["stop"] = "build log: models or download lines differ"
        C.write_json(LOCAL / "summary.json", res)
        return 2
    for a, p in PROBE:
        runs = [r for r in sorted(C.TRIALS.glob(f"*-{a}-*-a*")) if (m := C.load_manifest(r))["status"] == "complete"
                and m.get("base_config_hash") in ("d3edac7b", FROZEN_BASE)
                and any(x["page"] == p and x["readers"].get("vl", {}).get("status") == "ok" for x in m["pages"])]
        run = runs[-1]
        m = C.load_manifest(run)
        entry = next(x for x in m["pages"] if x["page"] == p)
        one = {"anchor": a, "page": p, "run": run.name, "render_dpi": entry["render"]["dpi"]}
        try:
            png = B.ensure_render(m, entry)
            one["render_sha256_equal"] = C.sha256_file(png) == entry["render"]["png_sha256"]
        except Exception as exc:  # noqa: BLE001
            one.update(result="STOP: render", error=str(exc))
            res["pages"].append(one)
            continue
        out = LOCAL / "out" / f"{a}-p{p}"
        s = time.time()
        predict_odb(pipeline, png, out)
        one["wall_s"] = round(time.time() - s, 2)
        one["gpu_after_cleanup"] = B.cuda_cleanup()
        fz = C.page_dir(run, "vl", p)
        md_f, md_n = sorted(fz.glob("*.md")), sorted(out.glob("*.md"))
        one["markdown_identical"] = len(md_f) == 1 and len(md_n) == 1 and md_f[0].read_bytes() == md_n[0].read_bytes()
        jf, jn = C.read_json(sorted(fz.glob("*_res.json"))[0]), C.read_json(sorted(out.glob("*_res.json"))[0])
        jf.pop("input_path", None)
        jn.pop("input_path", None)
        one["json_identical"] = jf == jn
        one["model_settings_equal"] = jn.get("model_settings") == FROZEN_SETTINGS
        cf = {x.relative_to(fz).as_posix(): C.sha256_file(x) for x in (fz / "imgs").rglob("*") if x.is_file()} if (fz / "imgs").is_dir() else {}
        cn = {x.relative_to(out).as_posix(): C.sha256_file(x) for x in (out / "imgs").rglob("*") if x.is_file()} if (out / "imgs").is_dir() else {}
        one["crops_identical"] = cf == cn
        one["crops"] = len(cf)
        lab_f = [b["block_label"] for b in jf.get("parsing_res_list", [])]
        lab_n = [b["block_label"] for b in jn.get("parsing_res_list", [])]
        one["same_form"] = lab_f == lab_n
        one["chars"] = len(re.sub(r"\s", "", md_n[0].read_text(encoding="utf-8"))) if md_n else 0
        if not one["markdown_identical"] and md_f and md_n:
            t1, t2 = md_f[0].read_bytes(), md_n[0].read_bytes()
            i = next((k for k in range(min(len(t1), len(t2))) if t1[k] != t2[k]), min(len(t1), len(t2)))
            one["first_divergence"] = {"byte": i, "frozen": t1[max(0, i - 80):i + 80].decode("utf-8", "replace"), "now": t2[max(0, i - 80):i + 80].decode("utf-8", "replace")}
        ident = one["markdown_identical"] and one["json_identical"] and one["crops_identical"]
        stop = (not one["render_sha256_equal"]) or one["chars"] < 20 or not one["same_form"]
        one["result"] = "STOP" if stop else ("identical" if ident else "different, same form (finding)")
        res["pages"].append(one)
    del pipeline
    res["end_cleanup"] = B.cuda_cleanup()
    res["identical"] = sum(1 for x in res["pages"] if x.get("result") == "identical")
    res["stops"] = [f"{x['anchor']} p{x['page']}" for x in res["pages"] if str(x.get("result", "")).startswith("STOP")]
    C.write_json(LOCAL / "summary.json", res)
    print(json.dumps({k: v for k, v in res.items() if k != "load_warnings"}, default=str))
    return 0 if not res["stops"] else 2


def cmd_probe() -> dict:
    before = C.gpu_used_mib()
    r = venv([str(Path(__file__).resolve()), "_probe"], timeout=7200)
    LOGS.mkdir(parents=True, exist_ok=True)
    C.atomic_write(LOGS / f"probe-{now().strftime('%Y%m%d-%H%M%S')}.log", r.stdout + b"\n--- stderr ---\n" + r.stderr)
    g = gpu_check("probe child exit")
    s = rj(LOCAL / "summary.json") or {}
    s.update(rc=r.returncode, gpu_before_child_mib=before, gpu_check_after=g, gpu_after_mib=C.gpu_used_mib())
    C.write_json(LOCAL / "summary.json", s)
    return {k: v for k, v in s.items() if k != "load_warnings"}


# ------------------------------------------------------------------ input map (item 2, OD3)
def cmd_inputmap() -> dict:
    import warnings
    from PIL import Image
    names = sorted(x.name for x in INPUTS.iterdir() if x.is_file())
    imgs = {}
    Image.MAX_IMAGE_PIXELS = None  # reading the header only; the engine decodes with OpenCV, not Pillow
    for name in names:
        data = (INPUTS / name).read_bytes()
        with warnings.catch_warnings(record=True) as wl:
            warnings.simplefilter("always")
            with Image.open(INPUTS / name) as im:
                try:
                    ori = im.getexif().get(0x0112)
                except Exception:  # noqa: BLE001
                    ori = None
                fmt, size, mode = im.format, list(im.size), im.mode
        imgs[name] = {"source": f"anchor/omnidocbench/aa1ee96d/inputs/images/{name}", "image_sha256": hashlib.sha256(data).hexdigest(),
                      "bytes": len(data), "format": fmt, "mode": mode, "size_px": size, "pixels": size[0] * size[1],
                      "exif_orientation": ori, "warnings": [str(x.message) for x in wl]}
    largest = max(imgs, key=lambda n: imgs[n]["pixels"])
    res = {"created_at": iso(), "rule": "OD3 (a): the pipeline gets the absolute path of each ODB image, unchanged (no resize, re-encode, crop or copy); "
                                         "PaddleX decodes the file by content with OpenCV (EXIF orientation applied by OpenCV's default). "
                                         "Format, size and EXIF here are read with Pillow (header only).",
           "count": len(imgs), "formats": dict(Counter(r["format"] for r in imgs.values())), "modes": dict(Counter(r["mode"] for r in imgs.values())),
           "exif_not_1": sorted(n for n, r in imgs.items() if r["exif_orientation"] not in (None, 1)),
           "exif_values": dict(Counter(str(r["exif_orientation"]) for r in imgs.values())),
           "largest": largest, "largest_pixels": imgs[largest]["pixels"], "opencv_default_limit": 2 ** 30,
           "over_opencv_limit": sorted(n for n, r in imgs.items() if r["pixels"] > 2 ** 30),
           "format_ext_mismatch": sorted(n for n, r in imgs.items() if (r["format"] or "").lower().replace("jpeg", "jpg") != Path(n).suffix.lower().lstrip(".").replace("jpeg", "jpg")),
           "duplicate_stems": sorted(k for k, v in Counter(stem(n) for n in imgs).items() if v > 1),
           "warnings": sorted(n for n, r in imgs.items() if r["warnings"]), "images": imgs}
    C.write_json(INPUT_MAP, res)
    return {k: v for k, v in res.items() if k != "images"}


def cmd_pilot_names() -> dict:
    im = C.read_json(INPUT_MAP)
    names = sorted(im["images"])[:30]
    if im["largest"] not in names:
        names.append(im["largest"])
    PILOT.mkdir(parents=True, exist_ok=True)
    (PILOT / "pilot-names.txt").write_text("\n".join(names) + "\n", encoding="utf-8")
    return {"names": len(names), "formats": dict(Counter(im["images"][n]["format"] for n in names)), "largest": im["largest"]}


# ------------------------------------------------------------------ supervisor (items 2, 3)
class Monitor(threading.Thread):
    """Samples nvidia-smi memory.used and the Windows shared GPU memory (ovisocr3_common.gpu_shared_mib, a reader only)
    every 10 s. No spill guard (OD16); shared memory above 2,048 MiB on 2 reads in a row is logged with the page."""

    def __init__(self, path: Path, current_file: Path):
        super().__init__(daemon=True)
        self.path, self.current_file = path, current_file
        self.stop_ev = threading.Event()
        self.high = 0
        self.noted = set()
        import ovisocr3_common as OC  # noqa: E402
        self.shared = OC.gpu_shared_mib

    def run(self):
        while not self.stop_ev.is_set():
            try:
                sh = self.shared()
                rec = {"at": iso(), "gpu_mib": C.gpu_used_mib(), "shared_mib": sh and sh.get("shared_mib"), "dedicated_mib": sh and sh.get("dedicated_mib")}
                cur = rj(self.current_file) or {}
                rec["page"] = cur.get("name")
                if (rec["shared_mib"] or 0) > SHARED_NOTE_MIB:
                    self.high += 1
                    if self.high >= 2 and rec["page"] not in self.noted:
                        self.noted.add(rec["page"])
                        rec["event"] = "SHARED_HIGH"
                        log(f"FINDING (OD16): shared GPU memory {rec['shared_mib']} MiB above {SHARED_NOTE_MIB} MiB on 2 reads in a row, page {rec['page']} (not stopped)")
                else:
                    self.high = 0
                with open(self.path, "ab") as fh:
                    fh.write((json.dumps(rec) + "\n").encode())
            except Exception:  # noqa: BLE001
                pass
            self.stop_ev.wait(10)


def monitor_peaks(paths: list) -> dict:
    g, sh = [], []
    for p in paths:
        if Path(p).is_file():
            for line in Path(p).read_bytes().decode("utf-8", "replace").splitlines():
                try:
                    s = json.loads(line)
                except ValueError:
                    continue
                if s.get("gpu_mib"):
                    g.append(s["gpu_mib"])
                if s.get("shared_mib") is not None:
                    sh.append(s["shared_mib"])
    return {"peak_vram_mib": max(g) if g else None, "peak_shared_mib": max(sh) if sh else None, "samples": len(g)}


def take_lock(cmd: str) -> None:
    if LOCK.is_file():
        lk = C.read_json(LOCK)
        if pid_alive(int(lk.get("pid") or 0)):
            raise RuntimeError(f"supervisor alive pid {lk['pid']}")
        log(f"stale lock pid {lk.get('pid')} removed")
        LOCK.unlink()
    C.write_json(LOCK, {"pid": os.getpid(), "command": cmd, "started_at": iso()})


def child_process_record(t_child: float) -> dict | None:
    """The venv python.exe is a launcher: the child's own PID differs from Popen's PID. Take the process record that the
    child wrote after this child started (newest first)."""
    recs = sorted((f for f in (STATE / "process").glob("*.json") if f.stat().st_mtime >= t_child - 1), key=lambda f: f.stat().st_mtime)
    return rj(recs[-1]) if recs else None


def tail(path: Path, n: int = 40) -> list:
    return path.read_bytes().decode("utf-8", "replace").splitlines()[-n:] if path.is_file() else []


def cmd_run(limit, names_file, tag: str) -> int:
    names = select_names(limit, names_file)
    free_e, free_c = shutil.disk_usage(REPO).free / 1e9, shutil.disk_usage("C:\\").free / 1e9
    if free_e < 20 or free_c < 20:
        log(f"DISK LOW E: {free_e:.1f} GB / C: {free_c:.1f} GB free; run not started")
        return 2
    take_lock(f"run {tag}")
    for d in (STATE / "attempts", STATE / "failed", STATE / "process", LOGS, PAGES):
        d.mkdir(parents=True, exist_ok=True)
    runs_log = TMPO / "runs.jsonl"
    rc, last_fail, no_progress, children = 0, None, 0, 0
    pending = [n for n in names if page_state(n) == "pending"]
    log(f"RUN START {tag}: {len(pending)} of {len(names)} pages pending; base config {C.config_hash(C.base_config())}; free E: {free_e:.0f} GB, C: {free_c:.0f} GB; GPU {C.gpu_used_mib()} MiB")
    # partial folders from an interrupted child are not results
    for p in PAGES.glob("*.partial"):
        shutil.rmtree(p, ignore_errors=True)
    try:
        while True:
            pending = [n for n in names if page_state(n) == "pending"]
            if not pending:
                break
            stamp = now().strftime("%Y%m%d-%H%M%S")
            nf, ff, cf = STATE / "child-names.txt", STATE / "child-fail.json", STATE / "current.json"
            nf.write_text("\n".join(pending) + "\n", encoding="utf-8")
            ff.unlink(missing_ok=True)
            cf.unlink(missing_ok=True)
            out_log = LOGS / f"child-{stamp}.log"
            mon_f = LOGS / f"monitor-{stamp}.jsonl"
            before = C.gpu_used_mib()
            done0 = sum(1 for n in names if page_state(n) == "done")
            env = dict(os.environ, **CHILD_ENV)
            with open(out_log, "ab") as fh:
                proc = subprocess.Popen([str(C.VENV_PY), "-B", str(Path(__file__).resolve()), "_child", "--names", str(nf), "--fail-file", str(ff),
                                         "--current", str(cf)], stdout=fh, stderr=subprocess.STDOUT, env=env, creationflags=NO_WINDOW, cwd=str(REPO))
            children += 1
            t_child = time.time()
            mon = Monitor(mon_f, cf)
            mon.start()
            stalled = None
            last_done, last_t = done0, time.time()
            while proc.poll() is None:
                time.sleep(10)
                cur = rj(cf)
                if cur and cur.get("name") and cur.get("started"):
                    if time.time() - cur["started"] > STALL_S:
                        stalled = cur["name"]
                elif time.time() - last_t > STALL_S + 600:  # load hang
                    stalled = "(load)"
                if stalled:
                    subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True)
                    proc.wait(timeout=120)
                    break
            code = proc.returncode
            mon.stop_ev.set()
            mon.join(timeout=30)
            gc_ = gpu_check(f"child {proc.pid} exit")
            after = C.gpu_used_mib()
            done1 = sum(1 for n in names if page_state(n) == "done")
            fail = rj(ff)
            if stalled and stalled != "(load)":
                fail = {"kind": "stall", "name": stalled, "error": f"stall: no page written for {STALL_S} s; child stopped", "at": iso()}
            elif stalled:
                fail = {"kind": "load", "error": "stall during pipeline load"}
            pk = monitor_peaks([mon_f])
            rec = {"tag": tag, "child_pid": proc.pid, "exit": code, "pages_done": done1 - done0, "gpu_before_mib": before, "gpu_after_mib": after,
                   "gpu_check": gc_, "log": out_log.name, "monitor": mon_f.name, "fail": fail and {k: fail.get(k) for k in ("kind", "name", "error")},
                   "process": child_process_record(t_child), **pk, "ended": iso()}
            with open(runs_log, "ab") as fh:
                fh.write((json.dumps(rec, default=str) + "\n").encode())
            if gc_.get("rc") != 0:
                raise RuntimeError(f"GPU memory held after child exit and not stopped: {gc_}")
            if done1 > done0:
                no_progress = 0
            if code == 0 and not stalled:
                if [n for n in names if page_state(n) == "pending"] and done1 == done0:
                    no_progress += 1
                continue
            if (fail or {}).get("kind") == "load" or code == B.EXIT_LOAD:
                raise RuntimeError(f"pipeline failed to load (EXIT_LOAD): {(fail or {}).get('error')}; baseline {before} MiB; log tail: {tail(out_log, 15)}")
            name = (fail or {}).get("name")
            if not name:
                raise RuntimeError(f"child exit {code} with no fail record; log tail: {tail(out_log, 15)}")
            att = rj(STATE / "attempts" / f"{stem(name)}.json") or []
            att.append({"child_pid": proc.pid, "at": iso(), "kind": fail["kind"], "error": fail["error"], "exit": code, "log": out_log.name})
            C.write_json(STATE / "attempts" / f"{stem(name)}.json", att)
            log(f"ENGINE ERROR {name}: {fail['kind']}: {fail['error'][:300]}; child {proc.pid} exit {code}; fresh child next")
            if last_fail == name:
                C.write_json(STATE / "failed" / f"{stem(name)}.json", {"image": name, "errors": att[-2:], "log_tail": tail(out_log), "at": iso()})
                log(f"PAGE FAILED {name}: failed in two consecutive fresh processes; recorded failed; run continues")
                last_fail = None
            else:
                last_fail = name
            no_progress += 1 if done1 == done0 else 0
            if no_progress > 6:
                raise RuntimeError("more than 6 child restarts with no page done in between")
    except BaseException as e:  # noqa: BLE001
        rc = 1
        log(f"RUN STOPPED {tag}: {type(e).__name__}: {e}")
    finally:
        if rc == 0:
            log(f"RUN COMPLETE {tag}: {json.dumps(status(names))}; children {children}")
        if LOCK.is_file() and (rj(LOCK) or {}).get("pid") == os.getpid():
            LOCK.unlink()
    return rc


def detached(argv: list, logname: str) -> int:
    TMPO.mkdir(parents=True, exist_ok=True)
    logf = open(TMPO / logname, "ab")
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8")
    p = subprocess.Popen([sys.executable, "-X", "utf8", "-B", str(Path(__file__).resolve()), *argv], stdout=logf, stderr=subprocess.STDOUT,
                         stdin=subprocess.DEVNULL, env=env, creationflags=DETACHED, cwd=str(REPO))
    print(json.dumps({"pid": p.pid}))
    return 0


def cmd_wait(lock: Path) -> int:
    time.sleep(20)
    while lock.is_file() and pid_alive(int((rj(lock) or {}).get("pid") or 0)):
        time.sleep(60)
    lines = PROGRESS.read_bytes().decode("utf-8").splitlines()
    print("\n".join(lines[-8:]))
    return 0 if lines and "COMPLETE" in lines[-1] else 1


def cmd_progress() -> dict:
    names = all_names()
    walls = []
    for n in names:
        j = page_dir(n) / "page.json"
        if j.is_file():
            walls.append(C.read_json(j)["wall_s"])
    st = status(names)
    spp = sum(walls) / len(walls) if walls else None
    lk = rj(LOCK)
    return {**st, "mean_wall_s": spp and round(spp, 2), "eta_h": spp and round(st["pending"] * spp / 3600, 2),
            "supervisor": lk and {**lk, "alive": pid_alive(int(lk.get("pid") or 0))}}


# ------------------------------------------------------------------ exports and checks (item 4)
IMG_MD = re.compile(r"!\[[^\]]*\]\([^)]*\)")
IMG_TAG = re.compile(r"<img\b[^>]*>", re.I)
TAG = re.compile(r"<[^>]+>")


def plain_md(name: str) -> Path:
    fs = sorted((page_dir(name) / "plain").glob("*.md"))
    if len(fs) != 1:
        raise RuntimeError(f"{name}: {len(fs)} plain Markdown files")
    return fs[0]


def pretty_md(name: str) -> Path:
    fs = sorted(page_dir(name).glob("*.md"))
    if len(fs) != 1:
        raise RuntimeError(f"{name}: {len(fs)} pretty Markdown files")
    return fs[0]


def same_blocks(a: str, b: str) -> dict:
    """§2: strip HTML wrappers (every tag, so also table tags) and image tags from both, normalise white space."""
    def n(s):
        s = IMG_TAG.sub(" ", IMG_MD.sub(" ", s))
        return re.sub(r"\s+", " ", TAG.sub(" ", s)).strip()
    def n_keep_tables(s):  # stricter: only <div>, <center>, <p> wrappers and image tags removed; table HTML kept
        s = IMG_TAG.sub(" ", IMG_MD.sub(" ", s))
        s = re.sub(r"</?(div|center|p)\b[^>]*>", " ", s, flags=re.I)
        s = re.sub(r"<(table|tr|td|th|tbody|thead)\b[^>]*>", lambda m: f"<{m.group(1).lower()}>", s, flags=re.I)
        return re.sub(r"\s+", " ", s).strip()
    na, nb = n(a), n(b)
    return {"equal_text": na == nb, "equal_tables_kept": n_keep_tables(a) == n_keep_tables(b), "raw_equal": a == b,
            "len_plain": len(a), "len_pretty": len(b)}


def cmd_compare(names_file=None, out_path: Path | None = None) -> dict:
    names = select_names(None, names_file)
    per = []
    for n in names:
        if page_state(n) != "done":
            continue
        a, b = plain_md(n).read_text(encoding="utf-8"), pretty_md(n).read_text(encoding="utf-8")
        per.append({"image": n, **same_blocks(a, b)})
    diff = [x["image"] for x in per if not x["equal_text"]]
    diff2 = [x["image"] for x in per if not x["equal_tables_kept"]]
    res = {"at": iso(), "pages": len(per), "pages_differ_text": len(diff), "pages_differ_tables_kept": len(diff2), "pages_raw_equal": sum(x["raw_equal"] for x in per),
           "differing_text": diff, "differing_tables_kept": diff2[:200],
           "rule": "plain (pretty=False) vs pretty (pretty=True): Markdown images and <img> tags removed; equal_text: every HTML tag removed, white "
                   "space normalised; equal_tables_kept: only div/center/p wrappers removed and table-tag attributes dropped", "per_page": per}
    C.write_json(out_path or (TMPO / "pred" / "plain-vs-pretty.json"), res)
    return res


def cmd_export(limit, names_file) -> dict:
    tag = "pilot-vl" if (limit or names_file) else "vl"
    out = TMPO / "pred" / tag
    out.mkdir(parents=True, exist_ok=True)
    names = select_names(limit, names_file)
    want = {stem(n) + ".md" for n in names}
    if len(want) != len(names):
        raise SystemExit("an image name does not map to one prediction file name")
    stale = [p.name for p in out.iterdir() if p.name not in want]
    for s in stale:
        (out / s).unlink()
    rec = {"input": tag, "rule": "OD2: plain/<stem>.md (save_to_markdown pretty=False) of each page, unchanged", "pages": len(names), "written": 0,
           "missing": [], "removed_stale": stale, "files": {}}
    for n in names:
        dst = out / (stem(n) + ".md")
        if page_state(n) != "done":
            dst.unlink(missing_ok=True)
            rec["missing"].append(n)
            continue
        data = plain_md(n).read_bytes()
        C.atomic_write(dst, data)
        rec["written"] += 1
        rec["files"][dst.name] = hashlib.sha256(data).hexdigest()
    rec["folder_sha256"] = hashlib.sha256(json.dumps(rec["files"], sort_keys=True).encode()).hexdigest()
    rec["code_sha256"] = code_hashes()
    C.write_json(TMPO / "pred" / f"export-{tag}.json", rec)
    return {k: rec[k] for k in ("input", "pages", "written", "folder_sha256")} | {"missing": len(rec["missing"]), "removed_stale": len(stale)}


def cmd_census(inp: str) -> dict:
    sys.path.insert(0, str(EV))
    from mineru_odb import md_tables_to_html  # noqa: E402  (OD15: imported, not copied)
    folder = TMPO / "pred" / inp
    per = {}
    files = sorted(folder.glob("*.md"))
    for f in files:
        k = md_tables_to_html(f.read_text(encoding="utf-8"))[1]
        if k:
            per[f.name] = k
    res = {"input": inp, "at": iso(), "files": len(files), "pipe_tables": sum(per.values()), "pages_with_pipe_tables": len(per), "per_page": per,
           "counter": "mineru_odb.md_tables_to_html(text)[1]"}
    C.write_json(TMPO / "pred" / f"census-{inp}.json", res)
    return res


def cmd_outcheck(inp: str = "vl") -> dict:
    names = all_names()
    out = TMPO / "pred" / inp
    bad, empty_files = [], []
    for n in names:
        f = out / (stem(n) + ".md")
        if f.is_file() and f.stat().st_size > 0:
            continue
        if f.is_file() and page_state(n) == "done":
            empty_files.append(n)  # the pipeline wrote an empty Markdown body (counted apart, §2)
            continue
        bad.append({"image": n, "file": "missing" if not f.is_file() else "0 bytes", "state": page_state(n),
                    "failed": rj(STATE / "failed" / f"{stem(n)}.json"), "attempts": rj(STATE / "attempts" / f"{stem(n)}.json")})
    st = status(names)
    res = {"input": inp, "pages": len(names), "missing_or_0_byte": len(bad), "limit": len(names) * 0.01, "list": bad,
           "empty_markdown_written_by_pipeline": empty_files, "failed_pages": st["failed"], "pending": st["pending"],
           "ok": len(bad) <= len(names) * 0.01 and st["pending"] == 0}
    C.write_json(TMPO / "pred" / f"outcheck-{inp}.json", res)
    return res


# ------------------------------------------------------------------ manifest and flags (S6)
def page_flags(md: str) -> dict:
    sys.path.insert(0, str(CODE4))
    import teleocr_batch as TB  # the repetition rule of the earlier ODB runs (imported, not copied)
    rep = TB.repetition(md)
    chars = len(re.sub(r"\s", "", md))
    return {"chars": chars, "empty": chars < 20, "repetition": bool(rep["line_flag"] or rep["window_flag"]), "repetition_detail": rep}


WARN_RX = re.compile(r"warn|error|imread|libpng|corrupt|decompress", re.I)


def cmd_manifest(names: list | None = None, out: Path | None = None) -> dict:
    names = names or all_names()
    st = status(names)
    walls, labels, failed, recovered = [], Counter(), [], []
    flagged = {"empty": [], "repetition": [], "empty_pretty_form": [], "repetition_pretty_form": [], "empty_trial_rule": []}
    settings_diff, gpu_alloc, gpu_res, rss_peak, fmts = [], [], [], 0, Counter()
    for n in names:
        s = page_state(n)
        if s == "failed":
            failed.append(rj(STATE / "failed" / f"{stem(n)}.json"))
            continue
        if s != "done":
            continue
        pj = C.read_json(page_dir(n) / "page.json")
        walls.append(pj["wall_s"])
        fmts[pj["format"]] += 1
        if pj.get("previous_errors"):
            recovered.append({"image": n, "errors": [{k: x.get(k) for k in ("kind", "error", "child_pid")} for x in pj["previous_errors"]]})
        g = pj.get("gpu_after_cleanup") or {}
        if "allocated_mib" in g:
            gpu_alloc.append(g["allocated_mib"])
            gpu_res.append(g["reserved_mib"])
        rss_peak = max(rss_peak, pj.get("process_peak_wset_mib") or 0)
        rjs = C.read_json(sorted(page_dir(n).glob("*_res.json"))[0])
        if rjs.get("model_settings") != FROZEN_SETTINGS:
            settings_diff.append(n)
        labels.update(b["block_label"] for b in rjs.get("parsing_res_list", []))
        f = page_flags(plain_md(n).read_text(encoding="utf-8"))
        fp = page_flags(pretty_md(n).read_text(encoding="utf-8"))  # same form as the frozen local Markdown (S6 comparison)
        for k in ("empty", "repetition"):
            if f[k]:
                flagged[k].append(n)
            if fp[k]:
                flagged[k + "_pretty_form"].append(n)
        if B.nchars(B.norm(pretty_md(n).read_text(encoding="utf-8"))) == 0:  # the trial's empty_readers:vl rule (merge_page), imported
            flagged["empty_trial_rule"].append(n)
    runs = [json.loads(ln) for ln in (TMPO / "runs.jsonl").read_bytes().decode("utf-8").splitlines()] if (TMPO / "runs.jsonl").is_file() else []
    if out is None:
        runs = [r for r in runs if r.get("tag") == "full" or r.get("tag") == "pilot"]
    pk = monitor_peaks([LOGS / r["monitor"] for r in runs])
    loads = [(r.get("process") or {}).get("load_seconds") for r in runs if r.get("process")]
    warns, warn_lines = Counter(), []
    for r in runs:
        for line in tail(LOGS / r["log"], 10 ** 9):
            if WARN_RX.search(line) and not line.startswith("[child"):
                key = re.sub(r"\d+", "#", line.strip())[:160]
                warns[key] += 1
    for k, v in warns.most_common(40):
        warn_lines.append(f"{v} x {k}")
    stats = lambda xs: xs and {"mean": round(sum(xs) / len(xs), 1), "max": max(xs), "min": min(xs)}  # noqa: E731
    sw = sorted(walls)
    ec = rj(TMPO / "engine-check.json") or {}
    man = {
        "service": "paddle-ocr (PaddleOCR-VL-1.6 in PaddleOCRVL, native Paddle backend)", "reader": "vl", "dataset": "OmniDocBench aa1ee96d (1651 pages)",
        "base_config_hash": C.config_hash(C.base_config()), "environment": (ec.get("venv") or {}).get("environment"), "versions": ec.get("versions"),
        "wrapper": {"path": str(C.WRAPPER), "sha256": ec.get("wrapper_sha256")}, "agents_md": {"path": str(C.AGENTS_MD), "sha256": ec.get("agents_md_sha256")},
        "models": ec.get("models"), "model_settings_frozen": FROZEN_SETTINGS, "pages_model_settings_differ": settings_diff,
        "predict_addition": {"code": PREDICT_ADDITION, "function_source": predict_source(), "function_sha256": hashlib.sha256(predict_source().encode()).hexdigest()},
        "child_env": CHILD_ENV, "image_input": (rj(INPUT_MAP) or {}).get("rule"),
        "counts": st, "failed_pages": failed, "pages_with_errors_then_ok": recovered, "recovered_crashes": len(recovered),
        "children": len(runs), "child_exits": dict(Counter(str(r.get("exit")) for r in runs)), "stall_stops": [r["fail"] for r in runs if (r.get("fail") or {}).get("kind") == "stall"],
        "flags": {k: len(v) for k, v in flagged.items()}, "flagged_pages": flagged, "block_labels": dict(labels.most_common()), "formats": dict(fmts),
        "seconds_per_page": {"mean": round(sum(walls) / len(walls), 3) if walls else None, "median": sw[len(sw) // 2] if sw else None,
                             "p95": sw[min(len(sw) - 1, int(round(0.95 * (len(sw) - 1))))] if sw else None,
                             "basis": "wall_s per finished page in the child (predict + both saves; cleanup after); load excluded (the trial's basis)"},
        "gpu_hours": round(sum(walls) / 3600, 2), "load_seconds": loads,
        "gpu_after_cleanup_mib": {"allocated": stats(gpu_alloc), "reserved": stats(gpu_res)},
        "peak_vram_mib": pk["peak_vram_mib"], "peak_shared_mib": pk["peak_shared_mib"], "peak_process_ram_mib": rss_peak, "monitor_samples": pk["samples"],
        "gpu_baselines_mib": [r.get("gpu_before_mib") for r in runs], "child_log_matches": warn_lines,
        "paddlex_home_listing_now": paddlex_home_listing(), "local_run": LOCAL_RUN, "code_sha256": code_hashes(),
        "gold_isolation": "engine side receives only absolute paths of anchor/omnidocbench/aa1ee96d/inputs/images/; no gold path", "created_at": iso(),
    }
    C.write_json(out or (TRIALO / "manifest.json"), man)
    return {k: man[k] for k in ("counts", "seconds_per_page", "recovered_crashes", "children", "child_exits", "flags", "block_labels", "formats",
                                "gpu_after_cleanup_mib", "peak_vram_mib", "peak_shared_mib", "peak_process_ram_mib", "load_seconds")} | {
        "failed": len(failed), "settings_differ": len(settings_diff), "stall_stops": len(man["stall_stops"]), "log_matches": warn_lines[:15]}


def cmd_local_counts() -> dict:
    """S6: empty and repetition on the frozen local `vl` Markdown (current reading per page), same rule as on ODB. CPU only."""
    base, langs = C.base_config(), C.languages()
    pred_base = C.predecessor_base(base)
    pages = flagged_e = flagged_r = 0
    er, rr = [], []
    for a in C.ALL_IDS:
        cur = {}
        for run, m in B.anchor_layers(a, base, langs, pred_base):
            for p in m["pages"]:
                if p["readers"].get("vl", {}).get("status") == "ok":
                    cur[p["page"]] = run
        for p, run in sorted(cur.items()):
            md = "\n".join(f.read_bytes().decode("utf-8") for f in sorted(C.page_dir(run, "vl", p).glob("*.md")))
            f = page_flags(md)
            pages += 1
            if f["empty"]:
                flagged_e += 1
                er.append(f"{a} p{p}")
            if f["repetition"]:
                flagged_r += 1
                rr.append(f"{a} p{p}")
    res = {"at": iso(), "pages": pages, "empty": flagged_e, "repetition": flagged_r, "empty_pages": er, "repetition_pages": rr,
           "rule": "the same page_flags() as on ODB, on the frozen pretty=True Markdown (the trial saved only that form)"}
    C.write_json(TMPO / "local-counts.json", res)
    return {k: v for k, v in res.items() if k not in ("empty_pages", "repetition_pages")} | {"repetition_pages": rr[:20]}


# ------------------------------------------------------------------ evals (item 4, OD14) and chain
def fallbacks(run_dir: Path) -> dict:
    s = sorted((run_dir / "result").glob("*_run_summary.json"))
    if not s:
        return {"error": "no run summary"}
    fb = C.read_json(s[0]).get("stage_execution", {}).get("page_match", {}).get("fallbacks") or {}
    pages = sorted({n for x in fb.values() for n in (x.get("cases") or [])})
    return {"kinds": {k: len(x.get("cases") or []) for k, x in fb.items()}, "pages": pages, "count": len(pages)}


def eval_argv(inp: str, variant: str, limits: tuple, pred: Path | None = None, name: str | None = None, out: Path | None = None) -> list:
    extra = ["--cdm"] if variant == "official" else ["--no-cdm", "--image", ROFIX]
    return [sys.executable, "-X", "utf8", "-B", str(EV / "run_eval.py"), "--name", name or f"{inp}-{variant}", "--pred", str(pred or TMPO / "pred" / inp),
            "--out", str(out or TMPO / "eval"), *extra, "--quick-timeout", str(limits[0]), "--match-timeout", str(limits[1])]


def eval_done(name: str) -> bool:
    sp = TMPO / "eval" / name / "summary.json"
    return sp.is_file() and (rj(sp) or {}).get("rc") == 0


def run_parallel(jobs: list) -> None:
    t0 = time.time()
    procs = []
    LOGS.mkdir(parents=True, exist_ok=True)
    for name, argv in jobs:
        d = TMPO / "eval" / name
        if d.exists():
            shutil.move(str(d), str(TMPO / "eval" / f"_incomplete-{name}-{now().strftime('%H%M%S')}"))
        procs.append((name, subprocess.Popen(argv, stdout=open(LOGS / f"chain-eval-{name}.log", "ab"), stderr=subprocess.STDOUT, cwd=str(REPO), creationflags=NO_WINDOW)))
    fails = []
    for name, p in procs:
        rc = p.wait()
        fb = fallbacks(TMPO / "eval" / name)
        log(f"CHAIN eval-{name}: rc {rc}, {time.time() - t0:.0f} s ({'parallel' if len(jobs) > 1 else 'alone'}); fallbacks {fb.get('count')} {fb.get('pages')}")
        if rc != 0 or not eval_done(name):
            fails.append(name)
    if fails:
        raise RuntimeError(f"evals failed: {fails}")


def gate_eval(inp: str = "vl") -> None:
    name = f"{inp}-official"
    if not eval_done(name) and not (TMPO / "eval" / f"_timeout-{name}").exists():
        log(f"EVALS START ['{name}'] (gate): standard limits {STD_LIMITS[0]}/{STD_LIMITS[1]} s, alone")
        run_parallel([(name, eval_argv(inp, "official", STD_LIMITS))])
    if not (TMPO / "eval" / f"_timeout-{name}").exists():
        fb = fallbacks(TMPO / "eval" / name)
        if fb.get("count"):
            shutil.move(str(TMPO / "eval" / name), str(TMPO / "eval" / f"_timeout-{name}"))
            log(f"OD14 {name}: {fb['count']} fallback pages {fb['pages']}; standard-limit folder kept as _timeout-{name} (gate value); re-run with {LONG_LIMITS[0]}/{LONG_LIMITS[1]} s")
    if (TMPO / "eval" / f"_timeout-{name}").exists() and not eval_done(name):
        run_parallel([(name, eval_argv(inp, "official", LONG_LIMITS))])


def gate_value(inp: str = "vl") -> dict:
    sys.path.insert(0, str(EV))
    import odb_metrics  # noqa: E402
    d = TMPO / "eval" / f"_timeout-{inp}-official"
    d = d if d.exists() else TMPO / "eval" / f"{inp}-official"
    m = odb_metrics.one(d)
    return {"folder": d.name, "overall": m.get("overall"), "metrics": m}


def ci_argv() -> list:
    out = TMPO / "eval"
    v1 = REPO / "tmp" / "v1odb"
    a = [sys.executable, "-X", "utf8", "-B", str(EV / "odb_ci.py"), "--run", f"paddle-vl={out / 'vl-official'}", "--rofix", f"paddle-vl={out / 'vl-rofix'}"]
    info = [("minicpm-B", v1 / "minicpmocr/eval/B-official", v1 / "minicpmocr/eval/B-rofix"),
            ("glm-B-noref", v1 / "glmocr/eval/B-noref-official", v1 / "glmocr/eval/B-noref-rofix"),
            ("lighton-0.8B", v1 / "lightonocr/eval/0.8B-grounding-official", v1 / "lightonocr/eval/0.8B-grounding-rofix"),
            ("mineru-B", v1 / "mineru/eval/B-official", v1 / "mineru/eval/B-rofix"),
            ("oxr-A-nohf", v1 / "oxr/eval/A-nohf-official", v1 / "oxr/eval/A-nohf-rofix"),
            ("tele-A", v1 / "teleocr/eval/A-official", v1 / "teleocr/eval/A-rofix"),
            ("ovis-A", v1 / "ovisocr3/eval/A-official", v1 / "ovisocr3/eval/A-rofix")]
    for nm, o, r in info:
        if not all((d / "summary.json").is_file() and (rj(d / "summary.json") or {}).get("rc") == 0 for d in (o, r)):
            log(f"OD8 information pair with {nm} skipped: eval folder not complete")
            continue
        a += ["--run", f"{nm}={o}", "--rofix", f"{nm}={r}", "--pair", f"paddle-vl,{nm}"]
    return a + ["--n", "10000", "--seed", "0", "--out", str(out / "ci")]


def cmd_chain(evals_only: bool = False) -> int:
    """OD9: run (resumable), manifest, OD2 compare, export, output check, census (OD15), evals (OD14), gate, intervals, metrics.
    A failing step runs again once by itself (owner, MinerU Q2 b); a second failure stops the chain."""
    C.write_json(CHAIN_LOCK, {"pid": os.getpid(), "started_at": iso()})
    py = [sys.executable, "-X", "utf8", "-B"]
    out = TMPO / "eval"
    me = str(Path(__file__).resolve())
    LOGS.mkdir(parents=True, exist_ok=True)

    def sh(name, argv):
        for attempt in (1, 2):
            t0 = time.time()
            with open(LOGS / f"chain-{name}.log", "ab") as f:
                r = subprocess.run(argv, stdout=f, stderr=subprocess.STDOUT, cwd=str(REPO), creationflags=NO_WINDOW)
            log(f"CHAIN {name}: rc {r.returncode}, {time.time() - t0:.0f} s" + (" (retry)" if attempt == 2 else ""))
            if r.returncode == 0:
                return
            if attempt == 1:
                log(f"CHAIN {name}: failed once; running it again (owner, MinerU Q2 b)")
        raise RuntimeError(f"{name} rc {r.returncode} (twice)")

    try:
        log(f"CHAIN START ({'evals only' if evals_only else 'full'}): run; manifest; OD2 compare; export vl; output check; census (OD15); evals (OD14); gate; ci; metrics")
        while LOCK.is_file() and pid_alive(int((rj(LOCK) or {}).get("pid") or 0)):
            time.sleep(60)
        if status()["pending"]:
            if evals_only:
                raise RuntimeError("pending pages; evals-only needs a complete run")
            sh("run", py + [me, "run", "--tag", "full"])
            if status()["pending"]:
                raise RuntimeError(f"pending pages after the run: {status()}")
        if not evals_only:
            sh("manifest", py + [me, "manifest"])
            sh("compare", py + [me, "compare"])
            cp = C.read_json(TMPO / "pred" / "plain-vs-pretty.json")
            log(f"OD2 same-blocks check (all pages): plain vs pretty, tags and images removed: {cp['pages_differ_text']} of {cp['pages']} pages differ; "
                f"with table HTML kept: {cp['pages_differ_tables_kept']} differ")
            sh("export-vl", py + [me, "export"])
        oc = cmd_outcheck("vl")
        log(f"OUTPUT CHECK vl: missing or 0-byte {oc['missing_or_0_byte']} (limit {oc['limit']:.1f}), failed pages {oc['failed_pages']}, pending {oc['pending']}; "
            f"empty Markdown written by the pipeline {len(oc['empty_markdown_written_by_pipeline'])}" + (f"; listed: {[x['image'] for x in oc['list']]}" if oc["list"] else ""))
        if not oc["ok"]:
            raise RuntimeError("output check failed for vl; see tmp/v1odb/paddlevl/pred/outcheck-vl.json")
        cs = cmd_census("vl")
        log(f"CENSUS (OD15) vl: {cs['pipe_tables']} pipe tables on {cs['pages_with_pipe_tables']} pages" + ("; fixed method = official" if cs["pipe_tables"] == 0 else "; vl-html needed"))
        if cs["pipe_tables"]:
            raise RuntimeError("OD15: pipe tables found in vl; the vl-html export and loss check are an operator step (not built into this driver)")
        gate_eval("vl")
        gv = gate_value("vl")
        diff = None if gv["overall"] is None else round(gv["overall"] - PUBLISHED_OVERALL, 2)
        passed = diff is not None and abs(diff) <= 1.0
        log(f"GATE (S5) vl-official ({gv['folder']}): Overall {gv['overall']} vs published {PUBLISHED_OVERALL}, difference {diff}: {'PASS' if passed else 'FAIL'}")
        if not eval_done("vl-rofix"):
            log(f"EVALS START ['vl-rofix']: 3x limits {LONG_LIMITS[0]}/{LONG_LIMITS[1]} s")
            run_parallel([("vl-rofix", eval_argv("vl", "rofix", LONG_LIMITS))])
        sh("ci", ci_argv())
        runs = [str(out / "vl-official"), str(out / "vl-rofix")] + ([str(out / "_timeout-vl-official")] if (out / "_timeout-vl-official").exists() else [])
        sh("metrics", py + [str(EV / "odb_metrics.py"), "--runs", *runs, "--published", "paddleocrvl16", "--json", str(out / "metrics-all.json")])
        log("CHAIN COMPLETE: items 3-5a machine work done; next: timeout re-checks (OD7), gold isolation check, report")
        return 0
    except BaseException as e:  # noqa: BLE001
        log(f"CHAIN STOPPED: {type(e).__name__}: {e}")
        return 1
    finally:
        CHAIN_LOCK.unlink(missing_ok=True)


# ------------------------------------------------------------------ OD7 timeout pages, S3 gold scan
def _per_page(run_dir: Path, el: str) -> dict:
    f = sorted((run_dir / "result").glob(f"*_quick_match_{el}_per_page_edit.json"))
    return C.read_json(f[0]) if f else {}


def cmd_timeouts(run: bool) -> dict:
    out = TMPO / "eval"
    res = {"at": iso(), "evals": {}, "rechecks": {}}
    pages = set()
    for name in ("vl-official", "vl-rofix"):
        first = out / f"_timeout-{name}"
        rec = {"reported": fallbacks(out / name), "standard_limit_gate_folder": fallbacks(first) if first.exists() else None}
        pages |= set(rec["reported"].get("pages") or [])
        pages |= set((rec["standard_limit_gate_folder"] or {}).get("pages") or [])
        res["evals"][name] = rec
    rr = {"pages": sorted(pages), "rechecks": []}
    if run:
        for n in sorted(pages):  # one at a time (owner 18 Nov)
            st_ = Path(n).stem
            pred = TMPO / "pred" / f"timeout1-vl-{st_}"
            shutil.rmtree(pred, ignore_errors=True)
            pred.mkdir(parents=True)
            shutil.copyfile(TMPO / "pred" / "vl" / (st_ + ".md"), pred / (st_ + ".md"))
            nm = f"vl-timeout1-{st_}"
            r = subprocess.run([sys.executable, "-X", "utf8", str(EV / "run_eval.py"), "--name", nm, "--pred", str(pred), "--out", str(out), "--no-cdm",
                                "--quick-timeout", "18000", "--match-timeout", "19800"], capture_output=True, cwd=str(REPO), creationflags=NO_WINDOW)
            tr = out / nm
            one = {"page": n, "rc": r.returncode, "fallbacks": fallbacks(tr)}
            for el in ("text_block", "reading_order"):
                one[el] = {"official": _per_page(out / "vl-official", el).get(n), "recheck": _per_page(tr, el).get(n)}
            rr["rechecks"].append(one)
    res["rechecks"]["vl"] = rr
    C.write_json(out / "timeouts.json", res)
    return res


def cmd_gold_scan() -> dict:
    roots = [TRIALO, LOCAL, PILOT, LOGS, STATE]
    files = [TMPO / x for x in ("input-map.json", "engine-check.json", "supervisor.log", "chain.log", "runs.jsonl", "collection-venv-freeze.txt")]
    hits, word, n = [], [], 0
    for p in [f for r in roots if r.is_dir() for f in r.rglob("*") if f.is_file()] + [f for f in files if f.is_file()]:
        if p.name.startswith("chain-eval") or p.name in ("chain-ci.log", "chain-metrics.log") or "pilot/eval" in p.as_posix() or p.name.startswith("pilot-eval"):
            continue
        n += 1
        if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".pdf"):
            continue
        t = p.read_bytes().decode("utf-8", "replace")
        if "aa1ee96d/gold" in t or "/gold/" in t or "\\gold\\" in t or "\\\\gold\\\\" in t or "OmniDocBench.json" in t:
            hits.append(p.relative_to(REPO).as_posix())
        elif re.search(r"gold", t, re.I):
            word.append(p.relative_to(REPO).as_posix())
    seen = Counter()
    for nm in all_names():
        if page_state(nm) == "done":
            j = C.read_json(sorted(page_dir(nm).glob("*_res.json"))[0])
            seen[Path(j["input_path"]).parent.as_posix()] += 1
    res = {"at": iso(), "files_scanned": n, "gold_path_hits": hits, "word_gold_only": word, "engine_input_folders": dict(seen)}
    C.write_json(TMPO / "gold-scan.json", res)
    return res


# ------------------------------------------------------------------ main
def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("command")
    ap.add_argument("context", nargs="?")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--names")
    ap.add_argument("--tag", default="full")
    ap.add_argument("--fail-file")
    ap.add_argument("--current")
    a = ap.parse_args()
    c = a.command
    J = lambda x, n=12000: print(json.dumps(x, indent=1, default=str, ensure_ascii=False)[:n])  # noqa: E731
    if c == "_child":
        return _child(Path(a.names), Path(a.fail_file), Path(a.current))
    if c == "_gpucheck":
        return _gpucheck(a.context or "check")
    if c == "_venvinfo":
        return _venv_info()
    if c == "_probe":
        return _probe()
    if c == "engine-check":
        J(cmd_engine_check())
    elif c == "probe":
        J(cmd_probe())
    elif c == "inputmap":
        J(cmd_inputmap())
    elif c == "pilot-names":
        J(cmd_pilot_names())
    elif c == "run":
        return cmd_run(a.limit, a.names, a.tag)
    elif c == "launch":
        return detached(["run", *sys.argv[2:]], "supervisor.log")
    elif c == "chain":
        return cmd_chain()
    elif c == "evals":
        return cmd_chain(evals_only=True)
    elif c in ("launch-chain", "launch-evals"):
        return detached(["chain" if c == "launch-chain" else "evals"], "chain.log")
    elif c == "wait":
        return cmd_wait(LOCK)
    elif c == "wait-chain":
        return cmd_wait(CHAIN_LOCK)
    elif c == "status":
        J(status(select_names(a.limit, a.names)))
    elif c == "progress":
        J(cmd_progress())
    elif c == "export":
        J(cmd_export(a.limit, a.names))
    elif c == "compare":
        r = cmd_compare(a.names, (PILOT / "plain-vs-pretty.json") if a.names else None)
        J({k: v for k, v in r.items() if k != "per_page"})
    elif c == "census":
        J({k: v for k, v in cmd_census(a.context or "vl").items() if k != "per_page"})
    elif c == "outcheck":
        J({k: v for k, v in cmd_outcheck(a.context or "vl").items() if k != "list"})
    elif c == "manifest":
        if a.names:
            J(cmd_manifest(select_names(None, a.names), PILOT / "pilot-manifest.json"))
        else:
            J(cmd_manifest())
    elif c == "local-counts":
        J(cmd_local_counts())
    elif c == "timeouts":
        J(cmd_timeouts(run=True), 6000)
    elif c == "timeouts-list":
        J(cmd_timeouts(run=False), 6000)
    elif c == "gold-scan":
        J(cmd_gold_scan(), 6000)
    else:
        raise SystemExit(f"unknown command {c}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
