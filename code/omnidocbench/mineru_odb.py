"""MinerU 4.1.7 (frozen A01-A107 trial engine) on OmniDocBench: batch driver (host side, Python 3.13).

Prompt: eval/prompts/v1-odb-mineru.md. The engine runs in the trial's host venv (tmp/mineru/.venv, Python 3.14.10)
through eval/code/omnidocbench/mineru_odb_worker.py, which imports the frozen trial code (mineru_common, mineru_child,
mineru_adapt) and changes no quality setting. One worker process per configuration loads the models once and parses
each image in turn (prompt §2). This driver (Python 3.13, no engine import) stages the inputs, supervises the worker
(restart, one retry per failed page, stop rule), exports the eval inputs, runs the evals and the intervals.

Image input (prompt §2, OD3): each ODB image is copied byte for byte to tmp/v1odb/mineru/pages/<sha256><original
extension>, and MinerU gets that path. The only source read is anchor/omnidocbench/aa1ee96d/inputs/images/.

    py -3.13 -X utf8 -B eval/code/omnidocbench/mineru_odb.py <command> [--config B|D|C] [--limit N] [--names FILE]
commands: engine-check local-check stage run launch wait adapt export outcheck manifest status chain launch-chain
          evals launch-evals timeouts timeouts-list gold-scan
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
CODE4 = REPO / "step4" / "code"
sys.path.insert(0, str(CODE4))
import mineru_common as C  # noqa: E402  (stdlib only at import time)

EV = REPO / "eval" / "code" / "omnidocbench"
INPUTS = REPO / "anchor" / "omnidocbench" / "aa1ee96d" / "inputs" / "images"
TMPO = REPO / "tmp" / "v1odb" / "mineru"
PAGES = TMPO / "pages"
STAGE_INDEX = TMPO / "stage-index.json"
LOCAL = TMPO / "local-check"
TRIALO = REPO / "trials" / "v1-odb" / "mineru"
DOCO = REPO / "doc" / "trials" / "v1-odb-mineru"
LOCK = TMPO / "lock.json"
WORKER = EV / "mineru_odb_worker.py"
CONFIGS = ["B", "D", "C"]  # OD9 order
FROZEN = {"C": "69e790a9", "B": "c50b0326", "D": "cc53e939"}
INPUTS_EVAL = ["B", "D", "C", "B-vendor"]
LOCAL_RUN = {  # A01-A107 trial (doc/trials/mineru/summary.md), S6
    "B": {"empty": 19, "repetition": 14, "peak_vram_mib": 7720, "peak_ram_gb": 8.4, "s_per_page": 2.10, "failed": 0},
    "D": {"empty": 19, "repetition": 10, "peak_vram_mib": 7903, "peak_ram_gb": 7.6, "s_per_page": 0.85, "failed": 0},
    "C": {"empty": 25, "repetition": 6, "peak_vram_mib": 3465, "peak_ram_gb": 5.9, "s_per_page": 1.11, "failed": 0},
}
STD_LIMITS = (300, 420)
LONG_LIMITS = (900, 1260)  # OD14: three times the standard limits
ROFIX = "nomi-omnidocbench-eval:7ddb8df4-rofix"
AGENT = "claude-code/claude-opus-5-5"

# Redirect the trial helpers' records away from the frozen trial's files.
C.PROGRESS = DOCO / "progress.md"
C.AGENT = AGENT


def log(msg: str) -> None:
    line = f"- {C.now_syd().strftime('%Y-%m-%d %H:%M %z')} [{AGENT}] {msg}\n"
    C.PROGRESS.parent.mkdir(parents=True, exist_ok=True)
    with open(C.PROGRESS, "ab") as fh:
        fh.write(line.encode("utf-8"))


def slog(name: str, msg: str) -> None:
    (TMPO / "logs").mkdir(parents=True, exist_ok=True)
    with open(TMPO / "logs" / f"{name}.log", "ab") as f:
        f.write(f"{C.iso_now()} {msg}\n".encode("utf-8"))


def pid_alive(pid: int) -> bool:
    """Windows: process exists and has not exited (no psutil on the host Python)."""
    if not pid:
        return False
    k = ctypes.windll.kernel32
    h = k.OpenProcess(0x1000, False, int(pid))  # PROCESS_QUERY_LIMITED_INFORMATION
    if not h:
        return False
    try:
        code = ctypes.c_ulong()
        ok = k.GetExitCodeProcess(h, ctypes.byref(code))
        return bool(ok) and code.value == 259  # STILL_ACTIVE
    finally:
        k.CloseHandle(h)


def code_hashes() -> dict:
    h = {f"step4/code/{k}": v for k, v in C.script_hashes().items()}
    for p in (Path(__file__).resolve(), WORKER):
        h[p.relative_to(REPO).as_posix()] = C.sha256_file(p)
    return h


def vpy(args: list, **kw) -> subprocess.CompletedProcess:
    """Run the trial venv's Python with the trial's environment (offline, telemetry off)."""
    return subprocess.run([C.py(), "-X", "utf8", "-B", *args], env=C.child_env(), cwd=str(REPO), capture_output=True, **kw)


def gpu_used() -> int | None:
    return C.gpu_mem_used()


def shared_usage_mib() -> int | None:
    """Windows counter GPU Adapter Memory(*)\\Shared Usage, max over adapters, MiB (as the earlier runs)."""
    ps = ("$s=(Get-Counter '\\GPU Adapter Memory(*)\\Shared Usage' -ErrorAction SilentlyContinue).CounterSamples;"
          "if($s){($s | Measure-Object -Property CookedValue -Maximum).Maximum}")
    try:
        r = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True, timeout=60,
                           creationflags=0x08000000)
        v = r.stdout.strip().splitlines()
        return int(float(v[-1]) / 2**20) if v else None
    except Exception:
        return None


class GpuPeak:
    """Peak GPU memory used (nvidia-smi whole GPU, every 2 s, as the trial) and Windows shared GPU memory (every 10 s)."""

    def __init__(self):
        self.peak = 0
        self.shared_peak = 0
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._loop, daemon=True)
        self._t2 = threading.Thread(target=self._loop_shared, daemon=True)

    def _loop(self):
        while not self._stop.is_set():
            u = gpu_used()
            if u:
                self.peak = max(self.peak, u)
            self._stop.wait(2)

    def _loop_shared(self):
        while not self._stop.is_set():
            s = shared_usage_mib()
            if s:
                self.shared_peak = max(self.shared_peak, s)
            self._stop.wait(10)

    def start(self):
        self._t.start()
        self._t2.start()
        return self

    def stop(self):
        self._stop.set()


# ------------------------------------------------------------------ engine check (item 1)
def cmd_engine_check() -> dict:
    out = {"at": C.iso_now(), "problems": []}
    r = vpy(["-c", "import sys,json;print(json.dumps(sys.version))"])
    out["python"] = json.loads(r.stdout.decode().strip() or "null")
    if not (out["python"] or "").startswith("3.14.10"):
        out["problems"].append(f"python {out['python']}")
    fr = vpy(["-m", "pip", "freeze", "--all"])
    freeze = fr.stdout.decode().replace("\r\n", "\n")
    C.atomic_write_bytes(TMPO / "venv-freeze.txt", freeze.encode("utf-8"))
    out["freeze_sha256"] = C.sha256_bytes(freeze.encode("utf-8"))
    got = {}
    for ln in freeze.splitlines():
        if "==" in ln:
            k, v = ln.split("==", 1)
            got[k.strip().lower().replace("_", "-")] = v.strip()
    want = {}
    for ln in (CODE4 / "mineru_requirements.txt").read_text(encoding="utf-8").splitlines():
        if "==" in ln and not ln.startswith("#"):
            k, v = ln.split("==", 1)
            want[k.strip().lower().replace("_", "-")] = v.strip()
    req_mismatch = {k: [v, got.get(k)] for k, v in want.items() if got.get(k) != v}
    extra = {k: v for k, v in got.items() if k not in want and k not in ("pip",)}
    out["requirements"] = {"pinned": len(want), "mismatch": req_mismatch, "not_in_requirements": extra}
    if req_mismatch:
        out["problems"].append(f"{len(req_mismatch)} packages differ from mineru_requirements.txt")
    t = C.load_templates()
    pk = {k.lower(): v for k, v in t["base"]["packages"].items()}
    pk_mismatch = {k: [v, got.get(k)] for k, v in pk.items() if got.get(k) != v}
    out["request_packages"] = {"pinned": len(pk), "mismatch": pk_mismatch}
    if pk_mismatch:
        out["problems"].append(f"packages differ from mineru_request.json: {pk_mismatch}")
    # MinerU commit: the installed package has no git metadata; the version and the dist-info RECORD are recorded
    r = vpy(["-c", "import importlib.metadata as m,json;d=m.distribution('mineru');print(json.dumps({'version':d.version,"
                   "'direct_url':d.read_text('direct_url.json'),'record_sha256':__import__('hashlib').sha256((d.read_text('RECORD') or '').encode()).hexdigest()}))"])
    out["mineru_dist"] = json.loads(r.stdout.decode().strip() or "{}")
    out["mineru_git_commit_recorded"] = t["base"]["mineru_git_commit"]
    # config file after the path substitution
    out["config_file_redacted"] = C.config_file_redacted()
    if out["config_file_redacted"] != t["base"]["mineru_config_file"]:
        out["problems"].append("MinerU config file differs after substitution")
    out["environment"] = {k: C.child_env().get(k) for k in t["base"]["environment"]}
    for k, v in t["base"]["environment"].items():
        have = out["environment"].get(k)
        if k == "MINERU_CONFIG":
            ok = Path(have).resolve() == (REPO / v).resolve()
        else:
            ok = have == v
        if not ok:
            out["problems"].append(f"environment {k}={have} != {v}")
    # models inventory: every file SHA-256 against the recorded inventory
    inv = C.read_json(C.INVENTORY)
    out["inventory_sha256"] = C.sha256_file(C.INVENTORY)
    if out["inventory_sha256"] != t["base"]["models_inventory_sha256"]:
        out["problems"].append("models inventory file differs")
    r = vpy(["-c", "import sys,json;sys.path.insert(0,'step4/code');import mineru_common as C;print(json.dumps(C.models_inventory()))"])
    now = json.loads(r.stdout.decode().strip() or "{}")
    C.write_json(TMPO / "models-inventory-now.json", now)
    out["inventory_now_sha256"] = C.sha256_bytes(C.json_bytes(now))
    out["inventory_now_equal"] = now == inv
    if now != inv:
        diff = []
        old = {(r_["name"], f["path"]): f for r_ in inv["repos"] for f in r_["files"]}
        new = {(r_["name"], f["path"]): f for r_ in now.get("repos", []) for f in r_["files"]}
        for k in sorted(set(old) | set(new)):
            if old.get(k) != new.get(k):
                diff.append({"file": "/".join(k), "frozen": old.get(k), "now": new.get(k)})
        out["inventory_diff"] = diff
        out["revisions_now"] = {r_["name"]: r_["revision"] for r_ in now.get("repos", [])}
        out["problems"].append(f"models inventory differs ({len(diff)} files)")
    # configuration hashes with the trial code
    hashes = {k: C.config_sha256(C.build_request(k))[:8] for k in FROZEN}
    out["config_hash"] = hashes
    for k, v in FROZEN.items():
        if hashes[k] != v:
            out["problems"].append(f"config hash {k} {hashes[k]} != {v}")
    out["gpu_used_mib"] = gpu_used()
    out["code_sha256"] = code_hashes()
    C.write_json(TMPO / "engine-check.json", out)
    return out


# ------------------------------------------------------------------ local check (item 1, OD12): the trial's probe pages
PROBE_ITEMS = [("A08", ""), ("A01", "1-2"), ("A55", "10-10")]  # 4 pages, as mineru_batch.cmd_probe
TRIAL_PROBE_DIFFS = {"C:A55:p10": "text content", "B:A55:p10": "box coordinates only", "D:A01:p2": "text content"}


def cmd_local_check() -> dict:
    """Each probe item in a fresh process with the frozen per-document child (mineru_batch._run_loose ->
    run_child -> mineru_child.py), then the trial's page comparison against the frozen packages in trials/mineru/."""
    r = vpy([str(EV / "mineru_odb_worker.py"), "local-check", str(LOCAL)], timeout=7200)
    sys.stdout.write(r.stdout.decode("utf-8", "replace")[-6000:])
    sys.stderr.write(r.stderr.decode("utf-8", "replace")[-3000:])
    return C.read_json(LOCAL / "summary.json") if (LOCAL / "summary.json").is_file() else {"error": r.returncode}


# ------------------------------------------------------------------ input step (item 2, OD3)
def cmd_stage() -> dict:
    from PIL import Image
    import PIL
    names = sorted(x.name for x in INPUTS.iterdir() if x.is_file())
    idx = C.read_json(STAGE_INDEX) if STAGE_INDEX.is_file() else {"images": {}}
    t0 = time.time()
    Image.MAX_IMAGE_PIXELS = None  # reading the header size only; MinerU's own limit is not changed (it runs elsewhere)
    for name in names:
        rec = idx["images"].get(name)
        if rec and (PAGES / rec["copy_name"]).is_file():
            continue
        src = INPUTS / name
        data = src.read_bytes()
        sha = C.sha256_bytes(data)
        ext = src.suffix  # original extension, unchanged
        dst = PAGES / f"{sha}{ext}"
        if not dst.is_file():
            C.atomic_write_bytes(dst, data)
        with Image.open(src) as im:
            fmt, mode, (w, h) = im.format, im.mode, im.size
            try:
                ori = im.getexif().get(0x0112)
            except Exception:
                ori = None
        idx["images"][name] = {"source": f"anchor/omnidocbench/aa1ee96d/inputs/images/{name}", "source_sha256": sha,
                               "bytes": len(data), "format": fmt, "mode": mode, "exif_orientation": ori,
                               "original_px": [w, h], "copy_name": dst.name, "copy_path": dst.relative_to(REPO).as_posix()}
    recs = idx["images"]
    idx.update(created_at=C.iso_now(), count=len(recs), pillow=PIL.__version__,
               rule="byte copy of the ODB image to tmp/v1odb/mineru/pages/<sha256><original extension>; no resize, no re-encode, no crop, no EXIF transpose",
               unique_sha=len({r["source_sha256"] for r in recs.values()}),
               extensions=dict(Counter(Path(n).suffix for n in recs)),
               exif_not_1=sorted(n for n, r in recs.items() if r["exif_orientation"] not in (None, 1)),
               largest=max(recs.items(), key=lambda kv: kv[1]["original_px"][0] * kv[1]["original_px"][1])[0],
               seconds=round(time.time() - t0, 1))
    C.write_json(STAGE_INDEX, idx)
    # every copy equals its source
    bad = [n for n, r in recs.items() if C.sha256_file(PAGES / r["copy_name"]) != r["source_sha256"]]
    idx["copy_mismatch"] = bad
    C.write_json(STAGE_INDEX, idx)
    return {k: idx[k] for k in ("count", "unique_sha", "extensions", "exif_not_1", "largest", "pillow", "seconds", "copy_mismatch")}


# ------------------------------------------------------------------ run (items 2, 3, 4)
def page_dir(config: str, name: str) -> Path:
    return TRIALO / config / "pages" / name


def page_state(config: str, name: str) -> str:
    pd = page_dir(config, name)
    if (pd / "meta.json").is_file():
        return "done"
    if (pd / "failed.json").is_file():
        return "failed"
    return "pending"


def all_names() -> list:
    return sorted(C.read_json(STAGE_INDEX)["images"])


def select_names(limit: int | None, names_file: str | None) -> list:
    names = all_names()
    if names_file:
        want = [ln.strip() for ln in Path(names_file).read_text(encoding="utf-8").splitlines() if ln.strip()]
        names = [n for n in want if n in set(names)]
    if limit:
        names = names[:limit]
    return names


def take_lock(cmd: str) -> None:
    if LOCK.is_file():
        lk = C.read_json(LOCK)
        if pid_alive(int(lk.get("pid") or 0)):
            raise RuntimeError(f"supervisor alive pid {lk['pid']}")
        log(f"stale lock pid {lk.get('pid')} removed")
        LOCK.unlink()
    C.write_json(LOCK, {"pid": os.getpid(), "command": cmd, "started_at": C.iso_now()})


def errors_path(config: str) -> Path:
    return TMPO / "errors" / f"{config}.json"


def cmd_run(config: str, limit: int | None, names_file: str | None, tag: str) -> int:
    names = select_names(limit, names_file)
    todo = [n for n in names if page_state(config, n) == "pending"]
    free_e = shutil.disk_usage(REPO).free / 2**30
    free_c = shutil.disk_usage(Path(os.environ["USERPROFILE"])).free / 2**30
    if free_e < 20 or free_c < 20:
        log(f"DISK LOW E: {free_e:.1f} GB / C: {free_c:.1f} GB free; run {config} not started")
        return 2
    take_lock(f"run {config} {tag}")
    runs_log = TMPO / f"runs-{config}.jsonl"
    (TRIALO / config / "_logs").mkdir(parents=True, exist_ok=True)
    restarts = deaths = raised = 0
    no_progress = 0
    rc = 0
    procs = []
    log(f"RUN START {config} {tag}: {len(todo)} of {len(names)} pages pending; free E: {free_e:.0f} GB, C: {free_c:.0f} GB")
    peak = GpuPeak().start()
    baseline = gpu_used()
    try:
        while True:
            todo = [n for n in names if page_state(config, n) == "pending"]
            if not todo:
                break
            work = TMPO / "work" / f"{config}.json"
            cur_p = TMPO / "work" / f"current-{config}.json"
            if cur_p.is_file():
                cur_p.unlink()
            C.write_json(work, {"config": config, "names": todo, "stage_index": str(STAGE_INDEX), "pages": str(PAGES),
                                "trial_root": str(TRIALO / config / "pages"), "staging": str(TMPO / "staging" / config),
                                "errors": str(errors_path(config)), "current": str(cur_p), "tag": tag})
            done_before = sum(1 for n in names if page_state(config, n) != "pending")
            k = len(procs) + 1
            lo = TRIALO / config / "_logs" / f"worker-{tag}-{C.date_syd()}-{k:03d}"
            gb = gpu_used()
            t0 = time.time()
            with open(f"{lo}.stdout.log", "wb") as fo, open(f"{lo}.stderr.log", "wb") as fe:
                p = subprocess.Popen([C.py(), "-X", "utf8", "-B", str(WORKER), "run", str(work)], env=C.child_env(),
                                     stdout=fo, stderr=fe, stdin=subprocess.DEVNULL, cwd=str(REPO), creationflags=0x08000000)
                C.write_json(TMPO / "work" / f"worker-{config}.json", {"pid": p.pid, "started_at": C.iso_now()})
                prc = p.wait()
            done_after = sum(1 for n in names if page_state(config, n) != "pending")
            after = C.wait_gpu_baseline(gb, 200, 90)
            rec = {"process": k, "pid": p.pid, "rc": prc, "wall_s": round(time.time() - t0, 1), "gpu_before_mib": gb,
                   "gpu_after_mib": after, "pages_finished": done_after - done_before, "log": lo.relative_to(REPO).as_posix()}
            procs.append(rec)
            with open(runs_log, "ab") as f:
                f.write((json.dumps({"process": rec, "t": C.iso_now()}) + "\n").encode())
            if prc == 0:
                continue  # the loop re-checks pending pages (normally none)
            # a page raised (rc 3, recorded by the worker) or the process died (recorded here)
            cur = C.read_json(cur_p) if cur_p.is_file() else None
            if prc != 3:
                deaths += 1
                if cur:
                    errs = C.read_json(errors_path(config)) if errors_path(config).is_file() else {}
                    lst = errs.setdefault(cur["name"], [])
                    lst.append({"kind": "process_died", "rc": prc, "at": C.iso_now(), "attempt": cur.get("attempt"),
                                "stderr_tail": Path(f"{lo}.stderr.log").read_bytes()[-3000:].decode("utf-8", "replace")})
                    C.write_json(errors_path(config), errs)
                    if len(lst) >= 2:
                        pd = page_dir(config, cur["name"])
                        pd.mkdir(parents=True, exist_ok=True)
                        C.write_json(pd / "failed.json", {"image_name": cur["name"], "status": "failed",
                                                          "reason": "no finished parse in two tries, each in a fresh process", "errors": lst})
                        log(f"PAGE FAILED {config} {cur['name']}: process died (rc {prc}) on the retry")
            else:
                raised += 1
            restarts += 1
            no_progress = 0 if done_after > done_before else no_progress + 1
            log(f"ENGINE {'ERROR (page raised)' if prc == 3 else f'PROCESS DIED rc {prc}'} on {config} "
                f"{cur and cur.get('name')}; restart {restarts}")
            if no_progress > 6:
                raise RuntimeError("more than 6 restarts with no page done in between")
    except BaseException as e:
        rc = 1
        log(f"RUN STOPPED {config} {tag}: {type(e).__name__}: {e}")
        raise
    finally:
        peak.stop()
        seg = {"tag": tag, "ended": C.iso_now(), "pages_attempted": len(names), "processes": procs, "restarts": restarts,
               "process_deaths": deaths, "pages_raised": raised, "peak_vram_mib": peak.peak, "peak_shared_mib": peak.shared_peak,
               "gpu_baseline_mib": baseline, "rc": rc}
        with open(runs_log, "ab") as f:
            f.write((json.dumps({"segment": seg}, default=str) + "\n").encode())
        if rc == 0:
            log(f"RUN COMPLETE {config} {tag}: {json.dumps(status(config, names))}; processes {len(procs)}, restarts {restarts} "
                f"(deaths {deaths}, raised {raised}), peak VRAM {peak.peak} MiB, peak shared {peak.shared_peak} MiB, baseline {baseline} MiB")
        if LOCK.is_file() and C.read_json(LOCK).get("pid") == os.getpid():
            LOCK.unlink()
    return rc


def cmd_launch(argv: list) -> int:
    """Start `run` detached (survives the agent session); hidden console (owner 16 Nov: no pop-up windows)."""
    TMPO.mkdir(parents=True, exist_ok=True)
    logf = open(TMPO / "supervisor.log", "ab")
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8")
    p = subprocess.Popen([sys.executable, "-X", "utf8", "-B", str(Path(__file__).resolve()), "run", *argv],
                         stdout=logf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env,
                         creationflags=0x00000200 | 0x08000000, cwd=str(REPO))
    print(json.dumps({"pid": p.pid}))
    return 0


def cmd_wait(lock: Path) -> int:
    """Wait until the lock holder ends, then up to 120 s for its final progress line (MiniCPM report Q4 fix)."""
    time.sleep(20)
    while lock.is_file() and pid_alive(int(C.read_json(lock).get("pid") or 0)):
        time.sleep(60)
    lines = []
    for _ in range(24):
        lines = C.PROGRESS.read_bytes().decode("utf-8").splitlines()
        if lines and any(x in lines[-1] for x in ("RUN COMPLETE", "RUN STOPPED", "CHAIN COMPLETE", "CHAIN STOPPED")):
            break
        time.sleep(5)
    print("\n".join(lines[-8:]))
    return 0 if lines and ("COMPLETE" in lines[-1]) else 1


# ------------------------------------------------------------------ status / adapt / export / manifest
def status(config: str, names: list | None = None) -> dict:
    names = names or all_names()
    st = {"done": 0, "failed": 0, "pending": 0}
    secs = []
    for n in names:
        s = page_state(config, n)
        st[s] += 1
        if s == "done":
            secs.append(C.read_json(page_dir(config, n) / "meta.json").get("convert_s") or 0)
    st["pages"] = len(names)
    st["s_per_page"] = round(sum(secs) / len(secs), 3) if secs else None
    return st


def cmd_adapt(config: str, limit: int | None, names_file: str | None) -> dict:
    """The frozen adapter (mineru_adapt.adapt) and checks (run_checks), in the trial venv, per finished page."""
    names = select_names(limit, names_file)
    work = TMPO / "work" / f"adapt-{config}.json"
    C.write_json(work, {"config": config, "names": names, "trial_root": str(TRIALO / config / "pages"), "stage_index": str(STAGE_INDEX)})
    r = vpy([str(WORKER), "adapt", str(work)], timeout=6 * 3600)
    if r.returncode != 0:
        raise RuntimeError(f"adapt {config} rc {r.returncode}: {r.stderr.decode('utf-8', 'replace')[-3000:]}")
    return json.loads(r.stdout.decode().strip().splitlines()[-1])


_ILS = None


def _pages_mineru():
    global _ILS
    if _ILS is None:
        sys.path.insert(0, str(REPO / "eval" / "code"))
        import info_loss_score as ils  # the local scored view (prompt §2): imported, not copied
        _ILS = ils
    return _ILS.pages_mineru


_MD_SEP = re.compile(r"^\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)*\|?$")
_PIPE = re.compile(r"(?<!\\)\|")


def _md_cells(line: str) -> list:
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|") and not s.endswith("\\|"):
        s = s[:-1]
    return [c.strip().replace("\\|", "|") for c in _PIPE.split(s)]


def md_tables_to_html(text: str) -> tuple[str, int]:
    """Owner Q3 (b), 19 Nov 2026: write Markdown pipe tables as plain HTML tables (<table><tr><td>, the gold's form).
    Lossless: same cells, same order. Reason: the eval turns pipe tables into HTML and writes colspan="1" rowspan="1"
    on every <td> (tools/omnidocbench/7ddb8df4 src/core/preprocess/table_utils.py convert_table), and its table edit
    (a string edit) counts those characters. Engines that write HTML tables do not pass through that step."""
    lines = text.split("\n")
    out, i, n = [], 0, 0
    while i < len(lines):
        if (i + 1 < len(lines) and lines[i].lstrip().startswith("|") and _MD_SEP.match(lines[i + 1].strip())):
            rows = [_md_cells(lines[i])]
            j = i + 2
            while j < len(lines) and lines[j].lstrip().startswith("|"):
                rows.append(_md_cells(lines[j]))
                j += 1
            out.append("<table>" + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows) + "</table>")
            n += 1
            i = j
            continue
        out.append(lines[i])
        i += 1
    return "\n".join(out), n


def cmd_export(inp: str, limit: int | None, names_file: str | None = None) -> dict:
    """Predictions folder for one eval input (OD2). Name: image[:-4] + '.md' (input contract §3.2).
    B, D, C: info_loss_score.pages_mineru(page run folder)[1] (falls back to the adapter Markdown if it raises).
    B-vendor: raw/markdown.md from config B, unchanged."""
    config = "B" if inp == "B-vendor" else inp
    tag = f"pilot-{inp}" if (limit or names_file) else inp
    out = TMPO / "pred" / tag
    out.mkdir(parents=True, exist_ok=True)
    names = select_names(limit, names_file)
    want = {n[:-4] + ".md" for n in names}
    if len(want) != len(names) or any(len(Path(n).suffix) != 4 for n in names):
        raise SystemExit("an image name does not map to one prediction file name")
    stale = [p.name for p in out.iterdir() if p.name not in want]
    for s in stale:
        (out / s).unlink()
    rec = {"input": tag, "config": config, "pages": len(names), "written": 0, "missing": [], "removed_stale": stale,
           "pages_mineru_raised": [], "files": {}}
    pm = _pages_mineru() if inp != "B-vendor" else None
    for n in names:
        pd = page_dir(config, n)
        dst = out / (n[:-4] + ".md")
        if page_state(config, n) != "done":
            if dst.exists():
                dst.unlink()
            rec["missing"].append(n)
            continue
        if inp == "B-vendor":
            data = (pd / "raw" / "markdown.md").read_bytes()
        else:
            try:
                data = pm(str(pd))[1][0].encode("utf-8")
            except Exception as e:
                doc = C.read_json(pd / "derived" / "v1" / "document.json")
                data = (doc["pages"][0]["markdown"] or "").encode("utf-8")
                rec["pages_mineru_raised"].append({"image": n, "error": f"{type(e).__name__}: {e}"[:500]})
        if inp != "B-vendor":  # owner Q3 (b), 19 Nov: pipe tables -> plain HTML tables (B-vendor, the gate input, unchanged)
            txt, k = md_tables_to_html(data.decode("utf-8"))
            data = txt.encode("utf-8")
            rec["md_tables_to_html"] = rec.get("md_tables_to_html", 0) + k
        data.decode("utf-8")
        C.atomic_write_bytes(dst, data)
        rec["written"] += 1
        rec["files"][dst.name] = hashlib.sha256(data).hexdigest()
    rec["folder_sha256"] = hashlib.sha256(json.dumps(rec["files"], sort_keys=True).encode()).hexdigest()
    rec["code_sha256"] = code_hashes()
    C.write_json(TMPO / "pred" / f"export-{tag}.json", rec)
    if rec["pages_mineru_raised"]:
        log(f"EXPORT {tag}: pages_mineru raised on {len(rec['pages_mineru_raised'])} pages; adapter Markdown used (listed in export-{tag}.json)")
    return {k: rec[k] for k in ("input", "pages", "written", "folder_sha256")} | {
        "missing": len(rec["missing"]), "removed_stale": len(stale), "pages_mineru_raised": len(rec["pages_mineru_raised"])}


def empty_count(config: str) -> tuple[int, list]:
    lst = []
    for n in all_names():
        cp = page_dir(config, n) / "checks" / "v1" / "results.json"
        if cp.is_file() and C.read_json(cp)["flags"]["empty_pages"]:
            lst.append(n)
    return len(lst), lst


def cmd_outcheck(inp: str) -> dict:
    """Prompt §2 'Output check': stop only for failed pages above 1% or missing prediction files of finished pages.
    Empty pages (trial rule: < 20 non-space content characters) are counted, not a stop."""
    config = "B" if inp == "B-vendor" else inp
    names = all_names()
    out = TMPO / "pred" / inp
    failed = [n for n in names if page_state(config, n) == "failed"]
    missing = [n for n in names if page_state(config, n) == "done" and not (out / (n[:-4] + ".md")).is_file()]
    pending = [n for n in names if page_state(config, n) == "pending"]
    ne, lst = empty_count(config)
    res = {"input": inp, "config": config, "pages": len(names), "failed": len(failed), "failed_list": failed,
           "failed_limit": int(len(names) * 0.01), "missing_prediction_files": missing, "pending": len(pending),
           "empty_trial_rule": ne, "empty_list": lst, "local_empty": f"{LOCAL_RUN[config]['empty']} of 2075",
           "ok": len(failed) <= len(names) * 0.01 and not missing and not pending}
    C.write_json(TMPO / "pred" / f"outcheck-{inp}.json", res)
    return res


def cmd_manifest(config: str) -> dict:
    idx = C.read_json(STAGE_INDEX)["images"]
    names = sorted(idx)
    st = status(config, names)
    errs = C.read_json(errors_path(config)) if errors_path(config).is_file() else {}
    secs, ram, tpk, loads = [], [], [], set()
    parse_types, worked, flags = Counter(), Counter(), Counter()
    failed, recovered = [], []
    flagged = {"empty": [], "repetition": []}
    layout_err = 0
    for n in names:
        s = page_state(config, n)
        pd = page_dir(config, n)
        if s == "failed":
            failed.append({"image": n, "errors": [{k: e.get(k) for k in ("kind", "error", "rc")} for e in C.read_json(pd / "failed.json")["errors"]]})
            continue
        if s != "done":
            continue
        m = C.read_json(pd / "meta.json")
        secs.append(m.get("convert_s") or 0)
        ram.append(m.get("peak_ram_bytes") or 0)
        tpk.append(m.get("torch_peak_reserved_bytes") or 0)
        parse_types[str(m.get("parse_type"))] += 1
        worked["same_as_original" if m.get("worked_px") == m.get("original_px") else "different"] += 1
        if m.get("layout_pdf_error"):
            layout_err += 1
        if errs.get(n):
            recovered.append({"image": n, "errors": [{k: e.get(k) for k in ("kind", "error", "rc")} for e in errs[n]]})
        cp = pd / "checks" / "v1" / "results.json"
        if cp.is_file():
            f = C.read_json(cp)["flags"]
            for k in ("empty_pages", "repetition_pages", "tables", "images", "discarded_blocks", "image_analysis_blocks",
                      "cross_page_tables", "tables_unequal_rows", "equations_without_latex", "mineru_error_lines",
                      "mineru_warning_lines", "bbox_invalid"):
                flags[k] += f.get(k) or 0
            if f.get("empty_pages"):
                flagged["empty"].append(n)
            if f.get("repetition_pages"):
                flagged["repetition"].append(n)
    segs = []
    rl = TMPO / f"runs-{config}.jsonl"
    if rl.is_file():
        for line in rl.read_bytes().decode("utf-8").splitlines():
            if '"segment"' in line:
                segs.append(json.loads(line)["segment"])
    full = [s for s in segs if s.get("tag") == "full" or s.get("tag") == "pilot"]
    ec = C.read_json(TMPO / "engine-check.json") if (TMPO / "engine-check.json").is_file() else {}
    req = C.build_request(config)
    deaths_recovered = [r for r in recovered if any(e.get("kind") == "process_died" for e in r["errors"])]
    man = {
        "service": "mineru", "dataset": "OmniDocBench aa1ee96d (v1.6 content, 1651 pages)", "configuration": config,
        "configuration_name": req["configuration_name"], "tier": req["tier"], "ocr_mode": req["ocr_mode"],
        "config_hash": C.config_sha256(req)[:8], "config_sha256": C.config_sha256(req), "request": req,
        "venv": {"python": ec.get("python"), "freeze_sha256": ec.get("freeze_sha256"), "requirements": ec.get("requirements")},
        "models_inventory_sha256": ec.get("inventory_sha256"), "models_inventory_now_equal": ec.get("inventory_now_equal"),
        "image_input": {"rule": C.read_json(STAGE_INDEX).get("rule"), "worked_px": dict(worked)},
        "counts": st, "failed_pages": failed, "pages_with_errors_then_ok": recovered,
        "recovered_crashes": len(deaths_recovered), "parse_types": dict(parse_types), "flags": dict(flags), "flagged_pages": flagged,
        "layout_pdf_errors": layout_err,
        "seconds_per_page": {"mean_convert_s": round(sum(secs) / len(secs), 3) if secs else None,
                             "basis": "mean of meta.json convert_s (MinerUParser.parse wall time) over finished pages; model load excluded; the trial's s/page is conversion wall time / pages (same basis)"},
        "gpu_hours_convert": round(sum(secs) / 3600, 2),
        "peak_ram_gb": round(max(ram or [0]) / 2**30, 2), "torch_peak_reserved_mib": round(max(tpk or [0]) / 2**20),
        "processes": sum(len(s.get("processes", [])) for s in segs), "restarts": sum(s.get("restarts", 0) for s in segs),
        "process_deaths": sum(s.get("process_deaths", 0) for s in segs), "pages_raised": sum(s.get("pages_raised", 0) for s in segs),
        "peak_vram_mib": max([s.get("peak_vram_mib") or 0 for s in full] or [0]),
        "peak_shared_mib": max([s.get("peak_shared_mib") or 0 for s in full] or [0]),
        "gpu_baseline_mib": [s.get("gpu_baseline_mib") for s in segs],
        "local_run": LOCAL_RUN[config], "segments": segs, "code_sha256": code_hashes(),
        "gold_isolation": "engine side receives only byte copies of inputs/images/ files (stage-index.json); no gold path",
        "created_at": C.iso_now(),
    }
    C.write_json(TRIALO / config / "manifest.json", man)
    return {k: man[k] for k in ("counts", "seconds_per_page", "recovered_crashes", "parse_types", "peak_vram_mib", "peak_shared_mib",
                                "peak_ram_gb", "restarts", "process_deaths", "layout_pdf_errors")} | {
        "failed": len(failed), "empty": flags["empty_pages"], "repetition": flags["repetition_pages"]}


# ------------------------------------------------------------------ evals (item 5, OD14)
def fallbacks(run_dir: Path) -> dict:
    s = sorted((run_dir / "result").glob("*_run_summary.json"))
    if not s:
        return {"error": "no run summary"}
    fb = C.read_json(s[0]).get("stage_execution", {}).get("page_match", {}).get("fallbacks") or {}
    pages = sorted({n for x in fb.values() for n in (x.get("cases") or [])})
    return {"kinds": {k: len(x.get("cases") or []) for k, x in fb.items()}, "pages": pages, "count": len(pages)}


def eval_argv(inp: str, variant: str, limits: tuple) -> list:
    extra = ["--cdm"] if variant == "official" else ["--no-cdm", "--image", ROFIX]
    return [sys.executable, "-X", "utf8", "-B", str(EV / "run_eval.py"), "--name", f"{inp}-{variant}", "--pred",
            str(TMPO / "pred" / inp), "--out", str(TMPO / "eval"), *extra, "--quick-timeout", str(limits[0]),
            "--match-timeout", str(limits[1])]


def eval_done(name: str) -> bool:
    sp = TMPO / "eval" / name / "summary.json"
    return sp.is_file() and C.read_json(sp).get("rc") == 0


def run_parallel(jobs: list) -> None:
    t0 = time.time()
    procs = []
    for name, argv in jobs:
        d = TMPO / "eval" / name
        if d.exists():
            shutil.move(str(d), str(TMPO / "eval" / f"_incomplete-{name}-{C.now_syd().strftime('%H%M%S')}"))
        procs.append((name, subprocess.Popen(argv, stdout=open(TMPO / "logs" / f"chain-eval-{name}.log", "ab"),
                                             stderr=subprocess.STDOUT, cwd=str(REPO), creationflags=0x08000000)))
    fails = []
    for name, p in procs:
        rc = p.wait()
        fb = fallbacks(TMPO / "eval" / name)
        log(f"CHAIN eval-{name}: rc {rc}, {time.time() - t0:.0f} s ({'parallel' if len(jobs) > 1 else 'alone'}); fallbacks {fb.get('count')} {fb.get('pages')}")
        if rc != 0 or not eval_done(name):
            fails.append(name)
    if fails:
        raise RuntimeError(f"evals failed: {fails}")


def cmd_evals_od14() -> None:
    """OD14: official and rofix of one input in parallel, standard limits; B-vendor (official only, the gate) first.
    Then, for each eval with a fallback, the same eval again with 3x limits; the first folder is kept as _timeout-<name>."""
    (TMPO / "logs").mkdir(parents=True, exist_ok=True)
    plan = [("B-vendor", ["official"])] + [(i, ["official", "rofix"]) for i in ("B", "D", "C")]
    for inp, variants in plan:
        jobs = [(f"{inp}-{v}", eval_argv(inp, v, STD_LIMITS)) for v in variants
                if not eval_done(f"{inp}-{v}") and not (TMPO / "eval" / f"_timeout-{inp}-{v}").exists()]
        if jobs:
            log(f"EVALS START {[n for n, _ in jobs]}: standard limits {STD_LIMITS[0]}/{STD_LIMITS[1]} s")
            run_parallel(jobs)
    reruns = []
    for inp, variants in plan:
        for v in variants:
            name = f"{inp}-{v}"
            if (TMPO / "eval" / f"_timeout-{name}").exists():
                continue
            fb = fallbacks(TMPO / "eval" / name)
            if fb.get("count"):
                shutil.move(str(TMPO / "eval" / name), str(TMPO / "eval" / f"_timeout-{name}"))
                log(f"OD14 {name}: {fb['count']} fallback pages {fb['pages']}; first folder kept as _timeout-{name}; re-run with {LONG_LIMITS[0]}/{LONG_LIMITS[1]} s")
                reruns.append((inp, v))
    for inp, variants in plan:  # also pick up a re-run that a stopped chain left unfinished
        for v in variants:
            name = f"{inp}-{v}"
            if (TMPO / "eval" / f"_timeout-{name}").exists() and not eval_done(name) and (inp, v) not in reruns:
                reruns.append((inp, v))
    by_input = {}
    for inp, v in reruns:
        by_input.setdefault(inp, []).append(v)
    for inp, vs in by_input.items():
        run_parallel([(f"{inp}-{v}", eval_argv(inp, v, LONG_LIMITS)) for v in vs])


def ci_argv() -> list:
    out = TMPO / "eval"
    mc = REPO / "tmp" / "v1odb" / "minicpmocr" / "eval"
    gc = REPO / "tmp" / "v1odb" / "glmocr" / "eval"
    lc = REPO / "tmp" / "v1odb" / "lightonocr" / "eval"
    a = [sys.executable, "-X", "utf8", "-B", str(EV / "odb_ci.py")]
    for cfg in ("B", "D", "C"):
        a += ["--run", f"mineru-{cfg}={out / f'{cfg}-official'}", "--rofix", f"mineru-{cfg}={out / f'{cfg}-rofix'}"]
    a += ["--run", f"mineru-B-vendor={out / 'B-vendor-official'}"]
    a += ["--pair", "mineru-B,mineru-D", "--pair", "mineru-B,mineru-C", "--pair", "mineru-B,mineru-B-vendor"]
    info = [("minicpm-B", mc / "B-official", mc / "B-rofix"), ("glm-B-noref", gc / "B-noref-official", gc / "B-noref-rofix"),
            ("lighton-0.8B", lc / "0.8B-grounding-official", lc / "0.8B-grounding-rofix"),
            ("lighton-1B", lc / "1B-grounding-official", lc / "1B-grounding-rofix")]
    for nm, o, r in info:
        ok = all((d / "summary.json").is_file() and C.read_json(d / "summary.json").get("rc") == 0 for d in (o, r))
        if not ok:
            log(f"OD8 information pair mineru-B,{nm} skipped: eval folder not complete")
            continue
        a += ["--run", f"{nm}={o}", "--rofix", f"{nm}={r}", "--pair", f"mineru-B,{nm}"]
    return a + ["--n", "10000", "--seed", "0", "--out", str(out / "ci")]


def cmd_chain(evals_only: bool = False) -> int:
    """OD9: run B, D, C (resumable; one process each), adapt, manifests, exports, output check, evals (OD14),
    intervals, metrics. A failing step stops it."""
    chain_lock = TMPO / "chain-lock.json"
    C.write_json(chain_lock, {"pid": os.getpid(), "started_at": C.iso_now()})
    py = [sys.executable, "-X", "utf8", "-B"]
    out = TMPO / "eval"
    me = str(Path(__file__).resolve())
    (TMPO / "logs").mkdir(parents=True, exist_ok=True)

    def sh(name, argv):
        # owner Q2 (b), 19 Nov 2026: a failed step runs again once by itself (transient file locks on the USB disk);
        # a real error fails twice and still stops the chain. Every step here is resumable (skips done work).
        for attempt in (1, 2):
            t0 = time.time()
            with open(TMPO / "logs" / f"chain-{name}.log", "ab") as f:
                r = subprocess.run(argv, stdout=f, stderr=subprocess.STDOUT, cwd=str(REPO), creationflags=0x08000000)
            log(f"CHAIN {name}: rc {r.returncode}, {time.time() - t0:.0f} s" + (" (retry)" if attempt == 2 else ""))
            if r.returncode == 0:
                return
            if attempt == 1:
                log(f"CHAIN {name}: failed once; running it again (owner Q2 b)")
        raise RuntimeError(f"{name} rc {r.returncode} (twice)")

    try:
        log(f"CHAIN START ({'evals only' if evals_only else 'full'}): run B, D, C; adapt; manifests; exports; output check; evals (OD14); ci; metrics")
        while LOCK.is_file() and pid_alive(int(C.read_json(LOCK).get("pid") or 0)):
            time.sleep(60)
        for cfg in CONFIGS:
            if status(cfg)["pending"]:
                if evals_only:
                    raise RuntimeError(f"{cfg} has pending pages; evals-only needs complete runs")
                sh(f"run-{cfg}", py + [me, "run", "--config", cfg, "--tag", "full"])
        if not evals_only:
            for cfg in CONFIGS:
                sh(f"adapt-{cfg}", py + [me, "adapt", "--config", cfg])
                sh(f"manifest-{cfg}", py + [me, "manifest", "--config", cfg])
            for inp in INPUTS_EVAL:
                sh(f"export-{inp}", py + [me, "export", "--config", inp])
        bad = []
        for inp in INPUTS_EVAL:
            oc = cmd_outcheck(inp)
            log(f"OUTPUT CHECK {inp}: failed {oc['failed']} (limit {oc['failed_limit']}), missing prediction files "
                f"{len(oc['missing_prediction_files'])}, pending {oc['pending']}; empty by the trial rule {oc['empty_trial_rule']} of 1651 (local {oc['local_empty']})")
            if not oc["ok"]:
                bad.append(inp)
        if bad:
            raise RuntimeError(f"output check failed for {bad}; see tmp/v1odb/mineru/pred/outcheck-<input>.json")
        cmd_evals_od14()
        sh("ci", ci_argv())
        sh("metrics", py + [str(EV / "odb_metrics.py"), "--runs",
                            *[str(out / f"{i}-{v}") for i in ("B", "D", "C") for v in ("official", "rofix")], str(out / "B-vendor-official"),
                            "--published", "mineru25pro", "--json", str(out / "metrics-all.json")])
        log("CHAIN COMPLETE: items 3-5 machine work done; next: timeout re-checks (OD7), gold isolation check, report")
        return 0
    except BaseException as e:
        log(f"CHAIN STOPPED: {type(e).__name__}: {e}")
        return 1
    finally:
        if chain_lock.is_file():
            chain_lock.unlink()


# ------------------------------------------------------------------ OD7 timeout pages, S3 gold scan
def _per_page(run_dir: Path, el: str) -> dict:
    f = sorted((run_dir / "result").glob(f"*_quick_match_{el}_per_page_edit.json"))
    return C.read_json(f[0]) if f else {}


def cmd_timeouts(run: bool) -> dict:
    """OD7: fallback pages per eval, before (the _timeout- folder) and after the OD14 re-run; each page that still
    falls back is re-checked alone with long limits (information only)."""
    out = TMPO / "eval"
    res = {"at": C.iso_now(), "evals": {}, "rechecks": {}}
    still = {}
    for inp in INPUTS_EVAL:
        for v in (("official",) if inp == "B-vendor" else ("official", "rofix")):
            name = f"{inp}-{v}"
            first = out / f"_timeout-{name}"
            rec = {"first": fallbacks(first if first.exists() else out / name),
                   "first_limits": list(STD_LIMITS), "rerun": fallbacks(out / name) if first.exists() else None,
                   "rerun_limits": list(LONG_LIMITS) if first.exists() else None}
            final = rec["rerun"] if first.exists() else rec["first"]
            for n in final.get("pages") or []:
                still.setdefault(inp, set()).add(n)
            res["evals"][name] = rec
    for inp, pages in still.items():
        rr = {"pages": sorted(pages)}
        if run:
            pred = TMPO / "pred" / f"timeout1-{inp}"
            if pred.exists():
                shutil.rmtree(pred)
            pred.mkdir(parents=True)
            for n in pages:
                shutil.copyfile(TMPO / "pred" / inp / (n[:-4] + ".md"), pred / (n[:-4] + ".md"))
            r = subprocess.run([sys.executable, "-X", "utf8", str(EV / "run_eval.py"), "--name", f"{inp}-timeout1", "--pred", str(pred),
                                "--out", str(out), "--no-cdm", "--quick-timeout", "18000", "--match-timeout", "19800"],
                               capture_output=True, cwd=str(REPO))
            tr = out / f"{inp}-timeout1"
            rr["recheck_rc"] = r.returncode
            rr["recheck_fallbacks"] = fallbacks(tr)
            rr["recheck_seconds"] = C.read_json(tr / "summary.json").get("seconds") if (tr / "summary.json").is_file() else None
            for el in ("text_block", "reading_order"):
                o, t = _per_page(out / f"{inp}-official", el), _per_page(tr, el)
                rr[el] = {n: {"official": o.get(n), "recheck": t.get(n)} for n in pages}
        res["rechecks"][inp] = rr
    C.write_json(out / "timeouts.json", res)
    return res


def cmd_gold_scan() -> dict:
    """S3: no engine-side file or argument list names a gold path."""
    roots = [TRIALO, LOCAL, TMPO / "work", TMPO / "errors", TMPO / "staging"]
    files = [TMPO / x for x in ("stage-index.json", "engine-check.json", "supervisor.log", "chain.log", "venv-freeze.txt",
                                "models-inventory-now.json")] + sorted(TMPO.glob("runs-*.jsonl"))
    files += [p for p in (TMPO / "logs").glob("*") if p.is_file() and not p.name.startswith("chain-eval")
              and p.name not in ("chain-ci.log", "chain-metrics.log")]
    hits, word, n = [], [], 0
    for p in [f for r in roots if r.is_dir() for f in r.rglob("*") if f.is_file()] + [f for f in files if f.is_file()]:
        n += 1
        if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".pdf", ".safetensors"):
            continue
        t = p.read_bytes().decode("utf-8", "replace")
        if "aa1ee96d/gold" in t or "/gold/" in t or "\\gold\\" in t or "OmniDocBench.json" in t:
            hits.append(p.relative_to(REPO).as_posix())
        elif re.search(r"gold", t, re.I):
            word.append(p.relative_to(REPO).as_posix())
    srcs = {r["source"].rsplit("/", 1)[0] for r in C.read_json(STAGE_INDEX)["images"].values()}
    inputs_seen = Counter()
    for cfg in CONFIGS:
        for n in all_names():
            mp = page_dir(cfg, n) / "meta.json"
            if mp.is_file():
                inputs_seen[str(Path(C.read_json(mp)["input_path"]).parent)] += 1
    res = {"at": C.iso_now(), "files_scanned": n, "gold_path_hits": hits, "word_gold_only": word, "stage_sources": sorted(srcs),
           "engine_input_folders": dict(inputs_seen)}
    C.write_json(TMPO / "gold-scan.json", res)
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("command")
    ap.add_argument("--config", default="B", choices=CONFIGS + ["B-vendor"])
    ap.add_argument("--limit", type=int)
    ap.add_argument("--names")
    ap.add_argument("--tag", default="full")
    a, _ = ap.parse_known_args()
    if a.command == "engine-check":
        print(json.dumps(cmd_engine_check(), indent=1, default=str)[:8000])
    elif a.command == "local-check":
        print(json.dumps(cmd_local_check(), indent=1, default=str)[:8000])
    elif a.command == "stage":
        print(json.dumps(cmd_stage(), ensure_ascii=False))
    elif a.command == "run":
        return cmd_run(a.config, a.limit, a.names, a.tag)
    elif a.command == "launch":
        return cmd_launch(sys.argv[2:])
    elif a.command == "chain":
        return cmd_chain()
    elif a.command == "evals":
        return cmd_chain(evals_only=True)
    elif a.command in ("launch-chain", "launch-evals"):
        TMPO.mkdir(parents=True, exist_ok=True)
        logf = open(TMPO / "chain.log", "ab")
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8")
        sub = "chain" if a.command == "launch-chain" else "evals"
        p = subprocess.Popen([sys.executable, "-X", "utf8", "-B", str(Path(__file__).resolve()), sub], stdout=logf,
                             stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env, creationflags=0x00000200 | 0x08000000,
                             cwd=str(REPO))
        print(json.dumps({"pid": p.pid}))
    elif a.command == "wait":
        return cmd_wait(LOCK)
    elif a.command == "wait-chain":
        return cmd_wait(TMPO / "chain-lock.json")
    elif a.command == "adapt":
        print(json.dumps(cmd_adapt(a.config, a.limit, a.names)))
    elif a.command == "export":
        print(json.dumps(cmd_export(a.config, a.limit, a.names)))
    elif a.command == "outcheck":
        print(json.dumps({k: v for k, v in cmd_outcheck(a.config).items() if not k.endswith("_list")}))
    elif a.command == "manifest":
        print(json.dumps(cmd_manifest(a.config), indent=1))
    elif a.command == "status":
        print(json.dumps(status(a.config, select_names(a.limit, a.names))))
    elif a.command == "timeouts":
        print(json.dumps(cmd_timeouts(run=True), indent=1, ensure_ascii=False)[:6000])
    elif a.command == "timeouts-list":
        print(json.dumps(cmd_timeouts(run=False), indent=1, ensure_ascii=False)[:6000])
    elif a.command == "gold-scan":
        r = cmd_gold_scan()
        print(json.dumps({k: (v if not isinstance(v, list) or len(v) < 30 else f"{len(v)} items") for k, v in r.items()}, indent=1, ensure_ascii=False))
    else:
        raise SystemExit(f"unknown command {a.command}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
