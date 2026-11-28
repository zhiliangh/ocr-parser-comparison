"""TeleOCR (frozen A01-A107 trial engine) on OmniDocBench: batch driver (host side, system Python 3.13).

Prompt: eval/prompts/v1-odb-teleocr.md. Uses the frozen trial's scripts in step4/code/ unchanged (teleocr_common incl.
Monitor, teleocr_serve, teleocr_batch adapter/prepare/probe helpers, the worker mounted read-only). Nothing here changes
a quality setting or a configuration hash. Only record paths are redirected at run time (state, logs, outputs, the
/work/ascii mount, lock, progress log), so the frozen trial records under tmp/teleocr/ stay unchanged.

Image input (OD3 option a): each ODB image is byte-copied to tmp/v1odb/teleocr/pages/<sha256><ext>; the one-shot
container step eval/code/omnidocbench/teleocr_odb_img2pdf.py calls TeleOCR's own read_fn (infer.py's image path) in the
pinned image, offline, no GPU, and writes tmp/v1odb/teleocr/ascii/<pdf sha256>.pdf. The frozen worker reads that PDF
(POST /page {sha256: pdf sha256, page_index: 0}). The only source read is anchor/omnidocbench/aa1ee96d/inputs/images/.

Failure rule (prompt §2): a page has a result only when the worker answers ok and <name>_middle.json and <name>.md exist.
Any other answer is an engine error: restart the container if it is not healthy, retry the page once; then failed.

    py -3.13 -X utf8 -B eval/code/omnidocbench/teleocr_odb.py <command> [--config A|A-vendor] [--limit N] [--names FILE]
commands: engine-check settings-check local-check stage pilot-names run launch wait infer-check pilot-compare adapt
          export census outcheck manifest status chain launch-chain wait-chain evals timeouts timeouts-list gold-scan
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
import time
from collections import Counter
from pathlib import Path
from zoneinfo import ZoneInfo

REPO = Path(__file__).resolve().parents[3]
CODE4 = REPO / "step4" / "code"
VENV_SP = REPO / "tmp" / "teleocr" / ".venv" / "Lib" / "site-packages"
sys.path.insert(0, str(VENV_SP))  # the trial's host venv first (prompt §2 "Host Python")
sys.path.insert(0, str(CODE4))
import teleocr_common as C  # noqa: E402

EV = REPO / "eval" / "code" / "omnidocbench"
INPUTS = REPO / "anchor" / "omnidocbench" / "aa1ee96d" / "inputs" / "images"
TMPO = REPO / "tmp" / "v1odb" / "teleocr"
PAGES = TMPO / "pages"
ASCII_RUN = TMPO / "ascii"
IMG2PDF_REC = TMPO / "img2pdf" / "img2pdf.jsonl"
INPUT_MAP = TMPO / "input-map.json"
LOCAL = TMPO / "local-check"
PILOT = TMPO / "pilot"
TRIALO = REPO / "trials" / "v1-odb" / "teleocr"
DOCO = REPO / "doc" / "trials" / "v1-odb-teleocr"
TRIAL_TMP = REPO / "tmp" / "teleocr"  # frozen trial records (read only)
TRIAL_PKGS = REPO / "trials" / "teleocr"  # frozen trial packages (read only, item 1 comparison)
FROZEN_HASH = {"base": "522b8892", "A": "10aadd19"}
FROZEN_IMAGE_ID = "sha256:49576eca58f55796b99099a9b3b52fdb7714df5d04d48b02b31dc75ca5005882"
BASE_DIGEST = "vllm/vllm-openai@sha256:014a95f21c9edf6abe0aea6b07353f96baa4ec291c427bb1176dc7c93a85845c"
CODE_COMMIT = "1e71f4fe792d12bbb86d2671c5ed6f3a1499b27d"
INPUT_CONFIG = {"A": "A", "A-vendor": "A"}
LOCAL_RUN = {  # A01-A107 trial, config A (doc/trials/teleocr/summary.md), S6
    "failed": 0, "recovered_crashes": 0, "restarts": 0, "spill_events": 0, "empty": 4, "repetition": 2,
    "events": {"invalid_crop": 3, "retry": 0, "json_repair": 0, "vllm_warning": 0, "truncated": 0, "error": 0},
    "peak_vram_mib": 7834, "peak_shared_mib": 194, "peak_wsl_vm_mib": 12495, "s_per_page": 7.02, "load_s": 102.4, "pages": 2075}
STD_LIMITS = (300, 420)
LONG_LIMITS = (900, 1260)  # OD14: three times the standard limits
ROFIX = "nomi-omnidocbench-eval:7ddb8df4-rofix"
AGENT = "claude-code/claude-opus-5-5"
SYD = ZoneInfo("Australia/Sydney")
PAGE_TIMEOUT_S = 3600  # the trial child's default per-page timeout
TAG = "odb"

# Redirect the trial helpers' records away from the frozen trial's files. Read-only paths stay: request template,
# models inventory, weights (C.MODELS), code mount (C.CODE).
C.STATE = TMPO / "state"
C.LOGS = TMPO / "logs"
C.OUTPUTS = TMPO / "outputs"
C.ASCII = ASCII_RUN
C.LOCK = TMPO / "lock.json"
C.PROGRESS = DOCO / "progress.md"
C.AGENT = AGENT
for _d in (C.STATE, C.LOGS, C.OUTPUTS):
    _d.mkdir(parents=True, exist_ok=True)
import teleocr_serve as S  # noqa: E402
import teleocr_batch as B  # noqa: E402  (adapt_run, prepare, repetition, LOG_EVENTS, _strip_middle, _first_diff, _sanitize)


def now() -> _dt.datetime:
    return _dt.datetime.now(SYD)


def iso() -> str:
    return now().isoformat(timespec="seconds")


def log(msg: str) -> None:
    line = f"- {now().strftime('%Y-%m-%d %H:%M %z')} [{AGENT}] {msg}\n"
    C.PROGRESS.parent.mkdir(parents=True, exist_ok=True)
    with open(C.PROGRESS, "ab") as fh:
        fh.write(line.encode("utf-8"))


def pid_alive(pid: int) -> bool:
    if not pid:
        return False
    k = ctypes.windll.kernel32
    h = k.OpenProcess(0x1000, False, int(pid))
    if not h:
        return False
    try:
        code = ctypes.c_ulong()
        ok = k.GetExitCodeProcess(h, ctypes.byref(code))
        return bool(ok) and code.value == 259
    finally:
        k.CloseHandle(h)


def code_hashes() -> dict:
    h = {f"step4/code/{k}": v for k, v in C.script_hashes().items()}
    for p in (Path(__file__).resolve(), EV / "teleocr_odb_img2pdf.py"):
        h[p.relative_to(REPO).as_posix()] = C.sha256_file(p)
    return h


def ident(config: str = "A") -> dict:
    full, short = C.config_identity(config)
    base = C.base_config_hash()
    if base != FROZEN_HASH["base"] or short != FROZEN_HASH[config]:
        raise RuntimeError(f"configuration hash differs: base {base} {config} {short}")
    return {"config_sha256": full, "config_hash": short, "base_config_hash": base}


# ------------------------------------------------------------------ engine check (item 1, S1)
def frozen_packages() -> list:
    lines = (CODE4 / "teleocr_container_packages.txt").read_text(encoding="utf-8").replace("\r\n", "\n").splitlines()
    out = []
    for ln in lines[1:]:
        if ln.startswith("# pip changes"):
            break
        if ln.strip() and not ln.startswith("#"):
            out.append(ln.strip())
    return out


def cmd_engine_check() -> dict:
    out = {"at": iso(), "problems": [], "deviations": []}
    t = C.load_template()["base"]
    r = C.docker("image", "inspect", "nomi-teleocr:1", "--format", "{{json .}}")
    if r.returncode != 0:
        out["problems"].append("image missing")
        C.write_json(TMPO / "engine-check.json", out)
        return out
    info = json.loads(r.stdout_text)
    out["image"] = {"tag": "nomi-teleocr:1", "id": info["Id"], "frozen_id": FROZEN_IMAGE_ID, "id_equal": info["Id"] == FROZEN_IMAGE_ID,
                    "created": info.get("Created"), "size_gb": round(info.get("Size", 0) / 1e9, 2)}
    blog = TRIAL_TMP / "logs" / "v1odb-build.log"
    bt = blog.read_text(encoding="utf-8", errors="replace") if blog.is_file() else ""
    out["base_digest_in_build_log"] = BASE_DIGEST.split("@")[1] in bt
    if not out["base_digest_in_build_log"]:
        out["problems"].append("base image digest not found in the build log")
    df = (CODE4 / "teleocr.Dockerfile").read_text(encoding="utf-8")
    out["dockerfile_from"] = re.search(r"^FROM (\S+)", df, re.M).group(1)
    if out["dockerfile_from"] != BASE_DIGEST:
        out["problems"].append("Dockerfile base differs")
    head = subprocess.run(["git", "-c", "safe.directory=*", "-C", str(TRIAL_TMP / "repo"), "rev-parse", "HEAD"],
                          capture_output=True, text=True).stdout.strip()
    out["code_commit"] = head
    if head != CODE_COMMIT:
        out["problems"].append(f"code commit {head}")
    # build context = git archive of the commit: compare the tree in the image with the checkout
    r = C.docker("run", "--rm", "--network", "none", "--entrypoint", "bash", "nomi-teleocr:1", "-c",
                 "cat /opt/pip-freeze-after.txt; echo ===DIFF===; diff /opt/pip-freeze-before.txt /opt/pip-freeze-after.txt; "
                 "echo ===PY===; python3 -c 'import sys;print(sys.version)'", timeout=600)
    pk, _, rest = r.stdout_text.replace("\r\n", "\n").partition("===DIFF===")
    diff, _, py = rest.partition("===PY===")
    now_pk = [x.strip() for x in pk.strip().splitlines() if x.strip() and not x.startswith("#")]
    C.atomic_write_text(TMPO / "container_packages-now.txt", pk)
    fz = frozen_packages()
    out["container_packages"] = {"equal": sorted(fz) == sorted(now_pk), "lines_frozen": len(fz), "lines_now": len(now_pk),
                                 "only_frozen": sorted(set(fz) - set(now_pk)), "only_now": sorted(set(now_pk) - set(fz)),
                                 "pip_changes_vs_base_lines": len(diff.strip().splitlines())}
    if not out["container_packages"]["equal"]:
        out["problems"].append("container package lists differ (OD10: constraints rebuild)")
    out["container_python"] = py.strip()
    if not py.strip().startswith("3.12.11"):
        out["problems"].append(f"python {py.strip()}")
    # weights: every file against the inventory
    inv = C.read_json(C.INVENTORY)
    out["inventory_sha256"] = C.sha256_file(C.INVENTORY)
    if out["inventory_sha256"] != t["models_inventory_sha256"]:
        out["problems"].append("inventory file differs")
    bad = [f["path"] for f in inv["files"] if not (C.MODELS / f["path"]).is_file() or C.sha256_file(C.MODELS / f["path"]) != f["sha256"]]
    listed = {f["path"] for f in inv["files"]}
    extra = sorted(p.relative_to(C.MODELS).as_posix() for p in C.MODELS.rglob("*")
                   if p.is_file() and not p.relative_to(C.MODELS).as_posix().startswith(".cache/") and p.relative_to(C.MODELS).as_posix() not in listed)
    out["weights"] = {"revision": inv["revision"], "files": len(inv["files"]), "bad": bad, "extra_files": extra}
    if bad or inv["revision"] != t["weights"]["revision"]:
        out["problems"].append(f"weights differ: {bad}")
    out["config_hash"] = {"base": C.base_config_hash(), "A": C.config_identity("A")[1]}
    if out["config_hash"] != FROZEN_HASH:
        out["problems"].append(f"config hash {out['config_hash']}")
    out["worker_sha256"] = C.sha256_file(CODE4 / "teleocr_worker.py")
    out["memory"] = {"gpu_memory_utilization": t["runtime"]["gpu_memory_utilization"], "engine_args_extra": t["runtime"]["engine_args_extra"],
                     "spill_limit_mib": C.load_template().get("spill_limit_mib")}
    out["gpu_used_mib"] = C.gpu_used_mib()
    out["host_venv_freeze"] = subprocess.run([str(TRIAL_TMP / ".venv" / "Scripts" / "python.exe"), "-m", "pip", "freeze", "--disable-pip-version-check"],
                                             capture_output=True, text=True).stdout.split()
    req = [x.strip() for x in (CODE4 / "teleocr_requirements.txt").read_text(encoding="utf-8").splitlines() if x.strip() and not x.startswith("#")]
    out["host_venv_equal"] = sorted(req) == sorted(out["host_venv_freeze"])
    if not out["host_venv_equal"]:
        out["problems"].append("host venv differs from teleocr_requirements.txt")
    out["code_sha256"] = code_hashes()
    C.write_json(TMPO / "engine-check.json", out)
    return out


def settings_compare(settings: dict) -> dict:
    """S1: the worker's /settings against teleocr_request.json base (fields as the trial's build_template took them)."""
    t = C.load_template()["base"]
    rt = t["runtime"]
    eng = settings.get("engine") or {}
    cs = settings["client_settings"]
    v = settings["versions"]
    now_ = {
        "engine_effective": {k: eng.get(k) for k in rt["engine_effective"]},
        "container_env": {k: val for k, val in sorted(settings["env"].items())},
        "versions": {k: v.get(k) for k in rt["versions"]},
        "vllm_general_plugins": v.get("vllm_general_plugins"),
        "worker_version": settings.get("worker_version"),
        "teleocr_config": B._sanitize(cs["config"]),
        "client": B._sanitize({"module": cs["module"], "base_client": cs["base_client"], "instance": cs["instance"]}),
        "TeleOCR_package": v.get("TeleOCR"),
    }
    frozen = {"engine_effective": rt["engine_effective"], "container_env": rt["container_env"], "versions": rt["versions"],
              "vllm_general_plugins": rt["vllm_general_plugins"], "worker_version": rt["worker"]["version"],
              "teleocr_config": t["teleocr_config"], "client": t["client"], "TeleOCR_package": t["code"]["packages"]["TeleOCR"]}
    res = {}
    for k in frozen:
        d = B._first_diff(json.loads(json.dumps(frozen[k])), json.loads(json.dumps(now_[k])))
        res[k] = "equal" if d is None else f"DIFFERENT: {d}"
    return {"equal": all(x == "equal" for x in res.values()), "fields": res, "engine_args_passed": eng.get("engine_args_passed")}


# ------------------------------------------------------------------ container helpers
def start_container(tag: str = TAG) -> dict:
    busy, used = C.busy_check()
    if busy:
        raise RuntimeError(f"GPU busy {used} MiB")
    info = S.start(tag)
    rec = {"name": info["name"], "started": info["started"], "load_seconds": info["load_seconds"], "ready_after_s": info["ready_after_s"],
           "gpu_baseline_mib": info["gpu_baseline_mib"], "ascii_mount": str(C.ASCII), "outputs_mount": str(C.OUTPUTS)}
    C.append_bytes(C.STATE / "containers.jsonl", json.dumps(rec) + "\n")
    return info


def healthy() -> bool:
    h = S.health()
    return bool(h and h.get("ready") and not h.get("engine_errored"))


# ------------------------------------------------------------------ local check (item 1, OD12)
REPEAT = [("A13", 1), ("A55", 10), ("A20", 19), ("A107", 5)]


def frozen_run_dir(aid: str) -> Path:
    c = sorted(TRIAL_PKGS.glob(f"*-{aid}-{FROZEN_HASH['A']}-a01"))
    return c[0]


def middle_kinds(d: str | None) -> str:
    return "none" if d is None else ("bbox" if "/bbox/" in d else ("span_text" if "/content" in d else "other"))


def cmd_local_check() -> dict:
    ids = [a for a, _ in REPEAT]
    LOCAL.mkdir(parents=True, exist_ok=True)
    C.ASCII = LOCAL / "ascii"
    C.OUTPUTS = LOCAL / "outputs"
    C.ASCII.mkdir(parents=True, exist_ok=True)
    prep_res = B.prepare(ids)  # the trial's prepare: source SHA-256 against the anchors, ASCII copy <sha256>.pdf
    res = {"at": iso(), "prepare": prep_res, "pages": [],
           "rule": "OD12: render PNG SHA-256 equal; middle JSON (trial _strip_middle: timing fields, page_idx, crop names normalised) "
                   "and page Markdown equal, or differ only in the trial repeat-probe kind (a bbox coordinate by 1 pt; one span's LaTeX form)"}
    S.stop("probe")
    info = start_container("probe")  # fresh container start
    res["container"] = {"name": info["name"], "load_seconds": info["load_seconds"], "gpu_baseline_mib": info["gpu_baseline_mib"]}
    res["settings_compare"] = settings_compare(info["settings"])
    C.write_json(LOCAL / "settings-probe.json", info["settings"])
    try:
        for aid, p in REPEAT:
            prep = C.prepared(aid)
            rec = {"anchor": aid, "page": p, "prepare_status": prep.get("status")}
            if prep.get("status") != "ok":
                rec["result"] = "STOP: source differs"
                res["pages"].append(rec)
                continue
            req = {"sha256": prep["copy_sha256"], "page_index": p - 1, "out": "probe", "timeout": PAGE_TIMEOUT_S}
            code, w = S.http_json("/page", req, timeout=PAGE_TIMEOUT_S + 60)
            rec["http"], rec["status"] = code, w.get("status")
            fdir = frozen_run_dir(aid) / "raw" / "pages"
            fr = C.read_json(fdir / f"page_{p:04d}.request.json")
            fw = fr["worker"]
            nm = fw["name"]
            if code != 200 or w.get("status") != "ok":
                rec["result"] = "STOP: failed page"
                rec["error"] = w.get("error")
                res["pages"].append(rec)
                continue
            nd = C.OUTPUTS / "probe" / nm
            rec["render_png_sha256_identical"] = w["image"]["png_sha256"] == fw["image"]["png_sha256"]
            rec["render_size"] = [w["image"]["width"], w["image"]["height"], w["image"]["scale"]]
            ma = C.read_json(fdir / f"page_{p:04d}" / f"{nm}_middle.json")
            mb = C.read_json(nd / f"{nm}_middle.json")
            d = B._first_diff(B._strip_middle(ma), B._strip_middle(mb))
            rec["middle_json"] = "identical" if d is None else "different"
            rec["first_difference"] = d
            rec["difference_kind"] = middle_kinds(d)
            mda = (fdir / f"page_{p:04d}" / f"{nm}.md").read_bytes()
            mdb = (nd / f"{nm}.md").read_bytes()
            rec["markdown"] = "identical" if mda == mdb else "different"
            if mda != mdb:
                a, b = mda.decode("utf-8"), mdb.decode("utf-8")
                i = next((k for k in range(min(len(a), len(b))) if a[k] != b[k]), min(len(a), len(b)))
                rec["markdown_first_divergence"] = {"offset": i, "frozen": a[max(0, i - 40):i + 60], "now": b[max(0, i - 40):i + 60]}
            ta = [b_.get("type") for pg in ma["pdf_info"] for b_ in pg.get("para_blocks", []) + pg.get("discarded_blocks", [])]
            tb = [b_.get("type") for pg in mb["pdf_info"] for b_ in pg.get("para_blocks", []) + pg.get("discarded_blocks", [])]
            rec["block_types_equal"] = ta == tb
            rec["empty"] = len(re.sub(r"\s", "", mdb.decode("utf-8"))) < 20
            stop = (not rec["render_png_sha256_identical"]) or (not rec["block_types_equal"]) or rec["empty"]
            rec["result"] = "STOP" if stop else ("identical" if d is None and mda == mdb else "allowed-kind? (operator reads first_difference)")
            res["pages"].append(rec)
    finally:
        S.stop("probe")
        C.ASCII = ASCII_RUN
        C.OUTPUTS = TMPO / "outputs"
    res["identical"] = sum(1 for x in res["pages"] if x.get("result") == "identical")
    res["stops"] = [f"{x['anchor']} p{x['page']}" for x in res["pages"] if str(x.get("result", "")).startswith("STOP")]
    C.write_json(LOCAL / "summary.json", res)
    return res


# ------------------------------------------------------------------ image step (item 2, OD3)
def cmd_stage() -> dict:
    PAGES.mkdir(parents=True, exist_ok=True)
    ASCII_RUN.mkdir(parents=True, exist_ok=True)
    IMG2PDF_REC.parent.mkdir(parents=True, exist_ok=True)
    names = sorted(x.name for x in INPUTS.iterdir() if x.is_file())
    copies = {}
    for n in names:
        data = (INPUTS / n).read_bytes()
        sha = C.sha256_bytes(data)
        dst = PAGES / f"{sha}{Path(n).suffix.lower()}"
        if not dst.is_file() or C.sha256_file(dst) != sha:
            C.atomic_write_bytes(dst, data)
        copies[n] = {"image_sha256": sha, "copy": dst.name, "bytes": len(data)}
    dup = [s for s, k in Counter(v["image_sha256"] for v in copies.values()).items() if k > 1]
    # in-container step: TeleOCR's own read_fn on every byte copy (resumable by record)
    script = EV / "teleocr_odb_img2pdf.py"
    overrides = ["model_path=/models/TeleOCR", "BACKEND=vllm-async-engine", "LAYOUT_MODE=Detection", "GPU_MEMORY_UTILIZATION=0.85"]
    name = f"{C.CONTAINER_PREFIX}-img2pdf"
    C.docker("rm", "-f", name)
    args = ["run", "--rm", "--name", name, "--network", "none", "-e", "TELEOCR_OVERRIDES=" + json.dumps(overrides),
            "-e", "HF_HUB_OFFLINE=1", "-e", "TRANSFORMERS_OFFLINE=1",
            "-v", f"{PAGES}:/work/pages:ro", "-v", f"{ASCII_RUN}:/work/ascii", "-v", f"{IMG2PDF_REC.parent}:/work/rec",
            "-v", f"{script}:/work/odbcode/teleocr_odb_img2pdf.py:ro", "--entrypoint", "python3", "nomi-teleocr:1",
            "-B", "/work/odbcode/teleocr_odb_img2pdf.py", "--in", "/work/pages", "--out", "/work/ascii", "--records", "/work/rec/img2pdf.jsonl"]
    t0 = time.time()
    cp = C.docker(*args, timeout=None)
    C.atomic_write_text(TMPO / "logs" / f"img2pdf-{now().strftime('%Y%m%dT%H%M%S')}.log",
                        "docker " + " ".join(args) + "\n\n" + cp.stdout_text + "\n[stderr]\n" + cp.stderr_text)
    secs = round(time.time() - t0, 1)
    recs = {}
    for ln in IMG2PDF_REC.read_bytes().decode("utf-8").splitlines():
        if ln.strip():
            r = json.loads(ln)
            recs[r["file"]] = r
    imap = {"created_at": iso(), "rule": "OD3 (a): byte copy -> TeleOCR read_fn in nomi-teleocr:1 (magika, images_bytes_to_pdf_bytes: Image.open, "
                                         "ImageOps.exif_transpose, convert RGB, Image.save PDF) -> ascii/<pdf sha256>.pdf -> frozen worker page_index 0",
            "img2pdf_rc": cp.returncode, "img2pdf_seconds": secs, "images": {}}
    errors = []
    for n in names:
        c = copies[n]
        r = recs.get(c["copy"])
        if not r:
            errors.append({"image": n, "error": "no record"})
            continue
        e = {"source": f"anchor/omnidocbench/aa1ee96d/inputs/images/{n}", **c,
             **{k: r.get(k) for k in ("status", "error", "magika_label", "format", "mode", "size_px", "exif_orientation", "warnings",
                                      "pdf_sha256", "pdf_bytes", "pdf_pages", "pdf_page_size_pt", "pdf_filters", "read_fn_seconds")}}
        if r.get("status") == "ok":
            e["sha8"] = r["pdf_sha256"][:8]
            e["worker_name"] = f"{e['sha8']}_p0001"
        else:
            errors.append({"image": n, "error": r.get("error")})
        imap["images"][n] = e
    ims = imap["images"]
    ok = {n: e for n, e in ims.items() if e.get("status") == "ok"}
    sha8 = Counter(e["sha8"] for e in ok.values())
    pdf_by_sha8 = {}
    for e in ok.values():
        pdf_by_sha8.setdefault(e["sha8"], set()).add(e["pdf_sha256"])
    pdfs = Counter(e["pdf_sha256"] for e in ok.values())
    hdr = recs[next(iter(recs))] if recs else {}
    imap.update(count=len(ims), ok=len(ok), errors=errors, duplicate_image_bytes=dup,
                sha8_collisions=sorted(k for k, v in pdf_by_sha8.items() if len(v) > 1),
                images_sharing_one_pdf=sorted(k for k, v in pdfs.items() if v > 1),
                step={k: hdr.get(k) for k in ("step", "pdf_tools", "pillow", "pypdfium2", "max_image_pixels")},
                formats=dict(Counter(e.get("format") for e in ims.values())), extensions=dict(Counter(Path(n).suffix for n in ims)),
                magika=dict(Counter(e.get("magika_label") for e in ims.values())), modes=dict(Counter(e.get("mode") for e in ims.values())),
                pdf_filters=dict(Counter(",".join(e.get("pdf_filters") or []) for e in ok.values())),
                exif_not_1=sorted(n for n, e in ims.items() if e.get("exif_orientation") not in (None, 1)),
                warnings=sorted(n for n, e in ims.items() if e.get("warnings")),
                page_size_equals_px=sum(1 for e in ok.values() if [round(x) for x in e["pdf_page_size_pt"]] == e["size_px"]),
                largest=max(ims, key=lambda n: (ims[n].get("size_px") or [0, 0])[0] * (ims[n].get("size_px") or [0, 0])[1]),
                format_ext_mismatch=sorted(n for n, e in ims.items() if (e.get("format") or "").lower().replace("jpeg", "jpg") != Path(n).suffix.lower().lstrip(".").replace("jpeg", "jpg")))
    C.write_json(INPUT_MAP, imap)
    return {k: imap[k] for k in ("count", "ok", "errors", "img2pdf_rc", "img2pdf_seconds", "duplicate_image_bytes", "sha8_collisions",
                                 "images_sharing_one_pdf", "step", "formats", "extensions", "magika", "modes", "pdf_filters", "exif_not_1",
                                 "warnings", "page_size_equals_px", "largest")} | {"format_ext_mismatch": len(imap["format_ext_mismatch"])}


def cmd_pilot_names() -> list:
    im = C.read_json(INPUT_MAP)
    names = sorted(im["images"])[:30]
    if im["largest"] not in names:
        names.append(im["largest"])
    fm = Counter(im["images"][n]["format"] for n in names)
    PILOT.mkdir(parents=True, exist_ok=True)
    C.atomic_write_bytes(PILOT / "pilot-names.txt", ("\n".join(names) + "\n").encode("utf-8"))
    return {"names": names, "formats": dict(fm)}


# ------------------------------------------------------------------ run (items 2, 3)
def page_dir(config: str, name: str) -> Path:
    return TRIALO / config / "pages" / name


def page_state(config: str, name: str) -> str:
    rq = C.read_json(page_dir(config, name) / "raw" / "pages" / "page_0001.request.json")
    if not rq:
        return "pending"
    return "done" if rq.get("status") == "succeeded" else "failed"


def all_names() -> list:
    return sorted(C.read_json(INPUT_MAP)["images"])


def select_names(limit, names_file) -> list:
    names = all_names()
    if names_file:
        want = [ln.strip() for ln in Path(names_file).read_text(encoding="utf-8").splitlines() if ln.strip()]
        have = set(names)
        names = [n for n in want if n in have]
    if limit:
        names = names[:limit]
    return names


def take_lock(cmd: str) -> None:
    if C.LOCK.is_file():
        lk = C.read_json(C.LOCK)
        if pid_alive(int(lk.get("pid") or 0)):
            raise RuntimeError(f"supervisor alive pid {lk['pid']}")
        log(f"stale lock pid {lk.get('pid')} removed")
        C.LOCK.unlink()
    C.write_json(C.LOCK, {"pid": os.getpid(), "command": cmd, "started_at": iso()})


def request_page(config: str, name: str, e: dict, cname: str, mon) -> tuple[bool, str | None]:
    pd = page_dir(config, name)
    rawp = pd / "raw" / "pages"
    rawp.mkdir(parents=True, exist_ok=True)
    if C.sha256_file(INPUTS / name) != e["image_sha256"] or C.sha256_file(ASCII_RUN / f"{e['pdf_sha256']}.pdf") != e["pdf_sha256"]:
        raise RuntimeError(f"{name}: image or PDF hash differs from input-map")
    req = {"sha256": e["pdf_sha256"], "page_index": 0, "out": config, "timeout": PAGE_TIMEOUT_S}
    started, t0 = iso(), time.time()
    spills0 = len(mon.spills)
    try:
        code, res = S.http_json("/page", req, timeout=PAGE_TIMEOUT_S + 60)
    except Exception as exc:
        code, res = None, {"status": "error", "error": {"type": type(exc).__name__, "message": str(exc)}}
    wall = round(time.time() - t0, 3)
    nm = e["worker_name"]
    src = C.OUTPUTS / config / nm
    ok = code == 200 and res.get("status") == "ok" and (src / f"{nm}_middle.json").is_file() and (src / f"{nm}.md").is_file()
    err = None
    if not ok:
        err = res.get("error") if isinstance(res, dict) else {"message": str(res)}
        if code == 200 and res.get("status") == "ok":
            err = {"type": "missing_output", "message": "worker answered ok but the middle JSON or the page Markdown is missing"}
    if len(mon.spills) > spills0:
        ok = False
        err = {"type": "spill_guard", "message": f"shared GPU memory above {mon.spill_limit} MiB on 2 reads; container stopped", "worker": err}
    side = {"image_name": name, "input_path": e["source"], "image_sha256": e["image_sha256"], "image_size_px": e["size_px"],
            "pdf_sha256": e["pdf_sha256"], "pdf_page_size_pt": e["pdf_page_size_pt"], "container": cname, "started_at": started,
            "finished_at": iso(), "wall_seconds": wall}
    if ok:
        dst = rawp / "page_0001"
        if dst.exists():
            shutil.rmtree(dst)
        shutil.move(str(src), str(dst))
        png = C.OUTPUTS / config / f"{nm}.png"
        if png.is_file():
            shutil.move(str(png), str(rawp / "page_0001.png"))
        wj = C.OUTPUTS / config / f"{nm}.worker.json"
        if wj.is_file():
            wj.unlink()  # the same answer is kept in page_0001.request.json
        prev = [C.read_json(f) for f in sorted(rawp.glob("page_0001.fail*.json"))]
        C.write_json(rawp / "page_0001.request.json", {"request": req, "page": 1, "status": "succeeded", "worker": res, **side,
                                                        "previous_errors": prev})  # last: marks the page done
        return True, None
    k = len(list(rawp.glob("page_0001.fail*.json"))) + 1
    C.write_json(rawp / f"page_0001.fail{k}.json", {"request": req, "http": code, "error": err, "health_after": S.health(), **side,
                                                     "worker_tail": {x: (res.get(x) or "")[-4000:] for x in ("stdout", "stderr")} if isinstance(res, dict) else None})
    if k >= 2:
        errs = [C.read_json(f) for f in sorted(rawp.glob("page_0001.fail*.json"))]
        C.write_json(rawp / "page_0001.request.json", {"request": req, "page": 1, "status": "failed", "errors": errs, **side})
        log(f"PAGE FAILED {config} {name}: {json.dumps(err)[:300]}")
    return False, json.dumps(err)[:400]


def cmd_run(config: str, limit, names_file, tag: str) -> int:
    names = select_names(limit, names_file)
    imap = C.read_json(INPUT_MAP)["images"]
    free_e = shutil.disk_usage(REPO).free / 2**30
    free_c = shutil.disk_usage(Path(os.environ["USERPROFILE"])).free / 2**30
    if free_e < 20 or free_c < 20:
        log(f"DISK LOW E: {free_e:.1f} GB / C: {free_c:.1f} GB free; run {config} not started")
        return 2
    take_lock(f"run {config} {tag}")
    idt = ident("A")
    limit_mib = C.load_template().get("spill_limit_mib")
    runs_log = TMPO / f"runs-{config}.jsonl"
    restarts = no_progress = 0
    segs = []
    rc = 0
    todo = [n for n in names if page_state(config, n) == "pending"]
    log(f"RUN START {config} {tag}: {len(todo)} of {len(names)} pages pending; config {idt['config_hash']}; free E: {free_e:.0f} GB, C: {free_c:.0f} GB; GPU {C.gpu_used_mib()} MiB")
    mon, seg, cname = None, None, None

    def close_segment(reason):
        nonlocal mon, seg
        if mon is not None:
            mon.stop()
            seg.update(ended=iso(), end_reason=reason, peak_vram_mib=mon.peak_vram, peak_shared_mib=mon.peak_shared,
                       peak_wsl_vm_mib=mon.peak_vm, spill_events=mon.spills)
            segs.append(seg)
            C.append_bytes(runs_log, json.dumps({"segment": seg}, default=str) + "\n")
            mon = None

    try:
        i = 0
        done_now = 0
        t_start = time.time()
        while i < len(todo):
            name = todo[i]
            if page_state(config, name) != "pending":
                i += 1
                continue
            if mon is None or not healthy():
                if mon is not None:
                    close_segment("container not healthy")
                    S.stop(TAG)
                info = start_container(TAG)
                cname = info["name"]

                def trip(shared, cname=cname):
                    C.stage_log("infer", f"SPILL {shared} limit={limit_mib}; stopping container {cname}")
                    log(f"SPILL {shared} MiB > limit {limit_mib}; container {cname} stopped (server death)")
                    C.docker("stop", "-t", "5", cname, timeout=60)

                seg = {"tag": tag, "container": cname, "started": iso(), "pages_ok": 0, "load_seconds": info.get("load_seconds"),
                       "ready_after_s": info.get("ready_after_s"), "baseline_vram_mib": info.get("gpu_baseline_mib")}
                if not (C.STATE / "settings-run.json").is_file():
                    C.write_json(C.STATE / "settings-run.json", info["settings"])
                    sc = settings_compare(info["settings"])
                    C.write_json(TMPO / "settings-compare-run.json", sc)
                    if not sc["equal"]:
                        raise RuntimeError(f"/settings differ from the frozen template: {sc['fields']}")
                mon = C.Monitor(spill_limit_mib=limit_mib, on_spill=trip, path=TMPO / "monitor" / f"{cname}-{int(time.time())}.jsonl").start()
            ok, err = request_page(config, name, imap[name], cname, mon)
            if ok:
                seg["pages_ok"] += 1
                done_now += 1
                no_progress = 0
                i += 1
                if done_now % 50 == 0:
                    C.stage_log("run", f"{config} {tag}: {done_now} pages this run, {time.time() - t_start:.0f} s")
                continue
            # engine error: restart the container if it is not healthy; retry the page once (or move on if failed for good)
            if not healthy():
                restarts += 1
                no_progress += 1
                close_segment(f"engine error on {name}: {err}")
                S.stop(TAG)
                log(f"ENGINE ERROR {config} {name}: {err}; container not healthy -> restarted (restart {restarts})")
            else:
                log(f"ENGINE ERROR {config} {name}: {err}; container healthy -> page retried in the same container")
            if page_state(config, name) == "failed":
                i += 1
            if no_progress > 6:
                raise RuntimeError("more than 6 restarts with no page done in between")
    except BaseException as e:
        rc = 1
        log(f"RUN STOPPED {config} {tag}: {type(e).__name__}: {e}")
    finally:
        close_segment("run end")
        try:
            S.stop(TAG)
        except Exception as exc:
            log(f"stop error {exc!r}")
        if rc == 0:
            st = status(config, names)
            log(f"RUN COMPLETE {config} {tag}: {json.dumps(st)}; restarts {restarts}; peak VRAM {max([s.get('peak_vram_mib') or 0 for s in segs] or [0])} MiB, "
                f"peak shared {max([s.get('peak_shared_mib') or 0 for s in segs] or [0])} MiB, peak WSL VM {max([s.get('peak_wsl_vm_mib') or 0 for s in segs] or [0])} MiB")
        if C.LOCK.is_file() and C.read_json(C.LOCK).get("pid") == os.getpid():
            C.LOCK.unlink()
    return rc


def detached(argv: list, logname: str) -> int:
    TMPO.mkdir(parents=True, exist_ok=True)
    logf = open(TMPO / logname, "ab")
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8")
    p = subprocess.Popen([sys.executable, "-X", "utf8", "-B", str(Path(__file__).resolve()), *argv], stdout=logf,
                         stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env,
                         creationflags=0x00000200 | 0x08000000, cwd=str(REPO))  # CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW
    print(json.dumps({"pid": p.pid}))
    return 0


def cmd_wait(lock: Path) -> int:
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
    return 0 if lines and "COMPLETE" in lines[-1] else 1


def status(config: str, names: list | None = None) -> dict:
    names = names or all_names()
    st = Counter(page_state(config, n) for n in names)
    return {"pages": len(names), "done": st["done"], "failed": st["failed"], "pending": st["pending"]}


# ------------------------------------------------------------------ infer.py comparison (item 2, OD3)
def cmd_infer_check() -> dict:
    """OD3: the README infer.py command on 3 pilot images (one JPEG, one PNG, the largest) in a fresh container with
    the same image and memory settings, compared with the worker's results for the same images (trial probe method:
    _strip_middle with crop names normalised). The images are named <worker name><ext>, so both sides use one name."""
    im = C.read_json(INPUT_MAP)["images"]
    pil = [ln.strip() for ln in (PILOT / "pilot-names.txt").read_text(encoding="utf-8").splitlines() if ln.strip()]
    largest = C.read_json(INPUT_MAP)["largest"]
    jpgs = [n for n in pil if im[n]["format"] == "JPEG" and n != largest]
    pngs = [n for n in pil if im[n]["format"] == "PNG"]
    # the pilot's only JPEG is the largest image (a JPEG): then the third image is the last pilot PNG (another document)
    chosen = [pngs[0], jpgs[0] if jpgs else pngs[-1], largest]
    pin = PILOT / "infer-in"
    if pin.exists():
        shutil.rmtree(pin)
    pin.mkdir(parents=True)
    for n in chosen:
        e = im[n]
        shutil.copyfile(PAGES / e["copy"], pin / f"{e['worker_name']}{Path(n).suffix.lower()}")
    io = C.OUTPUTS / "infer"
    if io.exists():
        shutil.rmtree(io)
    rs = S.runtime_settings()
    wrapper = "\n".join([  # the trial probe's wrapper (teleocr_batch.probe), output folder renamed
        "import sys, json, os, asyncio",
        "sys.path.insert(0, '/opt/TeleOCR')",
        "sys.argv = ['infer.py', '--image_sub_path', '/work/probe_in', '--result_save_path', '/work/outputs/infer', '--use_async',",
        "            '--override', 'model_path=/models/TeleOCR', 'BACKEND=vllm-async-engine', 'LAYOUT_MODE=Detection', 'GPU_MEMORY_UTILIZATION=" + str(rs["gpu_memory_utilization"]) + "']",
        "import infer  # runs random.seed(42) at import, as the README command does",
        "import TeleOCR.config as CONFIG",
        "from pathlib import Path",
        "from TeleOCR.vlm_utils.TeleOCR_model import TeleOCRMODEL_SERVICE",
        "a = infer.parse_args()",
        "CONFIG.update(a.override)",
        "CONFIG.show()",
        "kw = json.loads(os.environ['TELEOCR_ENGINE_ARGS'])",
        "async def go():",
        "    TeleOCRMODEL_SERVICE.get_model(CONFIG.BACKEND, CONFIG.model_path, None, **kw)",
        "    Path(a.result_save_path).mkdir(parents=True, exist_ok=True)",
        "    await infer.async_main(sorted(infer.get_image_paths(Path(a.image_sub_path))), Path(a.result_save_path))",
        "asyncio.run(go())",
    ])
    name = f"{C.CONTAINER_PREFIX}-infer"
    C.docker("rm", "-f", name)
    args = S.launch_args(name, rs, entry_override=["python3", "-B", "-c", wrapper], publish=False,
                         extra_mounts=[(str(pin), "/work/probe_in", "ro")])
    t0 = time.time()
    C.docker(*args, timeout=180)
    C.docker("wait", name, timeout=7200)
    logs = S.container_logs(name)
    C.atomic_write_text(PILOT / "infer-container.log", logs)
    C.docker("rm", "-f", name)
    out = {"at": iso(), "infer_wall_s": round(time.time() - t0, 1), "images": chosen, "pages": [],
           "note": "README infer.py run through its own parse_args/CONFIG.update/async_main; model pre-loaded with the same engine args (seed, kv_cache_memory_bytes) so infer.py's _init_model reuses it (as the trial probe)"}
    for n in chosen:
        e = im[n]
        nm = e["worker_name"]
        rec = {"image": n, "format": e["format"]}
        mi = io / nm / f"{nm}_middle.json"
        pdw = page_dir("A", n) / "raw" / "pages" / "page_0001"
        if not mi.is_file():
            rec["result"] = "infer.py produced no middle JSON"
            out["pages"].append(rec)
            continue
        if not (pdw / f"{nm}_middle.json").is_file():
            rec["result"] = "worker page missing"
            out["pages"].append(rec)
            continue
        a, b = C.read_json(mi), C.read_json(pdw / f"{nm}_middle.json")
        sa = B._strip_middle({"blocks": a["pdf_info"][0]["para_blocks"], "d": a["pdf_info"][0]["discarded_blocks"], "size": a["pdf_info"][0]["page_size"]})
        sb = B._strip_middle({"blocks": b["pdf_info"][0]["para_blocks"], "d": b["pdf_info"][0]["discarded_blocks"], "size": b["pdf_info"][0]["page_size"]})
        d = B._first_diff(sa, sb)
        ma, mb = (io / nm / f"{nm}.md").read_bytes().decode("utf-8"), (pdw / f"{nm}.md").read_bytes().decode("utf-8")
        rec.update(pages_in_infer_output=len(a["pdf_info"]), middle_blocks="identical" if d is None else "different", first_difference=d,
                   difference_kind=middle_kinds(d), markdown_equal_names_normalised=B._norm_names(ma) == B._norm_names(mb),
                   markdown_equal=ma == mb)
        out["pages"].append(rec)
    C.write_json(PILOT / "infer-check.json", out)
    return out


# ------------------------------------------------------------------ adapt + per-page stats
def prep_wrapper(e: dict) -> dict:
    """The trial adapter's per-document prepare record for one ODB image (prompt §2: recorded wrapper): one page, the
    PDF from TeleOCR's image path; page size in points = the PDF page (pypdfium2), rotation 0."""
    w, h = e["pdf_page_size_pt"]
    return {"anchor": None, "status": "ok", "pages": 1, "copy_sha256": e["pdf_sha256"],
            "page_info": [{"physical_page": 1, "mediabox_pt": [w, h], "cropbox_pt": [w, h], "rect_pt": [w, h], "rotation": 0,
                           "text_layer_chars_lt20": True}],
            "wrapper": "eval/code/omnidocbench/teleocr_odb.py prep_wrapper: ODB image via TeleOCR read_fn; one-page PDF"}


def page_stats(config: str, name: str) -> dict:
    pd = page_dir(config, name)
    doc = C.read_json(pd / "derived" / "v1" / "document.json")
    pg = doc["pages"][0]
    rq = C.read_json(pd / "raw" / "pages" / "page_0001.request.json")
    w = rq.get("worker") or {}
    logtxt = "\n".join(w.get("loguru", [])) + "\n" + (w.get("stdout") or "") + "\n" + (w.get("stderr") or "")
    ev = {k: len(rx.findall(logtxt)) for k, rx in B.LOG_EVENTS.items()}
    md = pg["markdown"] or ""
    blocks = pg["blocks"] or []
    rep = B.repetition(md)
    img = w.get("image") or {}
    chars = len(re.sub(r"\s", "", md))
    return {"image": name, "status": pg["status"], "previous_errors": len(rq.get("previous_errors") or []),
            "log_events": {k: v for k, v in ev.items() if v}, "wall_s": rq.get("wall_seconds"),
            "worker_wall_s": w.get("worker_wall_seconds"), "timings": w.get("teleocr_timings"),
            "render": {"width": img.get("width"), "height": img.get("height"), "scale": img.get("scale"),
                       "capped": bool(img.get("scale")) and img["scale"] < 200 / 72 - 1e-9, "long_side": max(img.get("width") or 0, img.get("height") or 0)},
            "chars": chars, "empty": chars < 20, "no_blocks": not blocks, "repetition": bool(rep["line_flag"] or rep["window_flag"]),
            "blocks": len(blocks), "block_types": dict(Counter(b["type"] for b in blocks)),
            "header_footer_blocks": sum(1 for b in blocks if b["teleocr"].get("header_footer"))}


def cmd_adapt(config: str, limit, names_file, force: bool = False) -> dict:
    names = select_names(limit, names_file)
    imap = C.read_json(INPUT_MAP)["images"]
    n = skipped = 0
    t0 = time.time()
    unknown = Counter()
    for name in names:
        if page_state(config, name) != "done":
            continue
        pd = page_dir(config, name)
        if not force and (pd / "stats.json").is_file() and (pd / "derived" / "v1" / ".complete").is_file():
            skipped += 1
            continue
        if force and (pd / "derived" / "v1").exists():
            shutil.rmtree(pd / "derived" / "v1")
        r = B.adapt_run(pd, prep_wrapper(imap[name]), [1])
        unknown.update(r.get("unknown_types") or {})
        C.write_json(pd / "stats.json", page_stats(config, name))
        n += 1
    return {"config": config, "adapted": n, "skipped": skipped, "unknown_types": dict(unknown), "seconds": round(time.time() - t0, 1)}


# ------------------------------------------------------------------ export, census, output check
_ILS = None


def ils():
    global _ILS
    if _ILS is None:
        sys.path.insert(0, str(REPO / "eval" / "code"))
        import info_loss_score as m  # the local scored views (prompt §2): imported, not copied
        _ILS = m
    return _ILS


def vendor_md(config: str, name: str) -> str:
    pd = page_dir(config, name)
    nm = C.read_json(pd / "raw" / "pages" / "page_0001.request.json")["worker"]["name"]
    return (pd / "raw" / "pages" / "page_0001" / f"{nm}.md").read_bytes().decode("utf-8")


def cmd_export(inp: str, limit, names_file) -> dict:
    """Predictions folder (input contract §3.2: <image name without extension>.md).
    A: pages_teleocr (teleocr-detection) page Markdown; if it raises, TeleOCR's own page Markdown (listed).
    A-vendor: TeleOCR's own page Markdown file, unchanged."""
    config = INPUT_CONFIG[inp]
    tag = f"pilot-{inp}" if (limit or names_file) else inp
    out = TMPO / "pred" / tag
    out.mkdir(parents=True, exist_ok=True)
    names = select_names(limit, names_file)
    want = {Path(n).stem + ".md" for n in names}
    if len(want) != len(names):
        raise SystemExit("an image name does not map to one prediction file name")
    stale = [p.name for p in out.iterdir() if p.name not in want]
    for s in stale:
        (out / s).unlink()
    rec = {"input": tag, "config": config, "pages": len(names), "written": 0, "missing": [], "removed_stale": stale, "view_raised": [], "files": {}}
    for n in names:
        dst = out / (Path(n).stem + ".md")
        if page_state(config, n) != "done":
            if dst.exists():
                dst.unlink()
            rec["missing"].append(n)
            continue
        if inp == "A-vendor":
            text = vendor_md(config, n)
        else:
            try:
                text = ils().pages_teleocr(str(page_dir(config, n)))[1][0]
            except Exception as e:
                text = vendor_md(config, n)
                rec["view_raised"].append({"image": n, "error": f"{type(e).__name__}: {e}"[:400]})
        data = text.encode("utf-8")
        C.atomic_write_bytes(dst, data)
        rec["written"] += 1
        rec["files"][dst.name] = hashlib.sha256(data).hexdigest()
    rec["folder_sha256"] = hashlib.sha256(json.dumps(rec["files"], sort_keys=True).encode()).hexdigest()
    rec["code_sha256"] = code_hashes()
    C.write_json(TMPO / "pred" / f"export-{tag}.json", rec)
    if rec["view_raised"]:
        log(f"EXPORT {tag}: pages_teleocr raised on {len(rec['view_raised'])} pages; TeleOCR's own Markdown used (listed in export-{tag}.json)")
    return {k: rec[k] for k in ("input", "pages", "written", "folder_sha256")} | {
        "missing": len(rec["missing"]), "removed_stale": len(stale), "view_raised": len(rec["view_raised"])}


IMG_ANY = re.compile(r"(!\[[^\]]*\]\()([^)\s]+)(\))|(<img[^>]*?src=[\"'])([^\"']+)([\"'])")


def norm_links(s: str) -> str:
    return IMG_ANY.sub(lambda m: (m.group(1) + "<IMG>" + m.group(3)) if m.group(1) else (m.group(4) + "<IMG>" + m.group(6)), s)


def cmd_pilot_compare() -> dict:
    """OD2: A (step 2 view) against TeleOCR's own page Markdown on the pilot pages, image links normalised."""
    names = [ln.strip() for ln in (PILOT / "pilot-names.txt").read_text(encoding="utf-8").splitlines() if ln.strip()]
    per = []
    for n in names:
        if page_state("A", n) != "done":
            per.append({"image": n, "state": page_state("A", n)})
            continue
        a = ils().pages_teleocr(str(page_dir("A", n)))[1][0]
        v = vendor_md("A", n)
        na, nv = norm_links(a), norm_links(v)
        import difflib
        sm = difflib.SequenceMatcher(None, na, nv, autojunk=False)
        diff_chars = sum(max(i2 - i1, j2 - j1) for op, i1, i2, j1, j2 in sm.get_opcodes() if op != "equal")
        per.append({"image": n, "raw_equal": a == v, "equal_after_link_normalisation": na == nv, "chars_differ": diff_chars,
                    "image_links": len(IMG_ANY.findall(v))})
    res = {"at": iso(), "pages": len(per), "pages_differ_after_normalisation": sum(1 for x in per if x.get("equal_after_link_normalisation") is False),
           "chars_differ_total": sum(x.get("chars_differ") or 0 for x in per), "pages_raw_equal": sum(1 for x in per if x.get("raw_equal")),
           "pages_with_image_links": sum(1 for x in per if x.get("image_links")), "per_page": per}
    res["A_vendor_needed"] = res["pages_differ_after_normalisation"] > 0
    C.write_json(PILOT / "a-vs-vendor.json", res)
    return res


def cmd_census(inp: str) -> dict:
    """OD15: Markdown pipe tables per input, counted by the MinerU converter (imported, not copied)."""
    sys.path.insert(0, str(EV))
    from mineru_odb import md_tables_to_html  # noqa: E402
    folder = TMPO / "pred" / inp
    per = {}
    for f in sorted(folder.glob("*.md")):
        k = md_tables_to_html(f.read_text(encoding="utf-8"))[1]
        if k:
            per[f.name] = k
    res = {"input": inp, "at": iso(), "files": len(list(folder.glob("*.md"))), "pipe_tables": sum(per.values()),
           "pages_with_pipe_tables": len(per), "per_page": per, "counter": "mineru_odb.md_tables_to_html(text)[1]"}
    C.write_json(TMPO / "pred" / f"census-{inp}.json", res)
    return res


def cmd_outcheck(inp: str) -> dict:
    """Prompt §2: missing or 0-byte prediction files per input; stop above 1% of the pages; list each with its worker
    answer, error and the server health at that time."""
    config = INPUT_CONFIG[inp]
    names = all_names()
    out = TMPO / "pred" / inp
    bad = []
    for n in names:
        f = out / (Path(n).stem + ".md")
        if f.is_file() and f.stat().st_size > 0:
            continue
        rp = page_dir(config, n) / "raw" / "pages"
        rq = C.read_json(rp / "page_0001.request.json") or {}
        fails = [C.read_json(x) for x in sorted(rp.glob("page_0001.fail*.json"))] if rp.exists() else []
        bad.append({"image": n, "file": "missing" if not f.is_file() else "0 bytes", "state": page_state(config, n),
                    "worker_status": (rq.get("worker") or {}).get("status"), "worker_error": (rq.get("worker") or {}).get("error"),
                    "attempts": [{k: a.get(k) for k in ("http", "error", "health_after", "container", "started_at")} for a in fails]})
    pages = len(names)
    st = status(config, names)
    empty = sum(1 for n in names if (page_dir(config, n) / "stats.json").is_file() and C.read_json(page_dir(config, n) / "stats.json").get("empty"))
    res = {"input": inp, "config": config, "pages": pages, "missing_or_0_byte": len(bad), "limit": pages * 0.01, "list": bad,
           "failed_pages": st["failed"], "pending": st["pending"], "empty_trial_rule": empty,
           "local_empty": f"{LOCAL_RUN['empty']} of {LOCAL_RUN['pages']}", "ok": len(bad) <= pages * 0.01 and st["pending"] == 0}
    C.write_json(TMPO / "pred" / f"outcheck-{inp}.json", res)
    return res


# ------------------------------------------------------------------ manifest
def cmd_manifest(config: str) -> dict:
    names = all_names()
    st = status(config, names)
    secs, ev, types = [], Counter(), Counter()
    failed, recovered, flagged = [], [], {"empty": [], "no_blocks": [], "repetition": []}
    capped, hf = 0, 0
    for n in names:
        s = page_state(config, n)
        pd = page_dir(config, n)
        rp = pd / "raw" / "pages"
        if s == "failed":
            failed.append({"image": n, "errors": [x.get("error") for x in C.read_json(rp / "page_0001.request.json")["errors"]]})
            continue
        if s != "done":
            continue
        rq = C.read_json(rp / "page_0001.request.json")
        if rq.get("previous_errors"):
            recovered.append({"image": n, "errors": [x.get("error") for x in rq["previous_errors"]]})
        sp = pd / "stats.json"
        if not sp.is_file():
            continue
        x = C.read_json(sp)
        secs.append(x.get("wall_s") or 0)
        ev.update(x.get("log_events") or {})
        types.update(x.get("block_types") or {})
        hf += x.get("header_footer_blocks") or 0
        capped += 1 if (x.get("render") or {}).get("capped") else 0
        for k in ("empty", "no_blocks", "repetition"):
            if x.get(k):
                flagged[k].append(n)
    segs = []
    rl = TMPO / f"runs-{config}.jsonl"
    if rl.is_file():
        for line in rl.read_bytes().decode("utf-8").splitlines():
            if '"segment"' in line:
                segs.append(json.loads(line)["segment"])
    ec = C.read_json(TMPO / "engine-check.json") or {}
    idt = ident("A")
    spills = [e for s in segs for e in (s.get("spill_events") or [])]
    man = {
        "service": "teleocr", "dataset": "OmniDocBench aa1ee96d (v1.6 content, 1651 pages)", "configuration": config, **idt,
        "request": C.effective_request("A"), "image": ec.get("image"), "code_commit": ec.get("code_commit"), "weights": ec.get("weights"),
        "memory": ec.get("memory"), "image_input": C.read_json(INPUT_MAP).get("rule"),
        "counts": st, "failed_pages": failed, "pages_with_errors_then_ok": recovered, "recovered_crashes": len(recovered),
        "container_starts": len(segs), "container_restarts": max(len(segs) - 1, 0), "spill_events": spills,
        "empty_pages": len(flagged["empty"]), "repetition_pages": len(flagged["repetition"]), "flagged_pages": flagged,
        "renders_capped_at_3500": capped, "log_events": dict(ev), "block_types": dict(types), "header_footer_blocks": hf,
        "seconds_per_page": {"mean_wall_s": round(sum(secs) / len(secs), 3) if secs else None,
                             "basis": "mean request wall time per finished page (the trial child's wall_seconds basis); container load excluded"},
        "gpu_hours": round(sum(secs) / 3600, 2), "load_seconds": [s.get("load_seconds") for s in segs],
        "peak_vram_mib": max([s.get("peak_vram_mib") or 0 for s in segs] or [0]),
        "peak_shared_mib": max([s.get("peak_shared_mib") or 0 for s in segs] or [0]),
        "peak_wsl_vm_mib": max([s.get("peak_wsl_vm_mib") or 0 for s in segs] or [0]),
        "gpu_baselines_mib": [s.get("baseline_vram_mib") for s in segs], "segments": segs,
        "local_run": LOCAL_RUN, "code_sha256": code_hashes(),
        "gold_isolation": "engine side receives only PDFs made by TeleOCR read_fn from byte copies of anchor/omnidocbench/aa1ee96d/inputs/images/; no gold path",
        "created_at": iso(),
    }
    C.write_json(TRIALO / config / "manifest.json", man)
    return {k: man[k] for k in ("counts", "seconds_per_page", "recovered_crashes", "container_restarts", "empty_pages", "repetition_pages",
                                "renders_capped_at_3500", "log_events", "peak_vram_mib", "peak_shared_mib", "peak_wsl_vm_mib", "load_seconds")} | {
        "failed": len(failed), "spills": len(spills), "no_blocks": len(flagged["no_blocks"])}


# ------------------------------------------------------------------ evals (item 4, OD14)
def fallbacks(run_dir: Path) -> dict:
    s = sorted((run_dir / "result").glob("*_run_summary.json"))
    if not s:
        return {"error": "no run summary"}
    fb = C.read_json(s[0]).get("stage_execution", {}).get("page_match", {}).get("fallbacks") or {}
    pages = sorted({n for x in fb.values() for n in (x.get("cases") or [])})
    return {"kinds": {k: len(x.get("cases") or []) for k, x in fb.items()}, "pages": pages, "count": len(pages)}


def eval_argv(inp: str, variant: str, limits: tuple, pred: Path | None = None, name: str | None = None) -> list:
    extra = ["--cdm"] if variant == "official" else ["--no-cdm", "--image", ROFIX]
    return [sys.executable, "-X", "utf8", "-B", str(EV / "run_eval.py"), "--name", name or f"{inp}-{variant}", "--pred",
            str(pred or TMPO / "pred" / inp), "--out", str(TMPO / "eval"), *extra, "--quick-timeout", str(limits[0]),
            "--match-timeout", str(limits[1])]


def eval_done(name: str) -> bool:
    sp = TMPO / "eval" / name / "summary.json"
    return sp.is_file() and (C.read_json(sp) or {}).get("rc") == 0


def run_parallel(jobs: list) -> None:
    t0 = time.time()
    procs = []
    (TMPO / "logs").mkdir(parents=True, exist_ok=True)
    for name, argv in jobs:
        d = TMPO / "eval" / name
        if d.exists():
            shutil.move(str(d), str(TMPO / "eval" / f"_incomplete-{name}-{now().strftime('%H%M%S')}"))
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


def run_metrics(run_dir: Path) -> dict:
    sys.path.insert(0, str(EV))
    import odb_metrics  # noqa: E402
    return odb_metrics.one(run_dir)


def gate_eval(inp: str) -> None:
    """OD14: the gate eval alone at the standard limits; with a fallback, again at 3x (first folder kept as
    _timeout-<name>; the 3x run is the reported value, the standard run the gate value)."""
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


def gate_value(inp: str) -> dict:
    name = f"{inp}-official"
    d = TMPO / "eval" / f"_timeout-{name}"
    d = d if d.exists() else TMPO / "eval" / name
    m = run_metrics(d)
    return {"folder": d.name, "overall": m.get("overall"), "metrics": m}


def vendor_gate() -> bool:
    r = C.read_json(PILOT / "a-vs-vendor.json")
    if r is None:
        raise RuntimeError("OD2 pilot comparison missing (pilot/a-vs-vendor.json)")
    return bool(r["A_vendor_needed"])


def cmd_evals(with_vendor: bool) -> str:
    if with_vendor:
        gate_eval("A-vendor")
        jobs = [(f"A-{v}", eval_argv("A", v, LONG_LIMITS)) for v in ("official", "rofix") if not eval_done(f"A-{v}")]
        if jobs:
            log(f"EVALS START {[n for n, _ in jobs]}: 3x limits {LONG_LIMITS[0]}/{LONG_LIMITS[1]} s, in parallel")
            run_parallel(jobs)
        return "A-vendor"
    gate_eval("A")
    if not eval_done("A-rofix"):
        log(f"EVALS START ['A-rofix']: 3x limits {LONG_LIMITS[0]}/{LONG_LIMITS[1]} s")
        run_parallel([("A-rofix", eval_argv("A", "rofix", LONG_LIMITS))])
    return "A"


def ci_argv(with_vendor: bool) -> list:
    out = TMPO / "eval"
    v1 = REPO / "tmp" / "v1odb"
    a = [sys.executable, "-X", "utf8", "-B", str(EV / "odb_ci.py"), "--run", f"tele-A={out / 'A-official'}", "--rofix", f"tele-A={out / 'A-rofix'}"]
    if with_vendor:
        a += ["--run", f"tele-A-vendor={out / 'A-vendor-official'}", "--pair", "tele-A,tele-A-vendor"]
    info = [("minicpm-B", v1 / "minicpmocr/eval/B-official", v1 / "minicpmocr/eval/B-rofix"),
            ("glm-B-noref", v1 / "glmocr/eval/B-noref-official", v1 / "glmocr/eval/B-noref-rofix"),
            ("lighton-0.8B", v1 / "lightonocr/eval/0.8B-grounding-official", v1 / "lightonocr/eval/0.8B-grounding-rofix"),
            ("mineru-B", v1 / "mineru/eval/B-official", v1 / "mineru/eval/B-rofix"),
            ("oxr-A-nohf", v1 / "oxr/eval/A-nohf-official", v1 / "oxr/eval/A-nohf-rofix")]
    for nm, o, r in info:
        ok = all((d / "summary.json").is_file() and (C.read_json(d / "summary.json") or {}).get("rc") == 0 for d in (o, r))
        if not ok:
            log(f"OD8 information pair with {nm} skipped: eval folder not complete")
            continue
        a += ["--run", f"{nm}={o}", "--rofix", f"{nm}={r}", "--pair", f"tele-A,{nm}"]
    return a + ["--n", "10000", "--seed", "0", "--out", str(out / "ci")]


def cmd_chain(evals_only: bool = False) -> int:
    """OD9: run A (resumable), adapt, manifest, exports, output check, census (OD15), evals (OD14), gate, intervals,
    metrics. A failing step runs again once by itself (owner, MinerU Q2 b); a second failure stops the chain."""
    chain_lock = TMPO / "chain-lock.json"
    C.write_json(chain_lock, {"pid": os.getpid(), "started_at": iso()})
    py = [sys.executable, "-X", "utf8", "-B"]
    out = TMPO / "eval"
    me = str(Path(__file__).resolve())
    (TMPO / "logs").mkdir(parents=True, exist_ok=True)

    def sh(name, argv):
        for attempt in (1, 2):
            t0 = time.time()
            with open(TMPO / "logs" / f"chain-{name}.log", "ab") as f:
                r = subprocess.run(argv, stdout=f, stderr=subprocess.STDOUT, cwd=str(REPO), creationflags=0x08000000)
            log(f"CHAIN {name}: rc {r.returncode}, {time.time() - t0:.0f} s" + (" (retry)" if attempt == 2 else ""))
            if r.returncode == 0:
                return
            if attempt == 1:
                log(f"CHAIN {name}: failed once; running it again (owner, MinerU Q2 b)")
        raise RuntimeError(f"{name} rc {r.returncode} (twice)")

    try:
        with_vendor = vendor_gate()
        inputs = ["A", "A-vendor"] if with_vendor else ["A"]
        log(f"CHAIN START ({'evals only' if evals_only else 'full'}): inputs {inputs} (OD2 from the pilot); run A; adapt; manifest; exports; output check; census (OD15); evals (OD14); gate; ci; metrics")
        while C.LOCK.is_file() and pid_alive(int(C.read_json(C.LOCK).get("pid") or 0)):
            time.sleep(60)
        if status("A")["pending"]:
            if evals_only:
                raise RuntimeError("A has pending pages; evals-only needs a complete run")
            sh("run-A", py + [me, "run", "--config", "A", "--tag", "full"])
        if not evals_only:
            sh("adapt-A", py + [me, "adapt", "--config", "A"])
            sh("manifest-A", py + [me, "manifest", "--config", "A"])
            for inp in inputs:
                sh(f"export-{inp}", py + [me, "export", "--config", inp])
        bad = []
        for inp in inputs:
            oc = cmd_outcheck(inp)
            log(f"OUTPUT CHECK {inp}: missing or 0-byte {oc['missing_or_0_byte']} (limit {oc['limit']:.1f}), failed pages {oc['failed_pages']}, "
                f"pending {oc['pending']}; empty by the trial rule {oc['empty_trial_rule']} of {oc['pages']} (local {oc['local_empty']})"
                + (f"; listed: {[x['image'] for x in oc['list']]}" if oc["list"] else ""))
            if not oc["ok"]:
                bad.append(inp)
        if bad:
            raise RuntimeError(f"output check failed for {bad}; see tmp/v1odb/teleocr/pred/outcheck-<input>.json")
        cs = cmd_census("A")  # OD15: never for the gate-only vendor input
        log(f"CENSUS (OD15) A: {cs['pipe_tables']} pipe tables on {cs['pages_with_pipe_tables']} pages"
            + ("; fixed method = official" if cs["pipe_tables"] == 0 else "; A-html needed"))
        if cs["pipe_tables"]:
            raise RuntimeError("OD15: pipe tables found in A; the A-html export and loss check are an operator step (not built into this driver)")
        gate_inp = cmd_evals(with_vendor)
        gv = gate_value(gate_inp)
        diff = None if gv["overall"] is None else round(gv["overall"] - 96.91, 2)
        passed = diff is not None and abs(diff) <= 1.0
        log(f"GATE (S5) {gate_inp}-official ({gv['folder']}): Overall {gv['overall']} vs published 96.91, difference {diff}: {'PASS' if passed else 'FAIL'}")
        sh("ci", ci_argv(with_vendor))
        runs = [str(out / f"A-{v}") for v in ("official", "rofix")] + ([str(out / "A-vendor-official")] if with_vendor else [])
        sh("metrics", py + [str(EV / "odb_metrics.py"), "--runs", *runs, "--published", "teleocr", "--json", str(out / "metrics-all.json")])
        log("CHAIN COMPLETE: items 3-5a machine work done; next: timeout re-checks (OD7), gold isolation check, report")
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


def eval_names() -> list:
    names = ["A-official", "A-rofix"]
    if (TMPO / "eval" / "A-vendor-official").exists():
        names.append("A-vendor-official")
    return names


def cmd_timeouts(run: bool) -> dict:
    out = TMPO / "eval"
    res = {"at": iso(), "evals": {}, "rechecks": {}}
    still = {}
    for name in eval_names():
        first = out / f"_timeout-{name}"
        rec = {"reported": fallbacks(out / name), "standard_limit_gate_folder": fallbacks(first) if first.exists() else None}
        for n in rec["reported"].get("pages") or []:
            still.setdefault(name.rsplit("-", 1)[0], set()).add(n)
        if first.exists():
            for n in (rec["standard_limit_gate_folder"] or {}).get("pages") or []:
                still.setdefault(name.rsplit("-", 1)[0], set()).add(n)
        res["evals"][name] = rec
    for inp, pages in still.items():
        rr = {"pages": sorted(pages), "rechecks": []}
        if run:
            for n in sorted(pages):  # one at a time (owner 18 Nov)
                stem = Path(n).stem
                pred = TMPO / "pred" / f"timeout1-{inp}-{stem}"
                if pred.exists():
                    shutil.rmtree(pred)
                pred.mkdir(parents=True)
                shutil.copyfile(TMPO / "pred" / inp / (stem + ".md"), pred / (stem + ".md"))
                nm = f"{inp}-timeout1-{stem}"
                r = subprocess.run([sys.executable, "-X", "utf8", str(EV / "run_eval.py"), "--name", nm, "--pred", str(pred),
                                    "--out", str(out), "--no-cdm", "--quick-timeout", "18000", "--match-timeout", "19800"],
                                   capture_output=True, cwd=str(REPO), creationflags=0x08000000)
                tr = out / nm
                one = {"page": n, "rc": r.returncode, "fallbacks": fallbacks(tr)}
                for el in ("text_block", "reading_order"):
                    one[el] = {"official": _per_page(out / f"{inp}-official", el).get(n), "recheck": _per_page(tr, el).get(n)}
                rr["rechecks"].append(one)
        res["rechecks"][inp] = rr
    C.write_json(out / "timeouts.json", res)
    return res


def cmd_gold_scan() -> dict:
    roots = [TRIALO, LOCAL, PILOT, TMPO / "monitor", TMPO / "logs", TMPO / "state", TMPO / "img2pdf"]
    files = [TMPO / x for x in ("input-map.json", "engine-check.json", "supervisor.log", "chain.log", "container_packages-now.txt",
                                "settings-compare-run.json")] + sorted(TMPO.glob("runs-*.jsonl"))
    hits, word, n = [], [], 0
    for p in [f for r in roots if r.is_dir() for f in r.rglob("*") if f.is_file()] + [f for f in files if f.is_file()]:
        if p.name.startswith("chain-eval") or p.name in ("chain-ci.log", "chain-metrics.log") or p.name.startswith("pilot-eval"):
            continue
        n += 1
        if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".pdf"):
            continue
        t = p.read_bytes().decode("utf-8", "replace")
        if "aa1ee96d/gold" in t or "/gold/" in t or "\\gold\\" in t or "OmniDocBench.json" in t:
            hits.append(p.relative_to(REPO).as_posix())
        elif re.search(r"gold", t, re.I):
            word.append(p.relative_to(REPO).as_posix())
    seen = Counter()
    for nm in all_names():
        rq = C.read_json(page_dir("A", nm) / "raw" / "pages" / "page_0001.request.json")
        if rq:
            seen[str(Path(rq["input_path"]).parent.as_posix())] += 1
    res = {"at": iso(), "files_scanned": n, "gold_path_hits": hits, "word_gold_only": word, "engine_input_folders": dict(seen)}
    C.write_json(TMPO / "gold-scan.json", res)
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("command")
    ap.add_argument("--config", default="A")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--names")
    ap.add_argument("--tag", default="full")
    ap.add_argument("--force", action="store_true")
    a, _ = ap.parse_known_args()
    c = a.command
    J = lambda x, n=12000: print(json.dumps(x, indent=1, default=str, ensure_ascii=False)[:n])  # noqa: E731
    if c == "engine-check":
        J(cmd_engine_check())
    elif c == "local-check":
        J(cmd_local_check())
    elif c == "stage":
        J(cmd_stage())
    elif c == "pilot-names":
        J(cmd_pilot_names())
    elif c == "run":
        return cmd_run(a.config, a.limit, a.names, a.tag)
    elif c == "launch":
        return detached(["run", *sys.argv[2:]], "supervisor.log")
    elif c == "chain":
        return cmd_chain()
    elif c == "evals":
        return cmd_chain(evals_only=True)
    elif c in ("launch-chain", "launch-evals"):
        return detached(["chain" if c == "launch-chain" else "evals"], "chain.log")
    elif c == "wait":
        return cmd_wait(C.LOCK)
    elif c == "wait-chain":
        return cmd_wait(TMPO / "chain-lock.json")
    elif c == "infer-check":
        J(cmd_infer_check())
    elif c == "pilot-compare":
        J({k: v for k, v in cmd_pilot_compare().items() if k != "per_page"})
    elif c == "adapt":
        J(cmd_adapt(a.config, a.limit, a.names, a.force))
    elif c == "export":
        J(cmd_export(a.config, a.limit, a.names))
    elif c == "census":
        J({k: v for k, v in cmd_census(a.config).items() if k != "per_page"})
    elif c == "outcheck":
        J({k: v for k, v in cmd_outcheck(a.config).items() if k != "list"})
    elif c == "manifest":
        J(cmd_manifest(a.config))
    elif c == "status":
        J(status(a.config, select_names(a.limit, a.names)))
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
