"""OXR-1.0 (frozen A01-A107 trial engine) on OmniDocBench: batch driver (host side, system Python 3.13).

Prompt: eval/prompts/v1-odb-oxr.md. Uses the frozen trial's scripts in step4/code/ unchanged (oxr_common, oxr_serve,
oxr_child helpers, oxr_adapt, oxr_checks helpers, oxr_render, oxr_batch probe helpers). Nothing here changes a quality
setting or a configuration hash. Only record paths are redirected at run time (container state, logs, crops, lock,
progress log), so that the frozen trial records under tmp/oxr/ stay unchanged.

Image input (prompt §2, OD3): the original ODB file bytes are sent as the form field `file`, name
<sha8>_p0001<original extension>, content type image/jpeg or image/png. The OXR API decodes by content
(oxr/pipeline/orchestrator.py _decode_document_images: cv2.imdecode(..., IMREAD_COLOR) for every extension but .pdf).
The only source read is anchor/omnidocbench/aa1ee96d/inputs/images/.

Request and failure rule (prompt §2): the trial child's form fields (api_key local, output_formats markdown+json,
feature_config from the configuration); a page has a result only when HTTP 200, code 0 and data.result exist
(oxr_common.parse_response ok). Any other answer -> page_0001.fail<k>.json, container restarted (as the trial), page
retried once; a second failure -> failed.json.

    py -3.13 -X utf8 -B eval/code/omnidocbench/oxr_odb.py <command> [--config A|V|A-keephf|A-nohf|V-vendor] [--limit N] [--names FILE]
commands: engine-check local-check stage pilot-names run launch wait adapt export census outcheck manifest status
          chain launch-chain wait-chain evals timeouts timeouts-list gold-scan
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
import time
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
CODE4 = REPO / "step4" / "code"
sys.path.insert(0, str(CODE4))
import oxr_common as C  # noqa: E402  (puts the trial's host venv site-packages first on sys.path)

EV = REPO / "eval" / "code" / "omnidocbench"
INPUTS = REPO / "anchor" / "omnidocbench" / "aa1ee96d" / "inputs" / "images"
TMPO = REPO / "tmp" / "v1odb" / "oxr"
STAGE_INDEX = TMPO / "stage-index.json"
LOCAL = TMPO / "local-check"
TRIALO = REPO / "trials" / "v1-odb" / "oxr"
DOCO = REPO / "doc" / "trials" / "v1-odb-oxr"
TRIAL_TMP = REPO / "tmp" / "oxr"  # frozen trial records (read only)
FROZEN_HASH = {"base": "de816554", "A": "b46b9a9c"}
INPUT_CONFIG = {"A-keephf": "A", "A-nohf": "A", "V-vendor": "V"}
LOCAL_RUN = {  # A01-A107 trial, config A (doc/trials/oxr/summary.md; comparison doc §3.1, §5.2), S6
    "failed": 2, "failed_pages": "A61 p3, p7 (code 1137)", "recovered_crashes": 3, "empty": 12, "repetition": 22,
    "events": {"reading_order_repaired": 34, "token_cap_recovery": 59, "token_cap_unrecovered": 41,
               "document_processing_failed": 4, "token_cap_no_recovery": 2},
    "peak_vram_mib": 7940, "peak_shared_mib": 7311, "peak_wsl_vm_mib": 19415, "s_per_page": 5.51, "pages": 2075}
STD_LIMITS = (300, 420)
LONG_LIMITS = (900, 1260)  # OD14: three times the standard limits
ROFIX = "nomi-omnidocbench-eval:7ddb8df4-rofix"
AGENT = "claude-code/claude-opus-5-5"
CT = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png"}

# Redirect the trial helpers' records away from the frozen trial's files (read-only paths stay: template, frozen.json,
# models inventory). C.TMP is used for the crop folder (/app/outputs mount) and containers.jsonl.
C.TMP = TMPO
C.LOGS = TMPO / "logs"
C.CONTAINER_STATE = TMPO / "container.json"
C.LOCK = TMPO / "lock.json"
C.PROGRESS = DOCO / "progress.md"
C.AGENT = AGENT
import oxr_serve as S  # noqa: E402
S.OUTPUTS = TMPO / "outputs"
S.MODEL_DIR = TRIAL_TMP / "models" / "OXR-1.0"  # the trial's weights path (oxr_serve computes it from C.TMP at import)
import oxr_child as CH  # noqa: E402  (copy_crops, container_slice, cgroup_cpu_usec)
import oxr_adapt as AD  # noqa: E402
import oxr_checks as CK  # noqa: E402  (repetition, slice_container_log, EVENT_PATTERNS)


def log(msg: str) -> None:
    line = f"- {C.now_sydney().strftime('%Y-%m-%d %H:%M %z')} [{AGENT}] {msg}\n"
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
    h[Path(__file__).resolve().relative_to(REPO).as_posix()] = C.sha256_file(Path(__file__).resolve())
    return h


def ident(config: str) -> dict:
    i = C.config_identity(config)
    if i["base_config_hash"] != FROZEN_HASH["base"] or (config in FROZEN_HASH and i["config_hash"] != FROZEN_HASH[config]):
        raise RuntimeError(f"configuration hash differs: base {i['base_config_hash']} {config} {i['config_hash']}")
    return i


def form_fields(config: str) -> dict:
    fc = ident(config)["request"]["configuration"]["feature_config"]
    return {"api_key": "local", "output_formats": ["markdown", "json"], "feature_config": json.dumps(fc)}


# ------------------------------------------------------------------ engine check (item 1, S1)
def cmd_engine_check() -> dict:
    out = {"at": C.iso_now(), "problems": []}
    t = C.load_template()["base"]
    prod = t["product"]
    r = C.docker("image", "inspect", prod["built_image"], "--format", "{{json .}}")
    if r.returncode != 0:
        out["problems"].append("image missing")
        C.write_json(TMPO / "engine-check.json", out)
        return out
    info = json.loads(r.stdout.decode())
    out["image"] = {"tag": prod["built_image"], "id": info["Id"], "frozen_id": prod["built_image_id"],
                    "id_equal": info["Id"] == prod["built_image_id"], "created": info.get("Created"),
                    "size_gb": round(info.get("Size", 0) / 1e9, 2)}
    # BuildKit keeps no tagged copy of the base image: the digest is read from the build log (FROM ... resolve)
    blog = TRIAL_TMP / "logs" / "v1odb-build.log"
    bt = blog.read_text(encoding="utf-8", errors="replace") if blog.is_file() else ""
    out["base_resolved_in_build_log"] = f"resolve docker.io/{prod['base_image']}" in bt
    if not out["base_resolved_in_build_log"]:
        out["problems"].append("base image digest not found in the build log")
    df = (TRIAL_TMP / "repo" / "docker" / "Dockerfile.allinone").read_text(encoding="utf-8")
    out["dockerfile_base_arg"] = re.search(r"ARG VLLM_IMAGE=(\S+)", df).group(1)
    if out["dockerfile_base_arg"] != prod["base_image"]:
        out["problems"].append("Dockerfile base differs")
    head = subprocess.run(["git", "-c", "safe.directory=*", "-C", str(TRIAL_TMP / "repo"), "rev-parse", "HEAD"],
                          capture_output=True, text=True).stdout.strip()
    out["code_commit"] = head
    if head != prod["code_commit"]:
        out["problems"].append(f"code commit {head}")
    # container versions and package lists of the three venvs (frozen record: step4/code/oxr_container_packages.txt)
    sh = ("for v in /opt/vllm-venv /opt/oxr-venv /opt/dfine-venv; do echo \"## $v (system-site-packages)\"; "
          "$v/bin/python -m pip freeze --all 2>/dev/null; done")
    r = C.docker("run", "--rm", "--network", "none", "--entrypoint", "/bin/sh", prod["built_image"], "-c", sh, timeout=600)
    pk = r.stdout.decode("utf-8", "replace").replace("\r\n", "\n")
    C.atomic_write_bytes(TMPO / "container_packages-now.txt", pk.encode())
    frozen_pk = (CODE4 / "oxr_container_packages.txt").read_text(encoding="utf-8").replace("\r\n", "\n")
    a_lines, b_lines = frozen_pk.strip().splitlines(), pk.strip().splitlines()
    out["container_packages"] = {"equal": a_lines == b_lines, "lines_frozen": len(a_lines), "lines_now": len(b_lines),
                                 "only_frozen": sorted(set(a_lines) - set(b_lines))[:40],
                                 "only_now": sorted(set(b_lines) - set(a_lines))[:40]}
    if a_lines != b_lines:
        out["problems"].append("container package lists differ")
    vers = {}
    for name in ("vllm", "torch", "transformers", "somark-oxr", "oxr-vllm-plugin", "sopdf", "pypdfium2"):
        m = re.findall(rf"(?im)^{re.escape(name).replace('-', '[-_]')}==(\S+)$", pk)
        vers[name] = sorted(set(m))
    rp = C.docker("run", "--rm", "--network", "none", "--entrypoint", "/opt/oxr-venv/bin/python", prod["built_image"],
                  "-c", "import sys;print(sys.version.split()[0])", timeout=300)
    vers["python"] = rp.stdout.decode().strip()
    out["container_versions"] = vers
    # weights: every file against the inventory
    inv = C.read_json(TRIAL_TMP / "models-inventory.json")
    out["inventory_sha256"] = C.sha256_file(TRIAL_TMP / "models-inventory.json")
    if out["inventory_sha256"] != t["models_inventory_sha256"]:
        out["problems"].append("inventory file differs")
    root = TRIAL_TMP / "models" / "OXR-1.0"
    bad = [f["path"] for f in inv["files"] if not (root / f["path"]).is_file() or C.sha256_file(root / f["path"]) != f["sha256"]]
    out["weights"] = {"revision": inv["revision"], "files": len(inv["files"]), "bad": bad}
    if bad or inv["revision"] != prod["weights_revision"]:
        out["problems"].append(f"weights differ: {bad}")
    # configuration hashes with the trial code
    i = C.config_identity("A")
    out["config_hash"] = {"base": i["base_config_hash"], "A": i["config_hash"]}
    if out["config_hash"] != FROZEN_HASH:
        out["problems"].append(f"config hash {out['config_hash']}")
    out["server_args"] = t["server"]["vllm_args"]
    out["container_env"] = t["server"]["container_env"]
    out["memory"] = {k: v for k, v in t["server"]["memory"].items() if k != "note"}
    out["spill_limit_mib"] = C.frozen().get("spill_limit_mib")
    out["launch_args_preview"] = S.launch_args("preview", S.memory_settings())
    out["gpu_used_mib"] = C.gpu_used_mib()
    out["host_venv_freeze_sha256"] = hashlib.sha256(subprocess.run(
        [str(TRIAL_TMP / ".venv" / "Scripts" / "python.exe"), "-m", "pip", "freeze", "--all", "--disable-pip-version-check"],
        capture_output=True).stdout.replace(b"\r\n", b"\n")).hexdigest()
    out["code_sha256"] = code_hashes()
    C.write_json(TMPO / "engine-check.json", out)
    return out


# ------------------------------------------------------------------ container helpers
def container_running() -> bool:
    return any(len(c) > 1 and c[1] == "running" for c in C.our_containers())


def ensure_container() -> dict:
    if container_running():
        return C.read_json(C.CONTAINER_STATE)
    st = S.start()
    if st["status"] != "ready":
        raise RuntimeError(f"container failed to start: {st.get('health')}")
    return st


# ------------------------------------------------------------------ local check (item 1, OD12)
REPEAT = [("A08", 1, "A08-pall"), ("A13", 2, "A13-pall"), ("A55", 10, "A55-p10-12"), ("A20", 19, "A20-p19-21")]


def cmd_local_check() -> dict:
    import requests
    import oxr_render as R
    import oxr_batch as B  # strip_volatile, first_diff (trial probe helpers)
    anchors = {a["id"]: a for a in C.load_anchors()}
    res = {"at": C.iso_now(), "pages": [], "rule": "OD12: canonical JSON with data.task_id, metadata.processing_time_ms and "
           "metadata.debug_timing removed (trial strip_volatile), against the frozen pilot response"}
    if container_running():
        S.stop()
    st = ensure_container()  # fresh container start
    res["container"] = st["name"]
    form = form_fields("A")
    try:
        for aid, p, pdir in REPEAT:
            prep = C.read_json(TRIAL_TMP / "prepare" / f"{aid}.json")
            info = next(x for x in prep["pages"] if x["page"] == p)
            a = anchors[aid]
            src = Path(a["absolute_source"])
            pdf = src.read_bytes()
            rec = {"anchor": aid, "page": p, "source_sha256_ok": C.sha256_bytes(pdf) == prep["source_sha256"]}
            png = next(R.render_pages(pdf, [p]))[1]
            rec["png_sha256_ok"] = C.sha256_bytes(png) == info["png_sha256"]
            if not (rec["source_sha256_ok"] and rec["png_sha256_ok"]):
                rec["error"] = "input differs from the trial"
                res["pages"].append(rec)
                continue
            t0 = time.time()
            r = requests.post(C.API_URL + "/v1/parse/sync", data=form, files={"file": (info["file_name"], png, "image/png")}, timeout=3600)
            rec["wall_s"] = round(time.time() - t0, 2)
            rec["http"] = r.status_code
            C.atomic_write_bytes(LOCAL / f"{aid}-p{p}.json", r.content)
            pr = C.parse_response(r.content)
            rec["ok"] = pr["ok"]
            frozen_body = (TRIAL_TMP / "pilot" / pdir / "raw" / "pages" / f"page_{p:04d}.json").read_bytes()
            fa = C.canonical_json(B.strip_volatile(json.loads(frozen_body)))
            fb = C.canonical_json(B.strip_volatile(json.loads(r.content))) if pr["ok"] else ""
            rec["identical"] = fa == fb
            rec["first_difference"] = None if fa == fb else B.first_diff(fa, fb)
            fp = C.parse_response(frozen_body)
            types = lambda q: [b.get("type") for pg in q["pages"] for b in pg.get("blocks", [])]
            rec["block_types_equal"] = types(fp) == types(pr) if pr["ok"] else False
            rec["markdown_equal"] = (fp["markdown"] or "") == (pr["markdown"] or "")
            rec["form"] = "same" if pr["ok"] and rec["block_types_equal"] and (pr["markdown"] or "").strip() else "DIFFERENT"
            res["pages"].append(rec)
    finally:
        S.stop()
    res["identical"] = sum(1 for x in res["pages"] if x.get("identical"))
    res["pass_form"] = all(x.get("form") == "same" for x in res["pages"]) and len(res["pages"]) == 4
    C.write_json(LOCAL / "summary.json", res)
    return res


# ------------------------------------------------------------------ input step (item 2, OD3)
def cmd_stage() -> dict:
    from PIL import Image
    import PIL
    names = sorted(x.name for x in INPUTS.iterdir() if x.is_file())
    idx = C.read_json(STAGE_INDEX) if STAGE_INDEX.is_file() else {"images": {}}
    Image.MAX_IMAGE_PIXELS = None  # header read only (size, EXIF); the engine gets the original bytes
    for name in names:
        if name in idx["images"]:
            continue
        data = (INPUTS / name).read_bytes()
        sha = C.sha256_bytes(data)
        with Image.open(INPUTS / name) as im:
            fmt, mode, (w, h) = im.format, im.mode, im.size
            try:
                ori = im.getexif().get(0x0112)
            except Exception:
                ori = None
        ext = Path(name).suffix.lower()
        idx["images"][name] = {"source": f"anchor/omnidocbench/aa1ee96d/inputs/images/{name}", "sha256": sha, "bytes": len(data),
                               "format": fmt, "mode": mode, "exif_orientation": ori, "original_px": [w, h],
                               "file_name": f"{sha[:8]}_p0001{ext}", "content_type": f"image/{fmt.lower()}"}
    recs = idx["images"]
    idx.update(created_at=C.iso_now(), count=len(recs), pillow=PIL.__version__,
               rule="original file bytes sent unchanged (no resize, no re-encode, no crop, no EXIF transpose); name <sha8>_p0001<original extension>; content type from the decoded format (Pillow), not the extension",
               extensions=dict(Counter(Path(n).suffix for n in recs)), formats=dict(Counter(r["format"] for r in recs.values())),
               exif_not_1=sorted(n for n, r in recs.items() if r["exif_orientation"] not in (None, 1)),
               largest=max(recs, key=lambda n: recs[n]["original_px"][0] * recs[n]["original_px"][1]),
               largest_png=max((n for n in recs if recs[n]["format"] == "PNG"), key=lambda n: recs[n]["original_px"][0] * recs[n]["original_px"][1]),
               format_ext_mismatch=sorted(n for n, r in recs.items() if CT[Path(n).suffix.lower()] != f"image/{r['format'].lower()}"))
    C.write_json(STAGE_INDEX, idx)
    return {k: idx[k] for k in ("count", "extensions", "formats", "exif_not_1", "largest", "largest_png", "format_ext_mismatch", "pillow")}


def cmd_pilot_names() -> list:
    idx = C.read_json(STAGE_INDEX)
    names = sorted(idx["images"])[:30]
    for n in (idx["largest"], idx["largest_png"]):
        if n not in names:
            names.append(n)
    p = TMPO / "pilot-names.txt"
    C.atomic_write_bytes(p, ("\n".join(names) + "\n").encode("utf-8"))
    return names


# ------------------------------------------------------------------ run (items 2, 3)
def page_dir(config: str, name: str) -> Path:
    return TRIALO / config / "pages" / name


def page_state(config: str, name: str) -> str:
    rp = page_dir(config, name) / "raw" / "pages"
    if (rp / "page_0001.json").is_file():
        return "done"
    if (rp / "page_0001.failed.json").is_file():
        return "failed"
    return "pending"


def all_names() -> list:
    return sorted(C.read_json(STAGE_INDEX)["images"])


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
    C.write_json(C.LOCK, {"pid": os.getpid(), "command": cmd, "started_at": C.iso_now()})


def request_page(config: str, name: str, rec: dict, form: dict, idt: dict, cname: str, mon) -> tuple[bool, str | None]:
    import requests
    pd = page_dir(config, name)
    rawp = pd / "raw" / "pages"
    data = (INPUTS / name).read_bytes()
    sha = C.sha256_bytes(data)
    if sha != rec["sha256"]:
        raise RuntimeError(f"{name}: image hash differs from stage index")
    cpu0 = CH.cgroup_cpu_usec(cname)
    t0 = time.time()
    status, body, err = None, None, None
    try:
        r = requests.post(C.API_URL + "/v1/parse/sync", data=form, files={"file": (rec["file_name"], data, rec["content_type"])},
                          timeout=idt["request"]["api"]["client"]["http_timeout_s"])
        status, body = r.status_code, r.content
    except Exception as exc:
        err = f"{type(exc).__name__}: {exc}"
    t1 = time.time()
    cpu1 = CH.cgroup_cpu_usec(cname) if err is None else None
    parsed = C.parse_response(body) if body is not None else None
    ok = bool(err is None and status == 200 and parsed and parsed["ok"])
    if not ok and err is None:
        err = f"http {status}; " + (parsed["error"] if parsed else "no body")
    if mon.tripped.is_set():
        ok = False
        err = (err or "") + f"; SPILL guard tripped (shared > {mon.limit} MiB)"
    size = ((parsed or {}).get("pages") or [{}])[0].get("page_size") if parsed and parsed["ok"] else None
    side = {"image_name": name, "input_path": rec["source"], "file_name": rec["file_name"], "content_type": rec["content_type"],
            "image_sha256": sha, "image_bytes": len(data), "original_px": rec["original_px"], "endpoint": "POST /v1/parse/sync",
            "form_fields": form, "http_status": status, "code": parsed["code"] if parsed else None,
            "message": parsed["message"] if parsed else None, "wall_s": round(t1 - t0, 3),
            "started_utc": C.utc_rfc3339(t0), "finished_utc": C.utc_rfc3339(t1), "container": cname,
            "container_cpu_usec": (cpu1 - cpu0) if cpu0 is not None and cpu1 is not None else None,
            "response_sha256": C.sha256_bytes(body) if body is not None else None, "task_id": parsed["task_id"] if parsed else None,
            "page_size": size, "page_size_equals_original": (size == {"w": rec["original_px"][0], "h": rec["original_px"][1]}) if size else None,
            "error": None if ok else err, "config": config, "config_hash": idt["config_hash"]}
    logs_dir = pd / "raw" / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    sl = CH.container_slice(cname, t0, t1)
    with open(logs_dir / "container.log", "ab") as fh:
        fh.write(f"=== page 1 {side['started_utc']} .. {side['finished_utc']} container {cname} ok={ok}\n".encode())
        fh.write(sl)
    if ok:
        side["crops"] = CH.copy_crops(pd, parsed["markdown"], parsed["pages"])
        C.write_json(rawp / "page_0001.request.json", side)
        C.atomic_write_bytes(rawp / "page_0001.json", body)  # last: its presence marks the page done
        return True, None
    k = len(list(rawp.glob("page_0001.fail*.request.json"))) + 1 if rawp.exists() else 1
    if body is not None:
        C.atomic_write_bytes(rawp / f"page_0001.fail{k}.json", body)
    C.write_json(rawp / f"page_0001.fail{k}.request.json", side)
    if k >= 2:
        errs = [C.read_json(f).get("error") for f in sorted(rawp.glob("page_0001.fail*.request.json"))]
        C.write_json(rawp / "page_0001.failed.json", {"image_name": name, "status": "failed",
                                                       "reason": "failed in two consecutive fresh containers", "errors": errs})
        log(f"PAGE FAILED {config} {name}: {err}")
    return False, err


def cmd_run(config: str, limit, names_file, tag: str) -> int:
    names = select_names(limit, names_file)
    idx = C.read_json(STAGE_INDEX)["images"]
    free_e = shutil.disk_usage(REPO).free / 2**30
    free_c = shutil.disk_usage(Path(os.environ["USERPROFILE"])).free / 2**30
    if free_e < 20 or free_c < 20:
        log(f"DISK LOW E: {free_e:.1f} GB / C: {free_c:.1f} GB free; run {config} not started")
        return 2
    take_lock(f"run {config} {tag}")
    idt = ident(config)
    form = form_fields(config)
    limit_mib = C.frozen().get("spill_limit_mib")
    runs_log = TMPO / f"runs-{config}.jsonl"
    restarts = no_progress = 0
    segs = []
    rc = 0
    todo = [n for n in names if page_state(config, n) == "pending"]
    log(f"RUN START {config} {tag}: {len(todo)} of {len(names)} pages pending; config {idt['config_hash']}; free E: {free_e:.0f} GB, C: {free_c:.0f} GB; GPU {C.gpu_used_mib()} MiB")
    mon, cname = None, None
    seg = None

    def close_segment(reason):
        nonlocal mon, seg
        if mon is not None:
            s = mon.stop()
            seg.update(s, ended=C.iso_now(), end_reason=reason)
            segs.append(seg)
            with open(runs_log, "ab") as f:
                f.write((json.dumps({"segment": seg}, default=str) + "\n").encode())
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
            if mon is None:
                st = ensure_container()
                cname = st["name"]

                def trip(shared, cname=cname):
                    C.stage_log("infer", f"SPILL {shared} limit={limit_mib}; stopping container {cname}")
                    log(f"SPILL {shared} MiB > limit {limit_mib}; container {cname} stopped (server death)")
                    C.docker("stop", "-t", "5", cname, timeout=60)

                seg = {"tag": tag, "container": cname, "started": C.iso_now(), "pages_ok": 0, "start_s": st.get("start_s"),
                       "baseline_vram_mib": st.get("baseline_vram_mib")}
                mon = C.Monitor(sink=TMPO / "monitor" / f"{cname}.jsonl", spill_limit_mib=limit_mib, on_trip=trip).start()
            ok, err = request_page(config, name, idx[name], form, idt, cname, mon)
            if ok:
                seg["pages_ok"] += 1
                done_now += 1
                no_progress = 0
                i += 1
                if done_now % 50 == 0:
                    C.stage_log("run", f"{config} {tag}: {done_now} pages this run, {time.time() - t_start:.0f} s")
                continue
            # engine error: restart the container (trial rule) and retry the page once (or move on if it failed for good)
            restarts += 1
            no_progress += 1
            close_segment(f"engine error on {name}: {err}")
            S.stop()
            log(f"ENGINE ERROR {config} {name}: {err}; container restarted (restart {restarts})")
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
            S.stop()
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


# ------------------------------------------------------------------ adapt + per-page stats
def prep_wrapper(rec: dict) -> dict:
    """The trial adapter's per-document record for one ODB image (prompt §2: recorded wrapper). The image has no PDF
    page, so the 'page rect' is the image in pixels: bbox.pt then equals bbox.px."""
    w, h = rec["original_px"]
    return {"source_sha256": rec["sha256"], "page_count": 1,
            "pages": [{"page": 1, "png_path": rec["source"], "png_sha256": rec["sha256"], "pdf_rect_pt": [w, h],
                       "mediabox_pt": [0, 0, w, h], "rotation": 0, "png_px": [w, h]}],
            "wrapper": "eval/code/omnidocbench/oxr_odb.py prep_wrapper: ODB image; page rect = image pixels"}


def page_stats(config: str, name: str) -> dict:
    pd = page_dir(config, name)
    doc = C.read_json(pd / AD.DERIVED / "document.json")
    pg = doc["pages"][0]
    lines = CK.slice_container_log(pd).get(1, [])
    ev = {k: sum(1 for l in lines if re.search(rx, l)) for k, rx in CK.EVENT_PATTERNS.items()}
    side = C.read_json(pd / "raw" / "pages" / "page_0001.request.json")
    fails = sorted((pd / "raw" / "pages").glob("page_0001.fail*.request.json"))
    out = {"image": name, "status": pg["status"], "fail_attempts": len(fails),
           "fail_errors": [C.read_json(f).get("error") for f in fails], "log_events": {k: v for k, v in ev.items() if v},
           "wall_s": side.get("wall_s"), "page_size_equals_original": side.get("page_size_equals_original")}
    md = pg["markdown"] or ""
    blocks = pg["blocks"] or []
    rep = CK.repetition(md)
    out.update({"chars": sum(1 for ch in md if not ch.isspace()), "empty": sum(1 for ch in md if not ch.isspace()) < 20,
                "repetition": bool(rep["line_flag"] or rep["window_flag"]), "blocks": len(blocks),
                "block_types": dict(Counter(b["type"] for b in blocks)),
                "header_footer_blocks": sum(1 for b in blocks if b.get("oxr.header_footer")),
                "api_warnings": len(pg.get("warnings") or [])})
    return out


def cmd_adapt(config: str, limit, names_file, force: bool = False) -> dict:
    names = select_names(limit, names_file)
    idx = C.read_json(STAGE_INDEX)["images"]
    n = skipped = 0
    t0 = time.time()
    for name in names:
        if page_state(config, name) != "done":
            continue
        pd = page_dir(config, name)
        if not force and (pd / "stats.json").is_file() and (pd / AD.DERIVED / "document.json").is_file():
            skipped += 1
            continue
        AD.adapt_run(pd, prep_wrapper(idx[name]), [1])
        C.write_json(pd / "stats.json", page_stats(config, name))
        n += 1
    return {"config": config, "adapted": n, "skipped": skipped, "seconds": round(time.time() - t0, 1)}


# ------------------------------------------------------------------ export, census, output check
_ILS = None


def ils():
    global _ILS
    if _ILS is None:
        sys.path.insert(0, str(REPO / "eval" / "code"))
        import info_loss_score as m  # the local scored views (prompt §2): imported, not copied
        _ILS = m
    return _ILS


def cmd_export(inp: str, limit, names_file) -> dict:
    """Predictions folder (input contract §3.2: <image name without extension>.md).
    A-keephf: pages_oxr(False); A-nohf: pages_oxr(True) (falls back to the A-keephf Markdown if it raises);
    V-vendor: outputs.markdown of config V, unchanged."""
    config = INPUT_CONFIG[inp]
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
           "nohf_raised": [], "files": {}}
    for n in names:
        pd = page_dir(config, n)
        dst = out / (n[:-4] + ".md")
        if page_state(config, n) != "done":
            if dst.exists():
                dst.unlink()
            rec["missing"].append(n)
            continue
        if inp == "V-vendor":
            text = C.parse_response((pd / "raw" / "pages" / "page_0001.json").read_bytes())["markdown"] or ""
        elif inp == "A-keephf":
            text = ils().pages_oxr(False)(str(pd))[1][0]
        else:
            try:
                text = ils().pages_oxr(True)(str(pd))[1][0]
            except Exception as e:
                text = ils().pages_oxr(False)(str(pd))[1][0]
                rec["nohf_raised"].append({"image": n, "error": f"{type(e).__name__}: {e}"[:400]})
        data = text.encode("utf-8")
        C.atomic_write_bytes(dst, data)
        rec["written"] += 1
        rec["files"][dst.name] = hashlib.sha256(data).hexdigest()
    rec["folder_sha256"] = hashlib.sha256(json.dumps(rec["files"], sort_keys=True).encode()).hexdigest()
    rec["code_sha256"] = code_hashes()
    C.write_json(TMPO / "pred" / f"export-{tag}.json", rec)
    if rec["nohf_raised"]:
        log(f"EXPORT {tag}: _oxr_drop_hf raised on {len(rec['nohf_raised'])} pages; A-keephf Markdown used (listed in export-{tag}.json)")
    return {k: rec[k] for k in ("input", "pages", "written", "folder_sha256")} | {
        "missing": len(rec["missing"]), "removed_stale": len(stale), "nohf_raised": len(rec["nohf_raised"])}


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
    res = {"input": inp, "at": C.iso_now(), "files": len(list(folder.glob("*.md"))), "pipe_tables": sum(per.values()),
           "pages_with_pipe_tables": len(per), "per_page": per, "counter": "mineru_odb.md_tables_to_html(text)[1]"}
    C.write_json(TMPO / "pred" / f"census-{inp}.json", res)
    return res


def cmd_outcheck(inp: str) -> dict:
    """Prompt §2: missing or 0-byte prediction files per input; stop above 1% of the pages; list each with its
    HTTP status, code, message and the container health at that time (container-start records)."""
    config = INPUT_CONFIG[inp]
    names = all_names()
    out = TMPO / "pred" / inp
    bad = []
    for n in names:
        f = out / (n[:-4] + ".md")
        if f.is_file() and f.stat().st_size > 0:
            continue
        pd = page_dir(config, n)
        rp = pd / "raw" / "pages"
        attempts = [C.read_json(x) for x in sorted(rp.glob("page_0001*.request.json"))] if rp.exists() else []
        bad.append({"image": n, "file": "missing" if not f.is_file() else "0 bytes", "state": page_state(config, n),
                    "attempts": [{k: a.get(k) for k in ("http_status", "code", "message", "error", "container", "started_utc")} for a in attempts]})
    pages = len(names)
    st = status(config, names)
    empty = 0
    for n in names:
        sp = page_dir(config, n) / "stats.json"
        if sp.is_file() and C.read_json(sp).get("empty"):
            empty += 1
    res = {"input": inp, "config": config, "pages": pages, "missing_or_0_byte": len(bad), "limit": pages * 0.01, "list": bad,
           "failed_pages": st["failed"], "pending": st["pending"], "empty_trial_rule": empty,
           "local_empty": f"{LOCAL_RUN['empty']} of {LOCAL_RUN['pages']}", "ok": len(bad) <= pages * 0.01 and st["pending"] == 0}
    C.write_json(TMPO / "pred" / f"outcheck-{inp}.json", res)
    return res


# ------------------------------------------------------------------ manifest
def cmd_manifest(config: str) -> dict:
    names = all_names()
    st = status(config, names)
    secs, ev, flags, types = [], Counter(), Counter(), Counter()
    failed, recovered, flagged = [], [], {"empty": [], "repetition": []}
    size_ne = []
    for n in names:
        s = page_state(config, n)
        pd = page_dir(config, n)
        rp = pd / "raw" / "pages"
        fails = sorted(rp.glob("page_0001.fail*.request.json")) if rp.exists() else []
        if s == "failed":
            failed.append({"image": n, "errors": C.read_json(rp / "page_0001.failed.json")["errors"]})
            continue
        if s != "done":
            continue
        if fails:
            recovered.append({"image": n, "errors": [C.read_json(f).get("error") for f in fails]})
        sp = pd / "stats.json"
        if not sp.is_file():
            continue
        x = C.read_json(sp)
        secs.append(x.get("wall_s") or 0)
        ev.update(x.get("log_events") or {})
        types.update(x.get("block_types") or {})
        flags["header_footer_blocks"] += x.get("header_footer_blocks") or 0
        flags["api_warnings"] += x.get("api_warnings") or 0
        if x.get("empty"):
            flagged["empty"].append(n)
        if x.get("repetition"):
            flagged["repetition"].append(n)
        if x.get("page_size_equals_original") is False:
            size_ne.append(n)
    segs = []
    rl = TMPO / f"runs-{config}.jsonl"
    if rl.is_file():
        for line in rl.read_bytes().decode("utf-8").splitlines():
            if '"segment"' in line:
                segs.append(json.loads(line)["segment"])
    ec = C.read_json(TMPO / "engine-check.json") if (TMPO / "engine-check.json").is_file() else {}
    idt = C.config_identity(config)
    spills = [e for s in segs for e in (s.get("spill_events") or []) if e.get("event") == "SPILL"]
    man = {
        "service": "oxr", "dataset": "OmniDocBench aa1ee96d (v1.6 content, 1651 pages)", "configuration": config,
        "config_hash": idt["config_hash"], "config_sha256": idt["config_sha256"], "base_config_hash": idt["base_config_hash"],
        "request": idt["request"], "image": ec.get("image"), "code_commit": ec.get("code_commit"), "weights": ec.get("weights"),
        "memory": S.memory_settings(), "spill_limit_mib": C.frozen().get("spill_limit_mib"),
        "image_input": C.read_json(STAGE_INDEX).get("rule"), "page_size_not_equal_original": size_ne,
        "counts": st, "failed_pages": failed, "pages_with_errors_then_ok": recovered,
        "recovered_crashes": len(recovered), "container_restarts": len(segs) - 1 if segs else 0, "spill_events": spills,
        "empty_pages": len(flagged["empty"]), "repetition_pages": len(flagged["repetition"]), "flagged_pages": flagged,
        "log_events": dict(ev), "block_types": dict(types), "flags": dict(flags),
        "seconds_per_page": {"mean_wall_s": round(sum(secs) / len(secs), 3) if secs else None,
                             "basis": "mean request wall time per finished page (the trial's s/page basis); container start excluded"},
        "gpu_hours": round(sum(secs) / 3600, 2),
        "peak_vram_mib": max([s.get("peak_vram_mib") or 0 for s in segs] or [0]),
        "peak_shared_mib": max([s.get("peak_shared_mib") or 0 for s in segs] or [0]),
        "peak_wsl_vm_mib": max([s.get("peak_wsl_vm_mib") or 0 for s in segs] or [0]),
        "gpu_baselines_mib": [s.get("baseline_vram_mib") for s in segs], "segments": segs,
        "local_run": LOCAL_RUN, "code_sha256": code_hashes(),
        "gold_isolation": "engine side receives only anchor/omnidocbench/aa1ee96d/inputs/images/ file bytes; no gold path",
        "created_at": C.iso_now(),
    }
    C.write_json(TRIALO / config / "manifest.json", man)
    return {k: man[k] for k in ("counts", "seconds_per_page", "recovered_crashes", "container_restarts", "empty_pages",
                                "repetition_pages", "log_events", "peak_vram_mib", "peak_shared_mib", "peak_wsl_vm_mib")} | {
        "failed": len(failed), "spills": len(spills), "page_size_not_equal_original": len(size_ne)}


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
    return sp.is_file() and C.read_json(sp).get("rc") == 0


def run_parallel(jobs: list) -> None:
    t0 = time.time()
    procs = []
    (TMPO / "logs").mkdir(parents=True, exist_ok=True)
    for name, argv in jobs:
        d = TMPO / "eval" / name
        if d.exists():
            shutil.move(str(d), str(TMPO / "eval" / f"_incomplete-{name}-{C.now_sydney().strftime('%H%M%S')}"))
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
    import odb_metrics  # noqa: E402  (Overall = the eval's notebook value, as in every earlier ODB report)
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


def cmd_evals_a() -> None:
    gate_eval("A-nohf")
    jobs = [("A-nohf-rofix", eval_argv("A-nohf", "rofix", LONG_LIMITS))] if not eval_done("A-nohf-rofix") else []
    if jobs:
        log(f"EVALS START ['A-nohf-rofix']: 3x limits {LONG_LIMITS[0]}/{LONG_LIMITS[1]} s")
        run_parallel(jobs)
    jobs = [(f"A-keephf-{v}", eval_argv("A-keephf", v, LONG_LIMITS)) for v in ("official", "rofix") if not eval_done(f"A-keephf-{v}")]
    if jobs:
        log(f"EVALS START {[n for n, _ in jobs]}: 3x limits {LONG_LIMITS[0]}/{LONG_LIMITS[1]} s, in parallel")
        run_parallel(jobs)


def ci_argv(with_v: bool) -> list:
    out = TMPO / "eval"
    v1 = REPO / "tmp" / "v1odb"
    a = [sys.executable, "-X", "utf8", "-B", str(EV / "odb_ci.py")]
    for inp in ("A-keephf", "A-nohf"):
        a += ["--run", f"oxr-{inp}={out / f'{inp}-official'}", "--rofix", f"oxr-{inp}={out / f'{inp}-rofix'}"]
    a += ["--pair", "oxr-A-keephf,oxr-A-nohf"]
    if with_v:
        a += ["--run", f"oxr-V-vendor={out / 'V-vendor-official'}", "--pair", "oxr-A-nohf,oxr-V-vendor"]
    info = [("minicpm-B", v1 / "minicpmocr/eval/B-official", v1 / "minicpmocr/eval/B-rofix"),
            ("glm-B-noref", v1 / "glmocr/eval/B-noref-official", v1 / "glmocr/eval/B-noref-rofix"),
            ("lighton-0.8B", v1 / "lightonocr/eval/0.8B-grounding-official", v1 / "lightonocr/eval/0.8B-grounding-rofix"),
            ("mineru-B", v1 / "mineru/eval/B-official", v1 / "mineru/eval/B-rofix")]
    for nm, o, r in info:
        ok = all((d / "summary.json").is_file() and C.read_json(d / "summary.json").get("rc") == 0 for d in (o, r))
        if not ok:
            log(f"OD8 information pairs with {nm} skipped: eval folder not complete")
            continue
        a += ["--run", f"{nm}={o}", "--rofix", f"{nm}={r}", "--pair", f"oxr-A-keephf,{nm}", "--pair", f"oxr-A-nohf,{nm}"]
    return a + ["--n", "10000", "--seed", "0", "--out", str(out / "ci")]


def cmd_chain(evals_only: bool = False) -> int:
    """OD9: run A (resumable), adapt, manifest, exports, output check, census (OD15), evals (OD14), gate; config V only if
    the gate fails (OD2); intervals, metrics. A failing step stops it (each step runs again once first)."""
    chain_lock = TMPO / "chain-lock.json"
    C.write_json(chain_lock, {"pid": os.getpid(), "started_at": C.iso_now()})
    py = [sys.executable, "-X", "utf8", "-B"]
    out = TMPO / "eval"
    me = str(Path(__file__).resolve())
    (TMPO / "logs").mkdir(parents=True, exist_ok=True)

    def sh(name, argv):
        for attempt in (1, 2):  # owner Q2 (b), 19 Nov: a failed step runs again once by itself
            t0 = time.time()
            with open(TMPO / "logs" / f"chain-{name}.log", "ab") as f:
                r = subprocess.run(argv, stdout=f, stderr=subprocess.STDOUT, cwd=str(REPO), creationflags=0x08000000)
            log(f"CHAIN {name}: rc {r.returncode}, {time.time() - t0:.0f} s" + (" (retry)" if attempt == 2 else ""))
            if r.returncode == 0:
                return
            if attempt == 1:
                log(f"CHAIN {name}: failed once; running it again (owner Q2 b)")
        raise RuntimeError(f"{name} rc {r.returncode} (twice)")

    def prepare_inputs(cfg, inputs):
        if status(cfg)["pending"]:
            if evals_only:
                raise RuntimeError(f"{cfg} has pending pages; evals-only needs a complete run")
            sh(f"run-{cfg}", py + [me, "run", "--config", cfg, "--tag", "full"])
        if not evals_only:
            sh(f"adapt-{cfg}", py + [me, "adapt", "--config", cfg])
            sh(f"manifest-{cfg}", py + [me, "manifest", "--config", cfg])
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
            raise RuntimeError(f"output check failed for {bad}; see tmp/v1odb/oxr/pred/outcheck-<input>.json")

    try:
        log(f"CHAIN START ({'evals only' if evals_only else 'full'}): run A; adapt; manifest; exports; output check; census (OD15); evals (OD14); gate; V only if the gate fails; ci; metrics")
        while C.LOCK.is_file() and pid_alive(int(C.read_json(C.LOCK).get("pid") or 0)):
            time.sleep(60)
        prepare_inputs("A", ["A-keephf", "A-nohf"])
        html_needed = []
        for inp in ("A-keephf", "A-nohf"):
            cs = cmd_census(inp)
            log(f"CENSUS (OD15) {inp}: {cs['pipe_tables']} pipe tables on {cs['pages_with_pipe_tables']} pages"
                + ("; fixed method = official" if cs["pipe_tables"] == 0 else "; <input>-html needed"))
            if cs["pipe_tables"]:
                html_needed.append(inp)
        if html_needed:
            raise RuntimeError(f"OD15: pipe tables found in {html_needed}; the -html export and loss check are not built into this driver yet (operator step)")
        cmd_evals_a()
        gv = gate_value("A-nohf")
        diff = None if gv["overall"] is None else round(gv["overall"] - 97.03, 2)
        passed = diff is not None and abs(diff) <= 1.0
        log(f"GATE (S5) A-nohf-official ({gv['folder']}): Overall {gv['overall']} vs published 97.03, difference {diff}: {'PASS' if passed else 'FAIL'}")
        with_v = False
        if not passed:
            log("OD2: gate failed -> item 5, config V (vendor default)")
            prepare_inputs("V", ["V-vendor"])
            gate_eval("V-vendor")
            gvv = gate_value("V-vendor")
            log(f"GATE line 2 V-vendor-official ({gvv['folder']}): Overall {gvv['overall']} vs 97.03, difference {None if gvv['overall'] is None else round(gvv['overall'] - 97.03, 2)}")
            with_v = True
        else:
            log("item 5 not needed (gate passed)")
        sh("ci", ci_argv(with_v))
        runs = [str(out / f"{i}-{v}") for i in ("A-nohf", "A-keephf") for v in ("official", "rofix")]
        runs += [str(out / "V-vendor-official")] if with_v else []
        sh("metrics", py + [str(EV / "odb_metrics.py"), "--runs", *runs, "--published", "oxr10", "--json", str(out / "metrics-all.json")])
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
    names = ["A-nohf-official", "A-nohf-rofix", "A-keephf-official", "A-keephf-rofix"]
    if (TMPO / "eval" / "V-vendor-official").exists():
        names.append("V-vendor-official")
    return names


def cmd_timeouts(run: bool) -> dict:
    """OD7: fallback pages per eval (the reported folder, and the standard-limit gate folder if kept); each page that
    falls back in a reported folder is re-checked alone, one at a time, with long limits (information only)."""
    out = TMPO / "eval"
    res = {"at": C.iso_now(), "evals": {}, "rechecks": {}}
    still = {}
    for name in eval_names():
        first = out / f"_timeout-{name}"
        rec = {"reported": fallbacks(out / name), "standard_limit_gate_folder": fallbacks(first) if first.exists() else None}
        for n in rec["reported"].get("pages") or []:
            still.setdefault(name.rsplit("-", 1)[0], set()).add(n)
        res["evals"][name] = rec
    for inp, pages in still.items():
        rr = {"pages": sorted(pages), "rechecks": []}
        if run:
            for n in sorted(pages):  # one at a time (owner 18 Nov)
                pred = TMPO / "pred" / f"timeout1-{inp}-{n[:-4]}"
                if pred.exists():
                    shutil.rmtree(pred)
                pred.mkdir(parents=True)
                shutil.copyfile(TMPO / "pred" / inp / (n[:-4] + ".md"), pred / (n[:-4] + ".md"))
                nm = f"{inp}-timeout1-{n[:-4]}"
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
    roots = [TRIALO, LOCAL, TMPO / "monitor", TMPO / "logs"]
    files = [TMPO / x for x in ("stage-index.json", "engine-check.json", "supervisor.log", "chain.log", "container.json",
                                "containers.jsonl", "container_packages-now.txt")] + sorted(TMPO.glob("runs-*.jsonl"))
    hits, word, n = [], [], 0
    for p in [f for r in roots if r.is_dir() for f in r.rglob("*") if f.is_file()] + [f for f in files if f.is_file()]:
        if p.name.startswith("chain-eval") or p.name in ("chain-ci.log", "chain-metrics.log"):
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
    for cfg in ("A", "V"):
        for nm in all_names():
            rq = page_dir(cfg, nm) / "raw" / "pages" / "page_0001.request.json"
            if rq.is_file():
                seen[str(Path(C.read_json(rq)["input_path"]).parent.as_posix())] += 1
    res = {"at": C.iso_now(), "files_scanned": n, "gold_path_hits": hits, "word_gold_only": word, "engine_input_folders": dict(seen)}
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
    if c == "engine-check":
        print(json.dumps(cmd_engine_check(), indent=1, default=str)[:12000])
    elif c == "local-check":
        print(json.dumps(cmd_local_check(), indent=1, default=str, ensure_ascii=False)[:12000])
    elif c == "stage":
        print(json.dumps(cmd_stage(), ensure_ascii=False))
    elif c == "pilot-names":
        print(json.dumps(cmd_pilot_names(), ensure_ascii=False))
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
    elif c == "adapt":
        print(json.dumps(cmd_adapt(a.config, a.limit, a.names, a.force)))
    elif c == "export":
        print(json.dumps(cmd_export(a.config, a.limit, a.names)))
    elif c == "census":
        print(json.dumps({k: v for k, v in cmd_census(a.config).items() if k != "per_page"}))
    elif c == "outcheck":
        print(json.dumps({k: v for k, v in cmd_outcheck(a.config).items() if k != "list"}))
    elif c == "manifest":
        print(json.dumps(cmd_manifest(a.config), indent=1))
    elif c == "status":
        print(json.dumps(status(a.config, select_names(a.limit, a.names))))
    elif c == "timeouts":
        print(json.dumps(cmd_timeouts(run=True), indent=1, ensure_ascii=False)[:6000])
    elif c == "timeouts-list":
        print(json.dumps(cmd_timeouts(run=False), indent=1, ensure_ascii=False)[:6000])
    elif c == "gold-scan":
        print(json.dumps(cmd_gold_scan(), indent=1, ensure_ascii=False)[:6000])
    else:
        raise SystemExit(f"unknown command {c}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
