"""OvisOCR3 (frozen A01-A107 trial engine, config A structured) on OmniDocBench: batch driver (host side, Python 3.13).

Prompt: eval/prompts/v1-odb-ovisocr3.md. Uses the frozen trial's scripts in step4/code/ unchanged: ovisocr3_common
(docker, GPU and shared-memory readers), ovisocr3_serve (container start/stop/health with the frozen engine arguments),
ovisocr3_batch.Monitor (the trial's spill guard), ovisocr3_batch.verify_frozen, ovisocr3_child.native_view and
effective_request, ovisocr3_adapt.adapt (adapter ovisocr3-adapter-v1) and ovisocr3_checks.check_run (the trial's flags).
Nothing here changes a quality setting or a configuration hash. Only record paths are redirected at run time (pages
mount, logs, monitor, lock, progress log, serve state), so the frozen trial records under tmp/ovisocr3/ stay unchanged.

Image input (OD3 option a): each ODB image is byte-copied to tmp/v1odb/ovisocr3/pages/<image sha256>/page_0001.png
(JPEG bytes stay JPEG; Pillow decodes by content). The frozen worker reads it (POST /page {sha256: image sha256,
page_index: 1, image_sha256: image sha256, config: A}). The only source read is anchor/omnidocbench/aa1ee96d/inputs/images/.

Adapter wrapper (prompt §2): ovisocr3_render.page_index is replaced at run time by wrapper_index(), which gives the
adapter one page per image: page size in points = image size in pixels (1 pt per pixel; there is no PDF), rotation 0,
the image's pixel size and SHA-256. Crops follow the card rule from the original image (C.PAGES byte copy).

Failure rule (prompt §2): a page has a result only when the worker answers HTTP 200 with `text` and `finish_reason`.
Any other answer is an engine error: restart the container if it is not healthy, retry the page once; then failed.

    py -3.13 -X utf8 -B eval/code/omnidocbench/ovisocr3_odb.py <command> [--config A|A-vendor] [--limit N] [--names FILE]
commands: engine-check local-check stage pilot-names pilot-decode run launch wait adapt export compare census outcheck
          manifest status chain launch-chain wait-chain evals timeouts timeouts-list gold-scan
"""
from __future__ import annotations

import argparse
import ctypes
import datetime as _dt
import difflib
import hashlib
import io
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
sys.path.insert(0, str(CODE4))
import ovisocr3_common as C  # noqa: E402  (puts the trial's host venv site-packages first on sys.path)

EV = REPO / "eval" / "code" / "omnidocbench"
INPUTS = REPO / "anchor" / "omnidocbench" / "aa1ee96d" / "inputs" / "images"
TMPO = REPO / "tmp" / "v1odb" / "ovisocr3"
PAGES_RUN = TMPO / "pages"
INPUT_MAP = TMPO / "input-map.json"
LOCAL = TMPO / "local-check"
PILOT = TMPO / "pilot"
TRIALO = REPO / "trials" / "v1-odb" / "ovisocr3"
DOCO = REPO / "doc" / "trials" / "v1-odb-ovisocr3"
TRIAL_TMP = REPO / "tmp" / "ovisocr3"  # frozen trial records (read only)
TRIAL_PKGS = REPO / "trials" / "ovisocr3"  # frozen trial packages (read only, item 1 comparison)
FROZEN_HASH = {"base": "ece155ff", "A": "5213662f"}
FROZEN_IMAGE_ID = "sha256:8871995027ea0c1d9c1dd315288bb4350682652448bee3d561a9feafd451e13b"
BASE_DIGEST = "vllm/vllm-openai@sha256:953d3a06d5e64ab582985cd7401289d3abf2a2c14ef2158e9a84313daeec77d7"
SPILL_LIMIT_MIB = 2261
INPUT_CONFIG = {"A": "A", "A-vendor": "A"}
LOCAL_RUN = {  # A01-A107 trial, config A (doc/trials/ovisocr3/summary.md; prompt S6)
    "failed": 0, "restarts": 0, "spill_events": 0, "empty": 10, "truncated": 0, "repeat_trimmed": 0,
    "json_incomplete": 0, "repetition": 4, "schema_issue_elements": 0, "image_tags_malformed": 7,
    "peak_vram_mib": 7453, "peak_shared_mib": 209, "peak_wsl_vm_mib": 12639, "load_s": 146.6,
    "largest_prompt_tokens_pilot": 8337, "s_per_page": 12.98, "pages": 2075}
LONG_LIMITS = (900, 1260)  # OD14: three times the standard limits, every eval
ROFIX = "nomi-omnidocbench-eval:7ddb8df4-rofix"
AGENT = "claude-code/claude-opus-5-5"
SYD = ZoneInfo("Australia/Sydney")
PAGE_TIMEOUT_S = 900  # prompt §2 failure rule (the trial child's TIMEOUT)
MAX_PX, MIN_PX = 2880 * 2880, 448 * 448
WRAPPER_RULE = ("eval/code/omnidocbench/ovisocr3_odb.py wrapper_index: ovisocr3_render.page_index replaced at run time; "
                "one page per ODB image; pdf_width_pt/pdf_height_pt = image width/height in pixels (1 pt per pixel, "
                "no PDF), rotation 0, width/height = image pixel size, sha256 = image SHA-256; page image = the byte "
                "copy tmp/v1odb/ovisocr3/pages/<sha256>/page_0001.png")

# Redirect the trial helpers' records away from the frozen trial's files. Read-only paths stay: request template,
# models inventory, weights (C.MODELS), code (C.CODE), spill-limit record.
C.PAGES = PAGES_RUN
C.LOGS = TMPO / "logs"
C.MONITOR = TMPO / "monitor"
C.LOCK = TMPO / "lock.json"
C.PROGRESS = DOCO / "progress.md"
C.ASCII = LOCAL / "ascii"
C.AGENT = AGENT
for _d in (C.LOGS, C.MONITOR):
    _d.mkdir(parents=True, exist_ok=True)
import ovisocr3_serve as S  # noqa: E402
import ovisocr3_batch as B  # noqa: E402
import ovisocr3_render as R  # noqa: E402
import ovisocr3_adapt as AD  # noqa: E402
import ovisocr3_checks as K  # noqa: E402
import ovisocr3_child as CH  # noqa: E402

S.STATE_P = TMPO / "serve-state.json"
B.CONTAINERS_P = TMPO / "containers.json"
_TRIAL_PAGE_INDEX = R.page_index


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
    p = Path(__file__).resolve()
    h[p.relative_to(REPO).as_posix()] = C.sha256_file(p)
    return h


def template() -> dict:
    return C.read_json(C.REQUEST_TEMPLATE)


def ident() -> dict:
    tpl = template()
    base = C.config_sha(tpl["base"])[:8]
    req = CH.effective_request("A")
    full = C.config_sha(req)
    if base != FROZEN_HASH["base"] or tpl["base_config_hash"] != FROZEN_HASH["base"] or full[:8] != FROZEN_HASH["A"]:
        raise RuntimeError(f"configuration hash differs: base {base} / {tpl['base_config_hash']}, A {full[:8]}")
    return {"config_sha256": full, "config_hash": full[:8], "base_config_hash": base}


# ------------------------------------------------------------------ engine check (item 1, S1)
def cmd_engine_check() -> dict:
    out = {"at": iso(), "problems": [], "deviations": []}
    tpl = template()
    b = tpl["base"]
    r = C.docker("image", "inspect", S.IMAGE, "--format", "{{json .}}")
    if r.returncode != 0:
        out["problems"].append("image missing")
        C.write_json(TMPO / "engine-check.json", out)
        return out
    info = json.loads(r.stdout.decode())
    out["image"] = {"tag": S.IMAGE, "id": info["Id"], "frozen_id": FROZEN_IMAGE_ID, "id_equal": info["Id"] == FROZEN_IMAGE_ID,
                    "created": info.get("Created"), "size_gb": round(info.get("Size", 0) / 1e9, 2)}
    bi = C.docker("image", "inspect", BASE_DIGEST, "--format", "{{json .RepoDigests}}")
    out["base_image"] = {"digest": BASE_DIGEST, "present": bi.returncode == 0, "repo_digests": bi.stdout.decode().strip()}
    if bi.returncode != 0:
        out["problems"].append("base image by digest missing")
    df = (CODE4 / "ovisocr3.Dockerfile").read_text(encoding="utf-8")
    out["dockerfile_from"] = re.search(r"^FROM (\S+)", df, re.M).group(1)
    if out["dockerfile_from"] != BASE_DIGEST or b["route"]["base_image"].split("@")[1] != BASE_DIGEST.split("@")[1]:
        out["problems"].append("Dockerfile base differs")
    for k, f in (("dockerfile_sha256", "ovisocr3.Dockerfile"), ("worker_sha256", "ovisocr3_worker.py"), ("vendor_sha256", "ovisocr3_vendor.py")):
        now_ = C.sha256_file(CODE4 / f)
        out[k] = {"now": now_, "frozen": b["route"][k], "equal": now_ == b["route"][k]}
        if now_ != b["route"][k]:
            out["problems"].append(f"{f} SHA-256 differs")
    # files in the image equal the repository files
    r = C.docker("run", "--rm", "--network", "none", "--entrypoint", "bash", S.IMAGE, "-c",
                 "cat /opt/pip-freeze.txt; echo ===PY===; python3 -c 'import sys;print(sys.version.split()[0])'; "
                 "echo ===SHA===; sha256sum /opt/ovisocr3/ovisocr3_worker.py /opt/ovisocr3/ovisocr3_vendor.py", timeout=600)
    txt = r.stdout.decode().replace("\r\n", "\n")
    pk, _, rest = txt.partition("===PY===")
    py, _, shas = rest.partition("===SHA===")
    now_pk = [x.strip() for x in pk.strip().splitlines() if x.strip() and not x.startswith("#")]
    C.write_text(TMPO / "container_packages-now.txt", pk.strip() + "\n")
    fz = [x.strip() for x in (CODE4 / "ovisocr3_container_packages.txt").read_text(encoding="utf-8").splitlines() if x.strip() and not x.startswith("#")]
    out["container_packages"] = {"equal": sorted(fz) == sorted(now_pk), "lines_frozen": len(fz), "lines_now": len(now_pk),
                                 "only_frozen": sorted(set(fz) - set(now_pk)), "only_now": sorted(set(now_pk) - set(fz))}
    if not out["container_packages"]["equal"]:
        out["problems"].append("container package lists differ (OD10: constraints rebuild)")
    out["container_python"] = py.strip()
    if py.strip() != b["runtime_versions"]["python"]:
        out["problems"].append(f"python {py.strip()}")
    in_img = {ln.split()[1].rsplit("/", 1)[1]: ln.split()[0] for ln in shas.strip().splitlines() if len(ln.split()) == 2}
    out["files_in_image"] = in_img
    if in_img.get("ovisocr3_worker.py") != b["route"]["worker_sha256"] or in_img.get("ovisocr3_vendor.py") != b["route"]["vendor_sha256"]:
        out["problems"].append("worker or vendor file in the image differs")
    # weights: every file against the inventory
    inv = C.read_json(C.INVENTORY)
    out["inventory_sha256"] = C.sha256_file(C.INVENTORY)
    if out["inventory_sha256"] != b["model"]["models_inventory_sha256"]:
        out["problems"].append("inventory file differs")
    bad = []
    for f in inv["files"]:
        p = C.MODELS / f["path"]
        if not p.is_file() or p.stat().st_size != f.get("bytes", p.stat().st_size) or C.sha256_file(p) != f["sha256"]:
            bad.append(f["path"])
    listed = {f["path"] for f in inv["files"]}
    extra = sorted(p.relative_to(C.MODELS).as_posix() for p in C.MODELS.rglob("*")
                   if p.is_file() and not p.relative_to(C.MODELS).as_posix().startswith(".cache/") and p.relative_to(C.MODELS).as_posix() not in listed)
    out["weights"] = {"repository": inv["repository"], "revision": inv["revision"], "files": len(inv["files"]), "bad": bad, "extra_files": extra}
    if bad or inv["revision"] != b["model"]["revision"] or extra:
        out["problems"].append(f"weights differ: bad {bad} extra {extra}")
    card = next(f for f in inv["files"] if f["path"] == "README.md")
    out["card_readme_sha256"] = card["sha256"]
    out["config_hash"] = ident()
    out["memory"] = {"engine_args": b["engine"]["engine_args"], "memory_settings": b["engine"]["memory_settings"],
                     "memory_settings_changed": b["engine"]["memory_settings_changed"],
                     "spill_limit_mib": C.read_json(B.SPILL_P)["limit_mib"]}
    if out["memory"]["spill_limit_mib"] != SPILL_LIMIT_MIB:
        out["problems"].append("spill limit differs")
    out["sampling_frozen"] = b["sampling"]["effective_repr"]
    out["gpu_used_mib"] = C.gpu_used_mib()
    vs = REPO / "tmp" / "ovisocr3" / ".venv" / "Lib" / "site-packages"
    have = sorted(f"{d.name.split('-')[0]}=={d.name.split('-')[1].removesuffix('.dist')}" for d in vs.glob("*.dist-info")
                  if d.name.split("-")[0].lower() != "pip")  # the venv's own pip (python -m venv) is not a requirement
    req = sorted(x.strip() for x in (CODE4 / "ovisocr3_requirements.txt").read_text(encoding="utf-8").splitlines() if x.strip() and not x.startswith("#"))
    norm = lambda s: s.lower().replace("_", "-")  # noqa: E731
    out["host_venv"] = {"equal": sorted(map(norm, have)) == sorted(map(norm, req)), "installed": have,
                        "only_req": sorted(set(map(norm, req)) - set(map(norm, have))), "only_installed": sorted(set(map(norm, have)) - set(map(norm, req)))}
    if not out["host_venv"]["equal"]:
        out["problems"].append("host venv differs from ovisocr3_requirements.txt")
    out["code_sha256"] = code_hashes()
    C.write_json(TMPO / "engine-check.json", out)
    return out


def settings_compare(h: dict) -> dict:
    """S1: the worker's /health against ovisocr3_request.json (engine args, both rendered prompts, versions: the trial's
    verify_frozen) plus sampling repr, prompt file SHA-256 and the effective cache/scheduler values."""
    tpl = template()
    b = tpl["base"]
    res = {}
    try:
        B.verify_frozen(h)
        res["verify_frozen"] = "equal"
    except RuntimeError as e:
        res["verify_frozen"] = f"DIFFERENT: {e}"
    res["sampling_params"] = "equal" if h.get("sampling_params") == b["sampling"]["effective_repr"] else f"DIFFERENT: {h.get('sampling_params')}"
    res["prompt_A_sha256"] = "equal" if h["prompts"]["A"]["sha256"] == tpl["configs"]["A"]["prompt"]["sha256"] else "DIFFERENT"
    res["prompt_A_file"] = "equal" if h["prompts"]["A"]["file"] == tpl["configs"]["A"]["prompt"]["file"] else "DIFFERENT"
    res["prefix_caching"] = "equal" if (h.get("cache_config") or {}).get("enable_prefix_caching") == b["engine"]["prefix_caching"]["enabled"] else "DIFFERENT"
    res["max_num_seqs"] = "equal" if (h.get("scheduler_config") or {}).get("max_num_seqs") == b["engine"]["memory_settings"]["max_num_seqs"] else "DIFFERENT"
    res["max_num_batched_tokens"] = "equal" if (h.get("scheduler_config") or {}).get("max_num_batched_tokens") == b["engine"]["max_num_batched_tokens"] else "DIFFERENT"
    res["dtype"] = "equal" if (h.get("model_config") or {}).get("dtype") == b["model"]["dtype"] else "DIFFERENT"
    res["env_offline"] = "equal" if h["env"].get("HF_HUB_OFFLINE") == "1" and h["env"].get("TRANSFORMERS_OFFLINE") == "1" else "DIFFERENT"
    return {"equal": all(v == "equal" for v in res.values()), "fields": res, "engine_args": h.get("engine_args"),
            "versions": h.get("versions"), "cache_config": h.get("cache_config"), "load_s": h.get("load_s")}


# ------------------------------------------------------------------ container helpers
def healthy() -> bool:
    h = S.health()
    return bool(h and h.get("ready") and not h.get("broken"))


def start_container() -> dict:
    rec = S.start(template()["base"]["engine"]["engine_args"])
    rec["image_id"] = C.docker("image", "inspect", "-f", "{{.Id}}", S.IMAGE).stdout.decode().strip()
    B.container_record(rec["health"], rec)
    with open(TMPO / "containers.jsonl", "ab") as fh:
        fh.write((json.dumps({k: rec[k] for k in ("name", "container_id", "started_at", "ready_wall_s", "worker_load_s", "baseline_mib",
                                                  "peak_gpu_mib_load", "peak_shared_mib_load", "image_id")} | {"pages_mount": str(C.PAGES)}) + "\n").encode())
    return rec


def post_page(body: dict) -> tuple[int | None, dict]:
    import requests
    try:
        r = requests.post(S.URL + "/page", json=body, timeout=PAGE_TIMEOUT_S)
        try:
            res = r.json()
        except ValueError:
            res = {"error": f"non-JSON answer: {r.text[:500]}"}
        return r.status_code, res
    except Exception as e:  # noqa: BLE001 - connection error or timeout = engine error
        return None, {"error": f"{type(e).__name__}: {e}"}


def good_answer(code, res) -> bool:
    return code == 200 and isinstance(res, dict) and isinstance(res.get("text"), str) and bool(res.get("finish_reason"))


def monitor_peaks(path: Path, t0: str | None = None, t1: str | None = None) -> dict:
    g, sh, ram, spills = [], [], [], []
    if path.is_file():
        for line in path.read_bytes().decode("utf-8", "replace").splitlines():
            try:
                s = json.loads(line)
            except ValueError:
                continue
            if (t0 and s["at"] < t0) or (t1 and s["at"] > t1):
                continue
            if s.get("gpu_mib"):
                g.append(s["gpu_mib"])
            if s.get("shared_mib") is not None:
                sh.append(s["shared_mib"])
            if s.get("wsl_ram_mib"):
                ram.append(s["wsl_ram_mib"])
            if s.get("event") == "SPILL":
                spills.append(s)
    return {"peak_vram_mib": max(g) if g else None, "peak_shared_mib": max(sh) if sh else None,
            "peak_wsl_vm_mib": max(ram) if ram else None, "spill_events": spills, "samples": len(g)}


# ------------------------------------------------------------------ local check (item 1, OD12)
REPEAT = [("A08", 1), ("A13", 2), ("A61", 1), ("A55", 10)]


def cmd_local_check() -> dict:
    """OD12: the trial's 4 probe pages in config A after a fresh container start; renders (trial ovisocr3_render, source
    SHA-256 against the anchors) against tmp/ovisocr3/probe.json; raw text SHA-256 against the frozen packages."""
    LOCAL.mkdir(parents=True, exist_ok=True)
    C.PAGES = LOCAL / "pages"
    C.ASCII = LOCAL / "ascii"
    trial_probe = C.read_json(TRIAL_TMP / "probe.json")
    frozen_render = {(x["anchor"], x["page"]): x["sha256"] for x in trial_probe["render"]}
    recs = {r["anchor"]: r for r in C.anchors([a for a, _ in REPEAT])}
    res = {"at": iso(), "pages": [], "rule": "OD12: render SHA-256 equal to tmp/ovisocr3/probe.json; raw text SHA-256 equal to the frozen packages (trials/ovisocr3/*-<anchor>-5213662f-a01/raw/pages/page_NNNN.txt)"}
    for a in recs:
        r = recs[a]
        if not r["join_ok"]:
            raise RuntimeError(f"{a}: {r['reason']}")
        sha = C.sha256_file(Path(r["path"]))  # the trial's source_check cache lives in tmp/ovisocr3; check directly
        if sha != r["sha256"]:
            raise RuntimeError(f"{a}: source SHA-256 differs from the anchor")
        R.render_anchor(r)
    S.stop(reason="local-check fresh start")
    rec = start_container()  # fresh container
    h = rec["health"]
    res["container"] = {"name": rec["name"], "worker_load_s": h.get("load_s"), "ready_wall_s": rec["ready_wall_s"], "baseline_mib": rec["baseline_mib"],
                        "peak_gpu_mib_load": rec["peak_gpu_mib_load"], "peak_shared_mib_load": rec["peak_shared_mib_load"], "image_id": rec["image_id"]}
    res["settings_compare"] = settings_compare(h)
    C.write_json(LOCAL / "health-probe.json", h)
    try:
        for a, p in REPEAT:
            r = recs[a]
            ent = R.page_index(r["sha256"])["pages"][str(p)]
            one = {"anchor": a, "page": p, "render_sha256": ent["sha256"], "render_identical": ent["sha256"] == frozen_render[(a, p)],
                   "render_size": [ent["width"], ent["height"]]}
            code, w = post_page({"sha256": r["sha256"], "page_index": p, "image_sha256": ent["sha256"], "config": "A"})
            one["http"] = code
            if not good_answer(code, w):
                one["result"] = "STOP: failed page"
                one["error"] = w.get("error")
                res["pages"].append(one)
                continue
            od = LOCAL / "out" / f"{a}-p{p}"
            od.mkdir(parents=True, exist_ok=True)
            C.atomic_write(od / "page.txt", w["text"].encode("utf-8"))
            C.write_json(od / "page.json", {k: v for k, v in w.items() if k != "text"})
            CH.native_view("A", w["text"], w["finish_reason"], C.PAGES / r["sha256"] / f"page_{p:04d}.png", od / "native")
            fr = sorted(TRIAL_PKGS.glob(f"*-{a}-{FROZEN_HASH['A']}-a01"))[0] / "raw" / "pages" / f"page_{p:04d}.txt"
            t1, t2 = fr.read_bytes(), w["text"].encode("utf-8")
            one.update(frozen_sha256=C.sha256_bytes(t1), now_sha256=C.sha256_bytes(t2), raw_identical=t1 == t2,
                       finish_reason=w["finish_reason"], prompt_tokens=w["prompt_tokens"], completion_tokens=w["completion_tokens"],
                       image_tokens=w["image_tokens"], mm_processor_kwargs=w["request"]["mm_processor_kwargs"])
            if t1 != t2:
                i = next((k for k in range(min(len(t1), len(t2))) if t1[k] != t2[k]), min(len(t1), len(t2)))
                one["first_divergence"] = {"byte": i, "frozen": t1[max(0, i - 60):i + 80].decode("utf-8", "replace"),
                                           "now": t2[max(0, i - 60):i + 80].decode("utf-8", "replace")}
                fa = C.read_json(od / "native" / "adapter.json")
                fb = json.loads(json.dumps(V_struct(t1.decode("utf-8"))))
                one["form"] = {"json_complete_now": fa.get("json_complete"), "json_complete_frozen": fb[2].get("json_complete"),
                               "categories_equal": [x.get("category") for x in C.read_json(od / "native" / "blocks.json")] == [x.get("category") for x in fb[1]]}
            one["empty"] = len(re.sub(r"\s", "", w["text"])) < 20
            stop = (not one["render_identical"]) or one["empty"] or (not one["raw_identical"] and not (one.get("form") or {}).get("categories_equal"))
            one["result"] = "STOP" if stop else ("identical" if one["raw_identical"] else "different, same form (finding)")
            res["pages"].append(one)
    finally:
        S.stop(reason="local-check end")
        C.PAGES = PAGES_RUN
    res["render_identical"] = sum(1 for x in res["pages"] if x.get("render_identical"))
    res["raw_identical"] = sum(1 for x in res["pages"] if x.get("raw_identical"))
    res["stops"] = [f"{x['anchor']} p{x['page']}" for x in res["pages"] if str(x.get("result", "")).startswith("STOP")]
    C.write_json(LOCAL / "summary.json", res)
    return res


def V_struct(text: str):
    import ovisocr3_vendor as V
    return V.structured_to_markdown(V._clean_truncated_repeats(text.strip()))


# ------------------------------------------------------------------ image staging (item 2, OD3)
def cmd_stage() -> dict:
    import warnings
    from PIL import Image
    names = sorted(x.name for x in INPUTS.iterdir() if x.is_file())
    old = C.read_json(INPUT_MAP) if INPUT_MAP.is_file() else {"images": {}}
    imgs = {}
    for name in names:
        rec = old["images"].get(name)
        if rec and (PAGES_RUN / rec["image_sha256"] / "page_0001.png").is_file() and (PAGES_RUN / rec["image_sha256"] / "page_0001.png").stat().st_size == rec["bytes"]:
            imgs[name] = rec
            continue
        src = INPUTS / name
        data = src.read_bytes()
        h = C.sha256_bytes(data)
        dst = PAGES_RUN / h / "page_0001.png"
        C.atomic_write(dst, data)
        if C.sha256_file(dst) != h:
            raise RuntimeError(f"copy hash mismatch {name}")
        with warnings.catch_warnings(record=True) as wl:
            warnings.simplefilter("always")
            with Image.open(io.BytesIO(data)) as im:
                try:
                    ori = im.getexif().get(0x0112)
                except Exception:  # noqa: BLE001
                    ori = None
                fmt, size, mode = im.format, list(im.size), im.mode
        px = size[0] * size[1]
        imgs[name] = {"source": f"anchor/omnidocbench/aa1ee96d/inputs/images/{name}", "image_sha256": h, "bytes": len(data),
                      "format": fmt, "mode": mode, "size_px": size, "exif_orientation": ori,
                      "processor_scale": "down" if px > MAX_PX else ("up" if px < MIN_PX else "none"),
                      "warnings": [str(x.message) for x in wl], "staged": f"tmp/v1odb/ovisocr3/pages/{h}/page_0001.png"}
    shas = Counter(r["image_sha256"] for r in imgs.values())
    import PIL
    imap = {"created_at": iso(), "rule": "OD3 (a): byte copy of each ODB image to pages/<image sha256>/page_0001.png; the frozen worker opens the "
                                         "bytes with Pillow (decode by content), converts to RGB in the card's infer, the processor resizes within "
                                         "448^2..2880^2 pixels; no resize, re-encode, crop or EXIF transpose by our code",
            "host_pillow": PIL.__version__, "images": imgs, "count": len(imgs), "duplicate_image_bytes": sorted(k for k, v in shas.items() if v > 1),
            "formats": dict(Counter(r["format"] for r in imgs.values())), "extensions": dict(Counter(Path(n).suffix for n in imgs)),
            "modes": dict(Counter(r["mode"] for r in imgs.values())),
            "exif_not_1": sorted(n for n, r in imgs.items() if r["exif_orientation"] not in (None, 1)),
            "processor_scale": dict(Counter(r["processor_scale"] for r in imgs.values())),
            "warnings": sorted(n for n, r in imgs.items() if r["warnings"]),
            "largest": max(imgs, key=lambda n: imgs[n]["size_px"][0] * imgs[n]["size_px"][1]),
            "format_ext_mismatch": sorted(n for n, r in imgs.items() if (r["format"] or "").lower().replace("jpeg", "jpg") != Path(n).suffix.lower().lstrip(".").replace("jpeg", "jpg")),
            "adapter_wrapper": WRAPPER_RULE}
    C.write_json(INPUT_MAP, imap)
    return {k: imap[k] for k in ("count", "duplicate_image_bytes", "formats", "extensions", "modes", "exif_not_1", "processor_scale", "warnings", "largest")} | {
        "format_ext_mismatch": len(imap["format_ext_mismatch"])}


_IMAP = None


def imap() -> dict:
    global _IMAP
    if _IMAP is None:
        _IMAP = C.read_json(INPUT_MAP)["images"]
    return _IMAP


_BY_SHA = None


def wrapper_index(sha: str) -> dict:
    """Prompt §2 adapter wrapper: replaces ovisocr3_render.page_index for ODB images (1 pt per pixel, rotation 0)."""
    global _BY_SHA
    if _BY_SHA is None:
        _BY_SHA = {e["image_sha256"]: e for e in imap().values()}
    e = _BY_SHA.get(sha)
    if e is None:
        return _TRIAL_PAGE_INDEX(sha)
    w, h = e["size_px"]
    return {"pages": {"1": {"page": 1, "pdf_width_pt": w, "pdf_height_pt": h, "rotation": 0, "sha256": sha, "width": w, "height": h}},
            "wrapper": WRAPPER_RULE}


def cmd_pilot_names() -> dict:
    im = C.read_json(INPUT_MAP)
    names = sorted(im["images"])[:30]
    if im["largest"] not in names:
        names.append(im["largest"])
    fm = Counter(im["images"][n]["format"] for n in names)
    PILOT.mkdir(parents=True, exist_ok=True)
    C.write_text(PILOT / "pilot-names.txt", "\n".join(names) + "\n")
    return {"names": names, "formats": dict(fm)}


def cmd_pilot_decode() -> dict:
    """OD3: open the pilot byte copies (and one JPEG, one PNG at least) in the engine image with its Pillow, as the
    worker does (Image.open(BytesIO(bytes)); load()); record the format, decoder, mode, size and warnings."""
    names = [ln.strip() for ln in (PILOT / "pilot-names.txt").read_text(encoding="utf-8").splitlines() if ln.strip()]
    im = imap()
    shas = [im[n]["image_sha256"] for n in names]
    code = ("import io,json,sys,warnings,PIL\nfrom PIL import Image\nout=[]\n"
            "for s in sys.argv[1:]:\n"
            "    d=open(f'/pages/{s}/page_0001.png','rb').read()\n"
            "    with warnings.catch_warnings(record=True) as w:\n"
            "        warnings.simplefilter('always')\n"
            "        i=Image.open(io.BytesIO(d)); dec=i.tile[0][0] if i.tile else None; i.load()\n"
            "    out.append({'sha':s,'format':i.format,'decoder':dec,'mode':i.mode,'size':list(i.size),'rgb_mode':i.convert('RGB').mode,'warnings':[str(x.message) for x in w]})\n"
            "print(json.dumps({'pillow':PIL.__version__,'images':out}))\n")
    r = C.docker("run", "--rm", "--network", "none", "-v", f"{PAGES_RUN}:/pages:ro", "--entrypoint", "python3", S.IMAGE, "-c", code, *shas, timeout=900)
    d = json.loads(r.stdout.decode().strip().splitlines()[-1])
    by = {x["sha"]: x for x in d["images"]}
    res = {"at": iso(), "pillow_in_image": d["pillow"], "images": [{"image": n, **by[im[n]["image_sha256"]]} for n in names]}
    res["formats"] = dict(Counter(x["format"] for x in res["images"]))
    res["decoders"] = dict(Counter(f"{x['format']}:{x['decoder']}" for x in res["images"]))
    res["warnings"] = [x["image"] for x in res["images"] if x["warnings"]]
    C.write_json(PILOT / "decode-check.json", res)
    return {k: v for k, v in res.items() if k != "images"}


# ------------------------------------------------------------------ run (items 2, 3)
def page_dir(config: str, name: str) -> Path:
    return TRIALO / config / "pages" / name


def page_state(config: str, name: str) -> str:
    rp = page_dir(config, name) / "raw" / "pages"
    if (rp / "page_0001.json").is_file() and (rp / "page_0001.txt").is_file():
        return "done"
    if (rp / "page_0001.error.json").is_file():
        return "failed"
    return "pending"


def all_names() -> list:
    return sorted(imap())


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


def request_page(config: str, name: str, e: dict, rec: dict, mon) -> tuple[bool, str | None]:
    pd = page_dir(config, name)
    rawp = pd / "raw" / "pages"
    rawp.mkdir(parents=True, exist_ok=True)
    if not (pd / "request.json").is_file():
        C.write_json(pd / "request.json", CH.effective_request(config))  # the child's run request record
    img = PAGES_RUN / e["image_sha256"] / "page_0001.png"
    if C.sha256_file(INPUTS / name) != e["image_sha256"] or C.sha256_file(img) != e["image_sha256"]:
        raise RuntimeError(f"{name}: image hash differs from input-map")
    body = {"sha256": e["image_sha256"], "page_index": 1, "image_sha256": e["image_sha256"], "config": config}
    started, t0 = iso(), time.time()
    spilled0 = mon.spilled
    code, res = post_page(body)
    ok = good_answer(code, res)
    if mon.spilled and mon.spilled != spilled0:
        ok = False
        res = {"error": f"spill guard: shared GPU memory {mon.spilled} MiB above {mon.limit} MiB on 2 reads; container stopped", "worker": res}
    side = {"image_name": name, "input_path": e["source"], "image_sha256": e["image_sha256"], "image_format": e["format"],
            "image_size_px": e["size_px"], "exif_orientation": e["exif_orientation"], "container": rec["health"].get("hostname"),
            "container_name": rec["name"], "started_at": started, "finished_at": iso(), "client_wall_s": round(time.time() - t0, 4),
            "request_body": body}
    if ok:
        text = res.pop("text")
        res.update({"page": 1, "config": config, **side, "image_pixel_size": e["size_px"],
                    "previous_errors": [C.read_json(f) for f in sorted(rawp.glob("page_0001.fail*.json"))]})
        C.atomic_write(rawp / "page_0001.txt", text.encode("utf-8"))
        CH.native_view(config, text, res["finish_reason"], img, pd / "raw" / "native" / "page_0001")
        C.write_json(rawp / "page_0001.json", res)  # last: marks the page done
        return True, None
    k = len(list(rawp.glob("page_0001.fail*.json"))) + 1
    err = res.get("error") if isinstance(res, dict) else str(res)
    C.write_json(rawp / f"page_0001.fail{k}.json", {"http": code, "error": err, "answer": {x: y for x, y in (res or {}).items() if x != "text"},
                                                     "health_after": (lambda h: h and {x: h.get(x) for x in ("ready", "broken", "requests", "hostname")})(S.health()),
                                                     "container_log_tail": container_log_tail(rec["name"]), **side})
    if k >= 2:
        errs = [C.read_json(f) for f in sorted(rawp.glob("page_0001.fail*.json"))]
        C.write_json(rawp / "page_0001.error.json", {"page": 1, "stage": "inference", "errors": errs, "at": iso(), **side})
        log(f"PAGE FAILED {config} {name}: {json.dumps(err)[:300]}")
    return False, json.dumps(err)[:400]


def container_log_tail(name: str, n: int = 40) -> list:
    f = C.LOGS / f"container-{name}.log"
    if not f.is_file():
        return []
    return f.read_bytes().decode("utf-8", "replace").splitlines()[-n:]


def cmd_run(config: str, limit, names_file, tag: str) -> int:
    names = select_names(limit, names_file)
    im = imap()
    free_e = shutil.disk_usage(REPO).free / 2**30
    free_c = shutil.disk_usage("C:\\").free / 2**30
    if free_e < 20 or free_c < 20:
        log(f"DISK LOW E: {free_e:.1f} GB / C: {free_c:.1f} GB free; run {config} not started")
        return 2
    take_lock(f"run {config} {tag}")
    idt = ident()
    runs_log = TMPO / f"runs-{config}.jsonl"
    restarts = no_progress = 0
    segs = []
    rc = 0
    todo = [n for n in names if page_state(config, n) == "pending"]
    log(f"RUN START {config} {tag}: {len(todo)} of {len(names)} pages pending; config {idt['config_hash']}; free E: {free_e:.0f} GB, C: {free_c:.0f} GB; GPU {C.gpu_used_mib()} MiB")
    mon, seg, rec = None, None, None

    def close_segment(reason):
        nonlocal mon, seg
        if mon is not None:
            mon.stop_ev.set()
            mon.join(timeout=30)
            pk = monitor_peaks(mon.f)
            seg.update(ended=iso(), end_reason=reason, **{k: pk[k] for k in ("peak_vram_mib", "peak_shared_mib", "peak_wsl_vm_mib", "spill_events")},
                       monitor=C.rel(mon.f, REPO))
            segs.append(seg)
            with open(runs_log, "ab") as fh:
                fh.write((json.dumps({"segment": seg}, default=str) + "\n").encode())
            mon = None

    try:
        i = done_now = 0
        t_start = time.time()
        while i < len(todo):
            name = todo[i]
            if page_state(config, name) != "pending":
                i += 1
                continue
            if mon is None or not healthy():
                if mon is not None:
                    close_segment("container not healthy")
                S.stop(reason="restart")
                rec = start_container()
                h = rec["health"]
                if not (TMPO / "health-run.json").is_file():
                    C.write_json(TMPO / "health-run.json", h)
                sc = settings_compare(h)
                if not sc["equal"]:
                    raise RuntimeError(f"/health differs from the frozen template: {sc['fields']}")
                seg = {"tag": tag, "container": rec["name"], "hostname": h.get("hostname"), "started": iso(), "pages_ok": 0,
                       "worker_load_s": h.get("load_s"), "ready_wall_s": rec["ready_wall_s"], "baseline_vram_mib": rec["baseline_mib"],
                       "peak_gpu_mib_load": rec["peak_gpu_mib_load"], "peak_shared_mib_load": rec["peak_shared_mib_load"], "image_id": rec["image_id"]}
                mon = B.Monitor(rec["name"], SPILL_LIMIT_MIB)
                mon.start()
            ok, err = request_page(config, name, im[name], rec, mon)
            if ok:
                seg["pages_ok"] += 1
                done_now += 1
                no_progress = 0
                i += 1
                if done_now % 50 == 0:
                    C.stage_log("run", f"{config} {tag}: {done_now} pages this run, {time.time() - t_start:.0f} s")
                continue
            if not healthy():
                restarts += 1
                no_progress += 1
                close_segment(f"engine error on {name}: {err}")
                S.stop(reason="engine error")
                log(f"ENGINE ERROR {config} {name}: {err}; container not healthy -> restarted (restart {restarts})")
            else:
                log(f"ENGINE ERROR {config} {name}: {err}; container healthy -> page retried in the same container")
            if page_state(config, name) == "failed":
                i += 1
            if no_progress > 6:
                raise RuntimeError("more than 6 restarts with no page done in between")
    except BaseException as e:  # noqa: BLE001
        rc = 1
        log(f"RUN STOPPED {config} {tag}: {type(e).__name__}: {e}")
    finally:
        close_segment("run end")
        try:
            S.stop(reason="run end")
        except Exception as exc:  # noqa: BLE001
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


def cmd_progress(config: str) -> dict:
    """Pages done, mean s/page of this run's pages, ETA for the pending pages."""
    names = all_names()
    walls, done = [], 0
    for n in names:
        j = page_dir(config, n) / "raw" / "pages" / "page_0001.json"
        if j.is_file():
            done += 1
            walls.append(C.read_json(j)["client_wall_s"])
    st = status(config, names)
    spp = sum(walls) / len(walls) if walls else None
    return {**st, "mean_client_wall_s": spp and round(spp, 2), "eta_h": spp and round(st["pending"] * spp / 3600, 2)}


# ------------------------------------------------------------------ adapt + per-page stats
def page_stats(config: str, name: str, chk: dict) -> dict:
    pd = page_dir(config, name)
    w = C.read_json(pd / "raw" / "pages" / "page_0001.json")
    e = imap()[name]
    pp = (chk.get("per_page") or [{}])[0]
    t = chk["summary"]["totals"]
    doc = C.read_json(pd / "derived" / "v1" / "document.json")
    pg = doc["pages"][0]
    ps = w.get("processed_image_size") or [None, None]
    px = e["size_px"][0] * e["size_px"][1]
    return {"image": name, "status": pg["status"], "previous_errors": len(w.get("previous_errors") or []),
            "finish_reason": w["finish_reason"], "client_wall_s": w["client_wall_s"], "worker_wall_s": w["wall_s"],
            "prompt_tokens": w["prompt_tokens"], "completion_tokens": w["completion_tokens"], "image_tokens": w["image_tokens"],
            "image_size": w["image_size"], "processed_image_size": ps, "format": e["format"],
            "scaled": "down" if px > MAX_PX else ("up" if px < MIN_PX else "none"),
            "max_total_tokens": w["prompt_tokens"] + 16384,
            "flags": {k: t[k] for k in ("empty", "truncated", "trimmed", "json_incomplete", "repetition", "schema_issue_elements",
                                        "image_tags_malformed", "image_tags_out_of_range", "image_tags_empty_after_clamp", "image_tags_noncard",
                                        "chat_tokens", "tables", "tables_unparsable", "formulas", "images", "header_footer_blocks",
                                        "boxes_out_of_range", "boxes_nonpositive")},
            "categories": chk["summary"].get("categories"), "chars": pp.get("chars"),
            "repetition_detail": pp.get("repetition"), "json_incomplete_detail": pp.get("json_incomplete")}


def cmd_adapt(config: str, limit, names_file, force: bool = False) -> dict:
    R.page_index = wrapper_index  # prompt §2 adapter wrapper (also used by ovisocr3_checks through R)
    names = select_names(limit, names_file)
    n = skipped = 0
    t0 = time.time()
    raised = []
    for name in names:
        if page_state(config, name) != "done":
            continue
        pd = page_dir(config, name)
        if not force and (pd / "stats.json").is_file() and (pd / "derived" / "v1" / "document.json").is_file():
            skipped += 1
            continue
        e = imap()[name]
        rec = {"anchor": name, "sha256": e["image_sha256"]}
        try:
            AD.adapt(pd, rec, config, [1])
            chk = K.check_run(pd, rec, config, [1])
        except Exception as ex:  # noqa: BLE001
            raised.append({"image": name, "error": f"{type(ex).__name__}: {ex}"[:400]})
            continue
        C.write_json(pd / "stats.json", page_stats(config, name, chk))
        n += 1
    res = {"config": config, "adapted": n, "skipped": skipped, "raised": raised, "seconds": round(time.time() - t0, 1)}
    if raised:
        log(f"ADAPT {config}: adapter raised on {len(raised)} pages: {[x['image'] for x in raised][:10]}")
        C.write_json(TMPO / f"adapt-raised-{config}.json", raised)
    return res


# ------------------------------------------------------------------ export, compare, census, output check
_ILS = None


def ils():
    global _ILS
    if _ILS is None:
        sys.path.insert(0, str(REPO / "eval" / "code"))
        import info_loss_score as m  # the local scored views (prompt §2): imported, not copied
        _ILS = m
    return _ILS


def vendor_md(config: str, name: str) -> str:
    return (page_dir(config, name) / "raw" / "native" / "page_0001" / "projected.md").read_bytes().decode("utf-8")


def a_view(config: str, name: str) -> str:
    return ils().pages_ovisocr3(str(page_dir(config, name)))[1][0]


def cmd_export(inp: str, limit, names_file) -> dict:
    """Predictions folder (input contract §3.2: <image name without extension>.md).
    A: pages_ovisocr3 (ovisocr3-structured) page Markdown; if it raises, the vendor's projected.md (listed).
    A-vendor: the vendor's raw/native/page_0001/projected.md, unchanged."""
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
                text = a_view(config, n)
            except Exception as ex:  # noqa: BLE001
                text = vendor_md(config, n)
                rec["view_raised"].append({"image": n, "error": f"{type(ex).__name__}: {ex}"[:400]})
        data = text.encode("utf-8")
        C.atomic_write(dst, data)
        rec["written"] += 1
        rec["files"][dst.name] = hashlib.sha256(data).hexdigest()
    rec["folder_sha256"] = hashlib.sha256(json.dumps(rec["files"], sort_keys=True).encode()).hexdigest()
    rec["code_sha256"] = code_hashes()
    rec["adapter_wrapper"] = WRAPPER_RULE
    C.write_json(TMPO / "pred" / f"export-{tag}.json", rec)
    if rec["view_raised"]:
        log(f"EXPORT {tag}: pages_ovisocr3 raised on {len(rec['view_raised'])} pages; the vendor's projected.md used (listed in export-{tag}.json)")
    return {k: rec[k] for k in ("input", "pages", "written", "folder_sha256")} | {
        "missing": len(rec["missing"]), "removed_stale": len(stale), "view_raised": len(rec["view_raised"])}


IMG_ANY = re.compile(r"(!\[[^\]]*\]\()([^)\s]+)(\))|(<img[^>]*?src=[\"'])([^\"']+)([\"'])")


def norm_links(s: str) -> str:
    return IMG_ANY.sub(lambda m: (m.group(1) + "<IMG>" + m.group(3)) if m.group(1) else (m.group(4) + "<IMG>" + m.group(6)), s)


def cmd_compare(names_file=None, out_path: Path | None = None) -> dict:
    """OD2: A (step 2 view) against the vendor's projected.md, image links normalised; every page (or the pilot)."""
    names = select_names(None, names_file)
    per = []
    for n in names:
        if page_state("A", n) != "done":
            per.append({"image": n, "state": page_state("A", n)})
            continue
        try:
            a = a_view("A", n)
        except Exception as ex:  # noqa: BLE001
            per.append({"image": n, "view_raised": f"{type(ex).__name__}: {ex}"[:300]})
            continue
        v = vendor_md("A", n)
        na, nv = norm_links(a), norm_links(v)
        dc = 0
        if na != nv:
            sm = difflib.SequenceMatcher(None, na, nv, autojunk=False)
            dc = sum(max(i2 - i1, j2 - j1) for op, i1, i2, j1, j2 in sm.get_opcodes() if op != "equal")
        st = C.read_json(page_dir("A", n) / "stats.json") or {}
        per.append({"image": n, "raw_equal": a == v, "equal_after_link_normalisation": na == nv, "chars_differ": dc,
                    "image_links": len(IMG_ANY.findall(v)), "json_incomplete": bool((st.get("flags") or {}).get("json_incomplete"))})
    diff = [x for x in per if x.get("equal_after_link_normalisation") is False]
    res = {"at": iso(), "pages": len(per), "pages_differ_after_normalisation": len(diff),
           "chars_differ_total": sum(x.get("chars_differ") or 0 for x in per), "pages_raw_equal": sum(1 for x in per if x.get("raw_equal")),
           "pages_with_image_links": sum(1 for x in per if x.get("image_links")),
           "differing_pages": [x["image"] for x in diff], "differing_pages_json_incomplete": sum(1 for x in diff if x.get("json_incomplete")),
           "view_raised": [x for x in per if x.get("view_raised")], "per_page": per}
    res["A_vendor_needed"] = res["pages_differ_after_normalisation"] > 0
    C.write_json(out_path or (TMPO / "pred" / "a-vs-vendor.json"), res)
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
    answer, finish reason, error and the server health at that time."""
    config = INPUT_CONFIG[inp]
    names = all_names()
    out = TMPO / "pred" / inp
    bad = []
    for n in names:
        f = out / (Path(n).stem + ".md")
        if f.is_file() and f.stat().st_size > 0:
            continue
        rp = page_dir(config, n) / "raw" / "pages"
        w = C.read_json(rp / "page_0001.json") if (rp / "page_0001.json").is_file() else {}
        fails = [C.read_json(x) for x in sorted(rp.glob("page_0001.fail*.json"))] if rp.exists() else []
        bad.append({"image": n, "file": "missing" if not f.is_file() else "0 bytes", "state": page_state(config, n),
                    "finish_reason": w.get("finish_reason"), "completion_tokens": w.get("completion_tokens"),
                    "attempts": [{k: a.get(k) for k in ("http", "error", "health_after", "container", "started_at")} for a in fails]})
    pages = len(names)
    st = status(config, names)
    empty = sum(1 for n in names if (page_dir(config, n) / "stats.json").is_file() and (C.read_json(page_dir(config, n) / "stats.json").get("flags") or {}).get("empty"))
    res = {"input": inp, "config": config, "pages": pages, "missing_or_0_byte": len(bad), "limit": pages * 0.01, "list": bad,
           "failed_pages": st["failed"], "pending": st["pending"], "empty_trial_rule": empty,
           "local_empty": f"{LOCAL_RUN['empty']} of {LOCAL_RUN['pages']}", "ok": len(bad) <= pages * 0.01 and st["pending"] == 0}
    C.write_json(TMPO / "pred" / f"outcheck-{inp}.json", res)
    return res


# ------------------------------------------------------------------ manifest
WARN_RX = {"decompression_bomb": re.compile(r"DecompressionBombWarning"), "token_limit": re.compile(r"Generation reached a token limit"),
           "warning": re.compile(r"\bWARNING\b"), "error": re.compile(r"\bERROR\b"), "traceback": re.compile(r"Traceback")}


def cmd_manifest(config: str, names: list | None = None, out: Path | None = None) -> dict:
    names = names or all_names()
    st = status(config, names)
    walls, wwalls, flags, failed, recovered = [], [], Counter(), [], []
    flagged = {k: [] for k in ("empty", "truncated", "trimmed", "json_incomplete", "repetition")}
    scaled, fmts, cats = Counter(), Counter(), Counter()
    max_prompt, max_img, ptok, ctok = (0, None), (0, None), 0, 0
    for n in names:
        s = page_state(config, n)
        rp = page_dir(config, n) / "raw" / "pages"
        if s == "failed":
            failed.append({"image": n, "errors": [x.get("error") for x in C.read_json(rp / "page_0001.error.json")["errors"]]})
            continue
        if s != "done":
            continue
        w = C.read_json(rp / "page_0001.json")
        if w.get("previous_errors"):
            recovered.append({"image": n, "errors": [x.get("error") for x in w["previous_errors"]]})
        x = C.read_json(page_dir(config, n) / "stats.json")
        if not x:
            continue
        walls.append(x["client_wall_s"])
        wwalls.append(x["worker_wall_s"])
        ptok += x["prompt_tokens"]
        ctok += x["completion_tokens"]
        max_prompt = max(max_prompt, (x["prompt_tokens"], n))
        max_img = max(max_img, (x["image_tokens"], n))
        scaled[x["scaled"]] += 1
        fmts[x["format"]] += 1
        cats.update(x.get("categories") or {})
        for k, v in x["flags"].items():
            flags[k] += v
        for k in flagged:
            if x["flags"].get(k):
                flagged[k].append(n)
    segs = []
    rl = TMPO / f"runs-{config}.jsonl"
    if rl.is_file():
        for line in rl.read_bytes().decode("utf-8").splitlines():
            if '"segment"' in line:
                segs.append(json.loads(line)["segment"])
    if out is None:
        segs = [s for s in segs if s.get("tag") == "full" or s.get("tag") == "pilot"]
    warns = Counter()
    warn_lines = []
    for s in segs:
        f = C.LOGS / f"container-{s['container']}.log"
        if f.is_file():
            for line in f.read_bytes().decode("utf-8", "replace").splitlines():
                for k, rx in WARN_RX.items():
                    if rx.search(line):
                        warns[k] += 1
                        if len(warn_lines) < 60 and k != "warning":
                            warn_lines.append(line[:300])
    ec = C.read_json(TMPO / "engine-check.json") or {}
    idt = ident()
    spills = [e for s in segs for e in (s.get("spill_events") or [])]
    man = {
        "service": "ovisocr3", "dataset": "OmniDocBench aa1ee96d (v1.6 content, 1651 pages)", "configuration": config, **idt,
        "image": ec.get("image"), "base_image": ec.get("base_image"), "weights": ec.get("weights"), "memory": ec.get("memory"),
        "image_input": C.read_json(INPUT_MAP).get("rule"), "adapter_wrapper": WRAPPER_RULE,
        "adapter_wrapper_code_sha256": C.sha256_file(Path(__file__).resolve()),
        "counts": st, "failed_pages": failed, "pages_with_errors_then_ok": recovered, "recovered_crashes": len(recovered),
        "container_starts": len(segs), "container_restarts": max(len(segs) - 1, 0), "spill_events": spills,
        "flags": dict(flags), "flagged_pages": flagged, "formats": dict(fmts), "processor_scaled": dict(scaled),
        "largest_prompt_tokens": {"tokens": max_prompt[0], "image": max_prompt[1], "plus_max_tokens": max_prompt[0] + 16384, "max_model_len": 32768},
        "largest_image_tokens": {"tokens": max_img[0], "image": max_img[1]}, "prompt_tokens": ptok, "completion_tokens": ctok,
        "categories": dict(cats), "container_log_matches": dict(warns), "container_log_lines": warn_lines,
        "seconds_per_page": {"mean_client_wall_s": round(sum(walls) / len(walls), 3) if walls else None,
                             "mean_worker_wall_s": round(sum(wwalls) / len(wwalls), 3) if wwalls else None,
                             "basis": "client_wall_s per finished page (the trial child's basis); container load excluded"},
        "completion_tokens_per_s": round(ctok / sum(wwalls), 1) if wwalls else None,
        "gpu_hours": round(sum(walls) / 3600, 2), "worker_load_s": [s.get("worker_load_s") for s in segs],
        "peak_vram_mib": max([s.get("peak_vram_mib") or 0 for s in segs] or [0]),
        "peak_shared_mib": max([s.get("peak_shared_mib") or 0 for s in segs] or [0]),
        "peak_wsl_vm_mib": max([s.get("peak_wsl_vm_mib") or 0 for s in segs] or [0]),
        "gpu_baselines_mib": [s.get("baseline_vram_mib") for s in segs], "segments": segs,
        "local_run": LOCAL_RUN, "code_sha256": code_hashes(),
        "gold_isolation": "engine side receives only byte copies of anchor/omnidocbench/aa1ee96d/inputs/images/ (pages/<sha256>/page_0001.png); no gold path",
        "created_at": iso(),
    }
    C.write_json(out or (TRIALO / config / "manifest.json"), man)
    return {k: man[k] for k in ("counts", "seconds_per_page", "completion_tokens_per_s", "recovered_crashes", "container_restarts", "flags", "formats",
                                "processor_scaled", "largest_prompt_tokens", "largest_image_tokens", "container_log_matches", "peak_vram_mib",
                                "peak_shared_mib", "peak_wsl_vm_mib", "worker_load_s")} | {"failed": len(failed), "spills": len(spills)}


# ------------------------------------------------------------------ evals (item 4, OD14)
def fallbacks(run_dir: Path) -> dict:
    s = sorted((run_dir / "result").glob("*_run_summary.json"))
    if not s:
        return {"error": "no run summary"}
    fb = C.read_json(s[0]).get("stage_execution", {}).get("page_match", {}).get("fallbacks") or {}
    pages = sorted({n for x in fb.values() for n in (x.get("cases") or [])})
    return {"kinds": {k: len(x.get("cases") or []) for k, x in fb.items()}, "pages": pages, "count": len(pages)}


def eval_argv(inp: str, variant: str, limits: tuple = LONG_LIMITS, pred: Path | None = None, name: str | None = None, out: Path | None = None) -> list:
    extra = ["--cdm"] if variant == "official" else ["--no-cdm", "--image", ROFIX]
    return [sys.executable, "-X", "utf8", "-B", str(EV / "run_eval.py"), "--name", name or f"{inp}-{variant}", "--pred",
            str(pred or TMPO / "pred" / inp), "--out", str(out or TMPO / "eval"), *extra, "--quick-timeout", str(limits[0]),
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


def cmd_evals(with_vendor: bool) -> None:
    jobs = [(f"A-{v}", eval_argv("A", v)) for v in ("official", "rofix") if not eval_done(f"A-{v}")]
    if jobs:
        log(f"EVALS START {[n for n, _ in jobs]}: 3x limits {LONG_LIMITS[0]}/{LONG_LIMITS[1]} s, in parallel")
        run_parallel(jobs)
    if with_vendor and not eval_done("A-vendor-official"):
        log(f"EVALS START ['A-vendor-official'] (OD2, information): 3x limits {LONG_LIMITS[0]}/{LONG_LIMITS[1]} s, alone")
        run_parallel([("A-vendor-official", eval_argv("A-vendor", "official"))])


def ci_argv(with_vendor: bool) -> list:
    out = TMPO / "eval"
    v1 = REPO / "tmp" / "v1odb"
    a = [sys.executable, "-X", "utf8", "-B", str(EV / "odb_ci.py"), "--run", f"ovis-A={out / 'A-official'}", "--rofix", f"ovis-A={out / 'A-rofix'}"]
    if with_vendor:
        a += ["--run", f"ovis-A-vendor={out / 'A-vendor-official'}", "--pair", "ovis-A,ovis-A-vendor"]
    info = [("minicpm-B", v1 / "minicpmocr/eval/B-official", v1 / "minicpmocr/eval/B-rofix"),
            ("glm-B-noref", v1 / "glmocr/eval/B-noref-official", v1 / "glmocr/eval/B-noref-rofix"),
            ("lighton-0.8B", v1 / "lightonocr/eval/0.8B-grounding-official", v1 / "lightonocr/eval/0.8B-grounding-rofix"),
            ("mineru-B", v1 / "mineru/eval/B-official", v1 / "mineru/eval/B-rofix"),
            ("oxr-A-nohf", v1 / "oxr/eval/A-nohf-official", v1 / "oxr/eval/A-nohf-rofix"),
            ("tele-A", v1 / "teleocr/eval/A-official", v1 / "teleocr/eval/A-rofix")]
    for nm, o, r in info:
        ok = all((d / "summary.json").is_file() and (C.read_json(d / "summary.json") or {}).get("rc") == 0 for d in (o, r))
        if not ok:
            log(f"OD8 information pair with {nm} skipped: eval folder not complete")
            continue
        a += ["--run", f"{nm}={o}", "--rofix", f"{nm}={r}", "--pair", f"ovis-A,{nm}"]
    return a + ["--n", "10000", "--seed", "0", "--out", str(out / "ci")]


def cmd_chain(evals_only: bool = False) -> int:
    """OD9: run A (resumable), adapt, manifest, OD2 compare, exports, output check, census (OD15), evals (OD14),
    intervals, metrics. A failing step runs again once by itself (owner, MinerU Q2 b); a second failure stops the chain."""
    chain_lock = TMPO / "chain-lock.json"
    C.write_json(chain_lock, {"pid": os.getpid(), "started_at": iso()})
    py = [sys.executable, "-X", "utf8", "-B"]
    out = TMPO / "eval"
    me = str(Path(__file__).resolve())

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
        log(f"CHAIN START ({'evals only' if evals_only else 'full'}): run A; adapt; manifest; OD2 compare; exports; output check; census (OD15); evals (OD14); ci; metrics")
        while C.LOCK.is_file() and pid_alive(int(C.read_json(C.LOCK).get("pid") or 0)):
            time.sleep(60)
        if status("A")["pending"]:
            if evals_only:
                raise RuntimeError("A has pending pages; evals-only needs a complete run")
            sh("run-A", py + [me, "run", "--config", "A", "--tag", "full"])
            if status("A")["pending"]:
                raise RuntimeError(f"A still has pending pages after the run: {status('A')}")
        if not evals_only:
            sh("adapt-A", py + [me, "adapt", "--config", "A"])
            sh("manifest-A", py + [me, "manifest", "--config", "A"])
            sh("compare-A", py + [me, "compare"])
        cmpr = C.read_json(TMPO / "pred" / "a-vs-vendor.json")
        with_vendor = bool(cmpr["A_vendor_needed"])
        log(f"OD2 compare (all pages): A vs projected.md, image links normalised: {cmpr['pages_differ_after_normalisation']} of {cmpr['pages']} pages differ, "
            f"{cmpr['chars_differ_total']} characters ({cmpr['differing_pages_json_incomplete']} of them json_incomplete) -> "
            + ("A-vendor exported and evaluated (information)" if with_vendor else "A-vendor not exported"))
        inputs = ["A", "A-vendor"] if with_vendor else ["A"]
        if not evals_only:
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
            raise RuntimeError(f"output check failed for {bad}; see tmp/v1odb/ovisocr3/pred/outcheck-<input>.json")
        cs = cmd_census("A")  # OD15: never for A-vendor
        log(f"CENSUS (OD15) A: {cs['pipe_tables']} pipe tables on {cs['pages_with_pipe_tables']} pages"
            + ("; fixed method = official" if cs["pipe_tables"] == 0 else "; A-html needed"))
        if cs["pipe_tables"]:
            raise RuntimeError("OD15: pipe tables found in A; the A-html export and loss check are an operator step (not built into this driver)")
        cmd_evals(with_vendor)
        sh("ci", ci_argv(with_vendor))
        runs = [str(out / f"A-{v}") for v in ("official", "rofix")] + ([str(out / "A-vendor-official")] if with_vendor else [])
        sh("metrics", py + [str(EV / "odb_metrics.py"), "--runs", *runs, "--published", "none", "--json", str(out / "metrics-all.json")])
        log("CHAIN COMPLETE: items 3-5a machine work done; next: timeout re-checks (OD7), gold isolation check, report")
        return 0
    except BaseException as e:  # noqa: BLE001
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
        rec = {"reported": fallbacks(out / name)}
        for n in rec["reported"].get("pages") or []:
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
    roots = [TRIALO, LOCAL, PILOT, TMPO / "monitor", TMPO / "logs"]
    files = [TMPO / x for x in ("input-map.json", "engine-check.json", "supervisor.log", "chain.log", "container_packages-now.txt",
                                "health-run.json", "serve-state.json", "containers.json", "containers.jsonl")] + sorted(TMPO.glob("runs-*.jsonl"))
    hits, word, n = [], [], 0
    for p in [f for r in roots if r.is_dir() for f in r.rglob("*") if f.is_file()] + [f for f in files if f.is_file()]:
        if p.name.startswith("chain-eval") or p.name in ("chain-ci.log", "chain-metrics.log") or "pilot/eval" in p.as_posix():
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
        j = page_dir("A", nm) / "raw" / "pages" / "page_0001.json"
        if j.is_file():
            seen[str(Path(C.read_json(j)["input_path"]).parent.as_posix())] += 1
    res = {"at": iso(), "files_scanned": n, "gold_path_hits": hits, "word_gold_only": word, "engine_input_folders": dict(seen),
           "pages_mount": "tmp/v1odb/ovisocr3/pages (byte copies only)"}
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
    elif c == "pilot-decode":
        J(cmd_pilot_decode())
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
        J(cmd_adapt(a.config, a.limit, a.names, a.force))
    elif c == "export":
        J(cmd_export(a.config, a.limit, a.names))
    elif c == "compare":
        r = cmd_compare(a.names, (PILOT / "a-vs-vendor.json") if a.names else None)
        J({k: v for k, v in r.items() if k != "per_page"})
    elif c == "census":
        J({k: v for k, v in cmd_census(a.config).items() if k != "per_page"})
    elif c == "outcheck":
        J({k: v for k, v in cmd_outcheck(a.config).items() if k != "list"})
    elif c == "manifest":
        if a.names:
            J(cmd_manifest(a.config, select_names(None, a.names), PILOT / "pilot-manifest.json"))
        else:
            J(cmd_manifest(a.config))
    elif c == "status":
        J(status(a.config, select_names(a.limit, a.names)))
    elif c == "progress":
        J(cmd_progress(a.config))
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
