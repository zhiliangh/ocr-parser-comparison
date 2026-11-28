"""LightOnOCR-3 (frozen A01-A107 trial engine) on OmniDocBench: batch driver.

Prompt: eval/prompts/v1-odb-lightonocr.md. Uses the frozen trial's code in step4/code/ unchanged: lightonocr_serve
(container start/stop with the template's server arguments), lightonocr_batch._cap_size (input rule), _post (HTTP),
_grounding_page (the eval prediction), _repetition and _expected_prompt_tokens (flags), lightonocr_common.page_seed and
config_identity. Nothing here changes a quality setting or a configuration hash. Only record paths are redirected at
run time (progress log, live-server record, server index, server logs), so the frozen trial's records stay unchanged.

Image input (prompt §2, OD3): each ODB image is decoded with Pillow 13.0.0 (host venv), converted to RGB, downscaled
with the trial's _cap_size (5,000,000 px, Lanczos) only when it is larger, and written as PNG (Pillow defaults, no
metadata) to tmp/v1odb/lightonocr/inputs/<sha256>.png. It is sent as data:image/png;base64 of those bytes, with no
client fit(). No EXIF transpose. The seed is the trial rule with the ODB image file's SHA-256 and page 1.
lightonocr_batch sets PIL.Image.MAX_IMAGE_PIXELS = None at import (trial code): it also covers the 145 MP ODB image.
The only source read is anchor/omnidocbench/aa1ee96d/inputs/images/.

    py -3.13 -X utf8 -B eval/code/omnidocbench/lightonocr_odb.py <command> [--config 0.8B-grounding|1B-grounding]
commands: engine-check local-check stage run launch wait adapt export outcheck manifest status chain launch-chain
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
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

os.environ.setdefault("LIGHTONOCR_AGENT", "claude-code/claude-opus-5-5")
REPO = Path(__file__).resolve().parents[3]
CODE4 = REPO / "step4" / "code"
sys.path.insert(0, str(CODE4))
import lightonocr_common as c  # noqa: E402  (puts the trial's host venv first on sys.path)
import lightonocr_serve as srv  # noqa: E402
import lightonocr_batch as B  # noqa: E402
import lightonocr_lighton_vendor as lv  # noqa: E402
from PIL import Image  # noqa: E402

INPUTS = REPO / "anchor" / "omnidocbench" / "aa1ee96d" / "inputs" / "images"
TMPO = REPO / "tmp" / "v1odb" / "lightonocr"
SUBMIT = TMPO / "inputs"
STAGE_INDEX = TMPO / "stage-index.json"
LOCAL = TMPO / "local-check"
TRIALO = REPO / "trials" / "v1-odb" / "lightonocr"
DOCO = REPO / "doc" / "trials" / "v1-odb-lightonocr"
LOCK = TMPO / "lock.json"
CONFIGS = {"0.8B-grounding": "0.8B", "1B-grounding": "1B"}
FROZEN = {"base": "042e7811", "0.8B-grounding": "61517248", "1B-grounding": "355ab692"}
FROZEN_IMAGE_ID = "sha256:bb3e13ae33b5aa17ea0694ea977a87e8ef60ae5943a72ad6cd3adbd8c3d0322f"
BASE_DIGEST = "8a69ffad015f138d7170c4ddc429e230a3bc1c1719f67e14324749df200a4b90"
DOCKERFILE_SHA = "e8811cea790003f8fbab29859a6b3aa1e1131a0447a48c7c52a314c52cb2640b"
PROBE_DICE_MIN = 0.89  # OD12: the trial's plain-vs-grounding token Dice mean
NEAR_EMPTY_BYTES = 100  # output check before the evals
AGENT = "claude-code/claude-opus-5-5"

# Redirect the trial helpers' records away from the frozen trial's files.
c.PROGRESS = DOCO / "progress.md"
srv.CURRENT = TMPO / "server.json"
srv.INDEX = TMPO / "servers.json"
srv.LOG_DIR = TRIALO / "_server-logs"


def log(msg: str) -> None:
    c.log(msg)


def slog(name: str, msg: str) -> None:
    (TMPO / "logs").mkdir(parents=True, exist_ok=True)
    with open(TMPO / "logs" / f"{name}.log", "ab") as f:
        f.write(f"{c.iso()} {msg}\n".encode("utf-8"))


def code_hashes() -> dict:
    h = {f"step4/code/{k}": v for k, v in c.script_hashes().items()}
    h[Path(__file__).resolve().relative_to(REPO).as_posix()] = c.sha256_file(Path(__file__).resolve())
    return h


def gpu_used() -> int | None:
    try:
        return srv.gpu_used_mib()
    except Exception:
        return None


# ------------------------------------------------------------------ engine check (item 1)
def frozen_run(aid: str, config: str) -> Path:
    runs = sorted((REPO / "trials" / "lightonocr").glob(f"*-{aid}-{FROZEN[config]}-a01"))
    if len(runs) != 1:
        raise RuntimeError(f"frozen package for {aid} {config}: {runs}")
    return runs[0]


def container_versions() -> dict:
    code = ("import json,vllm,transformers,torch;print(json.dumps({'vllm':vllm.__version__,"
            "'transformers':transformers.__version__,'torch':torch.__version__}))")
    r = srv.docker("run", "--rm", "--entrypoint", "python3", "nomi-lightonocr:1", "-c", code, check=False, timeout=900)
    try:
        return json.loads(r.stdout.decode().strip().splitlines()[-1])
    except Exception:
        return {"error": (r.stdout + r.stderr).decode("utf-8", "replace")[-2000:]}


def weights_check() -> dict:
    """Every file SHA-256 of tmp/lightonocr/environment.json, read inside the image from the mounted HF cache (the
    cache was written by the container's own `hf download`; its symlinks resolve inside Linux)."""
    env = c.environment()
    out = {"models": {}, "problems": []}
    for mid, m in env["models"].items():
        if mid.endswith("-4B"):
            continue  # skipped by the owner in the trial; not run here
        snap = f"/root/.cache/huggingface/hub/models--{mid.replace('/', '--')}/snapshots/{m['revision']}"
        r = srv.docker("run", "--rm", "--entrypoint", "bash", "-v", f"{srv.HF_CACHE}:/root/.cache/huggingface:ro",
                       "nomi-lightonocr:1", "-c", f"cd {snap} && find -L . -type f -printf '%P\\t%s\\t' -exec sha256sum {{}} \\;",
                       check=False, timeout=1800)
        got = {}
        for line in r.stdout.decode().splitlines():
            parts = line.split("\t")
            if len(parts) == 3:
                got[parts[0]] = {"bytes": int(parts[1]), "sha256": parts[2].split()[0]}
        bad = [f for f, v in m["files"].items() if got.get(f) != {"bytes": v["bytes"], "sha256": v["sha256"]}]
        extra = sorted(set(got) - set(m["files"]))
        out["models"][mid] = {"revision": m["revision"], "files_expected": len(m["files"]), "files_found": len(got),
                              "mismatch": bad, "extra": extra}
        if bad:
            out["problems"].append(f"{mid}: {len(bad)} files differ or are missing: {bad}")
    return out


def cmd_engine_check() -> dict:
    out = {"at": c.iso(), "problems": []}
    iid = srv.docker("image", "inspect", "nomi-lightonocr:1", "--format", "{{.Id}}", check=False).stdout.decode().strip()
    base = srv.docker("image", "inspect", f"vllm/vllm-openai@sha256:{BASE_DIGEST}", "--format", "{{.Id}} {{json .RepoDigests}}",
                      check=False).stdout.decode().strip()
    out["image"] = {"tag": "nomi-lightonocr:1", "rebuilt_id": iid, "frozen_id": FROZEN_IMAGE_ID, "base_inspect": base}
    if not iid:
        out["problems"].append("image missing")
    blog = TMPO / "logs" / "docker-build.log"
    from_line = next((ln for ln in (blog.read_text(encoding="utf-8", errors="replace").splitlines() if blog.is_file() else [])
                      if "FROM docker.io/vllm/vllm-openai" in ln), "")
    out["image"]["build_log_from"] = from_line.strip()
    # BuildKit resolves FROM by digest and does not keep the base as a separately tagged local image
    if BASE_DIGEST not in base and BASE_DIGEST not in from_line:
        out["problems"].append("base digest not present")
    df = c.sha256_file(CODE4 / "lightonocr.Dockerfile")
    out["dockerfile_sha256"] = df
    if df != DOCKERFILE_SHA:
        out["problems"].append("Dockerfile differs")
    out["container_versions"] = v = container_versions()
    t = c.load_templates()["base"]["runtime"]
    for k, want in (("vllm", t["vllm_version"]), ("transformers", t["transformers_version"]), ("torch", t["torch_version"])):
        if v.get(k) != want:
            out["problems"].append(f"container {k} {v.get(k)} != {want}")
    # LightOn client commit and vendored parser: the code files must equal the frozen trial's stage provenance
    fz = c.read_json(frozen_run("A08", "0.8B-grounding") / "manifest.json")["product"]["stage_provenance"]
    frozen_scripts = {}
    for stage in ("infer-0.8B", "adapt", "check"):
        for e in fz.get(stage, []):
            frozen_scripts.update({f"{stage}:{k}": v for k, v in e["scripts"].items()})
    now = c.script_hashes()
    diff = {}
    for key, h in frozen_scripts.items():
        name = key.split(":", 1)[1]
        if now.get(name) != h:
            diff[key] = {"frozen": h, "now": now.get(name)}
    out["code"] = {"lighton_client_commit": c.load_templates()["base"]["lighton_client"]["commit"],
                   "vendor_sha256": now.get("lightonocr_lighton_vendor.py"), "now": now, "differs_from_frozen_stage_provenance": diff}
    if any(k.endswith("lightonocr_lighton_vendor.py") for k in diff):
        out["problems"].append("vendored LightOn parser differs from the frozen trial")
    if not out["code"]["lighton_client_commit"].startswith("36755d46"):
        out["problems"].append("LightOn client commit differs")
    # configuration hashes
    hashes = {k: c.config_identity(k)["config_hash"] for k in CONFIGS}
    hashes["base"] = c.base_config_hash()
    out["config_hash"] = hashes
    for k, want in FROZEN.items():
        if hashes[k] != want:
            out["problems"].append(f"config hash {k} {hashes[k]} != {want}")
    # server arguments against the frozen server index
    fidx = c.read_json(REPO / "tmp" / "lightonocr" / "servers.json")
    out["server_args"] = {}
    for cfg, model in CONFIGS.items():
        spec = srv.server_spec(model)
        mine = ["--model", spec["model_id"], "--revision", spec["revision"], "--served-model-name", spec["served_model_name"],
                *spec["vllm_args"], "--port", "8000"]
        frozen = [e for e in fidx if e["model"] == model and e.get("state") == "stopped"][-1]["docker_args"]
        fz_tail = frozen[frozen.index("nomi-lightonocr:1") + 1:]
        same = fz_tail == mine
        out["server_args"][model] = {"args": mine, "same_as_frozen": same}
        if not same:
            out["problems"].append(f"server args {model} differ from the frozen server index")
    out["weights"] = w = weights_check()
    out["problems"] += w["problems"]
    out["gpu_used_mib"] = gpu_used()
    out["code_sha256"] = code_hashes()
    c.write_json(TMPO / "engine-check.json", out)
    return out


def cmd_code_equivalence() -> dict:
    """The three trial scripts were changed by the 4 Nov repository reorganisation after the freeze (old files not
    kept). Check that the functions this driver uses still give the frozen results on every frozen grounding package:
    page Markdown (_grounding_page) = frozen document.json markdown; seed (page_seed) = frozen page-map seed;
    _cap_size(render_px) = frozen submitted_px; flags (_repetition, _expected_prompt_tokens, empty) = frozen checks."""
    res = {"at": c.iso(), "configs": {}}
    anchors = {a["id"]: a for a in c.load_anchors()}
    cap = c.load_templates()["base"]["render"]["cap_pixels"]
    for cfg in CONFIGS:
        req = c.config_identity(cfg)["request"]
        cnt = Counter()
        bad = {"markdown": [], "seed": [], "cap": [], "flags": []}
        for d in sorted((REPO / "trials" / "lightonocr").glob(f"*-A*-{FROZEN[cfg]}-a01")):
            aid = d.name.split("-")[1]
            doc = c.read_json(d / "derived" / "v1" / "document.json")
            pm = {p["physical_page"]: p for p in c.read_json(d / "derived" / "v1" / "page-map.json")["pages"]}
            chk = {p["physical_page"]: p for p in c.read_json(d / "checks" / "v1" / "results.json")["pages"]}
            for p in doc["pages"]:
                n = p["physical_page"]
                if p["status"] != "succeeded":
                    continue
                cnt["pages"] += 1
                e = pm[n]
                raw = (d / "raw" / "pages" / f"p{n:04d}" / "content.md").read_bytes().decode("utf-8")
                rec = {"submitted_px": e["submitted_px"], "rotation": e["rotation"], "transforms": e["transforms"]}
                md, blocks, errs, _ = B._grounding_page(raw, n, rec)
                if md != p["markdown"] or blocks != p["blocks"] or errs != p.get("lightonocr.parse_errors"):
                    bad["markdown"].append(f"{aid} p{n}")
                if c.page_seed(anchors[aid]["sha256"], n) != e["seed"]:
                    bad["seed"].append(f"{aid} p{n}")
                if list(B._cap_size(*e["render"]["render_px"], cap)) != list(e["submitted_px"]):
                    bad["cap"].append(f"{aid} p{n}")
                meta = c.read_json(d / "raw" / "pages" / f"p{n:04d}" / "meta.json")
                u = meta.get("usage") or {}
                exp = B._expected_prompt_tokens(req, *meta["submitted_px"])
                mine = {"repetition": B._repetition(raw), "expected_prompt_tokens": exp,
                        "empty": len(re.sub(r"\s", "", md)) < B.NEAR_EMPTY,
                        "server_resized": None if exp is None or u.get("prompt_tokens") is None else u["prompt_tokens"] != exp}
                if any(mine[k] != chk[n].get(k) for k in mine):
                    bad["flags"].append(f"{aid} p{n}")
        res["configs"][cfg] = {"pages": cnt["pages"], "mismatch_counts": {k: len(v) for k, v in bad.items()},
                               "mismatch_examples": {k: v[:10] for k, v in bad.items()}}
    res["code_sha256"] = code_hashes()
    c.write_json(TMPO / "code-equivalence.json", res)
    return res


# ------------------------------------------------------------------ requests
def payload_for(config: str, png: bytes, seed: int) -> tuple[dict, dict]:
    """The trial's request (lightonocr_batch.infer, grounding mode), built from the frozen template."""
    req = c.config_identity(config)["request"]
    content = [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(png).decode()}}]
    content.append({"type": "text", "text": req["prompt_text"]})
    dec = req["decoding"]
    payload = {"model": req["model"]["served_model_name"], "messages": [{"role": "user", "content": content}],
               "temperature": dec["temperature"], "top_p": dec["top_p"], "seed": seed,
               "chat_template_kwargs": req["request"]["chat_template_kwargs"], "stream": False}
    logged = json.loads(json.dumps(payload))
    logged["messages"][0]["content"][0]["image_url"]["url"] = f"<omitted: data:image/png;base64, sha256 {c.sha256_bytes(png)}>"
    return payload, logged


def finished_answer(status, data: bytes):
    """(response, text, choice) when the server gave a finished model answer, else (None, None, error string)."""
    if status != 200:
        return None, None, f"http {status}"
    try:
        resp = json.loads(data)
        ch = resp["choices"][0]
        text = ch["message"].get("content")
    except Exception as e:
        return None, None, f"bad response: {type(e).__name__}: {e}"
    if not isinstance(text, str) or ch.get("finish_reason") not in ("stop", "length"):
        return None, None, f"no finished answer: finish_reason={ch.get('finish_reason')} content_type={type(text).__name__}"
    return resp, text, ch


class GpuPeak:
    """Peak GPU memory used (nvidia-smi total, every 5 s) while the engine runs."""

    def __init__(self):
        self.peak = 0
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._loop, daemon=True)

    def _loop(self):
        while not self._stop.is_set():
            u = gpu_used()
            if u:
                self.peak = max(self.peak, u)
            self._stop.wait(5)

    def start(self):
        self._t.start()
        return self

    def stop(self):
        self._stop.set()


# ------------------------------------------------------------------ local check (item 1): the trial's 4 probe pages
def form(raw: str, sw: int, sh: int) -> dict:
    rec = {"submitted_px": [sw, sh], "rotation": 0, "transforms": {"grounding_0_1000_to_page_pts": None, "page_pts_to_pdf_user_space": None}}
    md, blocks, errs, _ = B._grounding_page(raw, 1, rec)
    kinds = Counter(e["kind"] for e in errs)
    return {"markdown": md, "markers": len([b for b in blocks if b.get("bbox")]), "error_kinds": dict(kinds),
            "nonspace": len(re.sub(r"\s", "", md))}


def dice(a: str, b: str) -> float:
    x, y = B._norm_tokens(a), B._norm_tokens(b)
    tot = sum(x.values()) + sum(y.values())
    return 2 * sum((x & y).values()) / tot if tot else 1.0


def cmd_local_check() -> dict:
    LOCAL.mkdir(parents=True, exist_ok=True)
    res = {"at": c.iso(), "rule": f"OD12: same form and token Dice >= {PROBE_DICE_MIN}", "pages": {}, "servers": []}
    srv.stop("local-check: fresh container")
    res["gpu_baseline_mib"] = gpu_used()
    for cfg, model in CONFIGS.items():
        cur = srv.start(model)
        log(f"local-check serve start {model}: {cur['server_id']} ready in {cur['load_seconds']} s; GPU before {cur['gpu_before_mib']} MiB, loaded {cur['gpu_loaded_mib']} MiB")
        res["servers"].append({k: cur.get(k) for k in ("server_id", "model", "load_seconds", "gpu_before_mib", "gpu_loaded_mib")})
        try:
            for aid, n in B.PROBE_PAGES:
                fd = frozen_run(aid, cfg) / "raw" / "pages" / f"p{n:04d}"
                fm = c.read_json(fd / "meta.json")
                png = (REPO / "trials" / "lightonocr" / "_inputs" / f"{fm['input_sha256']}.png").read_bytes()
                if c.sha256_bytes(png) != fm["input_sha256"]:
                    raise RuntimeError(f"probe input hash {aid}")
                payload, logged = payload_for(cfg, png, fm["seed"])
                frozen_req = c.read_json(fd / "request.json")
                fr = json.loads(json.dumps(frozen_req))
                fr["messages"][0]["content"][0]["image_url"]["url"] = logged["messages"][0]["content"][0]["image_url"]["url"]
                st, data, t0, t1 = B._post(payload)
                resp, text, ch = finished_answer(st, data)
                od = LOCAL / cfg / f"{aid}-p{n:04d}"
                c.atomic_write_bytes(od / "response.json", data)
                c.atomic_write_bytes(od / "content.md", (text or "").encode("utf-8"))
                c.write_json(od / "request.json", logged)
                old = (fd / "content.md").read_bytes().decode("utf-8")
                sw, sh = fm["submitted_px"]
                fa, fb = form(old, sw, sh), form(text or "", sw, sh)
                new_unparse = fb["error_kinds"].get("unparseable_marker", 0) > fa["error_kinds"].get("unparseable_marker", 0)
                same_form = resp is not None and fb["nonspace"] > 0 and (fb["markers"] > 0) == (fa["markers"] > 0) \
                    and not new_unparse and ("no_markers" in fb["error_kinds"]) == ("no_markers" in fa["error_kinds"])
                d = dice(fa["markdown"], fb["markdown"])
                res["pages"][f"{cfg}:{aid}-p{n}"] = {
                    "request_same_as_frozen": fr == logged, "identical_raw": (text or "") == old, "dice": round(d, 4),
                    "same_form": same_form, "pass": same_form and d >= PROBE_DICE_MIN,
                    "frozen": {k: fa[k] for k in ("markers", "error_kinds", "nonspace")} | {"finish": fm["finish_reason"], "usage": fm["usage"]},
                    "now": {k: fb[k] for k in ("markers", "error_kinds", "nonspace")} | {"finish": (ch or {}).get("finish_reason") if resp else None,
                                                                                        "usage": (resp or {}).get("usage"), "seconds": round(t1 - t0, 2), "error": None if resp else ch}}
                c.write_json(LOCAL / "summary.json", res)
        finally:
            cur = srv.stop("local-check end")
            log(f"local-check serve stop {model}: GPU after stop {cur and cur.get('gpu_after_mib')} MiB")
    res["stop"] = [k for k, v in res["pages"].items() if not v["same_form"]]
    res["below_dice"] = [k for k, v in res["pages"].items() if v["same_form"] and v["dice"] < PROBE_DICE_MIN]
    c.write_json(LOCAL / "summary.json", res)
    return res


# ------------------------------------------------------------------ input step (item 2, OD3)
def cmd_stage() -> dict:
    cap = c.load_templates()["base"]["render"]["cap_pixels"]
    names = sorted(x.name for x in INPUTS.iterdir() if x.is_file())
    idx = c.read_json(STAGE_INDEX) if STAGE_INDEX.is_file() else {"images": {}}
    t0 = time.time()
    for i, name in enumerate(names):
        rec = idx["images"].get(name)
        if rec and (SUBMIT / f"{rec['submitted_sha256']}.png").is_file():
            continue
        src = INPUTS / name
        data = src.read_bytes()
        with Image.open(io.BytesIO(data)) as im0:
            fmt, mode, (w, h) = im0.format, im0.mode, im0.size
            try:
                ori = im0.getexif().get(0x0112)
            except Exception:
                ori = None
            im = im0.convert("RGB")
        sw, sh = B._cap_size(w, h, cap)
        if (sw, sh) != (w, h):
            im = im.resize((sw, sh), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, format="PNG")
        sub = buf.getvalue()
        ssha = c.sha256_bytes(sub)
        dst = SUBMIT / f"{ssha}.png"
        if not dst.is_file():
            c.atomic_write_bytes(dst, sub)
        source_sha = c.sha256_bytes(data)
        idx["images"][name] = {"source": f"anchor/omnidocbench/aa1ee96d/inputs/images/{name}", "source_sha256": source_sha,
                               "source_bytes": len(data), "format": fmt, "mode": mode, "exif_orientation": ori,
                               "original_px": [w, h], "submitted_px": [sw, sh], "resized": (sw, sh) != (w, h),
                               "submitted_sha256": ssha, "submitted_bytes": len(sub), "seed": c.page_seed(source_sha, 1)}
        if (i + 1) % 100 == 0:
            c.write_json(STAGE_INDEX, idx)
    recs = idx["images"].values()
    idx.update(created_at=c.iso(), count=len(idx["images"]), pillow=Image.__version__ if hasattr(Image, "__version__") else None,
               rule=("decode with Pillow, convert('RGB'), lightonocr_batch._cap_size to <= %d px with LANCZOS only when larger, "
                     "PNG (Pillow defaults, no metadata); no EXIF transpose; MAX_IMAGE_PIXELS = None (set by lightonocr_batch at import)") % cap,
               resized=sum(1 for r in recs if r["resized"]), unique_submitted=len({r["submitted_sha256"] for r in recs}),
               exif_not_1=sorted(n for n, r in idx["images"].items() if r["exif_orientation"] not in (None, 1)),
               largest=max(idx["images"].items(), key=lambda kv: kv[1]["original_px"][0] * kv[1]["original_px"][1])[0],
               seconds=round(time.time() - t0, 1))
    import PIL
    idx["pillow"] = PIL.__version__
    c.write_json(STAGE_INDEX, idx)
    return {k: idx[k] for k in ("count", "resized", "unique_submitted", "exif_not_1", "largest", "pillow", "seconds")}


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


def select_names(limit: int | None, names_file: str | None) -> list:
    idx = c.read_json(STAGE_INDEX)["images"]
    names = sorted(idx)
    if names_file:
        want = [ln.strip() for ln in Path(names_file).read_text(encoding="utf-8").splitlines() if ln.strip()]
        names = [n for n in want if n in idx]
    if limit:
        names = names[:limit]
    return names


def take_lock(cmd: str) -> None:
    if LOCK.is_file():
        lk = c.read_json(LOCK)
        if B._pid_alive(int(lk.get("pid") or 0)):
            raise RuntimeError(f"supervisor alive pid {lk['pid']}")
        log(f"stale lock pid {lk.get('pid')} removed")
        LOCK.unlink()
    c.write_json(LOCK, {"pid": os.getpid(), "command": cmd, "started_at": c.iso()})


def start_engine(model: str, segs: list) -> None:
    cur = srv.start(model)
    segs.append({k: cur.get(k) for k in ("server_id", "started_at", "load_seconds", "gpu_before_mib", "gpu_loaded_mib",
                                         "gpu_above_baseline_external")})
    log(f"serve start {model}: {cur['server_id']} ready in {cur['load_seconds']} s; GPU before {cur['gpu_before_mib']} MiB, loaded {cur['gpu_loaded_mib']} MiB")


def cmd_run(config: str, limit: int | None, names_file: str | None, tag: str) -> int:
    model = CONFIGS[config]
    idx = c.read_json(STAGE_INDEX)["images"]
    names = select_names(limit, names_file)
    todo = [n for n in names if page_state(config, n) == "pending"]
    free_gb = shutil.disk_usage(REPO).free / 2**30
    free_c = shutil.disk_usage(Path(os.environ["USERPROFILE"])).free / 2**30
    if free_gb < 20 or free_c < 20:
        log(f"DISK LOW E: {free_gb:.1f} GB / C: {free_c:.1f} GB free; run {config} not started")
        return 2
    take_lock(f"run {config} {tag}")
    runs_log = TMPO / f"runs-{config}.jsonl"
    segs: list = []
    restarts = deaths = 0
    no_progress = 0
    rc = 0
    log(f"RUN START {config} {tag}: {len(todo)} of {len(names)} pages pending; free E: {free_gb:.0f} GB, C: {free_c:.0f} GB")
    peak = GpuPeak().start()
    try:
        if todo:
            srv.stop("run start: no leftover server")
            start_engine(model, segs)
        for i, name in enumerate(todo):
            rec = idx[name]
            png = (SUBMIT / f"{rec['submitted_sha256']}.png").read_bytes()
            if c.sha256_bytes(png) != rec["submitted_sha256"]:
                raise RuntimeError(f"submitted image hash mismatch {name}")
            payload, logged = payload_for(config, png, rec["seed"])
            pd = page_dir(config, name)
            errs = []
            while True:
                cur = c.read_json(srv.CURRENT) if srv.CURRENT.is_file() else {}
                try:
                    st, data, t0, t1 = B._post(payload)
                    resp, text, ch = finished_answer(st, data)
                    err = None if resp else {"http_status": st, "error": ch, "body": data[:4000].decode("utf-8", "replace")}
                except Exception as e:
                    t0 = t1 = time.time()
                    resp = None
                    err = {"http_status": None, "error": f"{type(e).__name__}: {e}"}
                if resp is not None:
                    stage = pd.with_name(pd.name + ".partial")
                    shutil.rmtree(stage, ignore_errors=True)
                    c.atomic_write_bytes(stage / "response.json", data)
                    c.atomic_write_bytes(stage / "content.md", text.encode("utf-8"))
                    c.write_json(stage / "request.json", logged)
                    c.write_json(stage / "meta.json", {
                        "image_name": name, "source": rec["source"], "source_sha256": rec["source_sha256"],
                        "original_px": rec["original_px"], "submitted_px": rec["submitted_px"], "resized": rec["resized"],
                        "input_sha256": rec["submitted_sha256"], "seed": rec["seed"], "config": config,
                        "config_hash": c.config_identity(config)["config_hash"],
                        "server_id": cur.get("server_id"), "container_id": cur.get("container_id"),
                        "started_at": c.iso(c.datetime.fromtimestamp(t0, c.SYD)), "seconds": round(t1 - t0, 3),
                        "http_status": st, "finish_reason": ch.get("finish_reason"), "stop_reason": ch.get("stop_reason"),
                        "usage": resp.get("usage"), "prior_errors": errs, "gpu_used_mib_after": gpu_used()})
                    pd.parent.mkdir(parents=True, exist_ok=True)
                    os.replace(stage, pd)
                    no_progress = 0
                    break
                alive = bool(cur) and srv.container_alive(cur["container_id"])
                err.update(at=c.iso(), server_id=cur.get("server_id"), container_alive=alive, wall_s=round(t1 - t0, 1))
                errs.append(err)
                slog("odb-run", f"{config} {name} error: {json.dumps(err, ensure_ascii=False)[:2000]}")
                deaths += 0 if alive else 1
                restarts += 1
                no_progress += 1
                log(f"ENGINE ERROR on {config} {name} (container alive: {alive}): {str(err['error'])[:200]}; restart {restarts}")
                srv.stop(f"restart after error on {name}")
                if no_progress > 6:
                    raise RuntimeError("more than 6 restarts with no page done in between")
                start_engine(model, segs)
                if len(errs) >= 2:
                    pd.mkdir(parents=True, exist_ok=True)
                    c.write_json(pd / "failed.json", {"image_name": name, "status": "failed",
                                                      "reason": "no finished answer in two tries, each in a fresh server", "errors": errs})
                    log(f"PAGE FAILED {config} {name}: {str(err['error'])[:200]}")
                    break
            if (i + 1) % 50 == 0:
                with open(runs_log, "ab") as f:
                    f.write((json.dumps({"t": c.iso(), "done": i + 1, "of": len(todo), "peak_vram": peak.peak}) + "\n").encode())
    except BaseException as e:
        rc = 1
        log(f"RUN STOPPED {config} {tag}: {type(e).__name__}: {e}")
        raise
    finally:
        peak.stop()
        stop = srv.stop(f"{config} {tag} end") or {}
        seg = {"tag": tag, "ended": c.iso(), "pages_attempted": len(todo), "restarts": restarts, "container_deaths": deaths,
               "peak_vram_mib": peak.peak, "stop": {k: stop.get(k) for k in ("gpu_after_mib", "gpu_back_at_baseline", "log_path")},
               "servers": segs, "rc": rc}
        with open(runs_log, "ab") as f:
            f.write((json.dumps({"segment": seg}, default=str) + "\n").encode())
        if rc == 0:
            log(f"RUN COMPLETE {config} {tag}: {json.dumps(status(config, names))}; restarts {restarts}, container deaths {deaths}, peak VRAM {peak.peak} MiB")
        if LOCK.is_file() and c.read_json(LOCK).get("pid") == os.getpid():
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


def cmd_wait() -> int:
    time.sleep(20)
    while LOCK.is_file() and B._pid_alive(int(c.read_json(LOCK).get("pid") or 0)):
        time.sleep(60)
    lines = []
    for _ in range(24):
        lines = c.PROGRESS.read_bytes().decode("utf-8").splitlines()
        if lines and ("RUN COMPLETE" in lines[-1] or "RUN STOPPED" in lines[-1]):
            break
        time.sleep(5)
    print("\n".join(lines[-6:]))
    return 0 if lines and "RUN COMPLETE" in lines[-1] else 1


# ------------------------------------------------------------------ status / adapt / export / manifest
def status(config: str, names: list | None = None) -> dict:
    names = names or sorted(c.read_json(STAGE_INDEX)["images"])
    st = {"done": 0, "failed": 0, "pending": 0}
    secs = []
    for n in names:
        s = page_state(config, n)
        st[s] += 1
        if s == "done":
            secs.append(c.read_json(page_dir(config, n) / "meta.json")["seconds"])
    st["pages"] = len(names)
    st["s_per_page"] = round(sum(secs) / len(secs), 3) if secs else None
    return st


def cmd_adapt(config: str, limit: int | None, names_file: str | None) -> dict:
    """page.md = the trial adapter's grounding page Markdown (lightonocr_batch._grounding_page, imported unchanged);
    blocks.json = its blocks, parse errors and the trial's per-page flags."""
    req = c.config_identity(config)["request"]
    n_ok = 0
    flags = Counter()
    for name in select_names(limit, names_file):
        pd = page_dir(config, name)
        if page_state(config, name) != "done":
            continue
        m = c.read_json(pd / "meta.json")
        raw = (pd / "content.md").read_bytes().decode("utf-8")
        sw, sh = m["submitted_px"]
        W, H = m["original_px"]
        rec = {"submitted_px": [sw, sh], "rotation": 0,
               "transforms": {"grounding_0_1000_to_page_pts": [W / 1000, 0, 0, H / 1000, 0, 0],
                              "page_pts_to_pdf_user_space": None,
                              "note": "an ODB page is an image: 'page_pts' here are the original image pixels"}}
        md, blocks, errs, changed = B._grounding_page(raw, 1, rec)
        u = m.get("usage") or {}
        rep = B._repetition(raw)
        exp = B._expected_prompt_tokens(req, sw, sh)
        f = {"truncated": m["finish_reason"] == "length", "empty": len(re.sub(r"\s", "", md)) < B.NEAR_EMPTY,
             "repetition": rep["flag"], "server_resized": None if exp is None or u.get("prompt_tokens") is None else u["prompt_tokens"] != exp,
             "parse_errors": len(errs), "dollar_fix_changed": changed}
        for k in ("truncated", "empty", "repetition", "server_resized", "dollar_fix_changed"):
            if f[k]:
                flags[k] += 1
        if errs:
            flags["pages_with_parse_errors"] += 1
            flags["parse_errors"] += len(errs)
        c.atomic_write_bytes(pd / "page.md", md.encode("utf-8"))
        c.write_json(pd / "blocks.json", {"adapter": B.ADAPTER_VERSION, "image": name, "blocks": blocks, "parse_errors": errs,
                                          "flags": f, "repetition": rep, "expected_prompt_tokens": exp,
                                          "rule": "fix_escaped_dollars -> parse_blocks -> to_markdown, unmarked preamble kept in front (lightonocr_batch._grounding_page)"})
        n_ok += 1
    return {"adapted": n_ok, "flags": dict(flags)}


def cmd_export(config: str, limit: int | None, names_file: str | None = None) -> dict:
    """Predictions folder for one eval input. Target name: image[:-4] + '.md' (input contract §3.2). Content: page.md bytes."""
    tag = f"pilot-{config}" if (limit or names_file) else config
    out = TMPO / "pred" / tag
    out.mkdir(parents=True, exist_ok=True)
    names = select_names(limit, names_file)
    want = {n[:-4] + ".md" for n in names}
    if len(want) != len(names):
        raise SystemExit("two images map to one prediction file name")
    stale = [p.name for p in out.iterdir() if p.name not in want]
    for s in stale:
        (out / s).unlink()
    rec = {"input": tag, "config": config, "pages": len(names), "written": 0, "missing": [], "removed_stale": stale, "files": {}}
    for n in names:
        src = page_dir(config, n) / "page.md"
        dst = out / (n[:-4] + ".md")
        if not src.is_file():
            if dst.exists():
                dst.unlink()
            rec["missing"].append(n)
            continue
        data = src.read_bytes()
        data.decode("utf-8")
        c.atomic_write_bytes(dst, data)
        rec["written"] += 1
        rec["files"][dst.name] = hashlib.sha256(data).hexdigest()
    rec["folder_sha256"] = hashlib.sha256(json.dumps(rec["files"], sort_keys=True).encode()).hexdigest()
    rec["code_sha256"] = c.sha256_file(Path(__file__).resolve())
    c.write_json(TMPO / "pred" / f"export-{tag}.json", rec)
    return {k: rec[k] for k in ("input", "pages", "written", "folder_sha256")} | {"missing": len(rec["missing"]), "removed_stale": len(stale)}


def cmd_outcheck(config: str) -> dict:
    """Lesson of the GLM-OCR run (D6-D7): count empty and near-empty predictions before any eval."""
    out = TMPO / "pred" / config
    names = sorted(c.read_json(STAGE_INDEX)["images"])
    small = []
    for n in names:
        p = out / (n[:-4] + ".md")
        if not p.is_file() or p.stat().st_size < NEAR_EMPTY_BYTES:
            small.append({"image": n, "bytes": p.stat().st_size if p.is_file() else None})
    res = {"config": config, "pages": len(names), "under_100_bytes_or_missing": len(small), "limit": int(len(names) * 0.01),
           "pages_list": small, "local_empty_rate": {"0.8B-grounding": "12 of 2075", "1B-grounding": "15 of 2075"}[config],
           "ok": len(small) <= len(names) * 0.01}
    c.write_json(TMPO / "pred" / f"outcheck-{config}.json", res)
    return res


def cmd_manifest(config: str) -> dict:
    idx = c.read_json(STAGE_INDEX)["images"]
    names = sorted(idx)
    st = status(config, names)
    secs, pt, ct = [], [], []
    flags = Counter()
    failed, flagged = [], {"truncated": [], "empty": [], "repetition": []}
    largest_prompt = (0, None)
    for n in names:
        s = page_state(config, n)
        pd = page_dir(config, n)
        if s == "failed":
            failed.append({"image": n, "errors": [e.get("error") for e in c.read_json(pd / "failed.json")["errors"]]})
        if s != "done":
            continue
        m = c.read_json(pd / "meta.json")
        secs.append(m["seconds"])
        u = m.get("usage") or {}
        pt.append(u.get("prompt_tokens") or 0)
        ct.append(u.get("completion_tokens") or 0)
        if (u.get("prompt_tokens") or 0) > largest_prompt[0]:
            largest_prompt = (u["prompt_tokens"], n)
        bp = pd / "blocks.json"
        if bp.is_file():
            f = c.read_json(bp)["flags"]
            for k in ("truncated", "empty", "repetition", "server_resized"):
                if f.get(k):
                    flags[k] += 1
                    if k in flagged:
                        flagged[k].append(n)
            if f.get("parse_errors"):
                flags["pages_with_parse_errors"] += 1
            if f.get("dollar_fix_changed"):
                flags["dollar_fix_changed"] += 1
    segs = []
    rl = TMPO / f"runs-{config}.jsonl"
    if rl.is_file():
        for line in rl.read_bytes().decode("utf-8").splitlines():
            if '"segment"' in line:
                segs.append(json.loads(line)["segment"])
    ec = c.read_json(TMPO / "engine-check.json") if (TMPO / "engine-check.json").is_file() else {}
    ident = c.config_identity(config)
    model = CONFIGS[config]
    resized = sum(1 for r in idx.values() if r["resized"])
    man = {
        "service": "lightonocr", "dataset": "OmniDocBench aa1ee96d (v1.6 content, 1651 pages)", "configuration": config,
        "config_hash": ident["config_hash"], "config_sha256": ident["config_sha256"], "base_config_hash": c.base_config_hash(),
        "image": ec.get("image"), "container_versions": ec.get("container_versions"), "weights": (ec.get("weights") or {}).get("models", {}).get(ident["request"]["model"]["id"]),
        "server_args": srv.server_spec(model)["vllm_args"], "request": ident["request"],
        "image_input": {"rule": c.read_json(STAGE_INDEX).get("rule"), "resized_by_input_rule": resized, "of": len(idx)},
        "counts": st, "failed_pages": failed, "flags": dict(flags), "flagged_pages": flagged,
        "seconds_per_page": {"mean_request_wall_s": round(sum(secs) / len(secs), 3) if secs else None,
                             "basis": "mean of meta.json seconds (request wall time, one request in flight) over succeeded pages; same basis as the trial (per-page request time); server load excluded"},
        "usage": {"prompt_tokens": sum(pt), "completion_tokens": sum(ct), "largest_prompt_tokens": largest_prompt,
                  "gpu_hours_request_time": round(sum(secs) / 3600, 2)},
        "restarts": sum(s.get("restarts", 0) for s in segs), "container_deaths": sum(s.get("container_deaths", 0) for s in segs),
        "peak_vram_mib": max([s.get("peak_vram_mib") or 0 for s in segs] or [0]),
        "gpu_before_start_mib": [x.get("gpu_before_mib") for s in segs for x in s.get("servers", [])],
        "gpu_loaded_mib": [x.get("gpu_loaded_mib") for s in segs for x in s.get("servers", [])],
        "segments": segs, "code_sha256": code_hashes(),
        "gold_isolation": "engine side receives only PNGs made from inputs/images/ files (stage-index.json); no gold path",
        "created_at": c.iso(),
    }
    c.write_json(TRIALO / config / "manifest.json", man)
    return {k: man[k] for k in ("counts", "seconds_per_page", "usage", "restarts", "container_deaths", "peak_vram_mib", "flags")} | {"failed": len(failed)}


def _per_page(run_dir: Path, el: str) -> dict:
    f = sorted((run_dir / "result").glob(f"*_quick_match_{el}_per_page_edit.json"))
    return c.read_json(f[0]) if f else {}


def cmd_timeouts(run: bool) -> dict:
    """OD7: the pages on which the eval's quick match fell back after its timeout, per eval input (official and rofix
    runs), and a re-check of those pages alone with long limits (information only)."""
    ev = REPO / "eval" / "code" / "omnidocbench"
    out = TMPO / "eval"
    res = {"at": c.iso(), "inputs": {}}
    for cfg in CONFIGS:
        pages = {}
        for v in ("official", "rofix"):
            s = sorted((out / f"{cfg}-{v}" / "result").glob("*_run_summary.json"))
            fb = c.read_json(s[0])["stage_execution"]["page_match"]["fallbacks"] if s else {}
            for kind, x in (fb or {}).items():
                for n in x.get("cases") or []:
                    pages.setdefault(n, set()).add(f"{v}:{kind}")
        rec = {"pages": {n: sorted(k) for n, k in pages.items()}}
        if run and pages:
            pred = TMPO / "pred" / f"timeout1-{cfg}"
            if pred.exists():
                shutil.rmtree(pred)
            pred.mkdir(parents=True)
            for n in pages:
                shutil.copyfile(TMPO / "pred" / cfg / (n[:-4] + ".md"), pred / (n[:-4] + ".md"))
            r = subprocess.run([sys.executable, "-X", "utf8", str(ev / "run_eval.py"), "--name", f"{cfg}-timeout1", "--pred", str(pred),
                                "--out", str(out), "--no-cdm", "--quick-timeout", "18000", "--match-timeout", "19800"],
                               capture_output=True, cwd=str(REPO))
            rec["recheck_rc"] = r.returncode
            tr = out / f"{cfg}-timeout1"
            s = sorted((tr / "result").glob("*_run_summary.json"))
            rec["recheck_fallbacks"] = c.read_json(s[0])["stage_execution"]["page_match"]["fallbacks"] if s else None
            rec["recheck_seconds"] = c.read_json(tr / "summary.json").get("seconds") if (tr / "summary.json").is_file() else None
            for el in ("text_block", "reading_order"):
                o, t = _per_page(out / f"{cfg}-official", el), _per_page(tr, el)
                rec[el] = {n: {"official": o.get(n), "recheck": t.get(n)} for n in pages}
        res["inputs"][cfg] = rec
    c.write_json(out / "timeouts.json", res)
    return res


def cmd_gold_scan() -> dict:
    """S3: no engine-side file or argument list names a gold path."""
    roots = [TRIALO, TMPO / "local-check", TMPO / "inputs"]
    files = [TMPO / x for x in ("stage-index.json", "servers.json", "engine-check.json", "supervisor.log", "chain.log",
                                "runs-0.8B-grounding.jsonl", "runs-1B-grounding.jsonl", "code-equivalence.json")]
    files += [p for p in (TMPO / "logs").glob("*") if p.is_file() and not p.name.startswith("chain-eval")]
    hits, word, n = [], [], 0
    for p in [f for r in roots if r.is_dir() for f in r.rglob("*") if f.is_file()] + [f for f in files if f.is_file()]:
        n += 1
        if p.suffix == ".png":
            continue
        t = p.read_bytes().decode("utf-8", "replace")
        if "aa1ee96d/gold" in t or "/gold/" in t or "\\gold\\" in t or "OmniDocBench.json" in t:
            hits.append(p.relative_to(REPO).as_posix())
        elif re.search(r"gold", t, re.I):
            word.append(p.relative_to(REPO).as_posix())
    srcs = {r["source"].rsplit("/", 1)[0] for r in c.read_json(STAGE_INDEX)["images"].values()}
    args = [e.get("docker_args") for e in (c.read_json(srv.INDEX) if srv.INDEX.is_file() else [])]
    res = {"at": c.iso(), "files_scanned": n, "gold_path_hits": hits, "word_gold_only": word, "stage_sources": sorted(srcs),
           "server_args_with_gold": [a for a in args if a and any("gold" in x for x in a)]}
    c.write_json(TMPO / "gold-scan.json", res)
    return res


def cmd_chain(evals_only: bool = False) -> int:
    """Overnight chain (OD9): run 0.8B then 1B (one server each, resumable), adapt, manifests, exports, output check,
    the four evals one at a time (official with CDM, rofix without), intervals, metrics. A failing step stops it."""
    chain_lock = TMPO / "chain-lock.json"
    c.write_json(chain_lock, {"pid": os.getpid(), "started_at": c.iso()})
    py = [sys.executable, "-X", "utf8", "-B"]
    ev = REPO / "eval" / "code" / "omnidocbench"
    out = TMPO / "eval"
    me = str(Path(__file__).resolve())
    (TMPO / "logs").mkdir(parents=True, exist_ok=True)

    def sh(name, argv):
        t0 = time.time()
        with open(TMPO / "logs" / f"chain-{name}.log", "ab") as f:
            r = subprocess.run(argv, stdout=f, stderr=subprocess.STDOUT, cwd=str(REPO))
        log(f"CHAIN {name}: rc {r.returncode}, {time.time() - t0:.0f} s")
        if r.returncode != 0:
            raise RuntimeError(f"{name} rc {r.returncode}")

    try:
        log("CHAIN START: run 0.8B, run 1B, adapt, manifests, export, output check, evals, ci, metrics")
        while LOCK.is_file() and B._pid_alive(int(c.read_json(LOCK).get("pid") or 0)):
            time.sleep(60)
        for cfg in CONFIGS:
            if status(cfg)["pending"]:
                if evals_only:
                    raise RuntimeError(f"{cfg} has pending pages; evals-only needs complete runs")
                sh(f"run-{cfg}", py + [me, "run", "--config", cfg, "--tag", "full"])
        for cfg in (() if evals_only else CONFIGS):
            sh(f"adapt-{cfg}", py + [me, "adapt", "--config", cfg])
            sh(f"manifest-{cfg}", py + [me, "manifest", "--config", cfg])
            sh(f"export-{cfg}", py + [me, "export", "--config", cfg])
        bad = []
        for cfg in CONFIGS:
            oc = cmd_outcheck(cfg)
            log(f"OUTPUT CHECK {cfg}: {oc['under_100_bytes_or_missing']} of {oc['pages']} predictions under 100 bytes or missing (limit {oc['limit']}; local empty {oc['local_empty_rate']})")
            if not oc["ok"]:
                bad.append(cfg)
        if bad and not evals_only:
            raise RuntimeError(f"output check failed for {bad}; pages in tmp/v1odb/lightonocr/pred/outcheck-<config>.json")
        if bad:
            log(f"OUTPUT CHECK over the limit for {bad}; evals run under owner decision (a) of 2026-11-18 (short pages reviewed as model answers; same check would also stop MiniCPM and GLM)")
        rofix = "nomi-omnidocbench-eval:7ddb8df4-rofix"
        if evals_only:
            # Owner 2026-11-18: evals not yet done run in parallel, with 3x match limits (quick 900 s, match 1260 s)
            todo = []
            for cfg in CONFIGS:
                for v, extra in (("official", ["--cdm"]), ("rofix", ["--no-cdm", "--image", rofix])):
                    sp = out / f"{cfg}-{v}" / "summary.json"
                    if sp.is_file() and c.read_json(sp).get("rc") == 0:
                        log(f"EVAL {cfg}-{v}: already done (rc 0, standard limits 300/420); kept")
                        continue
                    todo.append((f"eval-{cfg}-{v}", py + [str(ev / "run_eval.py"), "--name", f"{cfg}-{v}", "--pred", str(TMPO / "pred" / cfg),
                                                          "--out", str(out), *extra, "--quick-timeout", "900", "--match-timeout", "1260"]))
            log(f"EVALS PARALLEL START: {[n for n, _ in todo]} with quick 900 s, match 1260 s (owner 2026-11-18)")
            t0 = time.time()
            procs = [(n, subprocess.Popen(argv, stdout=open(TMPO / "logs" / f"chain-{n}.log", "ab"), stderr=subprocess.STDOUT, cwd=str(REPO)))
                     for n, argv in todo]
            fails = []
            for n, p in procs:
                rc = p.wait()
                log(f"CHAIN {n}: rc {rc}, {time.time() - t0:.0f} s (parallel)")
                if rc != 0:
                    fails.append(n)
            if fails:
                raise RuntimeError(f"evals failed: {fails}")
        for cfg in (() if evals_only else CONFIGS):
            sh(f"eval-{cfg}-official", py + [str(ev / "run_eval.py"), "--name", f"{cfg}-official", "--pred", str(TMPO / "pred" / cfg), "--out", str(out), "--cdm"])
            sh(f"eval-{cfg}-rofix", py + [str(ev / "run_eval.py"), "--name", f"{cfg}-rofix", "--pred", str(TMPO / "pred" / cfg), "--out", str(out), "--no-cdm", "--image", rofix])
        mc = REPO / "tmp" / "v1odb" / "minicpmocr" / "eval"
        gc = REPO / "tmp" / "v1odb" / "glmocr" / "eval"
        sh("ci", py + [str(ev / "odb_ci.py"),
                       "--run", f"lighton-0.8B={out / '0.8B-grounding-official'}", "--rofix", f"lighton-0.8B={out / '0.8B-grounding-rofix'}",
                       "--run", f"lighton-1B={out / '1B-grounding-official'}", "--rofix", f"lighton-1B={out / '1B-grounding-rofix'}",
                       "--run", f"minicpm-B={mc / 'B-official'}", "--rofix", f"minicpm-B={mc / 'B-rofix'}",
                       "--run", f"glm-B-noref={gc / 'B-noref-official'}", "--rofix", f"glm-B-noref={gc / 'B-noref-rofix'}",
                       "--pair", "lighton-0.8B,lighton-1B",
                       "--pair", "lighton-0.8B,minicpm-B", "--pair", "lighton-0.8B,glm-B-noref",
                       "--pair", "lighton-1B,minicpm-B", "--pair", "lighton-1B,glm-B-noref",
                       "--n", "10000", "--seed", "0", "--out", str(out / "ci")])
        sh("metrics", py + [str(ev / "odb_metrics.py"), "--runs", *[str(out / f"{cfg}-{v}") for cfg in CONFIGS for v in ("official", "rofix")],
                            "--published", "none", "--json", str(out / "metrics-all.json")])
        log("CHAIN COMPLETE: items 3-5 machine work done; next: timeout re-checks (OD7), gold isolation check, report")
        return 0
    except BaseException as e:
        log(f"CHAIN STOPPED: {type(e).__name__}: {e}")
        return 1
    finally:
        if chain_lock.is_file():
            chain_lock.unlink()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("command")
    ap.add_argument("--config", default="0.8B-grounding", choices=list(CONFIGS))
    ap.add_argument("--limit", type=int)
    ap.add_argument("--names")
    ap.add_argument("--tag", default="full")
    a, _ = ap.parse_known_args()
    if a.command == "engine-check":
        print(json.dumps(cmd_engine_check(), indent=1, default=str)[:6000])
    elif a.command == "local-check":
        print(json.dumps(cmd_local_check(), indent=1, default=str)[:8000])
    elif a.command == "code-equivalence":
        print(json.dumps(cmd_code_equivalence(), indent=1)[:3000])
    elif a.command == "timeouts":
        print(json.dumps(cmd_timeouts(run=True), indent=1, ensure_ascii=False)[:4000])
    elif a.command == "timeouts-list":
        print(json.dumps(cmd_timeouts(run=False), indent=1, ensure_ascii=False)[:4000])
    elif a.command == "gold-scan":
        r = cmd_gold_scan()
        print(json.dumps({k: (v if not isinstance(v, list) or len(v) < 30 else f"{len(v)} items") for k, v in r.items()}, indent=1, ensure_ascii=False))
    elif a.command == "stage":
        print(json.dumps(cmd_stage()))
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
                             stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env, creationflags=0x00000200 | 0x08000000, cwd=str(REPO))
        print(json.dumps({"pid": p.pid}))
    elif a.command == "wait":
        return cmd_wait()
    elif a.command == "adapt":
        print(json.dumps(cmd_adapt(a.config, a.limit, a.names)))
    elif a.command == "export":
        print(json.dumps(cmd_export(a.config, a.limit, a.names)))
    elif a.command == "outcheck":
        print(json.dumps({k: v for k, v in cmd_outcheck(a.config).items() if k != "pages_list"}))
    elif a.command == "manifest":
        print(json.dumps(cmd_manifest(a.config), indent=1))
    elif a.command == "status":
        print(json.dumps(status(a.config, select_names(a.limit, a.names))))
    else:
        raise SystemExit(f"unknown command {a.command}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
