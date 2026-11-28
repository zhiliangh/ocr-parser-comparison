"""GLM-OCR (frozen A01-A107 trial engine) on OmniDocBench: batch driver.

Prompt: eval/prompts/v1-odb-glmocr.md. Uses the frozen trial's scripts in step4/code/ unchanged (serve, worker,
child.write_page, adapt.adapt_page, batch.SpillGuard); nothing here changes a quality setting or a configuration hash.
Only module paths are redirected at run time: the page mount (C.PAGES), the progress log and the spill-event file.

Image input (prompt §2 "Images go in unchanged"): each ODB image is copied byte for byte to
tmp/v1odb/glmocr/pages/<sha256>/page_0001.png, and that folder is mounted as /pages in place of the trial's rendered
pages. The frozen worker reads /pages/<key>/page_NNNN.png and gives the SDK the file:// path. The SDK opens an image
file with PIL Image.open(path) (glmocr/dataloader/page_loader.py:270-275 at 0288f96b), which finds the format from the
content, not from the name; it applies no EXIF transpose. So a JPEG under a .png name decodes exactly as the original
file. The only source read is anchor/omnidocbench/aa1ee96d/inputs/images/.

    py -3.13 -X utf8 -B eval/code/omnidocbench/glmocr_odb.py <command> [--config A|B] [--limit N] [--names FILE]
commands: engine-check  local-check  stage  run  launch  wait  adapt  export  manifest  status
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
CODE4 = REPO / "step4" / "code"
sys.path.insert(0, str(CODE4))
import glmocr_common as C  # noqa: E402  (puts the trial's host venv first on sys.path)
import glmocr_serve as S  # noqa: E402
import glmocr_child as CH  # noqa: E402
import glmocr_adapt as AD  # noqa: E402
import glmocr_batch as B  # noqa: E402

INPUTS = REPO / "anchor" / "omnidocbench" / "aa1ee96d" / "inputs" / "images"
TMPO = REPO / "tmp" / "v1odb" / "glmocr"
PAGES = TMPO / "pages"
STAGE_INDEX = TMPO / "stage-index.json"
LOCAL = TMPO / "local-check"
TRIALO = REPO / "trials" / "v1-odb" / "glmocr"
DOCO = REPO / "doc" / "trials" / "v1-odb-glmocr"
LOCK = TMPO / "lock.json"
FROZEN = {"A": "07a38acc", "B": "13b5341a", "base": "a96184b9"}
FROZEN_IMAGE_ID = "sha256:07d738bade7a1fb1294d2bb60acfe5af8bdb0befe674deab2595ae843c3acb1f"
BASE = "vllm/vllm-openai:v0.19.0-ubuntu2404@sha256:69234fc31ff1d5e1687b2f06bba39e0f8c58dd4755f0508dbe0595cd3692b851"
TAR_SHA = "d5f8dda57e428e0c1d80e0b4dfad74d69f14b9543e4bef796af22308475fda3c"
VENDOR_SHA = "9e4f7c2c1a16aa7f495cadb4b1aa696be64f0b1e94ffac4fb3bc79e1bb6bf73c"
PROBE_PAGES = [("A08", 1), ("A55", 11), ("A61", 1), ("A107", 5)]
PAGE_TIMEOUT = 900
AGENT = "claude-code/claude-opus-5-5"

# Redirect the trial helpers' records away from the frozen trial's files.
C.PROGRESS = DOCO / "progress.md"
C.AGENT = AGENT
B.SPILL_EVENTS = TMPO / "spill-events.json"
CH.FAILS = TMPO / "local-check-failures.json"


def log(msg: str) -> None:
    C.log_progress(msg)


def code_hashes() -> dict:
    h = C.script_hashes()
    for p in (Path(__file__).resolve(), REPO / "eval" / "code" / "omnidocbench" / "glmocr_odb.Dockerfile"):
        h[p.relative_to(REPO).as_posix()] = C.sha256_file(p)
    return h


# ------------------------------------------------------------------ engine check (item 1)
def container_exec_freeze(tag: str) -> list:
    r = C.docker("run", "--rm", "--entrypoint", "python3", tag, "-m", "pip", "freeze", "--all", check=False)
    return sorted(x.strip() for x in r.stdout.decode().splitlines() if x.strip())


def cmd_engine_check() -> dict:
    tag = S.image_tag()
    out = {"at": C.iso_now(), "problems": []}
    iid = C.docker("image", "inspect", tag, "--format", "{{.Id}}", check=False).stdout.decode().strip()
    bid = C.docker("image", "inspect", BASE, "--format", "{{.Id}} {{json .RepoDigests}}", check=False).stdout.decode().strip()
    out["image"] = {"tag": tag, "rebuilt_id": iid, "frozen_id": FROZEN_IMAGE_ID, "base": BASE, "base_inspect": bid}
    if not iid:
        out["problems"].append("image missing")
    if "69234fc31ff1d5e1687b2f06bba39e0f8c58dd4755f0508dbe0595cd3692b851" not in bid:
        out["problems"].append("base digest not present")
    tar = C.TMP / "build" / "glmocr-src.tar"
    out["sdk"] = {"commit": C.SDK_COMMIT, "tar_sha256": C.sha256_file(tar), "expected": TAR_SHA}
    if out["sdk"]["tar_sha256"] != TAR_SHA:
        out["problems"].append("SDK tar differs")
    out["vendor_config_sha256"] = C.sha256_file(C.VENDOR_CONFIG)
    if out["vendor_config_sha256"] != VENDOR_SHA:
        out["problems"].append("vendor config differs")
    hashes = {k: CH.config_identity(k)[2] for k in ("A", "B")}
    hashes["base"] = CH.config_identity("A")[0]["base_config_hash"]
    out["config_hash"] = hashes
    for k, v in FROZEN.items():
        if hashes[k] != v:
            out["problems"].append(f"config hash {k} {hashes[k]} != {v}")
    # container packages against the frozen list
    frozen = sorted(x.strip() for x in (CODE4 / "glmocr_container_packages.txt").read_bytes().decode().splitlines() if x.strip())
    now = container_exec_freeze(tag) if iid else []
    out["container_packages"] = {"frozen": len(frozen), "rebuilt": len(now),
                                 "only_frozen": sorted(set(frozen) - set(now)), "only_rebuilt": sorted(set(now) - set(frozen))}
    if out["container_packages"]["only_frozen"] or out["container_packages"]["only_rebuilt"]:
        out["problems"].append("container packages differ")
    # weights
    inv = C.read_json(C.INVENTORY)
    bad, n = [], 0
    for d, m in inv["models"].items():
        for rel, f in m["files"].items():
            n += 1
            p = C.MODELS / d / rel
            if not p.is_file() or p.stat().st_size != f["bytes"] or C.sha256_file(p) != f["sha256"]:
                bad.append(f"{d}/{rel}")
    out["weights"] = {"files_checked": n, "mismatch": bad, "revisions": {d: m["revision"] for d, m in inv["models"].items()},
                      "inventory_sha256": C.sha256_file(C.INVENTORY)}
    if bad:
        out["problems"].append(f"{len(bad)} weight files differ")
    t = S.template()
    out["vllm_serve_args"] = t["base"]["vllm_serve_args"]
    out["memory"] = t["base"]["memory"]
    out["spill_limit_mib"] = t.get("spill_limit_mib")
    out["code_sha256"] = code_hashes()
    out["gpu_used_mib"] = C.gpu_mem_used_mib()
    C.write_json(TMPO / "engine-check.json", out)
    return out


# ------------------------------------------------------------------ local check (item 1): the trial's 4 probe pages
def frozen_run(aid: str, key: str) -> Path:
    runs = sorted((REPO / "trials" / "glmocr").glob(f"*-{aid}-{FROZEN[key]}-a01"))
    if len(runs) != 1:
        raise RuntimeError(f"frozen package for {aid} {key}: {runs}")
    return runs[0]


def render_probe_pages() -> dict:
    """The trial's render (glmocr_render._render_pages: pypdfium2 200 dpi PNG) of the 4 probe pages only."""
    import glmocr_render as R
    anchors = {a["id"]: a for a in C.load_anchors(verify=True)}
    res = {}
    for aid, n in PROBE_PAGES:
        a = anchors[aid]
        if a["check"] != "ok":
            raise RuntimeError(f"{aid}: {a['reason']}")
        pdf = R.ascii_copy(a)
        sha = a["source_sha256"]
        idx_p = C.PAGES / sha / "index.json"
        idx = C.read_json(idx_p) if idx_p.is_file() else {"source_sha256": sha, "anchor": aid, "pages": {},
                                                           "note": "v1-odb-glmocr local check: only the probe pages are rendered"}
        rec = R._render_pages((pdf, sha, [n]))[0]
        idx["pages"][str(n)] = rec
        C.write_json(idx_p, idx)
        fz = C.read_json(frozen_run(aid, "A") / "raw" / "pages" / f"page_{n:04d}.meta.json")
        res[f"{aid}-p{n}"] = {"render_sha256": rec.get("png_sha256"), "frozen_sha256": fz["image_sha256"],
                              "identical": rec.get("png_sha256") == fz["image_sha256"]}
    return res


def compare_frozen(aid: str, n: int, key: str) -> dict:
    chash = CH.config_identity(key)[2]
    a = frozen_run(aid, key) / "raw" / "pages"
    b = LOCAL / key / f"{aid}-{key}-{chash}" / "raw" / "pages"
    stem = f"page_{n:04d}"
    la, lb = C.read_json(a / f"{stem}.layout.json"), C.read_json(b / f"{stem}.layout.json")
    ra, rb = C.read_json(a / f"{stem}.regions.json")["regions"], C.read_json(b / f"{stem}.regions.json")["regions"]
    cont = lambda r: [(x.get("attempts") or [{}])[-1].get("content") for x in r]
    ca, cb = cont(ra), cont(rb)
    diffs = [i for i, (x, y) in enumerate(zip(ca, cb)) if x != y]
    return {"layout_same": B._layout_sig(la) == B._layout_sig(lb), "layout_regions": [len(la["regions"]), len(lb["regions"])],
            "regions": [len(ca), len(cb)], "regions_same": sum(1 for x, y in zip(ca, cb) if x == y), "diff_regions": diffs,
            "crops_same": [x.get("crop_sha256") for x in ra] == [x.get("crop_sha256") for x in rb],
            "page_json_same": (a / f"{stem}.json").read_bytes() == (b / f"{stem}.json").read_bytes(),
            "markdown_same": (a / f"{stem}.md").read_bytes() == (b / f"{stem}.md").read_bytes(),
            "image_same": C.read_json(a / f"{stem}.meta.json")["image_sha256"] == C.read_json(b / f"{stem}.meta.json")["image_sha256"]}


def cmd_local_check() -> dict:
    LOCAL.mkdir(parents=True, exist_ok=True)
    res = {"at": C.iso_now(), "render": render_probe_pages(), "pages": {}}
    S.stop(wait_baseline=False) if C.our_containers() else None
    base = C.gpu_mem_used_mib()
    res["gpu_baseline_mib"] = base
    guard = B.SpillGuard(B.spill_limit(), {"stage": "local-check"}).start()
    try:
        for key in ("A", "B"):
            st = S.start(key)
            if not st:
                raise RuntimeError("container start failed")
            res.setdefault("containers", []).append({k: st.get(k) for k in ("container", "load_wall_s", "load_peak_vram_mib", "load_peak_shared_mib", "baseline_vram_mib")} | {"load": (st.get("ready") or {}).get("load"), "versions": (st.get("ready") or {}).get("versions")})
            for aid, n in PROBE_PAGES:
                rc = CH.run_child(aid, key, [n], str(LOCAL / key))
                res["pages"][f"{aid}-p{n}-{key}"] = {"child_rc": rc, **compare_frozen(aid, n, key)}
            S.stop()
    finally:
        guard.stop()
        if C.our_containers():
            S.stop()
    res["peaks"] = {"vram_mib": guard.peak_vram, "shared_mib": guard.peak_shared, "spill_tripped": guard.tripped}
    C.write_json(LOCAL / "summary.json", res)
    return res


# ------------------------------------------------------------------ staging (item 2)
def cmd_stage() -> dict:
    from PIL import Image
    names = sorted(x.name for x in INPUTS.iterdir() if x.is_file())
    idx = C.read_json(STAGE_INDEX) if STAGE_INDEX.is_file() else {"images": {}}
    for name in names:
        rec = idx["images"].get(name)
        if rec:
            dst = PAGES / rec["sha256"] / "page_0001.png"
            if dst.is_file() and dst.stat().st_size == rec["bytes"]:
                continue
        src = INPUTS / name
        data = src.read_bytes()
        h = C.sha256_bytes(data)
        dst = PAGES / h / "page_0001.png"
        C.atomic_write_bytes(dst, data)
        if C.sha256_file(dst) != h:
            raise RuntimeError(f"copy hash mismatch {name}")
        with Image.open(src) as im:
            try:
                ori = im.getexif().get(0x0112)
            except Exception:
                ori = None
            fmt, size = im.format, list(im.size)
        idx["images"][name] = {"sha256": h, "bytes": len(data), "format": fmt, "size": size, "exif_orientation": ori,
                               "source": f"anchor/omnidocbench/aa1ee96d/inputs/images/{name}",
                               "staged": f"tmp/v1odb/glmocr/pages/{h}/page_0001.png"}
    shas = [r["sha256"] for r in idx["images"].values()]
    idx.update(created_at=C.iso_now(), count=len(idx["images"]), unique_sha256=len(set(shas)),
               rule="byte-identical copy; the SDK decodes by content (PIL Image.open(path), page_loader.py:270-275); no EXIF transpose in the SDK",
               exif_not_1=sorted(n for n, r in idx["images"].items() if r["exif_orientation"] not in (None, 1)),
               formats={f: sum(1 for r in idx["images"].values() if r["format"] == f) for f in {r["format"] for r in idx["images"].values()}})
    C.write_json(STAGE_INDEX, idx)
    return {k: idx[k] for k in ("count", "unique_sha256", "exif_not_1", "formats")}


# ------------------------------------------------------------------ run (items 2, 3, 4)
def page_dir(config: str, name: str) -> Path:
    return TRIALO / config / "pages" / name


def page_state(config: str, name: str) -> str:
    rp = page_dir(config, name) / "raw" / "pages"
    if (rp / "page_0001.meta.json").is_file():
        return "done"
    if (rp / "page_0001.failed.json").is_file():
        return "failed"
    return "pending"


def region_errors(regions) -> int:
    """Regions whose recognition was attempted and no attempt got HTTP 200, with at least one server error (5xx) or
    connection exception: the engine died during the page (fix 2, 17 Nov: the first form found was 'every attempt
    raised'; the crash page itself shows 500 'EngineCore encountered an issue' first). Regions without attempts (images,
    skipped by design) and regions rejected only with 4xx (a request the server refused, not a crash) do not count."""
    def bad(g):
        at = g.get("attempts") or []
        if not at or any(a.get("status") == 200 for a in at):
            return False
        return any(a.get("exception") or (a.get("status") or 0) >= 500 for a in at)
    return sum(1 for g in (regions or []) if bad(g))


def cmd_quarantine(config: str, tag: str = "full") -> dict:
    """Move pages that were written with failed region recognitions (engine down during the page) out of the run, so
    that `run` treats them as pending. Nothing is deleted."""
    qname = config if tag == "full" else f"{config}-{tag}"
    qroot = TMPO / "quarantine" / qname
    moved = []
    for pd in sorted((TRIALO / config / "pages").iterdir()):
        f = pd / "raw" / "pages" / "page_0001.regions.json"
        if (pd / "raw" / "pages" / "page_0001.failed.json").is_file():
            continue  # already failed after its retry; stays failed
        if f.is_file() and region_errors(C.read_json(f).get("regions")):
            dst = qroot / pd.name
            if dst.exists():
                raise RuntimeError(f"quarantine target exists: {dst}")
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(pd), str(dst))
            moved.append(pd.name)
    C.write_json(qroot.parent / f"quarantine-{qname}.json", {"config": config, "at": C.iso_now(), "count": len(moved), "pages": moved})
    log(f"QUARANTINE {config}: {len(moved)} pages with failed region recognitions moved to {qroot.relative_to(REPO).as_posix()}; they run again")
    return {"count": len(moved)}


def select_names(limit: int | None, names_file: str | None) -> list:
    idx = C.read_json(STAGE_INDEX)["images"]
    names = sorted(idx)
    if names_file:
        want = [l.strip() for l in Path(names_file).read_text(encoding="utf-8").splitlines() if l.strip()]
        names = [n for n in want if n in idx]
    if limit:
        names = names[:limit]
    return names


def take_lock(cmd: str) -> None:
    if LOCK.is_file():
        lk = C.read_json(LOCK)
        if C.process_alive(lk.get("pid")):
            raise RuntimeError(f"supervisor alive pid {lk['pid']}")
        log(f"stale lock pid {lk.get('pid')} removed")
        LOCK.unlink()
    C.write_json(LOCK, {"pid": os.getpid(), "command": cmd, "started_at": C.iso_now()})


def start_engine(config: str, segs: list) -> None:
    C.PAGES = PAGES  # the mount /pages = the ODB byte copies (glmocr_serve.start reads C.PAGES at call time)
    st = S.start(config)
    if not st:
        raise RuntimeError("container start failed; see tmp/glmocr/logs/serve.log")
    info = {k: st.get(k) for k in ("container", "launch", "started_at", "baseline_vram_mib", "baseline_shared_mib",
                                   "load_wall_s", "load_peak_vram_mib", "load_peak_shared_mib")}
    info["load"] = (st.get("ready") or {}).get("load")
    info["versions"] = (st.get("ready") or {}).get("versions")
    segs.append(info)
    log(f"container {st['container']} ({config}) ready in {st.get('load_wall_s')} s; load {json.dumps(info['load'])}; baseline {st.get('baseline_vram_mib')} MiB")


def post_page(sha: str, config: str):
    t0 = time.time()
    try:
        code, r = S.http_json_any("POST", "/page", {"sha256": sha, "page_index": 1, "config": config}, timeout=PAGE_TIMEOUT)
        if code == 200 and r.get("image_sha256") == sha:
            return r, None, time.time() - t0
        err = {"stage": "worker", "http": code, "error": r.get("error") if code != 200 else f"image sha mismatch {r.get('image_sha256')}",
               "traceback": (r.get("traceback") or "")[-4000:], "vllm_health": r.get("vllm_health")}
    except Exception as e:
        err = {"stage": "connection", "error": repr(e)}
    err.update(at=C.iso_now(), wall_s=round(time.time() - t0, 1))
    return None, err, time.time() - t0


def cmd_run(config: str, limit: int | None, names_file: str | None, tag: str) -> int:
    idx = C.read_json(STAGE_INDEX)["images"]
    names = select_names(limit, names_file)
    todo = [n for n in names if page_state(config, n) == "pending"]
    free_gb = shutil.disk_usage(REPO).free / 2**30
    if free_gb < 20:
        log(f"DISK LOW {free_gb:.1f} GB free; run {config} not started")
        return 2
    busy, used = C.gpu_busy_check()
    if busy:
        log(f"GPU BUSY {used} MiB; run {config} not started")
        return 2
    take_lock(f"run {config} {tag}")
    runs_log = TMPO / f"runs-{config}.jsonl"
    segs: list = []
    restarts = spills = 0
    no_progress = 0  # restarts since the last page that succeeded (trial rule: stop after more than 6)
    rc = 0
    peaks = {}
    log(f"RUN START {config} {tag}: {len(todo)} of {len(names)} pages pending; free {free_gb:.0f} GB")
    guard = None
    try:
        if todo:
            start_engine(config, segs)
        guard = B.SpillGuard(B.spill_limit(), {"config": config, "tag": tag}).start()
        for i, name in enumerate(todo):
            rec = idx[name]
            pd = page_dir(config, name)
            raw = pd / "raw"
            errs = []
            while True:
                r, err, wall = post_page(rec["sha256"], config)
                if err is None and region_errors(r.get("regions")):
                    # fix 16 Nov: the SDK answers 200 when the vLLM server died during the page (every region
                    # "connection refused"); such a page is an engine error, not output
                    n_bad = region_errors(r.get("regions"))
                    err = {"stage": "regions", "error": f"{n_bad} of {len(r.get('regions') or [])} region recognitions failed",
                           "first_exception": next((a.get("exception") for g in r["regions"] for a in (g.get("attempts") or [])
                                                    if a.get("exception")), None),
                           "vllm_health": S.health().get("vllm"), "at": C.iso_now(), "wall_s": round(wall, 1)}
                    r = None
                if err is None:
                    vram = C.gpu_mem_used_mib()
                    CH.write_page(raw, 1, r, {"client_wall_s": round(wall, 3), "vram_used_mib_after": vram,
                                              "container": S.read_state().get("container"), "image_name": name,
                                              "source": rec["source"], "staged": rec["staged"],
                                              "pdf_width_pt": rec["size"][0], "pdf_height_pt": rec["size"][1],
                                              "points_note": "an image has no PDF page: pdf_*_pt are set equal to pixels",
                                              "rotation": 0, "render_dpi": None, "prior_errors": errs})
                    no_progress = 0
                    break
                errs.append(err)
                tripped = guard.tripped
                if tripped:
                    spills += 1
                    guard.tripped = False
                    guard.over = 0
                broken = tripped or err.get("stage") == "regions" or not S.health().get("vllm")
                C.stage_log("odb-run", f"{config} {name} error: {json.dumps(err)[:1500]}")
                if len(errs) >= 2:
                    C.write_json(raw / "pages" / "page_0001.failed.json", {"physical_page": 1, "image_name": name, "errors": errs})
                    log(f"PAGE FAILED {config} {name}: {str(err.get('error'))[:200]}")
                    if broken:
                        S.stop()
                        restarts += 1
                        start_engine(config, segs)
                    break
                if broken:
                    restarts += 1
                    log(f"ENGINE BROKEN on {config} {name}: restart {restarts}")
                    S.stop()
                    no_progress += 1
                    if no_progress > 6:
                        raise RuntimeError("more than 6 restarts with no page done in between")
                    start_engine(config, segs)
            if (i + 1) % 50 == 0:
                with open(runs_log, "ab") as f:
                    f.write((json.dumps({"t": C.iso_now(), "done": i + 1, "of": len(todo), "peak_vram": guard.peak_vram,
                                         "peak_shared": guard.peak_shared}) + "\n").encode())
        peaks = {"vram_mib": guard.peak_vram, "shared_mib": guard.peak_shared}
    except BaseException as e:
        rc = 1
        log(f"RUN STOPPED {config} {tag}: {type(e).__name__}: {e}")
        raise
    finally:
        if guard is not None:
            guard.stop()
            peaks = peaks or {"vram_mib": guard.peak_vram, "shared_mib": guard.peak_shared}
        stop = S.stop() if C.our_containers() else {"after_vram_mib": C.gpu_mem_used_mib()}
        seg = {"tag": tag, "ended": C.iso_now(), "pages_attempted": len(todo), "restarts": restarts, "spill_events": spills,
               "peaks": peaks, "stop": {k: stop.get(k) for k in ("after_vram_mib", "baseline_vram_mib", "baseline_ok")},
               "containers": segs, "rc": rc}
        with open(runs_log, "ab") as f:
            f.write((json.dumps({"segment": seg}, default=str) + "\n").encode())
        if rc == 0:
            st = status(config, names)
            log(f"RUN COMPLETE {config} {tag}: {json.dumps(st)}; restarts {restarts}, spill events {spills}, peaks {json.dumps(peaks)}")
        if LOCK.is_file() and C.read_json(LOCK).get("pid") == os.getpid():
            LOCK.unlink()
    return rc


def cmd_launch(argv: list) -> int:
    """Start `run` detached (survives the agent session)."""
    TMPO.mkdir(parents=True, exist_ok=True)
    logf = open(TMPO / "supervisor.log", "ab")
    # CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW: a hidden console that the console tools it calls (nvidia-smi,
    # powershell, docker, tasklist) inherit. DETACHED_PROCESS is not used: with no console, each tool call opened
    # a new visible window (owner report 16 Nov).
    flags = 0x00000200 | 0x08000000
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8")
    p = subprocess.Popen([sys.executable, "-X", "utf8", "-B", str(Path(__file__).resolve()), "run", *argv],
                         stdout=logf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env, creationflags=flags, cwd=str(REPO))
    print(json.dumps({"pid": p.pid}))
    return 0


def cmd_wait() -> int:
    time.sleep(20)
    while LOCK.is_file() and C.process_alive(C.read_json(LOCK).get("pid")):
        time.sleep(60)
    lines = []
    for _ in range(24):  # the run logs RUN COMPLETE just before it removes the lock; allow for a late final line
        lines = C.PROGRESS.read_bytes().decode("utf-8").splitlines()
        if lines and ("RUN COMPLETE" in lines[-1] or "RUN STOPPED" in lines[-1]):
            break
        time.sleep(5)
    print("\n".join(lines[-6:]))
    return 0 if lines and "RUN COMPLETE" in lines[-1] else 1


# ------------------------------------------------------------------ status / adapt / export / manifest
def status(config: str, names: list | None = None) -> dict:
    names = names or sorted(C.read_json(STAGE_INDEX)["images"])
    st = {"done": 0, "failed": 0, "pending": 0}
    secs = []
    for n in names:
        s = page_state(config, n)
        st[s] += 1
        if s == "done":
            secs.append(C.read_json(page_dir(config, n) / "raw" / "pages" / "page_0001.meta.json")["timing"]["total_s"])
    st["pages"] = len(names)
    st["s_per_page"] = round(sum(secs) / len(secs), 3) if secs else None
    return st


def cmd_adapt(config: str, limit: int | None, names_file: str | None) -> dict:
    C.PAGES = PAGES  # adapt_page cuts crops from C.PAGES/<sha>/page_0001.png
    idx = C.read_json(STAGE_INDEX)["images"]
    n_ok = n_skip = 0
    flags: dict = {}
    cache: dict = {}
    for name in select_names(limit, names_file):
        if page_state(config, name) != "done":
            continue
        pd = page_dir(config, name)
        bp = pd / "blocks.json"
        if bp.is_file():
            n_skip += 1
            continue
        page, pm = AD.adapt_page(pd, 1, config, cache, {"sha": idx[name]["sha256"]})
        pm["submitted_artifact"]["path"] = idx[name]["staged"]
        pm["submitted_artifact"]["dpi"] = None
        pm["submitted_artifact"]["format"] = idx[name]["format"]
        pm["source"] = idx[name]["source"]
        pm["note"] = "no rendering: byte-identical copy of the ODB image; pdf_page_size_pt equals pixels"
        for f in page.get("flags") or []:
            flags[f] = flags.get(f, 0) + 1
        C.write_json(bp, {"adapter": AD.ADAPTER, "image": name, "page": page, "page_map": pm})
        n_ok += 1
    return {"adapted": n_ok, "already": n_skip, "flags_new": flags}


def noref_markdown(name: str, sdk_md: str, blocks: list):
    """B-noref (OD2): the frozen _glmocr_drop_containers on {markdown: SDK page Markdown, blocks: adapter blocks}.
    Returns (markdown or None when the page has no reference container segment, segments removed, error)."""
    sys.path.insert(0, str(REPO / "eval" / "code"))
    import info_loss_score as ILS
    refs = [b for b in blocks or [] if b["type"] in ILS.GLMOCR_CONTAINERS and (b.get("markdown") or "").strip("\n").strip()]
    if not refs:
        return None, 0, None
    try:
        return ILS._glmocr_drop_containers({"markdown": sdk_md, "blocks": blocks, "physical_page": name}), len(refs), None
    except RuntimeError as e:
        return None, 0, str(e)


def cmd_export(inp: str, limit: int | None) -> dict:
    """Predictions folder for one eval input (A or B-noref). Target name: image[:-4] + '.md' (input contract §3.2)."""
    config = {"A": "A", "B-noref": "B"}[inp]
    out = TMPO / "pred" / (f"pilot{limit}-{inp}" if limit else inp)
    out.mkdir(parents=True, exist_ok=True)
    names = sorted(p.name for p in INPUTS.iterdir() if p.is_file())
    if limit:
        names = names[:limit]
    want = {n[:-4] + ".md" for n in names}
    if len(want) != len(names):
        raise SystemExit("two images map to one prediction file name")
    stale = [p.name for p in out.iterdir() if p.name not in want]
    for s in stale:
        (out / s).unlink()
    rec = {"input": inp, "config": config, "pages": len(names), "written": 0, "missing": [], "removed_stale": stale,
           "changed": {}, "not_found": [], "files": {}}
    for n in names:
        src = page_dir(config, n) / "raw" / "pages" / "page_0001.md"
        dst = out / (n[:-4] + ".md")
        if not src.is_file():
            if dst.exists():
                dst.unlink()
            rec["missing"].append(n)
            continue
        data = src.read_bytes()
        data.decode("utf-8")
        if inp == "B-noref":
            bp = page_dir(config, n) / "blocks.json"
            blocks = C.read_json(bp)["page"]["blocks"]
            md, nseg, err = noref_markdown(n, data.decode("utf-8"), blocks)
            if err:
                rec["not_found"].append({"image": n, "error": err})
            elif md is not None:
                old = data.decode("utf-8")
                data = md.encode("utf-8")
                rec["changed"][n] = {"segments": nseg, "chars_before": len(old), "chars_after": len(md)}
        C.atomic_write_bytes(dst, data)
        rec["written"] += 1
        rec["files"][dst.name] = hashlib.sha256(data).hexdigest()
    rec["folder_sha256"] = hashlib.sha256(json.dumps(rec["files"], sort_keys=True).encode()).hexdigest()
    rec["code_sha256"] = C.sha256_file(Path(__file__).resolve())
    C.write_json(TMPO / "pred" / f"export-{out.name}.json", rec)
    return {k: rec[k] for k in ("input", "pages", "written", "folder_sha256")} | {
        "missing": len(rec["missing"]), "pages_changed": len(rec["changed"]),
        "segments_removed": sum(v["segments"] for v in rec["changed"].values()), "not_found": len(rec["not_found"]),
        "removed_stale": len(stale)}


def cmd_manifest(config: str) -> dict:
    idx = C.read_json(STAGE_INDEX)["images"]
    names = sorted(idx)
    st = status(config, names)
    tot = {"total": 0.0, "layout": 0.0, "recognition": 0.0}
    calls = ptok = ctok = 0
    flags: dict = {}
    failed = []
    for n in names:
        s = page_state(config, n)
        rp = page_dir(config, n) / "raw" / "pages"
        if s == "failed":
            failed.append({"image": n, "errors": [e.get("error") for e in C.read_json(rp / "page_0001.failed.json")["errors"]]})
        if s != "done":
            continue
        m = C.read_json(rp / "page_0001.meta.json")["timing"]
        tot["total"] += m.get("total_s") or 0
        tot["layout"] += m.get("layout_s") or 0
        tot["recognition"] += m.get("recognition_s") or 0
        for c in C.read_json(rp / "page_0001.regions.json")["regions"]:
            if not c.get("recognised"):
                continue
            calls += 1
            u = ((c.get("attempts") or [{}])[-1].get("usage")) or {}
            ptok += u.get("prompt_tokens") or 0
            ctok += u.get("completion_tokens") or 0
        bp = page_dir(config, n) / "blocks.json"
        if bp.is_file():
            for f in C.read_json(bp)["page"].get("flags") or []:
                flags[f] = flags.get(f, 0) + 1
    segs = []
    rl = TMPO / f"runs-{config}.jsonl"
    if rl.is_file():
        for line in rl.read_bytes().decode("utf-8").splitlines():
            if '"segment"' in line:
                segs.append(json.loads(line)["segment"])
    pk = lambda k: max([(s.get("peaks") or {}).get(k) or 0 for s in segs] or [0])
    ec = C.read_json(TMPO / "engine-check.json") if (TMPO / "engine-check.json").is_file() else {}
    t = S.template()
    d = max(st["done"], 1)
    man = {
        "service": "glmocr", "dataset": "OmniDocBench aa1ee96d (v1.6 content, 1651 pages)", "configuration": config,
        "config_hash": CH.config_identity(config)[2], "base_config_hash": CH.config_identity(config)[0]["base_config_hash"],
        "image": ec.get("image"), "sdk": ec.get("sdk"), "weights": ec.get("weights"),
        "memory": t["base"]["memory"], "vllm_serve_args": t["base"]["vllm_serve_args"], "spill_limit_mib": t.get("spill_limit_mib"),
        "image_input": "byte-identical copy of each ODB image, named page_0001.png, mounted at /pages (eval/code/omnidocbench/glmocr_odb.py docstring)",
        "counts": st, "failed_pages": failed, "flags": flags,
        "seconds_per_page": {k: round(v / d, 3) for k, v in tot.items()} | {"basis": "mean of the worker's timing.total_s (layout_s, recognition_s) over succeeded pages; same basis as the trial summary"},
        "usage": {"recognition_calls": calls, "prompt_tokens": ptok, "completion_tokens": ctok, "gpu_hours_conversion": round(tot["total"] / 3600, 2)},
        "memory_peaks": {"vram_mib": pk("vram_mib"), "shared_mib": pk("shared_mib")},
        "gpu_baselines_mib": [c.get("baseline_vram_mib") for s in segs for c in s.get("containers", [])],
        "restarts": sum(s.get("restarts", 0) for s in segs), "spill_events": sum(s.get("spill_events", 0) for s in segs),
        "segments": segs, "code_sha256": code_hashes(),
        "gold_isolation": "engine side receives only /pages/<sha256>/page_0001.png copies of inputs/images/ files (stage-index.json)",
        "created_at": C.iso_now(),
    }
    C.write_json(TRIALO / config / "manifest.json", man)
    return {k: man[k] for k in ("counts", "seconds_per_page", "usage", "memory_peaks", "restarts", "spill_events", "flags")} | {"failed": len(failed)}


def cmd_chain() -> int:
    """Overnight chain (owner 16 Nov: no wait for the operator): wait for the A run, then run B, adapt and write
    manifests, export A and B-noref, run the four evals (official with CDM, rofix without) one at a time, then
    odb_ci.py. Each step is logged; a step that fails stops the chain with RUN STOPPED. Order follows OD9 (no eval
    shares the CPU with the engine)."""
    chain_lock = TMPO / "chain-lock.json"
    C.write_json(chain_lock, {"pid": os.getpid(), "started_at": C.iso_now()})
    py = [sys.executable, "-X", "utf8", "-B"]
    ev = REPO / "eval" / "code" / "omnidocbench"
    out = TMPO / "eval"

    def sh(name, argv):
        t0 = time.time()
        with open(TMPO / "logs" / f"chain-{name}.log", "ab") as f:
            r = subprocess.run(argv, stdout=f, stderr=subprocess.STDOUT, cwd=str(REPO))
        log(f"CHAIN {name}: rc {r.returncode}, {time.time() - t0:.0f} s")
        if r.returncode != 0:
            raise RuntimeError(f"{name} rc {r.returncode}")

    try:
        log("CHAIN START: wait A, run B, adapt, manifests, export, evals, ci")
        while LOCK.is_file() and C.process_alive(C.read_json(LOCK).get("pid")):
            time.sleep(60)
        if status("A")["pending"]:
            sh("run-A-rest", py + [__file__, "run", "--config", "A", "--tag", "full-chain"])
        sh("run-B", py + [__file__, "run", "--config", "B", "--tag", "full"])
        for c in ("A", "B"):
            sh(f"adapt-{c}", py + [__file__, "adapt", "--config", c])
            sh(f"manifest-{c}", py + [__file__, "manifest", "--config", c])
        for i in ("A", "B-noref"):
            sh(f"export-{i}", py + [__file__, "export", "--input", i])
        rofix = "nomi-omnidocbench-eval:7ddb8df4-rofix"
        for i in ("A", "B-noref"):
            sh(f"eval-{i}-official", py + [str(ev / "run_eval.py"), "--name", f"{i}-official", "--pred", str(TMPO / "pred" / i), "--out", str(out), "--cdm"])
            sh(f"eval-{i}-rofix", py + [str(ev / "run_eval.py"), "--name", f"{i}-rofix", "--pred", str(TMPO / "pred" / i), "--out", str(out), "--no-cdm", "--image", rofix])
        mc = REPO / "tmp" / "v1odb" / "minicpmocr" / "eval"
        sh("ci", py + [str(ev / "odb_ci.py"),
                       "--run", f"glm-A={out / 'A-official'}", "--rofix", f"glm-A={out / 'A-rofix'}",
                       "--run", f"glm-B-noref={out / 'B-noref-official'}", "--rofix", f"glm-B-noref={out / 'B-noref-rofix'}",
                       "--run", f"minicpm-A={mc / 'A-official'}", "--rofix", f"minicpm-A={mc / 'A-rofix'}",
                       "--run", f"minicpm-B={mc / 'B-official'}", "--rofix", f"minicpm-B={mc / 'B-rofix'}",
                       "--pair", "glm-A,glm-B-noref", "--pair", "glm-A,minicpm-A", "--pair", "glm-B-noref,minicpm-B",
                       "--n", "10000", "--seed", "0", "--out", str(out / "ci")])
        sh("metrics", py + [str(ev / "odb_metrics.py"), "--runs", str(out / "A-official"), str(out / "A-rofix"),
                            str(out / "B-noref-official"), str(out / "B-noref-rofix"), "--published", "glmocr",
                            "--json", str(out / "metrics-all.json")])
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
    ap.add_argument("--config", default="A")
    ap.add_argument("--input", default="A")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--names")
    ap.add_argument("--tag", default="full")
    a, _ = ap.parse_known_args()
    if a.command == "engine-check":
        print(json.dumps(cmd_engine_check(), indent=1, default=str)[:4000])
    elif a.command == "local-check":
        print(json.dumps(cmd_local_check(), indent=1, default=str)[:6000])
    elif a.command == "stage":
        print(json.dumps(cmd_stage()))
    elif a.command == "run":
        return cmd_run(a.config, a.limit, a.names, a.tag)
    elif a.command == "launch":
        return cmd_launch(sys.argv[2:])
    elif a.command == "chain":
        return cmd_chain()
    elif a.command == "launch-chain":
        TMPO.mkdir(parents=True, exist_ok=True)
        logf = open(TMPO / "chain.log", "ab")
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8")
        p = subprocess.Popen([sys.executable, "-X", "utf8", "-B", str(Path(__file__).resolve()), "chain"], stdout=logf,
                             stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env, creationflags=0x00000200 | 0x08000000, cwd=str(REPO))
        print(json.dumps({"pid": p.pid}))
    elif a.command == "wait":
        return cmd_wait()
    elif a.command == "adapt":
        print(json.dumps(cmd_adapt(a.config, a.limit, a.names)))
    elif a.command == "export":
        print(json.dumps(cmd_export(a.input, a.limit)))
    elif a.command == "manifest":
        print(json.dumps(cmd_manifest(a.config), indent=1))
    elif a.command == "quarantine":
        print(json.dumps(cmd_quarantine(a.config, a.tag)))
    elif a.command == "status":
        print(json.dumps(status(a.config, select_names(a.limit, a.names))))
    else:
        raise SystemExit(f"unknown command {a.command}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
