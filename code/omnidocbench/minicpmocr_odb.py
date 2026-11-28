"""MiniCPM-OCR 1.0 (frozen A01-A107 trial engine) on OmniDocBench: batch driver.

Prompt: eval/prompts/v1-odb-minicpmocr.md. Uses the frozen trial's scripts in step4/code/ unchanged
(serve, worker, child.write_page, adapt.adapt_page); nothing here changes a quality setting or a
configuration hash.

Image input (prompt §2 "Images go in unchanged"): each ODB image is copied byte for byte to
tmp/v1odb/minicpmocr/pages/<sha256>/page_0001.png and that folder is mounted as /pages in place of
the trial's rendered pages. The frozen worker only reads /pages/<key>/page_NNNN.png. The SDK opens an
image file with PIL Image.open(path).convert("RGB") (pipeline/_inputs.py:270), which detects the format
from the content, not from the name, so a JPEG under a .png name decodes exactly as the SDK decodes the
original file. The SDK applies no EXIF transpose; all 1,651 ODB images have orientation 1 (checked by
`stage`). The only source read is anchor/omnidocbench/aa1ee96d/inputs/images/.

    py -3.13 -X utf8 eval/code/omnidocbench/minicpmocr_odb.py <command> [--config A|B] [--limit N]
commands: engine-check  local-check  stage  run  launch  wait  adapt  manifest  status
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
CODE4 = REPO / "step4" / "code"
sys.path.insert(0, str(REPO / "tmp" / "minicpmocr" / ".venv" / "Lib" / "site-packages"))  # the trial's host packages first
sys.path.insert(0, str(CODE4))
import requests  # noqa: E402

import minicpmocr_common as C  # noqa: E402
import minicpmocr_serve as S  # noqa: E402
import minicpmocr_ops as O  # noqa: E402
import minicpmocr_child as CH  # noqa: E402
import minicpmocr_adapt as AD  # noqa: E402

INPUTS = REPO / "anchor" / "omnidocbench" / "aa1ee96d" / "inputs" / "images"
TMPO = REPO / "tmp" / "v1odb" / "minicpmocr"
PAGES = TMPO / "pages"
STAGE_INDEX = TMPO / "stage-index.json"
LOCAL = TMPO / "local-check"
TRIALO = REPO / "trials" / "v1-odb" / "minicpmocr"
DOCO = REPO / "doc" / "trials" / "v1-odb-minicpmocr"
LOCK = TMPO / "lock.json"
FROZEN = {"A": "76139b88", "B": "cb59632b", "base": "f0b3683d"}
IMAGE_ID = "sha256:7b2d785c2fd94356aa96756966b57c67a2f20d712fdb45fc20652ae4bf824054"
VENDOR = "openbmbofficial/minicpm-ocr@sha256:7c397ed0301736f7c9c29a3f9ec5c698a36592c73b2cb1dfd78fe2ad5e7ab773"
LOCAL_PAGES = [("A08", 1), ("A13", 1), ("A01", 1), ("A61", 1), ("A62", 1), ("A19", 1), ("A55", 10), ("A20", 19), ("A10", 1), ("A73", 1)]
PAGE_TIMEOUT = 900
AGENT = "claude-code/claude-opus-5-5"

# Redirect the trial helpers' progress log and monitor file away from the frozen trial's records.
C.PROGRESS = DOCO / "progress.md"
C.AGENT = AGENT
O.MON = TMPO / "monitor.jsonl"


def log(msg: str) -> None:
    C.log_progress(msg)


def jdump(p: Path, obj) -> None:
    C.atomic_write_json(p, obj)


# ------------------------------------------------------------------ engine check (item 1)
def cmd_engine_check() -> dict:
    out = {"at": C.iso_now(), "problems": []}
    iid = C.docker("image", "inspect", "nomi-minicpmocr:1", "--format", "{{.Id}}", check=False).stdout.decode().strip()
    vd = C.docker("image", "inspect", VENDOR, "--format", "{{.Id}}", check=False).stdout.decode().strip()
    out["image"] = {"nomi-minicpmocr:1": iid, "expected": IMAGE_ID, "vendor_digest": VENDOR, "vendor_present": bool(vd)}
    if iid != IMAGE_ID:
        out["problems"].append("built image id differs")
    if not vd:
        out["problems"].append("vendor image missing")
    out["config_hash"] = {"A": O.chash("A"), "B": O.chash("B"), "base": O.request_for("A")["base_config_hash"]}
    for k, v in FROZEN.items():
        if out["config_hash"][k] != v:
            out["problems"].append(f"config hash {k} {out['config_hash'][k]} != {v}")
    t = O.template()
    b = t["base"]
    out["memory"] = b.get("memory")
    argv = b["vllm_serve"]["argv"]
    out["serve_has"] = {"gpu_memory_utilization_0.85": "0.85" in argv, "kv_cache_1610612736": "1610612736" in argv}
    if not all(out["serve_has"].values()):
        out["problems"].append("memory settings differ from the trial summary")
    inv = C.read_json(C.TMP / "models-inventory.json")
    bad, n = [], 0
    for repo, r in inv["repositories"].items():
        d = REPO / r["local_dir"]
        for rel, f in r["files"].items():
            n += 1
            p = d / rel
            if not p.is_file() or p.stat().st_size != f["bytes"] or C.sha256_file(p) != f["sha256"]:
                bad.append(f"{repo}/{rel}")
    out["weights"] = {"files_checked": n, "mismatch": bad, "revisions": {k: v["revision"] for k, v in inv["repositories"].items()},
                      "inventory_sha256": C.sha256_file(C.TMP / "models-inventory.json")}
    if bad:
        out["problems"].append(f"{len(bad)} weight files differ")
    out["gpu_baseline_mib"] = C.gpu_used_mib()
    out["container_running"] = C.container_running()
    out["code_sha256"] = C.code_hashes()
    jdump(TMPO / "engine-check.json", out)
    return out


# ------------------------------------------------------------------ worker requests
def post_page(key: str, config: str) -> tuple[dict | None, dict | None]:
    t0 = time.time()
    try:
        r = requests.post(f"http://127.0.0.1:{C.WORKER_PORT}/page", json={"sha256": key, "page": 1, "config": config},
                          timeout=PAGE_TIMEOUT)
        out = r.json()
        if out.get("ok"):
            return out, None
        err = {"error": out.get("error"), "traceback": out.get("traceback"), "vllm_up": out.get("vllm_up")}
    except Exception as e:
        err = {"error": f"{type(e).__name__}: {e}", "vllm_up": None}
    err.update(at=C.iso_now(), wall_sec=round(time.time() - t0, 1), health=S.health())
    return None, err


def healthy() -> bool:
    h = S.health()
    return bool(h.get("ready") and h.get("vllm"))


# ------------------------------------------------------------------ local check (item 1)
def cmd_local_check() -> dict:
    busy, used = C.busy_check()
    if busy:
        log(f"GPU BUSY {used} MiB; local-check not started")
        return {"busy": used}
    LOCAL.mkdir(parents=True, exist_ok=True)
    base = C.gpu_used_mib()
    info = S.start("A", probe_image=O.probe_image_path())
    info["baseline_mib"] = base
    res = {"at": C.iso_now(), "container": info, "pages": []}
    try:
        with O.Monitor(O.spill_limit()) as mon:
            for aid, pg in LOCAL_PAGES:
                rc = O.run_child(aid, "A", out=LOCAL / aid, pages=f"{pg}-{pg}")
                res["pages"].append({"anchor": aid, "page": pg, "child_rc": rc})
            res["peaks"] = {"vram_mib": mon.peak_vram, "shared_mib": mon.peak_shared, "vm_ram_mib": mon.peak_vm_ram}
    finally:
        res["stop"] = S.stop()
    for rec in res["pages"]:
        rec.update(compare_frozen(rec["anchor"], rec["page"]))
    res["identical_markdown"] = sum(1 for r in res["pages"] if r.get("markdown_identical"))
    jdump(LOCAL / "summary.json", res)
    return res


def compare_frozen(aid: str, pg: int) -> dict:
    stem = f"page_{pg:04d}"
    frozen = sorted((REPO / "trials" / "minicpmocr").glob(f"*-{aid}-{FROZEN['A']}-a01"))
    if not frozen:
        return {"error": "frozen package missing"}
    fp = frozen[0] / "raw" / "pages"
    lp = LOCAL / aid / "raw" / "pages"
    out = {"frozen_run": frozen[0].name}
    if not (lp / f"{stem}.md").is_file():
        return {**out, "error": "local output missing"}
    out["markdown_identical"] = (lp / f"{stem}.md").read_bytes() == (fp / f"{stem}.md").read_bytes()
    out["sdk_json_identical"] = (lp / f"{stem}.json").read_bytes() == (fp / f"{stem}.json").read_bytes()
    la, fa = C.read_json(lp / f"{stem}.layout.json"), C.read_json(fp / f"{stem}.layout.json")
    out["layout_identical"] = json.dumps(la.get("layout"), sort_keys=True) == json.dumps(fa.get("layout"), sort_keys=True)
    lc, fc = C.read_json(lp / f"{stem}.regions.json")["calls"], C.read_json(fp / f"{stem}.regions.json")["calls"]
    out["calls"] = [len(lc), len(fc)]
    fmap = {}
    for c in fc:
        fmap.setdefault(c["crop_pixels_sha256"], []).append(((c.get("result") or {}).get("text"), c.get("prompt")))
    diff = 0
    for c in lc:
        cand = fmap.get(c["crop_pixels_sha256"]) or []
        if ((c.get("result") or {}).get("text"), c.get("prompt")) not in cand:
            diff += 1
    out["raw_responses_differ"] = diff
    return out


# ------------------------------------------------------------------ staging
def exif_orientation(p: Path):
    from PIL import Image
    with Image.open(p) as im:
        try:
            return im.getexif().get(0x0112), im.format, list(im.size)
        except Exception:
            return None, im.format, list(im.size)


def cmd_stage() -> dict:
    names = sorted(x.name for x in INPUTS.iterdir() if x.is_file())
    idx = C.read_json(STAGE_INDEX) if STAGE_INDEX.is_file() else {"images": {}}
    for name in names:
        rec = idx["images"].get(name)
        dst = PAGES / (rec or {}).get("sha256", "-") / "page_0001.png"
        if rec and dst.is_file() and dst.stat().st_size == rec["bytes"]:
            continue
        src = INPUTS / name
        data = src.read_bytes()
        h = C.sha256_bytes(data)
        dst = PAGES / h / "page_0001.png"
        C.atomic_write_bytes(dst, data)
        if C.sha256_file(dst) != h:
            raise RuntimeError(f"copy hash mismatch {name}")
        ori, fmt, size = exif_orientation(src)
        idx["images"][name] = {"sha256": h, "bytes": len(data), "format": fmt, "size": size, "exif_orientation": ori,
                               "source": f"anchor/omnidocbench/aa1ee96d/inputs/images/{name}",
                               "staged": f"tmp/v1odb/minicpmocr/pages/{h}/page_0001.png"}
    shas = [r["sha256"] for r in idx["images"].values()]
    idx.update(created_at=C.iso_now(), count=len(idx["images"]), unique_sha256=len(set(shas)),
               rule="byte-identical copy; the SDK decodes by content (PIL Image.open(...).convert('RGB')); no EXIF transpose in the SDK",
               exif_not_1=sorted(n for n, r in idx["images"].items() if r["exif_orientation"] not in (None, 1)),
               formats={f: sum(1 for r in idx["images"].values() if r["format"] == f) for f in {r["format"] for r in idx["images"].values()}})
    jdump(STAGE_INDEX, idx)
    return {k: idx[k] for k in ("count", "unique_sha256", "exif_not_1", "formats")}


def odb_mounts() -> list:
    m = C.TMP / "models"
    return ["-v", f"{m / 'MiniCPM-OCR-1.0'}:/opt/models/ocr:ro",
            "-v", f"{m / 'MiniCPM-OCR-1.0-DSpark'}:/opt/models/dspark:ro",
            "-v", f"{PAGES}:/pages:ro",
            "-v", f"{S.WORK}:/work",
            "-v", f"{S.RUNCFG}:/code-run:ro"]


# ------------------------------------------------------------------ run (items 2, 3, 5)
def page_dir(config: str, name: str) -> Path:
    return TRIALO / config / "pages" / name


def page_state(config: str, name: str) -> str:
    rp = page_dir(config, name) / "raw" / "pages"
    if (rp / "page_0001.meta.json").is_file():
        return "done"
    e = rp / "page_0001.error.json"
    if e.is_file() and C.read_json(e).get("final"):
        return "failed"
    return "pending"


def prep_page(rec: dict) -> dict:
    w, h = rec["size"]
    # an image has no PDF page: "points" are set equal to pixels (recorded in the manifest)
    return {"page": 1, "sha256": rec["sha256"], "width_px": w, "height_px": h, "pdf_width_pt": w, "pdf_height_pt": h, "rotation": 0}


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
        if O.pid_alive(lk["pid"]):
            raise RuntimeError(f"supervisor alive pid {lk['pid']}")
        log(f"stale lock pid {lk['pid']} removed")
    jdump(LOCK, {"pid": os.getpid(), "command": cmd, "started_at": C.iso_now()})


def start_engine(config: str, probe: str, segs: list) -> None:
    S.mounts = odb_mounts
    base = C.gpu_used_mib()
    info = S.start(config, probe_image=probe)
    info.update(baseline_mib=base, at=C.iso_now())
    segs.append({"container": info})
    log(f"container started ({config}) ready {info['ready_sec']} s, vllm {info['load'].get('vllm_sec', 0):.0f} s, baseline {base} MiB, peak load {info['peak_load_mib']} MiB")


def cmd_run(config: str, limit: int | None, names_file: str | None, tag: str) -> int:
    idx = C.read_json(STAGE_INDEX)["images"]
    names = select_names(limit, names_file)
    todo = [n for n in names if page_state(config, n) == "pending"]
    free_gb = shutil.disk_usage(REPO).free / 2**30
    if free_gb < 20:
        log(f"DISK LOW {free_gb:.1f} GB free; run {config} not started")
        return 2
    busy, used = C.busy_check()
    if busy:
        log(f"GPU BUSY {used} MiB; run {config} not started")
        return 2
    take_lock(f"run {config} {tag}")
    runs_log = TMPO / f"runs-{config}.jsonl"
    segs: list = []
    log(f"RUN START {config} {tag}: {len(todo)} of {len(names)} pages pending; free {free_gb:.0f} GB")
    probe = f"/pages/{idx[names[0]]['sha256']}/page_0001.png"
    restarts = spills = 0
    rc = 0
    try:
        if todo:
            start_engine(config, probe, segs)
        with O.Monitor(O.spill_limit()) as mon:
            for i, name in enumerate(todo):
                rec = idx[name]
                pd = page_dir(config, name)
                rp = pd / "raw" / "pages"
                ep = rp / "page_0001.error.json"
                erec = C.read_json(ep) if ep.is_file() else {"final": False, "attempts": []}
                while True:
                    out, err = post_page(rec["sha256"], config)
                    if err is None:
                        CH.write_page(rp, 1, prep_page(rec), out, config)
                        break
                    erec["attempts"].append(err)
                    broken = not healthy()
                    if mon.spill is not None:
                        spills += 1
                        mon.spill = None
                        mon.over = 0
                        broken = True
                    if len(erec["attempts"]) >= 2:
                        erec["final"] = True
                    C.atomic_write_json(ep, erec)
                    if erec["final"]:
                        log(f"PAGE FAILED {config} {name}: {str(err.get('error'))[:200]}")
                        if broken:
                            S.stop()
                            restarts += 1
                            start_engine(config, probe, segs)
                        break
                    if broken:
                        restarts += 1
                        log(f"ENGINE BROKEN on {name}: restart {restarts}")
                        S.stop()
                        if restarts > 20:
                            raise RuntimeError("too many restarts")
                        start_engine(config, probe, segs)
                if (i + 1) % 50 == 0:
                    with open(runs_log, "ab") as f:
                        f.write((json.dumps({"t": C.iso_now(), "done": i + 1, "of": len(todo), "peak_vram": mon.peak_vram,
                                             "peak_shared": mon.peak_shared, "peak_vm_ram": mon.peak_vm_ram}) + "\n").encode())
            peaks = {"vram_mib": mon.peak_vram, "shared_mib": mon.peak_shared, "vm_ram_mib": mon.peak_vm_ram,
                     "shared_samples": len(mon.samples_shared)}
    except BaseException as e:
        rc = 1
        log(f"RUN STOPPED {config} {tag}: {type(e).__name__}: {e}")
        peaks = {}
        raise
    finally:
        stop = S.stop() if C.container_running() else {"gpu_used_mib_after": C.gpu_used_mib()}
        seg = {"tag": tag, "ended": C.iso_now(), "pages_attempted": len(todo), "restarts": restarts, "spill_events": spills,
               "peaks": peaks if rc == 0 else {}, "stop": stop, "containers": segs}
        with open(runs_log, "ab") as f:
            f.write((json.dumps({"segment": seg}, default=str) + "\n").encode())
        if LOCK.is_file() and C.read_json(LOCK).get("pid") == os.getpid():
            LOCK.unlink()
    st = status(config, names)
    log(f"RUN COMPLETE {config} {tag}: {json.dumps(st)}; restarts {restarts}, spill events {spills}, peaks {json.dumps(peaks)}")
    return 0


def cmd_launch(argv: list) -> int:
    """Start `run` detached (survives the agent session)."""
    TMPO.mkdir(parents=True, exist_ok=True)
    logf = open(TMPO / "supervisor.log", "ab")
    flags = 0x00000008 | 0x00000200 | C.CREATE_NO_WINDOW  # DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP | NO_WINDOW
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8")
    p = subprocess.Popen([sys.executable, "-X", "utf8", "-B", str(Path(__file__).resolve()), "run", *argv],
                         stdout=logf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env, creationflags=flags, cwd=str(REPO))
    print(json.dumps({"pid": p.pid}))
    return 0


def cmd_wait() -> int:
    time.sleep(20)
    while LOCK.is_file() and O.pid_alive(C.read_json(LOCK)["pid"]):
        time.sleep(60)
    # The run removes its lock before it logs RUN COMPLETE (status of all pages comes first): wait for the final line.
    for _ in range(24):
        lines = C.PROGRESS.read_bytes().decode("utf-8").splitlines()
        if lines and ("RUN COMPLETE" in lines[-1] or "RUN STOPPED" in lines[-1]):
            break
        time.sleep(5)
    print("\n".join(lines[-6:]))
    return 0 if lines and "RUN COMPLETE" in lines[-1] else 1


# ------------------------------------------------------------------ status / adapt / manifest
def status(config: str, names: list | None = None) -> dict:
    names = names or sorted(C.read_json(STAGE_INDEX)["images"])
    st = {"done": 0, "failed": 0, "pending": 0}
    secs = []
    for n in names:
        s = page_state(config, n)
        st[s] += 1
        if s == "done":
            secs.append(C.read_json(page_dir(config, n) / "raw" / "pages" / "page_0001.meta.json")["timing"]["total_sec"])
    st["pages"] = len(names)
    st["s_per_page"] = round(sum(secs) / len(secs), 3) if secs else None
    return st


def cmd_adapt(config: str, limit: int | None, names_file: str | None) -> dict:
    idx = C.read_json(STAGE_INDEX)["images"]
    n_ok = n_skip = 0
    flags: dict = {}
    for name in select_names(limit, names_file):
        pd = page_dir(config, name)
        rp = pd / "raw" / "pages"
        bp = pd / "blocks.json"
        if not rp.is_dir():
            continue
        if bp.is_file():
            n_skip += 1
            continue
        prov: list = []
        page, pm = AD.adapt_page(rp, 1, prep_page(idx[name]), pd / "assets", prov)
        pm["render"] = {"image_sha256": idx[name]["sha256"], "pixel_size": idx[name]["size"],
                        "submitted_artifact": idx[name]["staged"], "source": idx[name]["source"],
                        "note": "no rendering: byte-identical copy of the ODB image; pdf_points fields equal pixels"}
        for f in page.get("flags") or []:
            flags[f] = flags.get(f, 0) + 1
        jdump(bp, {"adapter": AD.ADAPTER, "image": name, "page": page, "page_map": pm, "provenance": prov})
        n_ok += 1
    return {"adapted": n_ok, "already": n_skip, "flags_new": flags}


def cmd_manifest(config: str) -> dict:
    idx = C.read_json(STAGE_INDEX)["images"]
    names = sorted(idx)
    st = status(config, names)
    tot = {"total": 0.0, "layout_stage": 0.0, "infer_stage": 0.0}
    calls = ptok = ctok = 0
    flags: dict = {}
    failed = []
    for n in names:
        s = page_state(config, n)
        rp = page_dir(config, n) / "raw" / "pages"
        if s == "failed":
            failed.append({"image": n, "errors": [a.get("error") for a in C.read_json(rp / "page_0001.error.json")["attempts"]]})
        if s != "done":
            continue
        m = C.read_json(rp / "page_0001.meta.json")["timing"]
        tot["total"] += m.get("total_sec") or 0
        tot["layout_stage"] += m.get("layout_stage_sec") or 0
        tot["infer_stage"] += m.get("infer_stage_sec") or 0
        for c in C.read_json(rp / "page_0001.regions.json")["calls"]:
            calls += 1
            u = ((c.get("result") or {}).get("request_metrics")) or {}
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
            if line.strip() and '"segment"' in line:
                segs.append(json.loads(line)["segment"])
    peaks = {"vram_mib": max([s["peaks"].get("vram_mib", 0) for s in segs if s.get("peaks")] or [0]),
             "shared_mib": max([s["peaks"].get("shared_mib", 0) for s in segs if s.get("peaks")] or [0]),
             "vm_ram_mib": max([s["peaks"].get("vm_ram_mib", 0) for s in segs if s.get("peaks")] or [0])}
    baselines = [c["container"].get("baseline_mib") for s in segs for c in s.get("containers", [])]
    ec = C.read_json(TMPO / "engine-check.json") if (TMPO / "engine-check.json").is_file() else {}
    d = max(st["done"], 1)
    man = {
        "service": "minicpmocr", "dataset": "OmniDocBench aa1ee96d (v1.6 content, 1651 pages)", "configuration": config,
        "config_hash": O.chash(config), "base_config_hash": O.request_for(config)["base_config_hash"],
        "image": {"built": ec.get("image", {}).get("nomi-minicpmocr:1"), "vendor_digest": VENDOR},
        "weights": ec.get("weights"), "memory": O.template()["base"].get("memory"),
        "serve_argv": O.template()["base"]["vllm_serve"]["argv"], "spill_limit_mib": O.spill_limit(),
        "image_input": "byte-identical copy of each ODB image, named page_0001.png, mounted at /pages (see eval/code/omnidocbench/minicpmocr_odb.py docstring)",
        "counts": st, "failed_pages": failed, "flags": flags,
        "seconds_per_page": {"total": round(tot["total"] / d, 3), "layout_stage_incl_upright": round(tot["layout_stage"] / d, 3),
                             "recognition_stage": round(tot["infer_stage"] / d, 3), "basis": "mean of the worker's total_sec over succeeded pages (same as the trial summary)"},
        "usage": {"recognition_calls": calls, "prompt_tokens": ptok, "completion_tokens": ctok, "gpu_hours_conversion": round(tot["total"] / 3600, 2)},
        "memory_peaks": peaks, "gpu_baselines_mib": baselines,
        "restarts": sum(s.get("restarts", 0) for s in segs), "spill_events": sum(s.get("spill_events", 0) for s in segs),
        "segments": segs, "code_sha256": {**C.code_hashes(), "eval/code/omnidocbench/minicpmocr_odb.py": C.sha256_file(Path(__file__))},
        "gold_isolation": "engine side receives only /pages/<sha256>/page_0001.png copies of inputs/images/ files (stage-index.json)",
        "created_at": C.iso_now(),
    }
    jdump(TRIALO / config / "manifest.json", man)
    return {k: man[k] for k in ("counts", "seconds_per_page", "memory_peaks", "restarts", "spill_events", "flags")}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("command")
    ap.add_argument("--config", default="A")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--names")
    ap.add_argument("--tag", default="full")
    a, rest = ap.parse_known_args()
    if a.command == "engine-check":
        print(json.dumps(cmd_engine_check(), indent=1, default=str)[:3000])
    elif a.command == "local-check":
        print(json.dumps(cmd_local_check(), indent=1, default=str)[:6000])
    elif a.command == "stage":
        print(json.dumps(cmd_stage()))
    elif a.command == "run":
        return cmd_run(a.config, a.limit, a.names, a.tag)
    elif a.command == "launch":
        return cmd_launch(sys.argv[2:])
    elif a.command == "wait":
        return cmd_wait()
    elif a.command == "adapt":
        print(json.dumps(cmd_adapt(a.config, a.limit, a.names)))
    elif a.command == "manifest":
        print(json.dumps(cmd_manifest(a.config), indent=1))
    elif a.command == "status":
        print(json.dumps(status(a.config, select_names(a.limit, a.names))))
    else:
        raise SystemExit(f"unknown command {a.command}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
