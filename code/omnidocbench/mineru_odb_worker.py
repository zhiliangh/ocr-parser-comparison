"""MinerU 4.1.7 on OmniDocBench: engine-side worker. Runs only in the trial venv (tmp/mineru/.venv, Python 3.14.10),
started by mineru_odb.py with the trial's environment (mineru_common.child_env: offline, telemetry off).

Modes:
  run <work.json>          one process per configuration: load the models once (mineru_child.load_models), then for
                           each pending image: seed 0 (mineru_child._seed_all), parse (mineru_child.make_parser(...).parse),
                           save (mineru_child.save_outputs). The same per-call capture and save code as the frozen
                           per-document child, imported, not copied. Exit 0 = all done; 3 = a page raised (the driver
                           restarts the process before its one retry); any other code = the process died.
  adapt <work.json>        the frozen adapter (mineru_adapt.adapt) and checks (mineru_adapt.run_checks) per finished page.
  local-check <out dir>    OD12: the trial's probe items with the frozen per-document child (mineru_batch._run_loose),
                           compared with the frozen packages in trials/mineru/ (mineru_batch._page_slices/_diff_fields).

The engine gets only byte copies of anchor/omnidocbench/aa1ee96d/inputs/images/ files (tmp/v1odb/mineru/pages/).
MinerU writes into an ASCII staging folder (tmp/v1odb/mineru/staging/<config>/<sha256>/); the finished folder is then
moved to trials/v1-odb/mineru/<config>/pages/<image name>/ (meta.json last marks it finished).
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import time
import traceback
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "step4" / "code"))
import mineru_common as C  # noqa: E402

C.PROGRESS = REPO / "doc" / "trials" / "v1-odb-mineru" / "progress.md"  # never the frozen trial's log
C.AGENT = "claude-code/claude-opus-5-5"


def _peak_ram() -> int | None:
    try:
        import psutil
        mi = psutil.Process().memory_info()
        return int(max(mi.rss, getattr(mi, "peak_wset", 0) or 0))
    except Exception:
        return None


def image_facts(src: Path) -> dict:
    """What MinerU 4.1.7 does with an image file (OD3), read from the installed code (see mineru_odb.py notes)."""
    from PIL import Image
    with Image.open(src) as im:
        return {"format": im.format, "mode": im.mode, "px": list(im.size), "exif_orientation": (im.getexif() or {}).get(0x0112)}


def worked_size(middle: dict) -> dict:
    """The page size MinerU records for the page it worked on (middle json extensions.docvortex_layout)."""
    ext = middle.get("extensions") or {}
    lay = (ext.get("docvortex_layout") or {}).get("pages") or []
    mi = ext.get("mineru") or {}
    p0 = (middle.get("pages") or [{}])[0]
    return {"layout_page": lay[0] if lay else None, "mineru_ext": {k: v for k, v in mi.items() if k != "telemetry"},
            "page_keys": sorted(p0.keys())}


def render_px(w_pt, h_pt) -> list | None:
    """Pixel size of the page image MinerU renders (docvortex native_contracts: 200 dpi, DEFAULT_RENDER_MAX_EDGE 3500)."""
    if not w_pt or not h_pt:
        return None
    from docvortex.document.pdf.native_contracts import DEFAULT_RENDER_SCALE, DEFAULT_RENDER_MAX_EDGE
    s = DEFAULT_RENDER_SCALE
    if max(w_pt, h_pt) * s > DEFAULT_RENDER_MAX_EDGE:
        s = DEFAULT_RENDER_MAX_EDGE / max(w_pt, h_pt)
    return [int(round(w_pt * s)), int(round(h_pt * s))]


def cmd_run(work_p: str) -> int:
    import mineru_child as CH
    w = C.read_json(Path(work_p))
    cfg = w["config"]
    idx = C.read_json(Path(w["stage_index"]))["images"]
    pages, final_root, staging = Path(w["pages"]), Path(w["trial_root"]), Path(w["staging"])
    err_p, cur_p = Path(w["errors"]), Path(w["current"])
    req = C.build_request(cfg)
    chash = C.config_sha256(req)[:8]
    proc = {"pid": os.getpid(), "started_at": C.iso_now(), "argv": sys.argv[1:], "config": cfg, "config_hash": chash}
    proc["seeds_at_load"] = CH._seed_all()
    import torch
    from loguru import logger
    CH.load_models(req, proc)  # model load once per process (the trial's child measured it the same way)
    print(json.dumps({"process": proc}), flush=True)
    for name in w["names"]:
        fin = final_root / name
        if (fin / "meta.json").is_file() or (fin / "failed.json").is_file():
            continue
        rec = idx[name]
        src = pages / rec["copy_name"]
        errs_all = C.read_json(err_p) if err_p.is_file() else {}
        prior = errs_all.get(name, [])
        C.write_json(cur_p, {"name": name, "attempt": len(prior) + 1, "pid": os.getpid(), "started_at": C.iso_now()})
        stage = staging / rec["source_sha256"]
        if stage.exists():
            shutil.rmtree(stage)
        raw = stage / "raw"
        (raw / "logs").mkdir(parents=True, exist_ok=True)
        meta = {"image_name": name, "source": rec["source"], "source_sha256": rec["source_sha256"], "config": cfg,
                "config_hash": chash, "config_sha256": C.config_sha256(req), "tier": req["tier"], "ocr_mode": req["ocr_mode"],
                "image_analysis": req["image_analysis"], "started_at": C.iso_now(), "process": proc,
                "attempt": len(prior) + 1, "prior_errors": prior}
        sink = logger.add(str(raw / "logs" / "mineru.log"), level="DEBUG", enqueue=False)
        try:
            meta["input_path"] = str(src)
            meta["input_sha256"] = C.sha256_file(src)
            if meta["input_sha256"] != rec["source_sha256"]:
                raise RuntimeError("input copy hash differs from the ODB image")
            meta["input_image"] = image_facts(src)
            meta["original_px"] = meta["input_image"]["px"]
            meta["seeds"] = CH._seed_all()
            captured: dict = {}
            parser = CH.make_parser(req, captured)
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            t1 = time.perf_counter()
            result = parser.parse(src, page_range="")
            meta["convert_s"] = round(time.perf_counter() - t1, 3)
            CH.save_outputs(result, raw, captured, src, meta)
            if torch.cuda.is_available():
                meta["torch_peak_vram_bytes"] = int(torch.cuda.max_memory_allocated())
                meta["torch_peak_reserved_bytes"] = int(torch.cuda.max_memory_reserved())
            middle = C.read_json(raw / "middle_json.json")
            ws = worked_size(middle)
            meta["worked"] = ws
            lp = ws["layout_page"] or {}
            meta["worked_px"] = render_px(lp.get("width_pt"), lp.get("height_pt"))
            meta["worked_px_rule"] = ("docvortex _page_to_image: scale 200/72, reduced so that the long edge is at most "
                                      "3500 px; page size from middle json extensions.docvortex_layout (from_image wrote the PDF at 200 dpi)")
            meta["parse_type"] = (ws["mineru_ext"] or {}).get("parse_mode")
            meta["status"] = "ok"
        except Exception as exc:
            logger.remove(sink)
            e = {"kind": "raised", "error": repr(exc)[:2000], "traceback": traceback.format_exc()[-6000:], "at": C.iso_now(),
                 "attempt": len(prior) + 1, "pid": os.getpid()}
            errs_all = C.read_json(err_p) if err_p.is_file() else {}
            errs_all.setdefault(name, []).append(e)
            C.write_json(err_p, errs_all)
            if len(errs_all[name]) >= 2:
                fin.mkdir(parents=True, exist_ok=True)
                C.write_json(fin / "failed.json", {"image_name": name, "status": "failed",
                                                   "reason": "the parse raised in two tries, each in a fresh process", "errors": errs_all[name]})
                C.log(f"PAGE FAILED {cfg} {name}: {repr(exc)[:200]}")
                continue
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(3)  # restart before the retry (prompt §6)
        logger.remove(sink)
        meta["peak_ram_bytes"] = _peak_ram()
        meta["finished_at"] = C.iso_now()
        C.write_json(stage / "meta.json", meta)
        fin.parent.mkdir(parents=True, exist_ok=True)
        if fin.exists():
            shutil.rmtree(fin)
        for k in range(10):  # 18 Nov: a transient Windows lock gave WinError 5 once (driver fault, not the engine)
            try:
                os.replace(stage, fin)
                break
            except PermissionError:
                if k == 9:
                    raise
                time.sleep(3)
        print(json.dumps({"done": name, "convert_s": meta["convert_s"]}, ensure_ascii=False), flush=True)
    if cur_p.is_file():
        cur_p.unlink()
    sys.stdout.flush()
    os._exit(0)  # hard exit: engine threads must not keep the process (and VRAM) alive (as the trial child)


def cmd_adapt(work_p: str) -> int:
    import mineru_adapt as AD
    w = C.read_json(Path(work_p))
    cfg = w["config"]
    idx = C.read_json(Path(w["stage_index"]))["images"]
    root = Path(w["trial_root"])
    n_new = n_have = 0
    for name in w["names"]:
        pd = root / name
        if not (pd / "meta.json").is_file():
            continue
        if (pd / "derived" / "v1").exists() and (pd / "checks" / "v1" / "results.json").is_file():
            n_have += 1
            continue
        if not (pd / "derived" / "v1").exists():
            AD.adapt(pd, physical_pages=[1], source_sha256=idx[name]["source_sha256"], run_id=None,
                     parse_type_ns=cfg in ("A", "C", "D"))
        meta = C.read_json(pd / "meta.json")
        chk = AD.run_checks(pd, expected_pages=[1], manifest=None, child_meta=meta, config=cfg, request=None)
        C.write_json(pd / "checks" / "v1" / "results.json", chk)
        n_new += 1
    print(json.dumps({"config": cfg, "adapted": n_new, "already": n_have}))
    return 0


def cmd_local_check(out_dir: str) -> int:
    """OD12 probe: A08 p1, A01 p1-2, A55 p10 in B, D and C, each item in a fresh process (frozen child)."""
    import mineru_batch as B
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    frozen = {"C": "69e790a9", "B": "c50b0326", "D": "cc53e939"}
    res = {"at": C.iso_now(), "items": B_items(), "pages": {}, "runs": {}}
    for cfg in ("B", "D", "C"):
        for aid, rng in B_items():
            r = B._run_loose(aid, cfg, rng, out)
            res["runs"][f"{cfg}:{aid}:{rng or 'all'}"] = {k: r.get(k) for k in ("ok", "pages", "flags", "error")} | {
                "meta": {k: (r.get("meta") or {}).get(k) for k in ("model_load_s", "convert_s", "peak_ram_bytes", "gpu", "config_sha256", "input_sha256")}}
            if not r["ok"]:
                res["pages"][f"{cfg}:{aid}"] = {"form": "run failed", "error": r.get("error")}
                continue
            fz = sorted((REPO / "trials" / "mineru").glob(f"*-{aid}-{frozen[cfg]}-a01"))
            if len(fz) != 1:
                raise RuntimeError(f"frozen package {aid} {cfg}: {fz}")
            pa = B._page_slices(fz[0])
            pb = B._page_slices(out / cfg / f"{aid}-{rng.replace('-', '_') if rng else 'all'}")
            for pg, hb in pb.items():
                ha = pa[pg]
                same = {k: ha[k] == hb[k] for k in ("middle", "content_list", "markdown")}
                ta = [b.get("type") for p in ha["_mp"] for b in p.get("blocks", [])]
                tb = [b.get("type") for p in hb["_mp"] for b in p.get("blocks", [])]
                entry = {"identical": all(same.values()), **same, "block_types_same": ta == tb,
                         "blocks": [len(ta), len(tb)]}
                if not same["middle"]:
                    entry["differing_fields"] = sorted(B._diff_fields(ha["_mp"], hb["_mp"]))[:40]
                res["pages"][f"{cfg}:{aid}:p{pg}"] = entry
            C.write_json(out / "summary.json", res)
    res["identical"] = sum(1 for v in res["pages"].values() if v.get("identical"))
    res["compared"] = len(res["pages"])
    C.write_json(out / "summary.json", res)
    print(json.dumps({k: res[k] for k in ("identical", "compared")}))
    return 0


def B_items():
    return [("A08", ""), ("A01", "1-2"), ("A55", "10-10")]


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "run":
        sys.exit(cmd_run(sys.argv[2]))
    if mode == "adapt":
        sys.exit(cmd_adapt(sys.argv[2]))
    if mode == "local-check":
        sys.exit(cmd_local_check(sys.argv[2]))
    raise SystemExit(f"unknown mode {mode}")
