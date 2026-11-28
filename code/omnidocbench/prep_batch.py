"""Run v1 step 0 (identify) and step 1 (prepare) on every OmniDocBench page image.

Each page runs in its own processes (MuPDF is not thread-safe):
    py -3.13 -X utf8 step1/code/identify/identify.py source <path>
    py -3.13 -X utf8 step2/code/prepare/prepare.py prepare <path> --out <store root>
`prepare.py prepare <path>` writes to tmp/v1prepare/adhoc-store unless --out is given, so the default store root
(trials/v1-packages) is passed explicitly. Step 0 and step 1 code are never edited or imported for writing.

Gold isolation: this wrapper only lists anchor/omnidocbench/<rev8>/inputs/images/ and never opens gold/.
Every argument list it runs is appended to tmp/v1omnidocbench/prep/argv.jsonl for check 6.

    py -3.13 -X utf8 eval/code/omnidocbench/prep_batch.py run --rev8 aa1ee96d [--pilot] [--jobs 4]
    py -3.13 -X utf8 eval/code/omnidocbench/prep_batch.py check --rev8 aa1ee96d
"""
import argparse, json, os, subprocess, sys, time, threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
PY = [sys.executable, "-X", "utf8"]
IDENTIFY = REPO / "step1" / "code" / "identify" / "identify.py"
PREPARE = REPO / "step2" / "code" / "prepare" / "prepare.py"
STORE = REPO / "trials" / "v1-packages"
WORK = REPO / "tmp" / "v1omnidocbench" / "prep"
EXPECTED_PREP = "c3749e50"

sys.path.insert(0, str(IDENTIFY.parent))
import identify as idm  # noqa: E402  (read-only use: file_sha256, config_hash, Store.lookup)

_lock = threading.Lock()


def base(rev8):
    return REPO / "anchor" / "omnidocbench" / rev8


def atomic_json(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + f".tmp-{os.getpid()}-{threading.get_ident()}")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")
    for _ in range(100):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(0.1)
    raise PermissionError(path)


def prep_hash():
    p = subprocess.run(PY + [str(PREPARE), "hash"], capture_output=True, text=True, encoding="utf-8", check=True)
    return json.loads(p.stdout)["prep_hash"]


def exif_orientation(path):
    from PIL import Image
    with Image.open(path) as im:
        return im.getexif().get(0x0112, 1)


def log_argv(cmd):
    WORK.mkdir(parents=True, exist_ok=True)
    with _lock, open(WORK / "argv.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps([str(c) for c in cmd], ensure_ascii=False) + "\n")


def run_one(path, h, chash, store):
    sha = idm.file_sha256(path)
    hit = store.lookup(sha, chash)
    if hit:
        return {"sha256": sha, "status": "hit", "version": hit["v"], "seconds": 0.0}
    rec = {"sha256": sha}
    t0 = time.perf_counter()
    for step, cmd in (("identify", PY + [str(IDENTIFY), "source", str(path)]),
                      ("prepare", PY + [str(PREPARE), "prepare", str(path), "--out", str(STORE)])):
        log_argv(cmd)
        p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if p.returncode != 0:
            rec.update({"status": "failed", "step": step, "command": [str(c) for c in cmd], "rc": p.returncode,
                        "error": p.stderr.strip()[-600:]})
            rec["seconds"] = round(time.perf_counter() - t0, 2)
            return rec
    rec["seconds"] = round(time.perf_counter() - t0, 2)
    v = store.lookup(sha, chash)
    if not v:
        rec.update({"status": "failed", "step": "lookup", "error": "no complete v1-dev-prep version after prepare"})
        return rec
    rec["version"] = v["v"]
    rec["status"] = "ok"
    return rec


def stage_manifest(sha, h):
    p = STORE / sha / "stages" / "prepare" / h / "manifest.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def cmd_run(a):
    h = prep_hash()
    if h != EXPECTED_PREP:
        sys.exit(f"STOP: prep hash {h} != {EXPECTED_PREP}")
    chash = idm.config_hash({"prepare": h})
    store = idm.Store(STORE)
    imgs_dir = base(a.rev8) / "inputs" / "images"
    names = sorted(os.listdir(imgs_dir))
    if a.pilot:
        rot = [n for n in names if exif_orientation(imgs_dir / n) != 1]
        names = sorted(set(names[:20]) | set(rot))
        print(f"pilot: {len(names)} pages ({len(rot)} with EXIF orientation != 1)", flush=True)
    if a.limit:
        names = names[: a.limit]
    sj = base(a.rev8) / "sources.json"
    sources = json.loads(sj.read_text(encoding="utf-8")) if sj.exists() else {}
    t0 = time.time()
    done = 0

    def one(n):
        return n, run_one(imgs_dir / n, h, chash, store)

    with ThreadPoolExecutor(max_workers=a.jobs) as ex:
        for n, rec in ex.map(one, names):
            m = stage_manifest(rec["sha256"], h)
            if m:
                rec["prep_status"] = m["status"]
                rec["prep_reason"] = m.get("reason")
            prev = sources.get(n, {})
            if rec["status"] == "hit":
                rec["seconds"] = prev.get("seconds", 0.0)
                rec["status"] = prev.get("status", "ok") if prev.get("status") != "failed" else "ok"
            elif rec["status"] != "failed":
                rec["status"] = "ok"
            rec["prep_hash"] = h
            rec["config_hash"] = chash
            with _lock:
                sources[n] = rec
                done += 1
                if done % 50 == 0 or done == len(names):
                    atomic_json(sj, sources)
                    print(f"{done}/{len(names)} {time.time() - t0:.0f}s", flush=True)
    atomic_json(sj, sources)
    fails = {n: r for n, r in sources.items() if r["status"] == "failed"}
    print(f"done {len(names)} pages in {time.time() - t0:.0f}s; failed {len(fails)}")


def cmd_check(a):
    """Checks 1-7 of prompt item 2 (check 5 determinism is run by `det`)."""
    from PIL import Image, ImageOps
    h = prep_hash()
    out = {"prep_hash": h, "prep_hash_ok": h == EXPECTED_PREP}
    b = base(a.rev8)
    imgs_dir = b / "inputs" / "images"
    names = sorted(os.listdir(imgs_dir))
    sources = json.loads((b / "sources.json").read_text(encoding="utf-8"))
    # 1 every page complete or rejected/partial with reason
    store = idm.Store(STORE)
    chash = idm.config_hash({"prepare": h})
    c1 = {"pages": len(names), "complete": 0, "rejected_or_partial": [], "missing": []}
    c4 = {"bad": [], "pages_checked": 0}
    c7 = {"exif_orientation": {}, "rotated_applied": 0, "dpi_unknown": 0, "dpi_recorded": {}, "sizes": {},
          "seconds": []}
    for n in names:
        r = sources.get(n)
        if not r or r["status"] == "failed":
            c1["missing"].append({"page": n, "rec": r})
            continue
        v = store.lookup(r["sha256"], chash)
        m = stage_manifest(r["sha256"], h)
        if not v or not m:
            c1["missing"].append({"page": n, "rec": r, "why": "no complete version"})
            continue
        if m["status"] == "ready":
            c1["complete"] += 1
        else:
            c1["rejected_or_partial"].append({"page": n, "status": m["status"], "reason": m.get("reason")})
        sdir = STORE / r["sha256"] / "stages" / "prepare" / h
        pages = json.loads((sdir / "pages.json").read_text(encoding="utf-8"))
        words = (sdir / "words.jsonl").read_text(encoding="utf-8").strip()
        nums = (sdir / "numbers.jsonl").read_text(encoding="utf-8").strip()
        imgs = json.loads((sdir / "images.json").read_text(encoding="utf-8"))
        with Image.open(imgs_dir / n) as im:
            o = im.getexif().get(0x0112, 1)
            up = ImageOps.exif_transpose(im).size
        c7["exif_orientation"][str(o)] = c7["exif_orientation"].get(str(o), 0) + 1
        if o != 1:
            c7["rotated_applied"] += 1
        probs = []
        if len(pages) != 1:
            probs.append(f"{len(pages)} pages")
        for pg in pages:
            if pg["trust"]["text_layer"] is not False:
                probs.append("text_layer not false")
            if (pg["width"], pg["height"]) != tuple(up):
                probs.append(f"size {pg['width']}x{pg['height']} != {up}")
            d = pg["dpi"]
            if d == "unknown":
                c7["dpi_unknown"] += 1
            else:
                c7["dpi_recorded"][str(d)] = c7["dpi_recorded"].get(str(d), 0) + 1
            mp = round(pg["width"] * pg["height"] / 1e6, 0)
            k = f"{int(mp)}-{int(mp) + 1} MP"
            c7["sizes"][k] = c7["sizes"].get(k, 0) + 1
        if words:
            probs.append("words present")
        if nums:
            probs.append("numbers present")
        c4["pages_checked"] += 1
        if probs:
            c4["bad"].append({"page": n, "problems": probs})
        if r.get("seconds"):
            c7["seconds"].append(r["seconds"])
    out["check1"] = c1
    out["check4"] = c4
    # 2 store verify + incidents
    v = subprocess.run(PY + [str(IDENTIFY), "verify"], capture_output=True, text=True, encoding="utf-8")
    inc = subprocess.run(PY + [str(IDENTIFY), "incidents"], capture_output=True, text=True, encoding="utf-8")
    out["check2"] = {"verify_rc": v.returncode, "verify_tail": v.stdout.strip()[-800:] + v.stderr.strip()[-400:],
                     "incidents_rc": inc.returncode, "incidents": inc.stdout.strip()[-800:]}
    # 6 gold isolation: argv only inputs/, and no store file names gold/
    gold_abs = str((b / "gold").resolve())
    bad_argv = []
    for line in (WORK / "argv.jsonl").read_text(encoding="utf-8").splitlines():
        cmd = json.loads(line)
        # cmd = python -X utf8 <script> <subcommand> <input path> [--out <store root>]
        p = Path(cmd[5])
        if "inputs" not in p.parts or "gold" in p.parts or p.parent != (b / "inputs" / "images"):
            bad_argv.append(cmd)
        if any("gold" in Path(x).parts for x in cmd):
            bad_argv.append(cmd)
    hits = []
    needles = [b"/gold/", b"\\gold\\", b"\\\\gold\\\\", gold_abs.encode(), gold_abs.replace("\\", "\\\\").encode(),
               b"OmniDocBench.json", b"with_mask.json"]
    shas = {r["sha256"] for r in sources.values() if r.get("sha256")}
    files = [STORE / "sources.jsonl", STORE / "store.log", STORE / "queue.jsonl"]
    for s in shas:
        files += [p for p in (STORE / s).rglob("*") if p.is_file()]
    for p in files:
        if p.exists():
            data = p.read_bytes()
            if any(nd in data for nd in needles):
                hits.append(str(p))
    out["check6"] = {"argv_lines": sum(1 for _ in open(WORK / "argv.jsonl", encoding="utf-8")),
                     "argv_bad": bad_argv[:10], "files_scanned": len(files), "files_naming_gold": hits[:20]}
    s = sorted(c7["seconds"])
    c7["seconds_summary"] = {"n": len(s), "median": s[len(s) // 2] if s else None,
                             "mean": round(sum(s) / len(s), 3) if s else None, "max": s[-1] if s else None}
    del c7["seconds"]
    out["check7"] = c7
    WORK.mkdir(parents=True, exist_ok=True)
    atomic_json(WORK / f"checks-{h}.json", out)
    print(json.dumps({k: (v if k != "check1" else {kk: (vv if not isinstance(vv, list) else len(vv))
                                                     for kk, vv in v.items()}) for k, v in out.items()},
                     indent=1, ensure_ascii=False)[:6000])


def cmd_det(a):
    """Check 5: n pages prepared twice, separate processes, fresh temp store roots; compare stage files."""
    import shutil
    h = prep_hash()
    imgs_dir = base(a.rev8) / "inputs" / "images"
    names = sorted(os.listdir(imgs_dir))
    step = max(1, len(names) // a.n)
    pick = names[::step][: a.n]
    root = WORK / "det"
    if root.exists():
        shutil.rmtree(root)
    res = []
    for n in pick:
        roots = []
        for k in (1, 2):
            r = root / f"{k}"
            cmd = PY + [str(PREPARE), "prepare", str(imgs_dir / n), "--out", str(r)]
            log_argv(cmd)
            subprocess.run(cmd, check=True, capture_output=True)
            roots.append(r)
        sha = idm.file_sha256(imgs_dir / n)
        d1, d2 = (r / sha / "stages" / "prepare" / h for r in roots)
        diff = []
        for f in sorted(p.name for p in d1.iterdir()):
            if f == "timing.json":
                continue
            x, y = (d1 / f).read_bytes(), (d2 / f).read_bytes()
            if f == "stage.json":
                x, y = (json.loads(z) for z in (x, y))
                for z in (x, y):  # same rule as step2/code/prepare/checks.py:228-233
                    z.pop("created", None); z.pop("seconds", None)
                    z["files"] = [e for e in z.get("files", []) if e["path"] != "timing.json"]
            if x != y:
                diff.append(f)
        res.append({"page": n, "files": len(list(d1.iterdir())), "differ": diff})
    out = {"prep_hash": h, "pages": res, "pass": all(not r["differ"] for r in res)}
    atomic_json(WORK / f"det-{h}.json", out)
    print(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run"); r.add_argument("--rev8", required=True); r.add_argument("--pilot", action="store_true")
    r.add_argument("--jobs", type=int, default=4); r.add_argument("--limit", type=int, default=0)
    c = sp.add_parser("check"); c.add_argument("--rev8", required=True)
    d = sp.add_parser("det"); d.add_argument("--rev8", required=True); d.add_argument("--n", type=int, default=5)
    a = ap.parse_args()
    {"run": cmd_run, "check": cmd_check, "det": cmd_det}[a.cmd](a)


if __name__ == "__main__":
    main()
