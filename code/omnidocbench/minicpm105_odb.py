"""MiniCPM-OCR SDK 1.0.5 on OmniDocBench: batch driver and chain (step4/prompts/minicpmocr-105-rerun.md item 6).

Engine side: the frozen 1.0.4 ODB driver eval/code/omnidocbench/minicpmocr_odb.py, imported unchanged, with its
output paths rebound to the 1.0.5 run (paths105 binds the frozen step4 modules to the 1.0.5 image, template and
work folders). Image input (OD9): the 1.0.4 run's byte-identical copies tmp/v1odb/minicpmocr/pages/<sha256>/
page_0001.png and its stage-index.json, mounted and read only. Export: export_md.py, imported, with its trial folder
rebound. Census: mineru_odb.md_tables_to_html, imported. Evals: run_eval.py, odb_metrics.py and odb_ci.py as CLIs.

    py -3.13 -X utf8 -B eval/code/omnidocbench/minicpm105_odb.py <command> [--config A|B] [--names FILE]
commands: pilot-names run launch wait adapt manifest export outcheck census pilot-check chain launch-chain
          wait-chain timeouts timeouts-list gold-scan status
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
EV = REPO / "eval" / "code" / "omnidocbench"
sys.path.insert(0, str(REPO / "step4" / "code" / "minicpm105"))
sys.path.insert(0, str(EV))
import paths105 as P  # noqa: E402
from paths105 import C, O, S  # noqa: E402
import minicpmocr_odb as M  # noqa: E402  (its import rebinds C.PROGRESS and O.MON to the 1.0.4 run; undone below)
import export_md  # noqa: E402

TMPO = REPO / "tmp" / "v1odb" / "minicpmocr105"
TRIALO = REPO / "trials" / "v1-odb" / "minicpmocr105"
FROZEN_EVAL = REPO / "tmp" / "v1odb" / "minicpmocr" / "eval"
LOGS = TMPO / "logs"
CHAIN_LOCK = TMPO / "chain-lock.json"
LOCAL_LOCK = P.TMP / "lock.json"  # the local B supervisor (item 3)
STD_LIMITS = (300, 420)
LONG_LIMITS = (900, 1260)  # OD10: three times the standard limits
ROFIX = "nomi-omnidocbench-eval:7ddb8df4-rofix"
PUBLISHED_OVERALL = 96.44
NO_WINDOW = 0x08000000

# ---- rebind the frozen ODB driver to the 1.0.5 run (frozen staged pages and stage index stay, read only)
C.PROGRESS = P.C.DOCS / "progress.md"
O.MON = TMPO / "monitor.jsonl"
M.TMPO = TMPO
M.TRIALO = TRIALO
M.DOCO = P.C.DOCS
M.LOCK = TMPO / "lock.json"
M.LOCAL = TMPO / "local-check"
M.VENDOR = "openbmbofficial/minicpm-ocr@sha256:3cfeaf0d251ecb4e5615cf5ce97cb8c90583cfb70dc21d6978ca50a4bfc6fdd9"
M.IMAGE_ID = C.read_json(P.TEMPLATE)["base"]["image"]["built"]["image_id"]
M.odb_mounts = lambda: P.mounts(pages=M.PAGES)
assert M.PAGES == REPO / "tmp" / "v1odb" / "minicpmocr" / "pages" and M.STAGE_INDEX.parent == M.PAGES.parent
export_md.TRIALO = TRIALO


def log(msg: str) -> None:
    C.log_progress(msg)


def names_all() -> list:
    return sorted(C.read_json(M.STAGE_INDEX)["images"])


# ------------------------------------------------------------------ pilot (item 6)
def cmd_pilot_names() -> dict:
    idx = C.read_json(M.STAGE_INDEX)["images"]
    names = sorted(idx)[:30]
    largest = max(idx, key=lambda n: idx[n]["size"][0] * idx[n]["size"][1])
    if largest not in names:
        names.append(largest)
    TMPO.mkdir(parents=True, exist_ok=True)
    C.atomic_write_text(TMPO / "pilot-names.txt", "\n".join(names) + "\n")
    fm = sorted({idx[n]["format"] for n in names})
    return {"pages": len(names), "largest": largest, "largest_px": idx[largest]["size"], "formats": fm}


def export(config: str, out: Path, limit: int | None = None) -> dict:
    argv = ["export_md", "--config", config, "--out", str(out)] + (["--limit", str(limit)] if limit else [])
    old, sys.argv = sys.argv, argv
    try:
        export_md.main()
    finally:
        sys.argv = old
    return C.read_json(out.parent / f"export-{config}.json")


def export_names(config: str, names: list, out: Path) -> dict:
    """Pilot export: the same byte copy as export_md, for a name list (export_md takes only a prefix limit)."""
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    n = 0
    for name in names:
        src = TRIALO / config / "pages" / name / "raw" / "pages" / "page_0001.md"
        if src.is_file():
            data = src.read_bytes()
            data.decode("utf-8")
            C.atomic_write_bytes(out / (name[:-4] + ".md"), data)
            n += 1
    return {"written": n, "of": len(names)}


def fallbacks(run_dir: Path) -> dict:
    s = sorted((run_dir / "result").glob("*_run_summary.json"))
    if not s:
        return {"error": "no run summary"}
    fb = C.read_json(s[0]).get("stage_execution", {}).get("page_match", {}).get("fallbacks") or {}
    pages = sorted({n for x in fb.values() for n in (x.get("cases") or [])})
    return {"kinds": {k: len(x.get("cases") or []) for k, x in fb.items()}, "pages": pages, "count": len(pages)}


def cmd_pilot_check() -> dict:
    names = [l for l in (TMPO / "pilot-names.txt").read_bytes().decode().splitlines() if l]
    res = {"at": C.iso_now(), "pages": len(names), "configs": {}}
    for cfg in ("A", "B"):
        st = M.status(cfg, names)
        res["configs"][cfg] = {"status": st, "export": export_names(cfg, names, TMPO / "pred" / f"pilot31-{cfg}")}
    nm = "pilot31-A-official"
    shutil.rmtree(TMPO / "eval" / nm, ignore_errors=True)
    r = subprocess.run([sys.executable, "-X", "utf8", "-B", str(EV / "run_eval.py"), "--name", nm, "--pred", str(TMPO / "pred" / "pilot31-A"),
                        "--out", str(TMPO / "eval"), "--no-cdm"], capture_output=True, cwd=str(REPO), creationflags=NO_WINDOW)
    per = sorted((TMPO / "eval" / nm / "result").glob("*_quick_match_text_block_per_page_edit.json"))
    seen = set(C.read_json(per[0])) if per else set()
    res["eval"] = {"rc": r.returncode, "pilot_pages_in_per_page_text": sum(1 for n in names if n in seen),
                   "traceback": "Traceback" in (TMPO / "eval" / nm / "eval.log").read_text(encoding="utf-8", errors="replace") if (TMPO / "eval" / nm / "eval.log").is_file() else None}
    res["ok"] = (all(v["status"]["done"] == len(names) for v in res["configs"].values())
                 and all(v["export"]["written"] == len(names) for v in res["configs"].values()) and r.returncode == 0)
    C.atomic_write_json(TMPO / "pilot-check.json", res)
    return res


# ------------------------------------------------------------------ output check (S4), census (OD12)
def cmd_outcheck(config: str) -> dict:
    pred = TMPO / "pred" / config
    names = names_all()
    miss = [n for n in names if not (pred / (n[:-4] + ".md")).is_file()]
    zero = [n for n in names if (pred / (n[:-4] + ".md")).is_file() and (pred / (n[:-4] + ".md")).stat().st_size == 0]
    failed = [n for n in names if M.page_state(config, n) == "failed"]
    res = {"config": config, "pages": len(names), "missing": miss, "zero_byte": zero, "failed_pages": failed,
           "missing_or_0_byte": len(miss) + len(zero), "limit": 0.01 * len(names)}
    res["ok"] = res["missing_or_0_byte"] <= res["limit"]
    C.atomic_write_json(TMPO / "pred" / f"outcheck-{config}.json", res)
    return res


def cmd_census(config: str) -> dict:
    from mineru_odb import md_tables_to_html
    pred = TMPO / "pred" / config
    per = {}
    for f in sorted(pred.glob("*.md")):
        n = md_tables_to_html(f.read_bytes().decode("utf-8"))[1]
        if n:
            per[f.name] = n
    res = {"input": config, "pipe_tables": sum(per.values()), "pages_with_pipe_tables": len(per), "per_page": per,
           "rule": "md_tables_to_html(text)[1] from mineru_odb (imported)"}
    C.atomic_write_json(TMPO / "pred" / f"census-{config}.json", res)
    return res


# ------------------------------------------------------------------ evals (OD10, OD11), intervals (OD13)
def eval_argv(name: str, config: str, variant: str, limits: tuple) -> list:
    extra = ["--cdm"] if variant == "official" else ["--no-cdm", "--image", ROFIX]
    return [sys.executable, "-X", "utf8", "-B", str(EV / "run_eval.py"), "--name", name, "--pred", str(TMPO / "pred" / config),
            "--out", str(TMPO / "eval"), *extra, "--quick-timeout", str(limits[0]), "--match-timeout", str(limits[1])]


def eval_done(name: str) -> bool:
    sp = TMPO / "eval" / name / "summary.json"
    return sp.is_file() and (C.read_json(sp) or {}).get("rc") == 0


def run_parallel(jobs: list) -> None:
    t0 = time.time()
    LOGS.mkdir(parents=True, exist_ok=True)
    procs = []
    for name, argv in jobs:
        d = TMPO / "eval" / name
        if d.exists():
            shutil.move(str(d), str(TMPO / "eval" / f"_incomplete-{name}-{C.now().strftime('%H%M%S')}"))
        procs.append((name, subprocess.Popen(argv, stdout=open(LOGS / f"chain-eval-{name}.log", "ab"), stderr=subprocess.STDOUT,
                                             cwd=str(REPO), creationflags=NO_WINDOW)))
    fails = []
    for name, p in procs:
        rc = p.wait()
        fb = fallbacks(TMPO / "eval" / name)
        log(f"CHAIN eval-{name}: rc {rc}, {time.time() - t0:.0f} s ({'parallel' if len(jobs) > 1 else 'alone'}); fallbacks {fb.get('count')} {fb.get('pages')}")
        if rc != 0 or not eval_done(name):
            fails.append(name)
    if fails:
        raise RuntimeError(f"evals failed: {fails}")


def gate_eval() -> None:
    name = "A-official"
    if not eval_done(name) and not (TMPO / "eval" / f"_timeout-{name}").exists():
        log(f"EVALS START ['{name}'] (gate R1): standard limits {STD_LIMITS[0]}/{STD_LIMITS[1]} s, alone")
        run_parallel([(name, eval_argv(name, "A", "official", STD_LIMITS))])
    if not (TMPO / "eval" / f"_timeout-{name}").exists():
        fb = fallbacks(TMPO / "eval" / name)
        if fb.get("count"):
            shutil.move(str(TMPO / "eval" / name), str(TMPO / "eval" / f"_timeout-{name}"))
            log(f"OD10 {name}: {fb['count']} fallback pages {fb['pages']}; standard-limit folder kept as _timeout-{name} (gate value); re-run at 3x")
    if (TMPO / "eval" / f"_timeout-{name}").exists() and not eval_done(name):
        run_parallel([(name, eval_argv(name, "A", "official", LONG_LIMITS))])


def gate_value() -> dict:
    import odb_metrics
    d = TMPO / "eval" / "_timeout-A-official"
    d = d if d.exists() else TMPO / "eval" / "A-official"
    m = odb_metrics.one(d)
    return {"folder": d.name, "overall": m.get("overall")}


def ci_argv() -> list:
    out = TMPO / "eval"
    a = [sys.executable, "-X", "utf8", "-B", str(EV / "odb_ci.py")]
    for nm, d in (("m105-A", "A"), ("m105-B", "B")):
        a += ["--run", f"{nm}={out / (d + '-official')}", "--rofix", f"{nm}={out / (d + '-rofix')}"]
    for nm, d in (("m104-A", "A"), ("m104-B", "B")):
        o, r = FROZEN_EVAL / f"{d}-official", FROZEN_EVAL / f"{d}-rofix"
        if all((x / "summary.json").is_file() and (C.read_json(x / "summary.json") or {}).get("rc") == 0 for x in (o, r)):
            a += ["--run", f"{nm}={o}", "--rofix", f"{nm}={r}"]
        else:
            log(f"OD13 pair partner {nm} skipped: frozen eval folder not complete")
    return a + ["--pair", "m105-A,m104-A", "--pair", "m105-B,m104-B", "--pair", "m105-B,m105-A",
                "--n", "10000", "--seed", "0", "--out", str(out / "ci")]


def cmd_chain() -> int:
    """Item 6 after the local run: pilot (+check), A, B, adapt, manifests, exports, output check, census, evals, metrics,
    intervals, timeout re-checks, gold scan. A failing step runs again once by itself; a second failure stops the chain."""
    C.atomic_write_json(CHAIN_LOCK, {"pid": os.getpid(), "started_at": C.iso_now()})
    py = [sys.executable, "-X", "utf8", "-B"]
    me = str(Path(__file__).resolve())
    LOGS.mkdir(parents=True, exist_ok=True)
    out = TMPO / "eval"

    def sh(name, argv):
        for attempt in (1, 2):
            t0 = time.time()
            with open(LOGS / f"chain-{name}.log", "ab") as f:
                r = subprocess.run(argv, stdout=f, stderr=subprocess.STDOUT, cwd=str(REPO), creationflags=NO_WINDOW)
            log(f"CHAIN {name}: rc {r.returncode}, {time.time() - t0:.0f} s" + (" (retry)" if attempt == 2 else ""))
            if r.returncode == 0:
                return
            if attempt == 1:
                log(f"CHAIN {name}: failed once; running it again")
        raise RuntimeError(f"{name} rc {r.returncode} (twice)")

    try:
        log("CHAIN START: wait for the local run; pilot 31 (A, B, check); A; B; adapt; manifests; exports; output check; census; evals (OD10, OD11); metrics; ci (OD13); timeouts; gold scan")
        while LOCAL_LOCK.is_file() and O.pid_alive(int((C.read_json(LOCAL_LOCK) or {}).get("pid") or 0)):
            time.sleep(60)
        if not (TMPO / "pilot-check.json").is_file() or not C.read_json(TMPO / "pilot-check.json").get("ok"):
            log("CHAIN pilot: " + json.dumps(cmd_pilot_names()))
            for cfg in ("A", "B"):
                sh(f"pilot-{cfg}", py + [me, "run", "--config", cfg, "--names", str(TMPO / "pilot-names.txt"), "--tag", "pilot31"])
            pc = cmd_pilot_check()
            log(f"PILOT CHECK (item 6): ok {pc['ok']}; A {pc['configs']['A']['status']}; B {pc['configs']['B']['status']}; "
                f"pilot eval rc {pc['eval']['rc']}, {pc['eval']['pilot_pages_in_per_page_text']}/{pc['pages']} pages in per-page text, traceback {pc['eval']['traceback']}")
            if not pc["ok"]:
                raise RuntimeError("pilot check failed; see tmp/v1odb/minicpmocr105/pilot-check.json")
        for cfg in ("A", "B"):
            if M.status(cfg)["pending"]:
                sh(f"run-{cfg}", py + [me, "run", "--config", cfg, "--tag", "full"])
            st = M.status(cfg)
            if st["pending"]:
                raise RuntimeError(f"pending pages after run {cfg}: {st}")
        for cfg in ("A", "B"):
            sh(f"adapt-{cfg}", py + [me, "adapt", "--config", cfg])
            sh(f"manifest-{cfg}", py + [me, "manifest", "--config", cfg])
            ex = export(cfg, TMPO / "pred" / cfg)
            log(f"EXPORT {cfg}: written {ex['written']}, missing {len(ex['missing'])}, folder sha256 {ex['folder_sha256'][:12]}")
            oc = cmd_outcheck(cfg)
            log(f"OUTPUT CHECK (S4) {cfg}: missing or 0-byte {oc['missing_or_0_byte']} (limit {oc['limit']:.1f}); failed pages {len(oc['failed_pages'])}"
                + (f"; {oc['missing'] + oc['zero_byte']}" if oc["missing_or_0_byte"] else ""))
            if not oc["ok"]:
                raise RuntimeError(f"S4: more than 1% missing or 0-byte predictions in {cfg}; evals not run")
            cs = cmd_census(cfg)
            log(f"CENSUS (OD12) {cfg}: {cs['pipe_tables']} pipe tables on {cs['pages_with_pipe_tables']} pages" + ("; fixed method = official" if not cs["pipe_tables"] else ""))
            if cs["pipe_tables"]:
                raise RuntimeError(f"OD12: pipe tables in {cfg}; the -html export and loss check are an operator step")
        gate_eval()
        gv = gate_value()
        diff = None if gv["overall"] is None else round(gv["overall"] - PUBLISHED_OVERALL, 3)
        log(f"GATE (R1) A-official ({gv['folder']}): Overall {gv['overall']} vs published {PUBLISHED_OVERALL}, difference {diff}: "
            f"{'PASS' if diff is not None and abs(diff) <= 1.0 else 'FAIL'}")
        todo = [(n, eval_argv(n, c, v, LONG_LIMITS)) for n, c, v in (("B-official", "B", "official"), ("A-rofix", "A", "rofix")) if not eval_done(n)]
        if todo:
            log(f"EVALS START {[n for n, _ in todo]}: 3x limits {LONG_LIMITS[0]}/{LONG_LIMITS[1]} s, at most 2 at once")
            run_parallel(todo)
        if not eval_done("B-rofix"):
            run_parallel([("B-rofix", eval_argv("B-rofix", "B", "rofix", LONG_LIMITS))])
        runs = [str(out / n) for n in ("A-official", "A-rofix", "B-official", "B-rofix", "_timeout-A-official") if (out / n).exists()]
        sh("metrics", py + [str(EV / "odb_metrics.py"), "--runs", *runs, "--published", "minicpmocr", "--json", str(out / "metrics-all.json")])
        sh("ci", ci_argv())
        sh("timeouts", py + [me, "timeouts"])
        sh("gold-scan", py + [me, "gold-scan"])
        log("CHAIN COMPLETE: item 6 machine work done (pilot, A, B, exports, S4, census, evals, metrics, ci, timeouts, gold scan)")
        return 0
    except BaseException as e:  # noqa: BLE001
        log(f"CHAIN STOPPED: {type(e).__name__}: {e}")
        return 1
    finally:
        CHAIN_LOCK.unlink(missing_ok=True)


# ------------------------------------------------------------------ timeouts (OD10), gold scan (S3)
def _per_page(run_dir: Path, el: str) -> dict:
    f = sorted((run_dir / "result").glob(f"*_quick_match_{el}_per_page_edit.json"))
    return C.read_json(f[0]) if f else {}


def cmd_timeouts(run: bool) -> dict:
    out = TMPO / "eval"
    res = {"at": C.iso_now(), "evals": {}, "rechecks": []}
    pages = {}
    for name in ("A-official", "A-rofix", "B-official", "B-rofix"):
        first = out / f"_timeout-{name}"
        rec = {"reported": fallbacks(out / name), "standard_limit_gate_folder": fallbacks(first) if first.exists() else None}
        for p in (rec["reported"].get("pages") or []) + ((rec["standard_limit_gate_folder"] or {}).get("pages") or []):
            pages.setdefault(p, set()).add(name[0])
        res["evals"][name] = rec
    if run:
        for n, cfgs in sorted(pages.items()):  # one at a time, nothing else running (owner 18 Nov)
            for cfg in sorted(cfgs):
                st_ = Path(n).stem
                pred = TMPO / "pred" / f"timeout1-{cfg}-{st_}"
                shutil.rmtree(pred, ignore_errors=True)
                pred.mkdir(parents=True)
                shutil.copyfile(TMPO / "pred" / cfg / (st_ + ".md"), pred / (st_ + ".md"))
                nm = f"{cfg}-timeout1-{st_}"
                r = subprocess.run([sys.executable, "-X", "utf8", str(EV / "run_eval.py"), "--name", nm, "--pred", str(pred), "--out", str(out),
                                    "--no-cdm", "--quick-timeout", "18000", "--match-timeout", "19800"], capture_output=True, cwd=str(REPO), creationflags=NO_WINDOW)
                one = {"page": n, "config": cfg, "rc": r.returncode, "fallbacks": fallbacks(out / nm)}
                for el in ("text_block", "reading_order"):
                    one[el] = {"official": _per_page(out / f"{cfg}-official", el).get(n), "recheck": _per_page(out / nm, el).get(n)}
                res["rechecks"].append(one)
    C.atomic_write_json(out / "timeouts.json", res)
    return res


def cmd_gold_scan() -> dict:
    roots = [TRIALO, P.TMP / "run", LOGS]
    files = [P.TMP / "logs" / "serve.log", TMPO / "supervisor.log", TMPO / "pilot-names.txt"] + sorted(TMPO.glob("runs-*.jsonl"))
    hits, n = [], 0
    for p in [f for r in roots if r.is_dir() for f in r.rglob("*") if f.is_file()] + [f for f in files if f.is_file()]:
        if p.name.startswith("chain-eval") or p.name in ("chain-ci.log", "chain-metrics.log", "chain-timeouts.log"):
            continue  # eval-side logs read gold by design
        if p.suffix.lower() in (".png", ".jpg", ".jpeg"):
            continue
        n += 1
        t = p.read_bytes().decode("utf-8", "replace")
        if "aa1ee96d/gold" in t or "/gold/" in t or "\\gold\\" in t or "OmniDocBench.json" in t:
            hits.append(p.relative_to(REPO).as_posix())
    srcs = {}
    for r in C.read_json(M.STAGE_INDEX)["images"].values():
        k = r["source"].rsplit("/", 1)[0]
        srcs[k] = srcs.get(k, 0) + 1
    res = {"at": C.iso_now(), "files_scanned": n, "gold_path_hits": hits, "engine_input": "/pages/<sha256>/page_0001.png (byte copies)",
           "stage_sources": srcs}
    C.atomic_write_json(TMPO / "gold-scan.json", res)
    return res


def cmd_manifest(config: str) -> dict:
    r = M.cmd_manifest(config)
    mp = TRIALO / config / "manifest.json"
    man = C.read_json(mp)
    ec = C.read_json(P.TMP / "engine-check.json")
    man["image"] = {"built": ec["image"]["built_id"], "built_tag": P.IMAGE_TAG, "vendor_digest": M.VENDOR}
    man["weights"] = ec["weights"]
    man["service"] = "minicpmocr105"
    man["image_input"] = "OD9: the 1.0.4 run's byte-identical copies (tmp/v1odb/minicpmocr/pages, stage-index.json), mounted read only at /pages"
    man["code_sha256"]["eval/code/omnidocbench/minicpm105_odb.py"] = C.sha256_file(Path(__file__))
    C.atomic_write_json(mp, man)
    return r


def detached(argv: list, logname: str) -> int:
    TMPO.mkdir(parents=True, exist_ok=True)
    flags = 0x00000008 | 0x00000200 | NO_WINDOW
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8")
    p = subprocess.Popen([sys.executable, "-X", "utf8", "-B", str(Path(__file__).resolve()), *argv], stdout=open(TMPO / logname, "ab"),
                         stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env, creationflags=flags, cwd=str(REPO))
    print(json.dumps({"pid": p.pid}))
    return 0


def wait_lock(lock: Path) -> int:
    time.sleep(20)
    while lock.is_file() and O.pid_alive(int((C.read_json(lock) or {}).get("pid") or 0)):
        time.sleep(60)
    lines = C.PROGRESS.read_bytes().decode("utf-8").splitlines()
    print("\n".join(lines[-12:]))
    return 0 if lines and "CHAIN COMPLETE" in lines[-1] else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("command")
    ap.add_argument("--config", default="A")
    ap.add_argument("--names")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--tag", default="full")
    a = ap.parse_args()
    J = lambda x, n=6000: print(json.dumps(x, indent=1, default=str, ensure_ascii=False)[:n])  # noqa: E731
    c = a.command
    if c == "pilot-names":
        J(cmd_pilot_names())
    elif c == "run":
        return M.cmd_run(a.config, a.limit, a.names, a.tag)
    elif c == "adapt":
        J(M.cmd_adapt(a.config, a.limit, a.names))
    elif c == "manifest":
        J(cmd_manifest(a.config))
    elif c == "export":
        J({k: v for k, v in export(a.config, TMPO / "pred" / a.config).items() if k != "files"})
    elif c == "outcheck":
        J(cmd_outcheck(a.config))
    elif c == "census":
        J({k: v for k, v in cmd_census(a.config).items() if k != "per_page"})
    elif c == "pilot-check":
        J(cmd_pilot_check())
    elif c == "chain":
        return cmd_chain()
    elif c == "launch-chain":
        return detached(["chain"], "chain.log")
    elif c == "wait-chain":
        return wait_lock(CHAIN_LOCK)
    elif c == "timeouts":
        J(cmd_timeouts(run=True))
    elif c == "timeouts-list":
        J(cmd_timeouts(run=False))
    elif c == "gold-scan":
        J(cmd_gold_scan())
    elif c == "status":
        J({cfg: M.status(cfg) for cfg in ("A", "B")})
    else:
        raise SystemExit(f"unknown command {c}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
