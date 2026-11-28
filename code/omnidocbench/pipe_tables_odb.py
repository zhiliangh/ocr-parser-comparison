"""v1 W2 pipe-table check and re-eval (prompt eval/prompts/v1-odb-pipe-tables.md).

Items: census (P1), effect (P2), convert (P3), evals + timeouts + metrics (P4, P5), ci (P6).
No engine runs. Source prediction folders are read only. The converter is imported from mineru_odb (not copied).
Run: py -3.13 -X utf8 -B eval/code/omnidocbench/pipe_tables_odb.py <command>
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import re
import shutil
import subprocess
import sys
import time
import zoneinfo
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
EV = REPO / "eval" / "code" / "omnidocbench"
sys.path.insert(0, str(EV))
from mineru_odb import md_tables_to_html, _MD_SEP, _md_cells  # noqa: E402  (imported, not copied: prompt §2)

V1 = REPO / "tmp" / "v1odb"
OUT = V1 / "pipe-tables"
DOCO = REPO / "doc" / "trials" / "v1-odb-pipe-tables"
PROGRESS = DOCO / "progress.md"
AGENT = "claude-code/claude-opus-5-5"
ROFIX = "nomi-omnidocbench-eval:7ddb8df4-rofix"
LIMITS = (900, 1260)  # OD4
RECHECK = (18000, 19800)  # OD5

# OD1: §3.1 inputs (converted if affected) and the MinerU control (census and effect only).
SCOPE = {"minicpmocr": ["A", "B"], "glmocr": ["A", "B-noref"], "lightonocr": ["0.8B-grounding", "1B-grounding"]}
CONTROL = {"mineru": ["B", "D", "C", "B-vendor"]}
DENOM = {"text_block": 1557, "display_formula": 313, "table": 458, "reading_order": 1638}

LOOSE = re.compile(r'\|\s*.*?\s*\|\n', re.DOTALL)  # extract.py:94-96 (the eval's own trigger), information only
TAGS = re.compile(r"</?(table|tr|td)>")
STRIP = re.compile(r"[|\-:\s]")
SYD = zoneinfo.ZoneInfo("Australia/Sydney")


def now() -> str:
    return datetime.datetime.now(SYD).strftime("%Y-%m-%d %H:%M %z")


def log(msg: str) -> None:
    DOCO.mkdir(parents=True, exist_ok=True)
    if not PROGRESS.is_file():
        PROGRESS.write_text("# Progress: v1 W2 pipe-table check and re-eval\n\nPrompt: `eval/prompts/v1-odb-pipe-tables.md`. "
                            "One line per finished item (Australia/Sydney time).\n\n", encoding="utf-8")
    with open(PROGRESS, "a", encoding="utf-8") as f:
        f.write(f"- {now()} [{AGENT}] {msg}\n")
    print(msg, flush=True)


def rj(p: Path):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def wj(p: Path, obj) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(p)


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def all_inputs():
    for eng, ins in {**SCOPE, **CONTROL}.items():
        for i in ins:
            yield eng, i


def pred_dir(eng: str, inp: str) -> Path:
    return V1 / eng / "pred" / inp


def eval_dir(eng: str, name: str) -> Path:
    return V1 / eng / "eval" / name


def result_file(run: Path, kind: str) -> Path:
    f = sorted((run / "result").glob(f"*_quick_match_{kind}.json"))
    if not f:
        raise FileNotFoundError(f"{run}: no *_quick_match_{kind}.json")
    return f[0]


# ------------------------------------------------------------------ 1. census
def cmd_census() -> dict:
    res = {"at": now(), "rule": "md_tables_to_html(text)[1] (mineru_odb); HTML: count of '<table' (case-insensitive); "
                                "loose: the eval's md_table_reg on raw text + '\\n' >= 2 matches (raw text, before the eval's "
                                "formula extraction: information only)", "inputs": {}}
    for eng, inp in all_inputs():
        d = pred_dir(eng, inp)
        files = sorted(d.glob("*.md"))
        pages = {}
        tot = {"files": len(files), "pipe_tables": 0, "html_tables": 0, "pages_pipe": 0, "pages_html": 0,
               "pages_loose_trigger": 0, "pages_loose_trigger_no_pipe_table": 0}
        for f in files:
            t = f.read_text(encoding="utf-8")
            p = md_tables_to_html(t)[1]
            h = len(re.findall(r"<table", t, re.I))
            loose = len(LOOSE.findall(t + "\n")) >= 2
            if p or h or loose:
                pages[f.name] = {"pipe": p, "html": h, "loose_trigger": loose}
            tot["pipe_tables"] += p
            tot["html_tables"] += h
            tot["pages_pipe"] += p > 0
            tot["pages_html"] += h > 0
            tot["pages_loose_trigger"] += loose
            tot["pages_loose_trigger_no_pipe_table"] += loose and p == 0
        res["inputs"][f"{eng}/{inp}"] = {"totals": tot, "affected_OD2": tot["pipe_tables"] > 0,
                                         "converted_here": eng in SCOPE and tot["pipe_tables"] > 0, "pages": pages}
    wj(OUT / "census.json", res)
    parts = [f"{k} pipe {v['totals']['pipe_tables']}/{v['totals']['pages_pipe']}p html {v['totals']['html_tables']}/"
             f"{v['totals']['pages_html']}p loose-no-pipe {v['totals']['pages_loose_trigger_no_pipe_table']}p"
             for k, v in res["inputs"].items()]
    log(f"item 1 census DONE (P1): files {[v['totals']['files'] for v in res['inputs'].values()]}; " + "; ".join(parts)
        + f"; census.json {sha((OUT / 'census.json').read_bytes())[:8]}")
    return res


# ------------------------------------------------------------------ 2. effect
def table_edit(rows, strip_span: bool = False) -> tuple[float, dict]:
    from rapidfuzz.distance import Levenshtein
    per = {}
    for r in rows:
        g, p = r["norm_gt"], r["norm_pred"]
        if strip_span:
            p = p.replace(' colspan="1"', "").replace(' rowspan="1"', "")
        n = Levenshtein.distance(g, p)
        u = max(len(g), len(p))
        a = per.setdefault(r["image_name"], [0, 0])
        a[0] += n
        a[1] += u
    pp = {k: (v[0] / v[1] if v[1] else 0.0) for k, v in per.items()}
    return (sum(pp.values()) / len(pp) if pp else 0.0), pp


def cmd_effect() -> dict:
    from rapidfuzz.distance import Levenshtein
    census = rj(OUT / "census.json")
    res = {"at": now(), "inputs": {}}
    for eng, inp in all_inputs():
        run = eval_dir(eng, f"{inp}-official")
        rows = rj(result_file(run, "table_result"))
        metric = rj(result_file(run, "metric_result"))["table"]["page"]["Edit_dist"]["ALL"]
        bad = [i for i, r in enumerate(rows)
               if Levenshtein.distance(r["norm_gt"], r["norm_pred"]) != int(r["Edit_num"])
               or max(len(r["norm_gt"]), len(r["norm_pred"])) != int(r["upper_len"])]
        mean, pp = table_edit(rows)
        mean_ns, pp_ns = table_edit(rows, True)
        reproduced = not bad and round(mean, 4) == round(metric, 4)
        span = sum(1 for r in rows if 'colspan="1"' in r["norm_pred"] or 'rowspan="1"' in r["norm_pred"])
        matched_pred = {r["image_name"] for r in rows if r["norm_pred"].strip() and "<td" in r["norm_pred"]}
        pipe_pages = {k[:-3] for k, v in census["inputs"][f"{eng}/{inp}"]["pages"].items() if v["pipe"]}
        img_stem = {Path(r["image_name"]).stem: r["image_name"] for r in rows}
        unmatched = sorted(s for s in pipe_pages if s in img_stem and img_stem[s] not in matched_pred)
        pipe_not_gold_table = sorted(s for s in pipe_pages if s not in img_stem)
        delta = sorted(((pp[k] - pp_ns[k], k) for k in pp), reverse=True)[:10]
        res["inputs"][f"{eng}/{inp}"] = {
            "eval_dir": str(run.relative_to(REPO)), "samples": len(rows), "sample_mismatches": len(bad),
            "table_edit_eval": metric, "table_edit_recomputed": mean, "reproduced_P2": reproduced,
            "matched_with_span1": span, "table_edit_without_span1": mean_ns if reproduced else None,
            "pages_pipe_unmatched_as_table": unmatched, "pages_pipe_no_gold_table": len(pipe_not_gold_table),
            "top10_span1_effect": [[k, round(d, 4)] for d, k in delta if d > 0]}
    wj(OUT / "effect.json", res)
    def part(k, v):
        ns = v["table_edit_without_span1"]
        return (f"{k} {'OK' if v['reproduced_P2'] else 'BLOCKED'} edit {v['table_edit_eval']:.4f}"
                f"{'' if ns is None else f' -> {ns:.4f}'} span1 {v['matched_with_span1']} "
                f"unmatched-pipe-pages {len(v['pages_pipe_unmatched_as_table'])}")
    parts = [part(k, v) for k, v in res["inputs"].items()]
    log(f"item 2 effect DONE (P2): " + "; ".join(parts) + f"; effect.json {sha((OUT / 'effect.json').read_bytes())[:8]}")
    return res


# ------------------------------------------------------------------ 3. convert
def pipe_tables(text: str) -> list:
    """The tables md_tables_to_html converts, as rows of cells (same detection; for the ragged-row check)."""
    lines, i, out = text.split("\n"), 0, []
    while i < len(lines):
        if i + 1 < len(lines) and lines[i].lstrip().startswith("|") and _MD_SEP.match(lines[i + 1].strip()):
            rows, j = [_md_cells(lines[i])], i + 2
            while j < len(lines) and lines[j].lstrip().startswith("|"):
                rows.append(_md_cells(lines[j]))
                j += 1
            out.append(rows)
            i = j
            continue
        i += 1
    return out


def flat(text: str, src: bool) -> str:
    if src:
        text = text.replace("\\|", "|")
    return STRIP.sub("", TAGS.sub("", text))


def cmd_convert() -> dict:
    census = rj(OUT / "census.json")
    du = shutil.disk_usage(V1)
    if du.free < 20e9:
        log(f"item 3 STOP: disk free {du.free / 1e9:.1f} GB < 20 GB")
        raise SystemExit(1)
    done = []
    for eng, ins in SCOPE.items():
        for inp in ins:
            if not census["inputs"][f"{eng}/{inp}"]["affected_OD2"]:
                log(f"item 3 {eng}/{inp}: 0 pipe tables, not affected (OD2): fixed method = official value, no convert, no eval")
                continue
            src, dst = pred_dir(eng, inp), pred_dir(eng, f"{inp}-html")
            if dst.exists():
                shutil.rmtree(dst)
            dst.mkdir(parents=True)
            rec = {"engine": eng, "input": inp, "source": str(src.relative_to(REPO)), "dest": str(dst.relative_to(REPO)),
                   "files_source": 0, "files_written": 0, "tables_converted": 0, "mismatch_pages": [], "ragged_rows": 0,
                   "ragged_pages": [], "pipe_tables_left": 0, "files": {}}
            for f in sorted(src.glob("*.md")):
                rec["files_source"] += 1
                t = f.read_text(encoding="utf-8")
                o, n = md_tables_to_html(t)
                rag = sum(1 for tb in pipe_tables(t) for r in tb[1:] if len(r) != len(tb[0]))
                if rag:
                    rec["ragged_rows"] += rag
                    rec["ragged_pages"].append(f.name)
                if flat(t, n > 0) != flat(o, False):
                    rec["mismatch_pages"].append(f.name)
                rec["pipe_tables_left"] += md_tables_to_html(o)[1]
                rec["tables_converted"] += n
                b = o.encode("utf-8")
                (dst / f.name).write_bytes(b)
                rec["files_written"] += 1
                rec["files"][f.name] = sha(b)
            names_ok = sorted(p.name for p in src.iterdir()) == sorted(p.name for p in dst.iterdir())
            rec["same_names"] = names_ok
            rec["folder_sha256"] = sha(json.dumps(rec["files"], sort_keys=True).encode())
            rec["ok_P3"] = (not rec["mismatch_pages"] and rec["ragged_rows"] == 0 and rec["pipe_tables_left"] == 0
                            and names_ok and rec["files_written"] == rec["files_source"] == 1651)
            wj(OUT / f"convert-{eng}-{inp}.json", rec)
            log(f"item 3 convert {eng}/{inp}: {'OK' if rec['ok_P3'] else 'LOSS CHECK FAIL (not evaluated)'}; files "
                f"{rec['files_written']}/{rec['files_source']}, tables {rec['tables_converted']}, mismatches "
                f"{len(rec['mismatch_pages'])}, ragged rows {rec['ragged_rows']} ({len(rec['ragged_pages'])} pages), "
                f"left {rec['pipe_tables_left']}, folder {rec['folder_sha256'][:8]}")
            if rec["ok_P3"]:
                done.append(f"{eng}/{inp}")
    log(f"item 3 convert DONE (P3): to evaluate {done}")
    return {"to_eval": done}


def converted() -> list:
    out = []
    for eng, ins in SCOPE.items():
        for inp in ins:
            c = OUT / f"convert-{eng}-{inp}.json"
            if c.is_file() and rj(c)["ok_P3"]:
                out.append((eng, inp))
    return out


# ------------------------------------------------------------------ 4. evals
def fallbacks(run: Path) -> dict:
    s = sorted((run / "result").glob("*_run_summary.json"))
    if not s:
        return {"error": "no run summary"}
    fb = rj(s[0]).get("stage_execution", {}).get("page_match", {}).get("fallbacks") or {}
    pages = sorted({n for x in fb.values() for n in (x.get("cases") or [])})
    return {"kinds": {k: len(x.get("cases") or []) for k, x in fb.items()}, "pages": pages, "count": len(pages)}


def eval_ok(run: Path) -> bool:
    sp = run / "summary.json"
    return sp.is_file() and rj(sp).get("rc") == 0


def eval_argv(eng: str, inp: str, variant: str) -> list:
    extra = ["--cdm"] if variant == "official" else ["--no-cdm", "--image", ROFIX]
    return [sys.executable, "-X", "utf8", "-B", str(EV / "run_eval.py"), "--name", f"{inp}-html-{variant}",
            "--pred", str(pred_dir(eng, f"{inp}-html")), "--out", str(V1 / eng / "eval"), *extra,
            "--quick-timeout", str(LIMITS[0]), "--match-timeout", str(LIMITS[1])]


def machine_free() -> tuple[bool, str]:
    mp = (REPO / "doc" / "trials" / "v1-odb-mineru" / "progress.md").read_text(encoding="utf-8")
    chain = any("CHAIN COMPLETE" in l and l.startswith("- 2026-11-") and l[2:12] >= "2026-11-19" for l in mp.splitlines())
    r = subprocess.run(["docker", "ps", "--format", "{{.Image}}"], capture_output=True, text=True)
    busy = [x for x in r.stdout.split() if "nomi-omnidocbench-eval" in x]
    return chain and not busy and r.returncode == 0, f"mineru CHAIN COMPLETE {chain}; eval containers {len(busy)}; docker rc {r.returncode}"


def cmd_evals() -> None:
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    waited = False
    while True:
        ok, why = machine_free()
        if ok:
            break
        if not waited:
            log(f"item 4 WAIT for a free machine: {why}")
            waited = True
        time.sleep(120)
    log(f"item 4 machine free: {why}")
    for eng, inp in converted():
        jobs = []
        for v in ("official", "rofix"):
            run = eval_dir(eng, f"{inp}-html-{v}")
            if eval_ok(run):
                continue
            if run.exists():
                shutil.move(str(run), str(run.parent / f"_incomplete-{run.name}-{datetime.datetime.now(SYD):%H%M%S}"))
            jobs.append((v, run))
        if not jobs:
            continue
        log(f"item 4 EVAL START {eng}/{inp}-html {[v for v, _ in jobs]} (3x limits {LIMITS[0]}/{LIMITS[1]} s, parallel)")
        t0 = time.time()
        procs = [(v, run, subprocess.Popen(eval_argv(eng, inp, v), cwd=str(REPO), stderr=subprocess.STDOUT,
                                           stdout=open(OUT / "logs" / f"eval-{eng}-{inp}-html-{v}.log", "ab"),
                                           creationflags=0x08000000)) for v, run in jobs]
        for v, run, p in procs:
            rc = p.wait()
            fb = fallbacks(run)
            log(f"item 4 eval {eng}/{inp}-html-{v}: rc {rc}, ok {eval_ok(run)}, {time.time() - t0:.0f} s; fallbacks "
                f"{fb.get('count')} {fb.get('pages')}" + ("" if eval_ok(run) else " -> BLOCKED (traceback in log)"))


def cmd_timeouts() -> dict:
    res = {"at": now(), "evals": {}, "rechecks": {}}
    for eng, inp in converted():
        pages = set()
        for v in ("official", "rofix"):
            fb = fallbacks(eval_dir(eng, f"{inp}-html-{v}"))
            res["evals"][f"{eng}/{inp}-html-{v}"] = fb
            pages |= set(fb.get("pages") or [])
        for n in sorted(pages):  # OD5: one page at a time
            key = f"{eng}/{inp}-html/{n}"
            tag = f"{inp}-html-recheck-{Path(n).stem[:40]}"
            pred = OUT / "recheck" / tag
            if pred.exists():
                shutil.rmtree(pred)
            pred.mkdir(parents=True)
            shutil.copyfile(pred_dir(eng, f"{inp}-html") / (Path(n).stem + ".md"), pred / (Path(n).stem + ".md"))
            r = subprocess.run([sys.executable, "-X", "utf8", "-B", str(EV / "run_eval.py"), "--name", tag, "--pred", str(pred),
                                "--out", str(OUT / "recheck-eval"), "--no-cdm", "--quick-timeout", str(RECHECK[0]),
                                "--match-timeout", str(RECHECK[1])], capture_output=True, cwd=str(REPO))
            res["rechecks"][key] = {"rc": r.returncode, "fallbacks": fallbacks(OUT / "recheck-eval" / tag)}
            log(f"item 4 OD5 re-check {key}: rc {r.returncode}, fallbacks {res['rechecks'][key]['fallbacks'].get('count')}")
    wj(OUT / "timeouts.json", res)
    log(f"item 4 timeouts DONE (P5): fallback pages {sum(v.get('count') or 0 for v in res['evals'].values())}, re-checks {len(res['rechecks'])}")
    return res


def cmd_metrics() -> None:
    runs = []
    for eng, inp in converted():
        for v in ("official", "rofix"):
            runs += [str(eval_dir(eng, f"{inp}-{v}")), str(eval_dir(eng, f"{inp}-html-{v}"))]
    r = subprocess.run([sys.executable, "-X", "utf8", "-B", str(EV / "odb_metrics.py"), "--runs", *runs,
                        "--json", str(OUT / "metrics-all.json")], capture_output=True, text=True, cwd=str(REPO))
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    (OUT / "logs" / "metrics.log").write_text(r.stdout + r.stderr, encoding="utf-8")
    log(f"item 4 metrics: rc {r.returncode}, {len(runs)} runs -> tmp/v1odb/pipe-tables/metrics-all.json")


# ------------------------------------------------------------------ 5. intervals
ROWS = [("minicpm-A", "minicpmocr", "A"), ("minicpm-B", "minicpmocr", "B"), ("glm-A", "glmocr", "A"),
        ("glm-B-noref", "glmocr", "B-noref"), ("lighton-0.8B", "lightonocr", "0.8B-grounding"),
        ("lighton-1B", "lightonocr", "1B-grounding"), ("mineru-B", "mineru", "B"), ("mineru-D", "mineru", "D"),
        ("mineru-C", "mineru", "C")]
# Pairs the comparison doc already gives (§3.1), on the fixed method.
DOC_PAIRS = [("minicpm-A", "minicpm-B"), ("glm-A", "glm-B-noref"), ("glm-A", "minicpm-A"), ("glm-B-noref", "minicpm-B"),
             ("lighton-0.8B", "lighton-1B"), ("lighton-0.8B", "minicpm-B"), ("lighton-0.8B", "glm-B-noref"),
             ("lighton-1B", "minicpm-B"), ("lighton-1B", "glm-B-noref"), ("mineru-B", "mineru-D"), ("mineru-B", "mineru-C"),
             ("mineru-B", "minicpm-B"), ("mineru-B", "glm-B-noref"), ("mineru-B", "lighton-0.8B"), ("mineru-B", "lighton-1B")]


def cmd_ci() -> None:
    conv = set(converted())
    a = [sys.executable, "-X", "utf8", "-B", str(EV / "odb_ci.py")]
    fixed_names = {}
    for nm, eng, inp in ROWS:
        if eng == "mineru" or (eng, inp) in conv:
            o, r = eval_dir(eng, f"{inp}-html-official"), eval_dir(eng, f"{inp}-html-rofix")
        else:
            o, r = eval_dir(eng, f"{inp}-official"), eval_dir(eng, f"{inp}-rofix")
        if not (eval_ok(o) and eval_ok(r)):
            log(f"item 5: {nm} fixed-method eval not complete ({o.name}); row left out")
            continue
        fixed_names[nm] = (eng, inp)
        a += ["--run", f"{nm}={o}", "--rofix", f"{nm}={r}"]
    for nm, eng, inp in ROWS:  # fixed - official, each converted input
        if eng != "mineru" and (eng, inp) in conv and nm in fixed_names:
            o, r = eval_dir(eng, f"{inp}-official"), eval_dir(eng, f"{inp}-rofix")
            a += ["--run", f"{nm}-off={o}", "--rofix", f"{nm}-off={r}", "--pair", f"{nm},{nm}-off"]
    for x, y in DOC_PAIRS:
        if x in fixed_names and y in fixed_names:
            a += ["--pair", f"{x},{y}"]
    a += ["--n", "10000", "--seed", "0", "--out", str(OUT / "ci")]
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    r = subprocess.run(a, capture_output=True, text=True, cwd=str(REPO))
    (OUT / "logs" / "ci.log").write_text(" ".join(a) + "\n\n" + r.stdout + r.stderr, encoding="utf-8")
    cj = OUT / "ci" / "ci.json"
    log(f"item 5 ci DONE (P6): rc {r.returncode}, {time.time() - t0:.0f} s, rows {list(fixed_names)}; "
        f"ci.json {sha(cj.read_bytes())[:8] if cj.is_file() else 'missing'}")


def cmd_chain() -> int:
    try:
        cmd_evals()
        cmd_timeouts()
        cmd_metrics()
        cmd_ci()
        log("CHAIN COMPLETE: items 4-5 machine work done; next: report (item 6)")
        return 0
    except BaseException as e:
        log(f"CHAIN STOPPED: {type(e).__name__}: {e}")
        return 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["census", "effect", "convert", "evals", "timeouts", "metrics", "ci", "chain"])
    c = ap.parse_args().command
    r = {"census": cmd_census, "effect": cmd_effect, "convert": cmd_convert, "evals": cmd_evals, "timeouts": cmd_timeouts,
         "metrics": cmd_metrics, "ci": cmd_ci, "chain": cmd_chain}[c]()
    return r if isinstance(r, int) else 0


if __name__ == "__main__":
    raise SystemExit(main())
