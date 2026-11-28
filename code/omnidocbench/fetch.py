"""Fetch OmniDocBench (Hugging Face) at a pinned commit, then split it into inputs/ and gold/.

Run with the fetch venv (huggingface_hub is not installed in the global Python, so the prep hash stays the same):
    tools/hf-venv/Scripts/python.exe -X utf8 eval/code/omnidocbench/fetch.py download
    py -3.13 -X utf8 eval/code/omnidocbench/fetch.py split --rev8 <rev8>

Anonymous download only (no token). Retries up to 3 times (the hub resumes).
"""
import argparse, hashlib, json, os, shutil, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
REPO = "opendatalab/OmniDocBench"
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def atomic_json(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + f".tmp-{os.getpid()}")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")
    for i in range(100):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(0.1)
    raise


def cmd_download(a):
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    from huggingface_hub import HfApi, snapshot_download
    import huggingface_hub
    api = HfApi(token=False)
    info = api.dataset_info(REPO, revision=a.revision, files_metadata=True, token=False)
    sha = info.sha
    rev8 = sha[:8]
    total = sum(s.size or 0 for s in info.siblings)
    base = ROOT / "anchor" / "omnidocbench" / rev8
    dl = base / "download"
    dl.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(base).free
    log = {"repo": REPO, "commit": sha, "last_modified": str(info.last_modified),
           "hub_files": len(info.siblings), "hub_bytes": total, "free_bytes_before": free,
           "huggingface_hub": huggingface_hub.__version__}
    print(json.dumps(log, indent=1))
    if free < 3 * total:
        log["stopped"] = "free space < 3 x dataset size"
        atomic_json(base / "download.json", log)
        sys.exit("STOP: free space < 3 x dataset size")
    t0 = time.time()
    errors = []
    for attempt in range(1, 4):
        try:
            snapshot_download(REPO, repo_type="dataset", revision=sha, local_dir=str(dl),
                              token=False, max_workers=8)
            break
        except Exception as e:  # noqa: BLE001 - log and retry
            errors.append(f"attempt {attempt}: {type(e).__name__}: {e}")
            print(errors[-1], file=sys.stderr)
    else:
        log["errors"] = errors
        atomic_json(base / "download.json", log)
        sys.exit("STOP: download failed 3 times")
    files = [p for p in dl.rglob("*") if p.is_file() and ".cache" not in p.relative_to(dl).parts]
    log.update({"seconds": round(time.time() - t0, 1), "errors": errors,
                "local_files": len(files), "local_bytes": sum(p.stat().st_size for p in files)})
    atomic_json(base / "download.json", log)
    print(json.dumps(log, indent=1))


def cmd_split(a):
    base = ROOT / "anchor" / "omnidocbench" / a.rev8
    dl = base / "download"
    dlog = json.loads((base / "download.json").read_text(encoding="utf-8"))
    inputs = base / "inputs" / "images"
    gold = base / "gold"
    inputs.mkdir(parents=True, exist_ok=True)
    gold.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in dl.rglob("*") if p.is_file() and ".cache" not in p.relative_to(dl).parts)
    inv = {"files": [], "dataset": {"repo": REPO, "commit": dlog["commit"]}}
    by_sha = {}
    pdfs = 0
    for p in files:
        rel = p.relative_to(dl).as_posix()
        h = sha256(p)
        role = "other"
        if rel.startswith("images/") and p.suffix.lower() in IMAGE_EXT:
            role = "input-image"
            dst = inputs / p.name
            if (dst.exists() and sha256(dst) != h) or not dst.exists():
                shutil.copy2(p, dst)
            by_sha.setdefault(h, []).append(p.name)
        elif "/" not in rel and p.suffix.lower() == ".json":
            role = "gold"
            dst = gold / p.name
            if not dst.exists() or sha256(dst) != h:
                shutil.copy2(p, dst)
        elif p.suffix.lower() == ".pdf":
            pdfs += 1
            role = "pdf-unused"
        inv["files"].append({"path": "download/" + rel, "size": p.stat().st_size, "sha256": h, "role": role})
    # hash the split copies too
    for sub in (inputs, gold):
        for p in sorted(sub.iterdir()):
            inv["files"].append({"path": p.relative_to(base).as_posix(), "size": p.stat().st_size,
                                 "sha256": sha256(p), "role": "copy"})
    non_image = [p.name for p in inputs.iterdir() if p.suffix.lower() not in IMAGE_EXT]
    inv["counts"] = {"download_files": len(files), "input_images": len(list(inputs.iterdir())),
                     "gold_files": len(list(gold.iterdir())), "pdfs_unused": pdfs,
                     "non_image_in_inputs": non_image}
    inv["duplicates"] = {h: n for h, n in by_sha.items() if len(n) > 1}
    atomic_json(base / "inventory.json", inv)
    print(json.dumps(inv["counts"], indent=1), "duplicates:", len(inv["duplicates"]))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    d = sp.add_parser("download"); d.add_argument("--revision", default="main")
    s = sp.add_parser("split"); s.add_argument("--rev8", required=True)
    a = ap.parse_args()
    {"download": cmd_download, "split": cmd_split}[a.cmd](a)


if __name__ == "__main__":
    main()
