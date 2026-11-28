"""TeleOCR on OmniDocBench: the in-container image step (prompt eval/prompts/v1-odb-teleocr.md, OD3 option a).

Runs inside nomi-teleocr:1 (one-shot container, --network none, no GPU). For each byte copy of an ODB image it calls
TeleOCR's own image path, TeleOCR.tools.read_file.read_fn (the function infer.py calls for every input file):
magika type guess -> images_bytes_to_pdf_bytes (Image.open, ImageOps.exif_transpose, convert to RGB if needed,
Image.save(format="PDF")). It writes the returned PDF bytes unchanged to <out>/<pdf sha256>.pdf.

Observation only (the PDF comes from read_fn alone): the image header (Pillow format, mode, size, EXIF orientation),
the magika label, Python warnings raised during read_fn (for example DecompressionBombWarning), the PDF page size
(pypdfium2) and the image filter in the PDF. One JSON line per image in --records; images with a record are skipped.

    python3 -B teleocr_odb_img2pdf.py --in /work/pages --out /work/ascii --records /work/rec/img2pdf.jsonl
"""
import argparse
import hashlib
import json
import os
import re
import sys
import time
import traceback
import warnings

import TeleOCR.config as CONFIG

STEP_VERSION = "teleocr-odb-img2pdf-v1"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--records", required=True)
    a = ap.parse_args()
    CONFIG.update(json.loads(os.environ.get("TELEOCR_OVERRIDES") or "[]"))
    from TeleOCR.tools.read_file import read_fn  # TeleOCR's own image path (infer.py)
    from TeleOCR.tools.guess_suffix_or_lang import guess_suffix_by_bytes
    import PIL
    import pypdfium2 as pdfium
    from PIL import Image

    done = set()
    if os.path.exists(a.records):
        with open(a.records, "rb") as f:
            for ln in f.read().decode("utf-8").splitlines():
                if ln.strip():
                    done.add(json.loads(ln)["file"])
    names = sorted(n for n in os.listdir(a.inp) if os.path.isfile(os.path.join(a.inp, n)))
    os.makedirs(a.out, exist_ok=True)
    header = {"step": STEP_VERSION, "pdf_tools": CONFIG.PDF_TOOLS, "pillow": PIL.__version__,
              "pypdfium2": getattr(pdfium, "V_PYPDFIUM2", None), "max_image_pixels": Image.MAX_IMAGE_PIXELS}
    print("IMG2PDF START " + json.dumps(header), flush=True)
    n = 0
    for name in names:
        if name in done:
            continue
        p = os.path.join(a.inp, name)
        data = open(p, "rb").read()
        rec = dict(header, file=name, image_sha256=hashlib.sha256(data).hexdigest(), image_bytes=len(data))
        t0 = time.time()
        try:
            with warnings.catch_warnings(record=True) as wl:
                warnings.simplefilter("always")
                rec["magika_label"] = guess_suffix_by_bytes(data, p)
                pdf = read_fn(p)
            rec["warnings"] = [f"{w.category.__name__}: {w.message}" for w in wl]
            rec["read_fn_seconds"] = round(time.time() - t0, 3)
            Image.MAX_IMAGE_PIXELS = None  # header read for the record only (after read_fn ran with the default limit)
            with Image.open(p) as im:
                rec.update(format=im.format, mode=im.mode, size_px=list(im.size))
                try:
                    rec["exif_orientation"] = im.getexif().get(0x0112)
                except Exception:
                    rec["exif_orientation"] = None
            Image.MAX_IMAGE_PIXELS = header["max_image_pixels"]
            sha = hashlib.sha256(pdf).hexdigest()
            dst = os.path.join(a.out, f"{sha}.pdf")
            if not os.path.exists(dst):
                tmp = dst + ".partial"
                with open(tmp, "wb") as f:
                    f.write(pdf)
                os.replace(tmp, dst)
            doc = pdfium.PdfDocument(pdf)
            w, h = doc[0].get_size()
            rec.update(pdf_sha256=sha, pdf_bytes=len(pdf), pdf_pages=len(doc), pdf_page_size_pt=[round(w, 3), round(h, 3)],
                       pdf_filters=sorted(set(x.decode() for x in re.findall(rb"/(DCTDecode|FlateDecode|JPXDecode|LZWDecode|RunLengthDecode)", pdf))),
                       pdf_producer_comment=(re.search(rb"%[^\n]*Pillow[^\n]*", pdf).group(0).decode("latin-1") if re.search(rb"%[^\n]*Pillow[^\n]*", pdf) else None),
                       status="ok")
            doc.close()
        except Exception as e:
            rec.update(status="error", error=f"{type(e).__name__}: {e}"[:2000], traceback=traceback.format_exc()[-4000:])
        with open(a.records, "ab") as f:
            f.write((json.dumps(rec, ensure_ascii=False) + "\n").encode("utf-8"))
        n += 1
        if n % 100 == 0:
            print(f"IMG2PDF {n} done", flush=True)
    print(f"IMG2PDF END {n} new records", flush=True)


if __name__ == "__main__":
    sys.exit(main())
