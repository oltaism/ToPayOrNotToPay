"""Turn invoice PDFs into OCR JSON files, one per invoice.

For every PDF in the input folder this writes <output>/<id>.json with the text of
each page, line by line, and every word with its confidence and position.

* Pages with a real text layer (digital PDFs) are read directly: exact text, no OCR.
* Pages without one (scans, phone photos) are rendered to an image and read with
  EasyOCR (open weights, runs offline on CPU), in German, French, Italian and English.

This is a supporting step only: the fields and the pay decision must still come
from Apertus, which receives this text together with the page images.

Usage:
    uv run python -m invoice.ocr data/test ocr_output/test
    uv run python -m invoice.ocr data/train ocr_output/train --limit 20
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pypdfium2 as pdfium

DPI = 250                  # render resolution for OCR
MIN_TEXT_CHARS = 50        # below this a page counts as "no text layer"
LANGS = ["de", "fr", "it", "en"]


def page_text_layer(page: pdfium.PdfPage) -> str:
    textpage = page.get_textpage()
    try:
        return textpage.get_text_bounded() or ""
    finally:
        textpage.close()


def render(page: pdfium.PdfPage) -> np.ndarray:
    image = page.render(scale=DPI / 72).to_pil().convert("RGB")
    return np.asarray(image)


def group_lines(words: list[dict]) -> list[str]:
    """Order words top to bottom, left to right, and join those on one line."""
    words = sorted(words, key=lambda w: (w["box"][1], w["box"][0]))
    lines: list[list[dict]] = []
    for w in words:
        y_mid = (w["box"][1] + w["box"][3]) / 2
        height = max(w["box"][3] - w["box"][1], 1)
        if lines:
            last = lines[-1]
            ly = sum((x["box"][1] + x["box"][3]) / 2 for x in last) / len(last)
            if abs(y_mid - ly) < height * 0.5:
                last.append(w)
                continue
        lines.append([w])
    return [" ".join(x["text"] for x in sorted(line, key=lambda x: x["box"][0])) for line in lines]


def ocr_image(reader, image: np.ndarray) -> dict:
    words = []
    for box, text, conf in reader.readtext(image, paragraph=False):
        xs = [p[0] for p in box]
        ys = [p[1] for p in box]
        words.append({
            "text": text,
            "conf": round(float(conf), 3),
            "box": [int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))],
        })
    return {"lines": group_lines(words), "words": words}


def process(pdf_path: Path, reader_factory) -> dict:
    pdf = pdfium.PdfDocument(pdf_path)
    pages = []
    try:
        for n, page in enumerate(pdf, start=1):
            text = page_text_layer(page)
            if len(text.strip()) >= MIN_TEXT_CHARS:
                pages.append({
                    "page": n,
                    "source": "text_layer",
                    "lines": [l for l in text.splitlines() if l.strip()],
                    "words": [],
                })
            else:
                result = ocr_image(reader_factory(), render(page))
                pages.append({"page": n, "source": "ocr", "dpi": DPI, **result})
            page.close()
    finally:
        pdf.close()
    return {"id": pdf_path.stem, "file": pdf_path.name, "n_pages": len(pages), "pages": pages}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", type=Path, help="folder with the invoice PDFs")
    ap.add_argument("output", type=Path, help="folder for the JSON files")
    ap.add_argument("--limit", type=int, default=None, help="only the first N PDFs")
    ap.add_argument("--overwrite", action="store_true", help="redo PDFs already converted")
    ap.add_argument("--ids", type=Path, default=None, help="text file with one invoice id per line: only these, in this order")
    ap.add_argument("--shard", default="0/1", help="run part K of N, e.g. 2/4, to split work across processes")
    args = ap.parse_args()

    k, n = (int(x) for x in args.shard.split("/"))
    pdfs = sorted(args.input.glob("*.pdf"))
    if args.ids:
        wanted = [l.strip() for l in args.ids.read_text().splitlines() if l.strip()]
        by_id = {p.stem: p for p in pdfs}
        pdfs = [by_id[i] for i in wanted]
    pdfs = pdfs[: args.limit][k::n]
    args.output.mkdir(parents=True, exist_ok=True)

    reader = None

    def reader_factory():
        nonlocal reader
        if reader is None:
            import easyocr  # loaded only when a page needs OCR
            reader = easyocr.Reader(LANGS, gpu=False, verbose=False)
        return reader

    start = time.time()
    for i, pdf_path in enumerate(pdfs, start=1):
        out = args.output / f"{pdf_path.stem}.json"
        if out.exists() and not args.overwrite:
            continue  # resume: already done
        t = time.time()
        try:
            result = process(pdf_path, reader_factory)
        except Exception as exc:  # keep going; record the failure
            result = {"id": pdf_path.stem, "file": pdf_path.name, "error": repr(exc), "pages": []}
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(out)
        src = ",".join(p["source"] for p in result["pages"]) or "ERROR"
        print(f"[{i}/{len(pdfs)}] {pdf_path.stem}  {src}  {time.time() - t:.1f}s", flush=True)

    print(f"Done: {len(pdfs)} PDFs in {(time.time() - start) / 60:.1f} min -> {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
