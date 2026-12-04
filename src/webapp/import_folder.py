"""Add a folder of invoice PDFs to the app, reusing OCR already made for them.

    uv run python -m webapp.import_folder --pdfs data/test --ocr ocr_output/test [--data app_data] [--all]

Each PDF becomes one document in the app (state `queued`); the running server picks it up and takes
it through categorizing and validating like an upload. The OCR file of a PDF is reused when its
"file" field names that PDF, so nothing is read twice. Without --all, PDFs whose OCR is not
finished yet are left out: run the command again later to add them. A PDF already in the app
(same sha256) is never added twice, so the command is safe to repeat.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from .jobs import ROOT, Store


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdfs", type=Path, required=True)
    ap.add_argument("--ocr", type=Path, default=None, help="folder of OCR JSON files made for these PDFs")
    ap.add_argument("--data", type=Path, default=ROOT / "app_data")
    ap.add_argument("--batch", default=None, help="batch label (default: the folder name)")
    ap.add_argument("--all", action="store_true", help="also add PDFs without OCR (the app will OCR them)")
    args = ap.parse_args()
    store = Store(args.data)
    batch = args.batch or args.pdfs.name
    added = skipped_dup = waiting = 0
    for pdf in sorted(args.pdfs.glob("*.pdf")):
        data = pdf.read_bytes()
        if store.find_sha(hashlib.sha256(data).hexdigest()):
            skipped_dup += 1
            continue
        seed = None
        ocr_file = args.ocr / f"{pdf.stem}.json" if args.ocr else None
        if ocr_file and ocr_file.exists():
            seed = json.loads(ocr_file.read_text(encoding="utf-8"))
            if seed.get("file") != pdf.name:  # belongs to another PDF: do not use it
                print(f"{pdf.name}: OCR file names {seed.get('file')!r}, not reused")
                seed = None
        if seed is None and not args.all:
            waiting += 1
            continue
        store.create(pdf.name, data, batch, None, seed_ocr=seed)
        added += 1
    print(f"added {added}, already in the app {skipped_dup}, waiting for OCR {waiting} "
          f"(run again later to add those)")


if __name__ == "__main__":
    main()
