"""OCR JSON files -> extraction -> decision -> submission CSV (the organisers' format).

    uv run python -m invoice.run --mode apertus --ocr ocr_output/test --pdfs data/test \
        --ids data/submission.csv --out out/submission.csv
    uv run python -m invoice.run --ocr ocr_output/train --ids docs/splits/dev_ids.txt \
        --out out/dev.csv --score

--mode apertus  Apertus reads image + OCR text + candidates; code checks it (the submission)
--mode rules    deterministic extractor only: the baseline we measure Apertus against.
                NOT a submission: the challenge requires the answers to come from Apertus.

The extraction is what the invoice PRINTS. The company's records are used to decide whether
to pay, never to change a value read off the invoice (a misspelt vendor name or a wrong IBAN
is the right extraction, and a reason not to pay).
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

from .decide import Records, decide
from .extract_rules import extract
from .ocr_repair import repair_ocr_misreads
from .submission import score, write_submission


def read_ids(path: Path) -> list[str]:
    if path.suffix == ".csv":
        with open(path, encoding="utf-8", newline="") as f:
            return [r["id"] for r in csv.DictReader(f)]
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ocr", type=Path, required=True, help="folder of OCR JSON files")
    ap.add_argument("--ids", type=Path, required=True,
                    help="data/submission.csv or a file with one id per line")
    ap.add_argument("--pdfs", type=Path, default=None, help="folder of the PDFs (for --mode apertus)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--mode", choices=["rules", "apertus"], default="apertus")
    ap.add_argument("--db", type=Path, default=Path("data/elsinore.sqlite"))
    ap.add_argument("--score", action="store_true", help="score against data/train.csv")
    args = ap.parse_args()

    records = Records.load(args.db)
    ids = read_ids(args.ids)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    trace_dir = args.out.parent / (args.out.stem + "_trace")
    trace_dir.mkdir(exist_ok=True)

    if args.mode == "apertus":
        from .apertus import ApertusExtractor
        llm = ApertusExtractor.from_env()

    seen: set = set()
    rows = []
    t0 = time.time()
    for n, i in enumerate(ids, 1):
        ocr_path = args.ocr / f"{i}.json"
        doc = json.loads(ocr_path.read_text(encoding="utf-8")) if ocr_path.exists() else {"pages": []}
        ex, extras = extract(doc)
        if args.mode == "apertus":
            pdf = (args.pdfs / f"{i}.pdf") if args.pdfs else None
            ex, extras = llm.extract(doc, ex, extras, pdf)
        extras["ocr_repairs"] = repair_ocr_misreads(ex, records, doc)
        disposition, why = decide(ex, records, extras, seen)
        rows.append((i, ex, disposition))
        (trace_dir / f"{i}.json").write_text(json.dumps(
            {"id": i, "mode": args.mode, "extraction": ex, "disposition": disposition, "reasons": why,
             "extras": extras}, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
        if n % 20 == 0:
            print(f"{n}/{len(ids)}  {time.time() - t0:.0f}s", flush=True)

    dropped = write_submission(rows, args.out)
    print(f"wrote {len(rows)} rows -> {args.out}")
    for i, d in dropped.items():
        print(f"  {i}: dropped {d}")

    if args.score:
        r = score(args.out)
        print(f"official scorer, {r.invoice_count} invoices: extraction {r.extraction_score:.4f}  "
              f"classification {r.classification_score:.4f}  leaderboard {r.leaderboard_score:.4f}")
        from .score import evaluate  # per-field detail (same rules as the official scorer)
        d = evaluate(args.out, Path("data/train.csv"), args.out.with_name(args.out.stem + "_details.csv"))
        for k, v in sorted(d["per_field"].items(), key=lambda kv: kv[1]):
            print(f"  {k:28s} {v:.3f}")


if __name__ == "__main__":
    main()
