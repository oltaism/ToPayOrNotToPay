"""From the PDF files to the submission CSV, with no manual step.

    uv run python -m invoice.pipeline                      # test split -> out/submission.csv
    uv run python -m invoice.pipeline --split train --ids docs/splits/dev_ids.txt --score

Steps (each one skips what an earlier run already produced, so a re-run is cheap and gives
the same file):
  1. OCR       data/<split>/*.pdf -> ocr_output/<split>/<id>.json   (text layer, else EasyOCR)
  2. answers   Apertus (LLM_NAME / LLM_BASE_URL / LLM_API_KEY) reads every invoice;
               code checks the answers and decides pay / not_pay
  3. check     the CSV is read back with the organisers' own reader before it is kept
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from .submission import check_submission


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["test", "train"])
    ap.add_argument("--ids", type=Path, default=None,
                    help="invoices to answer (default: data/submission.csv for test, all of train)")
    ap.add_argument("--mode", default="apertus", choices=["apertus", "rules"])
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--score", action="store_true", help="train only: score with the organisers' scorer")
    args = ap.parse_args()

    pdfs = Path("data") / args.split
    ocr = Path("ocr_output") / args.split
    out = args.out or Path("out") / ("submission.csv" if args.split == "test" else f"{args.split}_{args.mode}.csv")
    ids = args.ids or (Path("data/submission.csv") if args.split == "test" else None)
    if ids is None:  # all of train
        ids = Path("out") / "train_ids.txt"
        ids.parent.mkdir(parents=True, exist_ok=True)
        ids.write_text("\n".join(sorted(p.stem for p in pdfs.glob("*.pdf"))) + "\n", encoding="utf-8")

    py = [sys.executable, "-m"]
    ocr_cmd = py + ["invoice.ocr", str(pdfs), str(ocr)]
    if args.ids:
        ocr_cmd += ["--ids", str(args.ids)]
    print("1/3 OCR:", " ".join(ocr_cmd[2:]), flush=True)
    subprocess.run(ocr_cmd, check=True)

    run_cmd = py + ["invoice.run", "--mode", args.mode, "--ocr", str(ocr), "--pdfs", str(pdfs),
                    "--ids", str(ids), "--out", str(out)] + (["--score"] if args.score else [])
    print("2/3 answers:", " ".join(run_cmd[2:]), flush=True)
    subprocess.run(run_cmd, check=True)

    if args.split == "test":
        print("3/3 check:", out, flush=True)
        problems = check_submission(out)
        if problems:
            print(f"{len(problems)} problem(s):", *problems[:20], sep="\n  ")
            return 1
        print(f"OK: {out} is ready to upload")
    if args.mode == "rules":
        print("note: --mode rules is the baseline; the submission must come from --mode apertus")
    return 0


if __name__ == "__main__":
    sys.exit(main())
