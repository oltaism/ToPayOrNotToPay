# To Pay, or Not to Pay — Elsinore invoice pipeline

Reads the invoices Elsinore Research AG receives and decides which to pay, for the
Hack Apertus x Artificialy challenge. One command goes from the PDF files to the
submission CSV, with no manual step.

```
PDF ──► OCR (text layer, else EasyOCR)      src/invoice/ocr.py        open weights, CPU
    ──► field candidates + evidence          invoice/extract_rules.py check digits, labels, arithmetic
    ──► Apertus v1.5 reads image + OCR       invoice/apertus.py       gives the answers
    ──► validation and correction            invoice/apertus.py, records_assist.py
    ──► pay / not_pay with reasons           invoice/decide.py        9 rules + elsinore.sqlite
    ──► submission.csv                       invoice/run.py
```

Measured with `invoice/score.py` (local copy of the metric, both scores apart) and
`invoice/failures.py` (wrong fields and wrong decisions, per invoice). Results and every
change are in `docs/EXPERIMENTS.md`; the decision rules and how they were found are in
`docs/RULES.md`.

## Setup

Requires [uv](https://docs.astral.sh/uv/). Python 3.12 is installed by uv.

```powershell
uv sync
```

## 1. OCR (slow on CPU, done once)

```powershell
uv run python -m invoice.ocr data/test ocr_output/test
uv run python -m invoice.ocr data/train ocr_output/train --ids docs/splits/dev_ids.txt
```

About 35 s per invoice on a 16-core CPU. Results are saved per invoice and the run
resumes where it stopped. `ocr_output/` is already filled when this folder is copied.

## 2. Apertus: connect to the Hack Apertus gateway

```powershell
$env:LLM_BASE_URL = "https://<gateway>/v1"
$env:LLM_API_KEY  = "<your key>"
$env:LLM_NAME    = "swiss-ai/Apertus-v1.5-70B"   # the name the gateway uses
$env:LLM_IMAGES   = "1"                            # 0 if the gateway takes text only
```

Responses are cached in `cache/apertus/`, so a rerun gives the same submission.

## 3. Measure on training invoices, then produce the submission

```powershell
uv run python -m invoice.run --mode apertus --ocr ocr_output/train --pdfs data/train --ids docs/splits/dev_ids.txt --out out/dev_apertus.csv --score
uv run python -m invoice.run --mode apertus --ocr ocr_output/test --pdfs test --ids submission.csv --out out/submission.csv
```

Upload `out/submission.csv` to Kaggle. Every invoice also gets a trace in
`out/<name>_trace/<id>.json`: the extraction, the decision and its reasons, what
Apertus returned and what the code corrected.

`--mode rules` runs without Apertus. It is the baseline every Apertus version is
compared with; **it is not an eligible submission**, because the rules require the
answers to come from Apertus.

## Models

| Model | Version | Role | Where it runs |
|---|---|---|---|
| Apertus v1.5 70B (or 8B) | swiss-ai/Apertus-v1.5-70B | reads the invoice, gives the extraction | Hack Apertus gateway / self-hosted vLLM |
| EasyOCR (CRAFT detector + Latin recognizer) | easyocr 1.7.2 | OCR of scans and photos | local CPU |
| Claude (Anthropic) | — | coding assistant during development only | not at runtime |

## Invoice processing app (local)

    uv run python -m webapp.server            # http://127.0.0.1:8765, data in app_data/

Upload PDFs; each invoice moves through `queued → ocr_running → structuring → validating → completed`
(or `failed`, with the error and a Retry button). "Download structured JSON" is enabled only for
`completed` invoices and serves the schema-validated categorized result (with the OCR under `raw_ocr`
and a `processing` block naming the document, attempt and PDF sha256). Raw OCR is a separate,
clearly named download. States live in `app_data/jobs.sqlite`: a page refresh or a server restart keeps
them, and interrupted attempts are resumed. Testing flags: `--test-hooks` (upload with
`?fail=structuring` to force one categorization failure) and `--stage-delay N`.

Batch (folders): `ocr_output/<split>/` holds RAW OCR only; the categorized files are in
`structured/<split>/`, built with `uv run python -m invoice.structure --ocr ocr_output/test --pdfs test --out structured/test`.
