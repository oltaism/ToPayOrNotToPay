# Technical report — `project name`, `team name`

A deeper write-up than the README: what you built, how it works, and what the
numbers say.

- **Challenge partner:** Artificialy
- **Challenge:** To Pay, or Not to Pay, that is the question
- **Event:** On-site Basel
- **Team:** `team name` — `member`, `member`, `member`
- **Demo:** `link to video`

## 1. Summary

Elsinore receives invoices as digital PDFs, scans and phone photos, in four languages, and must
decide which ones to pay. Our system reads each invoice in three layers: deterministic reading
of the document (the PDF's own text, or open-weights OCR for scans; the Swiss QR-bill decoded
from its code), **Apertus v1.5**, which receives the page images, the text and the candidates
found in it and returns the extraction, and deterministic checks that verify what Apertus
returned (check digits of IBAN, UID and payment reference, arithmetic of the totals) and take the
pay / not_pay decision with nine rules derived from the training labels and the company database.
Every decision carries its reasons. On a fixed development split of 60 training invoices, the
deterministic baseline alone (no Apertus, not a submission) scores **0.859 extraction × 0.880
classification = 0.756** with the organisers' scorer. `TODO: the Apertus run on the same split.`

## 2. Architecture

```
data/<split>/*.pdf
   │ 1. reading (deterministic + open-weights OCR)                      src/invoice/ocr.py
   │    page has a text layer → exact text and positions (pypdfium2)
   │    otherwise → EasyOCR 1.7.2 (de, fr, it, en), 250 DPI, CPU
   ▼
ocr_output/<split>/<id>.json         text, words, boxes, confidences per page
   │ 2. candidates (deterministic)                                       src/invoice/extract_rules.py
   │    labels in 4 languages, IBAN / UID / reference with check digits, amounts and VAT,
   │    the (subtotal, VAT, total) triple that adds up, Swiss QR-bill payload (OpenCV)
   ▼
   │ 3. Apertus v1.5 answers                                             src/invoice/apertus.py
   │    page images + OCR text + candidates (each with its evidence) → JSON extraction
   │    temperature 0, fixed seed, responses cached by input hash
   ▼
   │ 4. checks (deterministic)                                           src/invoice/apertus.py, ocr_repair.py
   │    an identifier failing its check digits is replaced only by an OCR candidate that
   │    passes them; on scans only, a UID/IBAN one character from the value on file is
   │    treated as an OCR misread; names, addresses and amounts are never changed
   ▼
   │ 5. decision (deterministic, with reasons)                           src/invoice/decide.py
   │    9 rules against data/elsinore.sqlite (vendors, blacklist, paid invoices)
   ▼
out/submission.csv  ← written through utils.models.InvoiceExtraction and read back with
                      utils.metric.SubmissionReader before it is kept (src/invoice/submission.py)
```

Beyond the submission, `src/invoice/structure.py` builds a richer, categorized JSON per invoice
(supplier, customer, line items, tax summary, totals, payment, notes, validation issues and the
evidence of every value with its page and box), and `src/webapp/` is a local web app that runs
the pipeline on uploaded invoices, shows each one's stage (queued, OCR, categorizing,
validating, completed / failed) and lets the user download only validated results.

### Target architecture (mandatory)

**a) On-premise, and b) air-gapped at runtime.** Every component runs on the organisation's own
machine: the OCR models, OpenCV and the rules are local files, and Apertus is reached through an
OpenAI-compatible endpoint that can be a vLLM server on the same network serving the open
weights (`LLM_BASE_URL=http://<host>:8000/v1`). No invoice data is sent anywhere else. During
the event we used the CSCS / Keera gateway, which is the only network dependency and is
replaced by the local server on-prem.

| | Build time (needs network once) | Runtime |
|---|---|---|
| Python packages | PyPI, PyTorch CPU index (`uv sync`) | none |
| EasyOCR weights | downloaded once to `~/.EasyOCR/model` | local files |
| Apertus weights | Hugging Face `swiss-ai/Apertus-v1.5-*` | local vLLM, or the event gateway |
| Data | Kaggle (`make download-data`) | local files in `data/` |

### Models used (development and runtime)

| Model | Version | Role | Where |
|---|---|---|---|
| Apertus | `swiss-ai/Apertus-v1.5-70B` (`TODO` or 8B) | extraction from image + text | gateway / vLLM |
| EasyOCR detector (CRAFT) | `craft_mlt_25k.pth`, easyocr 1.7.2 | text detection on scans | local CPU |
| EasyOCR recognizer | `latin_g2.pth`, easyocr 1.7.2 | text recognition (de, fr, it, en) | local CPU |
| OpenCV QR detector | opencv-python (no learned weights for QR decoding) | Swiss QR-bill | local CPU |

No closed model is used at runtime. `TODO: list any assistant used during development.`

## 3. Use of Apertus

- **Model:** `swiss-ai/Apertus-v1.5-70B` (`LLM_NAME`), `TODO: confirm and report 8B vs 70B`
- **How it is used:** inference — extraction of the invoice fields
- **Where it runs:** the Hack Apertus gateway during the event; a vLLM server on-prem

One call per invoice. The prompt (`SYSTEM_PROMPT` in `src/invoice/apertus.py`) states who the
customer is (so Elsinore's own name and VAT number are never returned as the vendor's), asks for
the values as printed, and gives the expected JSON. The user message carries the page images
(200 DPI), the OCR text and the deterministic candidates with their evidence. The answer is
parsed as JSON (one retry if it is not), normalised (dates, amounts, codes) and checked as in
step 4. Temperature 0, seed 0, and a cache keyed on the full request make a re-run return the
same answers.

Environment (the template's variables):

```
LLM_NAME      e.g. swiss-ai/Apertus-v1.5-70B
LLM_BASE_URL  e.g. https://<gateway>/v1  or  http://localhost:8000/v1
LLM_API_KEY   the key ("none" for a local server without one)
```

### Guardrails and context restriction

- Apertus only sees one invoice at a time and no database content: the records are used by
  code, after the extraction, so the model cannot copy a value from them into the extraction.
- Identifiers are accepted only if their check digits are valid or the value as printed is
  confirmed by the OCR; a model answer that is not on the page is not kept.
- The extraction is never "corrected" towards the records: the challenge scores what is
  printed, and a wrong name, IBAN or total on the invoice is a reason not to pay, not something
  to repair. We measured this choice (section 5).
- The decision is code, not model output: each `not_pay` names the rule that fired.

## 4. Data

The competition data (400 training invoices with answers, 200 test invoices, the company's
SQLite database), downloaded from Kaggle into `data/` and not committed (`.gitignore`). It is
synthetic, about a fictional company, and contains no personal data.

The decision rules (`docs/RULES.md`) were derived from the 400 training labels and the database:
each candidate rule was kept only if it never refuses an invoice that was paid. On the training
answers' own extractions, rules 1–8 explain 219 of 232 refusals with 0 of 168 paid invoices
refused (balanced accuracy 0.972). The test invoices were never labelled or answered by hand.

## 5. Evaluation

Development split: 60 invoices of train, fixed seed 42 (25 pay, 35 not_pay),
`docs/splits/dev_ids.txt`. Scores from the organisers' scorer (`utils/metric.py`), whose result
our per-field tool reproduces exactly. Full log: `docs/EXPERIMENTS.md`.

| Version | What changed | Extraction | Classification | Leaderboard |
|---|---|---|---|---|
| v1 (31 inv.) | rules baseline | 0.715 | 0.625 | 0.447 |
| v6 (39 inv.) | VAT rate vs amount, word-boundary labels, QR reference on two lines | 0.881 | 0.906 | 0.798 |
| v7 (60 inv.) | + names/addresses replaced from the records when similar | 0.867 | 0.880 | 0.763 |
| v8 (60 inv.) | records no longer change printed values; OCR misreads of UID/IBAN undone on scans only | 0.859 | 0.880 | **0.756** |
| Apertus | `TODO` | | | |

v7 → v8 costs 0.007 on the leaderboard and is the right trade: v7 turned printed misspellings
(e.g. "Chein des Prés") into the recorded spelling, which the challenge forbids and which would
hide a reason not to pay.

Weakest fields of v8: issue date (0.55: another date of the header is taken), the vendor address
parts (0.62–0.72) and the subtotal (0.72).

## 6. Limitations

- Scans and phone photos: EasyOCR on CPU takes ~35 s per invoice and misreads characters
  (O/0, I/1, separators). Check digits catch most of it for identifiers, not for names.
- Item tables are read by layout heuristics; on about 40 % of the test invoices the structured
  output finds no line item (not scored by the competition, visible in the app).
- The OpenCV QR decoder loses accented letters on some codes; such text is not used.
- Rule 9 (inconsistent VAT) cannot be measured on the labels, because the training answers do
  not contain the VAT amount.
- `tests/scoring_test.py::test_the_command_fails_and_names_the_predictions_it_cannot_read` fails
  on Windows only (the path in the error message is escaped differently); it passes on Linux.

## 7. Reproducibility

Hardware used: Windows 11 laptop, CPU only (no GPU). Python 3.12, environment from `uv.lock`.

```shell
make install                 # environment
make download-data           # data/ (needs the Kaggle token)
export LLM_NAME=swiss-ai/Apertus-v1.5-70B LLM_BASE_URL=... LLM_API_KEY=...
make predict                 # data/test/*.pdf -> ocr_output/test -> out/submission.csv (checked)
make evaluate                # the same on the 60 dev invoices, scored; MODE=rules for the baseline
make test                    # tests of utils/ and of the pipeline
make app                     # optional: the web app on http://127.0.0.1:8765
```

Without `make` (Windows): `uv run python -m invoice.pipeline` does what `make predict` does.
OCR results and Apertus answers are cached (`ocr_output/`, `cache/apertus/`), and the run is
deterministic (temperature 0, seed 0), so running it again gives the same `out/submission.csv`.
Exact commit: `TODO`.

## License

Creative Commons Attribution 4.0 (CC-BY-4.0). All HackApertus projects are open-sourced.

## References

- Swiss Payment Standards, QR-bill implementation guidelines (SIX), for the QR payload and the
  QR reference check digit.
- ISO 13616 (IBAN, mod 97), ISO 11649 (RF creditor reference), Swiss UID check digit (mod 11).
- EasyOCR, https://github.com/JaidedAI/EasyOCR; Apertus, https://huggingface.co/swiss-ai
