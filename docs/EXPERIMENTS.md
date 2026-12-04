# Experiment log

Scores from `invoice/score.py`, a local copy of the competition metric
(extraction × balanced accuracy), checked against the page's worked examples
(wrong IBAN → 23/26 = 0.8846; pay everything → 0.5).

Dev set: 60 training invoices, fixed seed 42, 25 pay / 35 not_pay (`docs/splits/dev_ids.txt`).
It is never used to write rules by hand-labelling; it is used to measure.

| Date | Version | Extraction | Classification | Leaderboard | n | Notes |
|---|---|---|---|---|---|---|
| 2026-12-04 | Apertus 8B, chat upload, whole PDF (manual test) | 0.13 | – | – | 1 | digits hallucinated; image too small |
| 2026-12-04 | Apertus 8B thinking, chat upload | 0.15 | – | – | 1 | same wrong numbers: perception, not reasoning |
| 2026-12-04 | Apertus (70B?), chat upload | 0.13 | – | – | 1 | null instead of invented dates; page 2 missing |
| 2026-12-04 | Decision rules 1–8 on true extractions | 1.00 | 0.972 | 0.972 | 400 | upper bound of the decision without rule 9 |
| 2026-12-04 | rules_v1: EasyOCR + deterministic extractor | 0.81 | 0.83 | 0.68 | 5 | first look, too few invoices |
| 2026-12-04 | rules_v1 | 0.715 | 0.625 | 0.447 | 31 | names/addresses mostly missed; amounts lose separators; VAT rate taken as VAT amount → false rule-9 refusals |
| 2026-12-04 | v2: contact text cut from name/address lines, robust amount parsing, (subtotal, VAT, total) chosen as a consistent triple, labels matched as whole words | 0.772 | 0.747 | 0.577 | 34 | |
| 2026-12-04 | v2 + records assist (recorded name/address when similarity ≥ 0.85) | 0.787 | 0.747 | 0.588 | 34 | +0.011; one printed typo "corrected" (Chein → Chemin): known trade-off |
| 2026-12-04 | v3: zero-VAT pair only if subtotal labelled; UID/IBAN repaired only toward a known vendor value (check digits + records must agree); case-insensitive CHE | 0.818 | 0.842 | 0.688 | 35 | UID 0.97; false refusals 9 → 4 |
| 2026-12-04 | v4: dates with label below/around the value, "Place, date" headings, "pay by" | 0.836 | 0.843 | 0.705 | 36 | issued_on 0.54 → 0.64 |
| 2026-12-04 | v5: lower-case IBAN country codes, "RFS1" → "RF51", QR reference over two lines, slip amount "326 82", dates rejected as invoice numbers | 0.869 | 0.900 | 0.782 | 38 | number 0.81 → 0.95, reference 0.86 → 0.92 |
| 2026-12-04 | v6: logo text removed before names ("Minho Beverages Minho Beverages Lda.") and before streets ("HC Zelgstrasse") | 0.881 | 0.906 | 0.798 | 39 | street 0.66 → 0.85 |

Note: n grows as the OCR of the dev set completes; the final comparison is re-run on the
full 60 with the final code (`out/dev_*.csv`).

## Structured output (invoice/structure.py), 60 dev invoices

Schema: schemas/structured_invoice.schema.json, 60/60 valid. Mapped to the competition fields
(invoice/eval_structured.py) and scored with the local metric, same 60 invoices:

| field | structured | rules v7 (with records assist) |
|---|---|---|
| payment.iban | 0.950 | 0.950 |
| total | 0.817 | 0.817 |
| currency | 0.950 | 0.967 |
| payment.reference | 0.950 | 0.950 |
| issuer.name | 0.900 | 0.800 |
| number | 0.950 | 0.917 |
| due_on | 0.733 | 0.733 |
| issuer.uid | 0.950 | 0.983 |
| issued_on | 0.517 | 0.550 |
| subtotal | 0.600 | 0.717 |
| extraction score | **0.868** | 0.867 |

Fixes in this round: tax row "rate base tax" read from the first two amounts (a repeated tax column
had made base = tax); totals labels without a value fall through to the next segment and to the whole
body when the item table swallowed the totals; Swiss whole amounts "29'000.-"; IBAN only with a real
country code and cut to that country's length ("RF…" references and "…CHE" tails were taken as IBANs);
currency inferred from the IBAN country only when nothing is printed, flagged as an info issue.
Weak spots left: issued_on (another date picked), subtotal labels not found, supplier country.

## v8: the template layout, and no correction of printed values (60 dev invoices)

Scored with the organisers' scorer (`utils/metric.py`); our `invoice/score.py` agrees exactly
(v7: 0.8667 / 0.880 in both).

| Version | Extraction | Classification | Leaderboard |
|---|---|---|---|
| v7, names/addresses and UID/IBAN corrected from the records | 0.8667 | 0.880 | 0.7627 |
| v8a, no correction at all | 0.8563 | 0.860 | 0.7364 |
| v8, OCR misreads of UID/IBAN undone on scans only | 0.8588 | 0.880 | **0.7558** |

Why: the challenge scores what the invoice prints and says a team never corrects a value.
v7 replaced names and addresses by the recorded ones (e.g. a printed "Chein des Prés" became
"Chemin des Prés"), which is forbidden and would hide a reason not to pay. v8 only undoes a
misreading: the invoice was OCR-read (no text layer), the value fails its check digits and
exactly one value on file is one character away (4 UIDs on the dev split). On digital PDFs an
invalid check digit is printed, so it is kept.
