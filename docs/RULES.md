# Pay / not_pay rules

Found on the 400 training invoices by testing each candidate rule against the
employee's 400 decisions, using the extraction in `train.csv` (what the invoices print)
and `elsinore.sqlite`. Kept only rules that **never fire on an invoice that was paid**.

| # | Rule: not_pay if… | Refusals it explains | Fires on paid invoices |
|---|---|---|---|
| 1 | Vendor UID missing, with invalid check digit, or not in `vendors` | 116 | 0 |
| 2 | IBAN missing, invalid check digits, different from the IBAN on file, or of another country than the vendor | 54 | 0 |
| 3 | UID, IBAN or name on the `blacklist` | 37 | 0 |
| 4 | Same vendor and invoice number already in `paid_invoices` (or twice in the batch) | 35 | 0 |
| 5 | No invoice number or no total printed | 22 | 0 |
| 6 | Total more than subtotal + 8.1 % (mostly a total inflated ~10x) | 12 | 0 |
| 7 | CHF billed by a vendor outside CH/LI | 9 (all also by another rule) | 0 |
| 8 | Invoice number out of sequence with the vendor's paid invoices | 3 (all also by another rule) | 0 |
| 9 | The invoice's own VAT arithmetic is wrong: printed VAT ≠ subtotal × rate, VAT shown but total = subtotal, subtotal + VAT ≠ total | the 13 left | not measurable on labels (VAT amount is not in `train.csv`) |

Rules 1–8 together: 219 / 232 refusals, 0 / 168 paid invoices refused, balanced accuracy
0.972 on perfect extractions. Rule 9 confirmed by eye on `doc-77308ab76207`,
`doc-d85af6080de4`, `doc-a03ee8d1c37b`.

Signals that look suspicious but are **not** reasons to refuse (they occur on paid invoices):
name differs from the records (31 paid), address differs (24 paid), EUR from a Swiss
vendor (14 paid), 0 % VAT (some Swiss services), missing payment reference.

Implementation: `invoice/decide.py`. Every decision carries its reasons.
