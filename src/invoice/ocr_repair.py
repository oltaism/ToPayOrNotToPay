"""Undo an OCR misreading of a UID or an IBAN, without ever changing what the invoice prints.

The extraction must be the printed value, even a wrong one (the challenge: "a team never corrects
one"). So a value is changed only when all of these hold:

  * the invoice was read by OCR (scan or photo). On a PDF with a text layer the value is read
    exactly, so an invalid check digit there was PRINTED that way: it stays, and it is a reason
    not to pay;
  * the value as read fails its check digits;
  * exactly one value on file (the vendors' UIDs, the IBAN on file for that vendor) is one
    character away from it and passes its check digits.

Names and addresses are never replaced from the records: a misspelling there may be printed.
"""

from __future__ import annotations

from .checks import compact, iban_ok, uid_ok


def _one_off(a: str, b: str) -> bool:
    return len(a) == len(b) and sum(x != y for x, y in zip(a, b)) == 1


def _digits(uid: str) -> str:
    return "".join(c for c in uid if c.isdigit())


def read_by_ocr(doc: dict) -> bool:
    pages = doc.get("pages") or []
    return bool(pages) and all(p.get("source") == "ocr" for p in pages)


def repair_ocr_misreads(ex: dict, records, doc: dict) -> list[str]:
    """Fix UID / IBAN misreadings in place; returns what was changed (for the trace)."""
    if not read_by_ocr(doc):
        return []
    done = []
    issuer = ex.get("issuer") or {}
    uid = issuer.get("uid")
    vendor = None
    if uid and not uid_ok(uid):
        near = [v for v in records.vendors if uid_ok(v) and _one_off(_digits(uid), _digits(v))]
        if len(near) == 1:
            issuer["uid"] = near[0]
            done.append(f"uid {uid} -> {near[0]} (OCR misread: one digit from a known vendor)")
    if issuer.get("uid"):
        vendor = records.vendors.get(issuer["uid"])
    pay = ex.get("payment") or {}
    iban = compact(pay.get("iban"))
    if iban and not iban_ok(iban) and vendor and vendor.get("iban"):
        on_file = compact(vendor["iban"])
        if iban_ok(on_file) and _one_off(iban, on_file):
            pay["iban"] = on_file
            done.append(f"iban {iban} -> {on_file} (OCR misread: one character from the IBAN on file)")
    return done
