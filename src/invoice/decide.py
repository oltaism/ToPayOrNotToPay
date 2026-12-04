"""pay / not_pay from an extraction and Elsinore's records.

The rules were found on the 400 training invoices (see docs/RULES.md). Rules 1-8 never
fire on an invoice the employee paid and explain 219 of the 232 refusals. Rule 9 (the
invoice's own VAT arithmetic is wrong) explains the 13 left; it needs the printed VAT
amount, which is not in the output schema and comes from the extractor's extra fields.

An invoice is paid only if no rule fires. Every rule returns its reason, so each
decision can be explained.
"""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path

from .checks import compact, iban_ok, uid_ok

STANDARD_VAT = 0.081
VAT_RATES = (0.081, 0.026, 0.038, 0.0)


def _norm_name(s: str | None) -> str:
    return re.sub(r"\s+", "", (s or "")).upper()


def _seq(number: str | None):
    """(year or None, running number) when the invoice number has a recognisable sequence."""
    if not number:
        return None
    if m := re.fullmatch(r"(\d{4})-(\d+)", number):
        return int(m[1]), int(m[2])
    if m := re.fullmatch(r"(\d+)/(\d{4})", number):
        return int(m[2]), int(m[1])
    if number.isdigit():
        return None, int(number)
    return None


@dataclass
class Records:
    vendors: dict = field(default_factory=dict)      # uid -> row dict
    blacklist: list = field(default_factory=list)
    paid: dict = field(default_factory=dict)         # vendor_key -> list of paid rows

    @classmethod
    def load(cls, path: Path | str) -> Records:
        db = sqlite3.connect(path)
        cols = ["vendor_key", "uid", "name", "iban", "street", "house_number", "zip", "city", "country"]
        vendors = {r[1]: dict(zip(cols, r)) for r in db.execute(f"select {','.join(cols)} from vendors")}
        blacklist = [dict(zip(["name", "uid", "iban", "reason"], r))
                     for r in db.execute("select name, uid, iban, reason from blacklist")]
        paid: dict = {}
        for r in db.execute("select vendor_key, invoice_number, issued_on, total, currency from paid_invoices"):
            paid.setdefault(r[0], []).append(dict(zip(["vendor_key", "number", "issued_on", "total", "currency"], r)))
        db.close()
        return cls(vendors, blacklist, paid)


def reasons(ex: dict, records: Records, extras: dict | None = None, seen: set | None = None) -> list[str]:
    """All reasons not to pay. Empty list means pay.

    extras: optional fields read off the invoice beyond the schema: vat_amount, vat_rate.
    seen:   (uid, number) pairs already decided in this batch, to catch duplicates.
    """
    extras = extras or {}
    out: list[str] = []
    issuer = ex.get("issuer") or {}
    addr = issuer.get("address") or {}
    pay = ex.get("payment") or {}
    uid, iban, number = issuer.get("uid"), compact(pay.get("iban")), ex.get("number")
    total, subtotal = ex.get("total"), ex.get("subtotal")

    # 1. Vendor must be known.
    vendor = records.vendors.get(uid) if uid else None
    if not uid:
        out.append("vendor: no UID on the invoice")
    elif not uid_ok(uid):
        out.append("vendor: UID check digit invalid")
    elif vendor is None:
        out.append("vendor: UID not in Elsinore's vendors")

    # 2. IBAN must be present, valid, the one on file and of the vendor's country.
    if not iban:
        out.append("iban: missing")
    elif not iban_ok(iban):
        out.append("iban: check digits invalid")
    else:
        if vendor and vendor["iban"] and compact(vendor["iban"]) != iban:
            out.append("iban: differs from the IBAN on file")
        if addr.get("country") and iban[:2] != addr["country"]:
            out.append(f"iban: country {iban[:2]} differs from vendor country {addr['country']}")

    # 3. Blacklist: UID, IBAN or name.
    for b in records.blacklist:
        if b["uid"] == uid or (iban and compact(b["iban"]) == iban) or (
                issuer.get("name") and _norm_name(b["name"]) == _norm_name(issuer.get("name"))):
            out.append(f"blacklist: {b['reason']}")

    # 4. Not paid already, not twice in this batch.
    if vendor and number:
        for p in records.paid.get(vendor["vendor_key"], []):
            if _norm_name(p["number"]) == _norm_name(number):
                out.append(f"duplicate: already paid on invoice {p['number']}")
                break
    if seen is not None and uid and number:
        if (uid, _norm_name(number)) in seen:
            out.append("duplicate: same invoice twice in this batch")
        seen.add((uid, _norm_name(number)))

    # 5. Number and total must be printed.
    if not number:
        out.append("missing: invoice number")
    if total is None:
        out.append("missing: total")

    # 6. Total cannot exceed subtotal + standard VAT (a misplaced decimal point, mostly).
    if total is not None and subtotal:
        if total / subtotal - 1 > STANDARD_VAT + 0.0005:
            out.append(f"amount: total {total} is more than subtotal {subtotal} + 8.1% VAT")
        if total < subtotal - 0.01:
            out.append("amount: total below subtotal")

    # 7. A foreign vendor bills in EUR.
    if ex.get("currency") == "CHF" and addr.get("country") not in (None, "CH", "LI"):
        out.append(f"currency: CHF from a vendor in {addr.get('country')}")

    # 8. Invoice number must fit the vendor's paid sequence.
    s = _seq(number)
    if vendor and s and ex.get("issued_on"):
        if s[0] is not None and s[0] != int(ex["issued_on"][:4]):
            out.append("numbering: year in invoice number differs from issue year")
        for p in records.paid.get(vendor["vendor_key"], []):
            ps = _seq(p["number"])
            if not ps or ps[0] != s[0]:
                continue
            if (p["issued_on"] < ex["issued_on"] and ps[1] > s[1]) or (p["issued_on"] > ex["issued_on"] and ps[1] < s[1]):
                out.append(f"numbering: out of sequence with paid invoice {p['number']}")
                break

    # 9. The invoice's own VAT arithmetic must hold.
    vat_amount, vat_rate = extras.get("vat_amount"), extras.get("vat_rate")
    if subtotal and total is not None:
        if vat_amount is not None and abs(subtotal + vat_amount - total) > 0.05:
            out.append(f"arithmetic: subtotal {subtotal} + VAT {vat_amount} != total {total}")
        if vat_amount is not None and vat_rate:
            expected = subtotal * vat_rate
            # mixed rates make a single-rate check loose; only flag clear errors
            if abs(expected - vat_amount) > max(1.0, 0.02 * expected) and vat_amount < expected * 0.9:
                out.append(f"arithmetic: VAT {vat_amount} is not {vat_rate:.1%} of {subtotal}")
        if vat_rate and vat_rate > 0 and abs(total - subtotal) < 0.01:
            out.append(f"arithmetic: {vat_rate:.1%} VAT shown but total equals subtotal")
    return out


def decide(ex: dict | None, records: Records, extras: dict | None = None, seen: set | None = None) -> tuple[str, list[str]]:
    if not ex:
        return "not_pay", ["no extraction"]
    r = reasons(ex, records, extras, seen)
    return ("not_pay" if r else "pay"), r
