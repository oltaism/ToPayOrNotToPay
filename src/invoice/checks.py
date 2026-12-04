"""Deterministic checks for identifiers, and repair of typical OCR confusions.

Every identifier on these invoices follows a public standard with a check digit:
IBAN (ISO 13616, mod 97), Swiss UID (CHE, mod 11), Swiss QR reference (mod 10
recursive) and creditor reference RF (ISO 11649, mod 97). A misread character almost
always breaks the check, so a value that passes is very likely read right, and a
value that fails can often be repaired by undoing one OCR confusion.
"""

from __future__ import annotations

import itertools
import re

# What OCR tends to read instead of a digit, and the reverse.
TO_DIGIT = {"O": "0", "o": "0", "D": "0", "Q": "0", "I": "1", "l": "1", "i": "1", "|": "1",
            "Z": "2", "z": "2", "S": "5", "s": "5", "B": "8", "G": "6", "b": "6", "T": "7", "g": "9", "q": "9"}
DIGIT_SWAPS = {"0": "86", "1": "7", "3": "8", "5": "6", "6": "58", "7": "1", "8": "306", "9": "4"}

IBAN_LENGTHS = {"CH": 21, "LI": 21, "DE": 22, "AT": 20, "FR": 27, "MC": 27, "BE": 16, "LU": 20, "NL": 18,
                "IT": 27, "SM": 27, "IE": 22, "ES": 24, "PT": 25, "FI": 18, "MT": 31, "GR": 27}


def compact(s: str | None) -> str:
    return re.sub(r"[\s\-.]", "", s or "").upper()


def _mod97(s: str) -> int:
    return int("".join(str(int(ch, 36)) for ch in s)) % 97


def iban_ok(iban: str | None) -> bool:
    s = compact(iban)
    if len(s) < 15 or not re.fullmatch(r"[A-Z]{2}\d{2}[A-Z0-9]+", s):
        return False
    if s[:2] in IBAN_LENGTHS and len(s) != IBAN_LENGTHS[s[:2]]:
        return False
    return _mod97(s[4:] + s[:4]) == 1


def uid_ok(uid: str | None) -> bool:
    d = re.sub(r"\D", "", uid or "")
    if len(d) != 9:
        return False
    s = sum(int(a) * w for a, w in zip(d[:8], [5, 4, 3, 2, 7, 6, 5, 4]))
    c = (11 - s % 11) % 11
    return c != 10 and c == int(d[8])


def format_uid(uid: str) -> str:
    d = re.sub(r"\D", "", uid)
    return f"CHE-{d[0:3]}.{d[3:6]}.{d[6:9]}"


def qr_reference_ok(ref: str | None) -> bool:
    d = compact(ref)
    if not re.fullmatch(r"\d{27}", d):
        return False
    table = [0, 9, 4, 6, 8, 2, 7, 1, 3, 5]
    carry = 0
    for ch in d[:-1]:
        carry = table[(carry + int(ch)) % 10]
    return (10 - carry) % 10 == int(d[-1])


def rf_reference_ok(ref: str | None) -> bool:
    s = compact(ref)
    return bool(re.fullmatch(r"RF\d{2}[A-Z0-9]{1,21}", s)) and _mod97(s[4:] + s[:4]) == 1


def reference_ok(ref: str | None) -> bool | None:
    """True/False for structured references, None for free-form ones (nothing to check)."""
    s = compact(ref)
    if not s:
        return None
    if s.startswith("RF"):
        return rf_reference_ok(s)
    if s.isdigit() and len(s) == 27:
        return qr_reference_ok(s)
    return None


def _variants(s: str, positions: list[int], max_changes: int):
    """Strings with up to max_changes characters at the given positions replaced by look-alikes."""
    for k in range(1, max_changes + 1):
        for pos in itertools.combinations(positions, k):
            options = []
            for p in pos:
                ch = s[p]
                alts = set()
                if ch in TO_DIGIT:
                    alts.add(TO_DIGIT[ch])
                alts.update(DIGIT_SWAPS.get(ch, ""))
                options.append(sorted(alts - {ch}))
            for combo in itertools.product(*options):
                t = list(s)
                for p, c in zip(pos, combo):
                    t[p] = c
                yield "".join(t)


def clean_iban(raw: str | None) -> tuple[str | None, bool]:
    """(IBAN, valid). Only letter->digit OCR confusions are undone.

    Some invoices print an invalid IBAN on purpose (a fraud signal), and the right
    extraction is what is printed. So a digit is never changed to make the check pass:
    an IBAN that is still invalid is returned as read, flagged, for a second reading.
    """
    s = compact(raw)
    if not s:
        return None, False
    if iban_ok(s):
        return s, True
    country = s[:2].replace("0", "O").replace("1", "I")
    body = s[2:]
    if country in ("CH", "LI"):  # Swiss IBANs: all digits after the country code
        body = "".join(TO_DIGIT.get(c, c) for c in body)
    else:  # check digits are digits; the rest may hold letters (e.g. Italian CIN)
        body = "".join(TO_DIGIT.get(c, c) for c in body[:2]) + body[2:]
    fixed = country + body
    return fixed, iban_ok(fixed)


def guess_iban_repairs(iban: str) -> list[str]:
    """Valid IBANs one digit-confusion away. A hint for a second reading, never applied blindly."""
    s = compact(iban)
    return sorted({v for v in _variants(s, list(range(4, len(s))), 1) if iban_ok(v)})


def clean_uid(raw: str | None) -> tuple[str | None, bool]:
    """(UID formatted CHE-xxx.xxx.xxx, valid). Letter->digit confusions only, as for IBANs."""
    if not raw:
        return None, False
    d = "".join(TO_DIGIT.get(c, c) for c in re.sub(r"(?i)^\s*CHE", "", raw))
    d = re.sub(r"\D", "", d)
    if len(d) != 9:
        return None, False
    return format_uid(d), uid_ok(d)


def repair_qr_reference(raw: str | None) -> str | None:
    d = "".join(TO_DIGIT.get(c, c) for c in compact(raw))
    if qr_reference_ok(d):
        return d
    if len(d) == 27 and d.isdigit():
        fixes = {v for v in _variants(d, list(range(27)), 1) if qr_reference_ok(v)}
        if len(fixes) == 1:
            return fixes.pop()
    return None
