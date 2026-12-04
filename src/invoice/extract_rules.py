"""Deterministic field candidates from OCR text.

This does not give the final answers: it proposes candidates, with the evidence for each
(label seen, checksum passed, arithmetic consistent), which Apertus then uses alongside
the page images. Run on its own it is the no-LLM baseline that every Apertus version is
measured against.
"""

from __future__ import annotations

import re
from datetime import date

from .checks import (
    IBAN_LENGTHS,
    TO_DIGIT,
    clean_iban,
    clean_uid,
    compact,
    repair_qr_reference,
    rf_reference_ok,
)

ELSINORE_UID_DIGITS = "030006295"
ELSINORE_WORDS = ("ELSINORE", "AUSTRASSE")

MONTHS = {
    # de / fr / it / en, accents removed because OCR drops them
    "januar": 1, "janvier": 1, "gennaio": 1, "january": 1, "jan": 1,
    "februar": 2, "fevrier": 2, "febbraio": 2, "february": 2, "feb": 2,
    "marz": 3, "maerz": 3, "mars": 3, "marzo": 3, "march": 3, "mar": 3,
    "april": 4, "avril": 4, "aprile": 4, "apr": 4,
    "mai": 5, "maggio": 5, "may": 5,
    "juni": 6, "juin": 6, "giugno": 6, "june": 6, "jun": 6,
    "juli": 7, "juillet": 7, "luglio": 7, "july": 7, "jul": 7,
    "august": 8, "aout": 8, "agosto": 8, "aug": 8,
    "september": 9, "septembre": 9, "settembre": 9, "sep": 9, "sept": 9,
    "oktober": 10, "octobre": 10, "ottobre": 10, "october": 10, "oct": 10, "okt": 10,
    "november": 11, "novembre": 11, "nov": 11,
    "dezember": 12, "decembre": 12, "dicembre": 12, "december": 12, "dec": 12, "dez": 12,
}

LABELS = {
    "number": ["rechnungsnummer", "rechnungs-nr", "rechnung nr", "faktura-nr", "faktura nr", "beleg-nr", "beleg nr",
               "n' facture", "n° facture", "no facture", "n facture", "facture n'", "facture n°", "facture no",
               "numero fattura", "fattura n.", "fattura n", "n. fattura", "nr. fattura",
               "invoice no", "invoice number", "invoice #", "document no", "inv no", "rechnung", "facture", "fattura",
               "invoice"],
    "issued_on": ["rechnungsdatum", "date de facturation", "date de facture", "date facture", "date d'emission",
                  "date d emission", "data emissione", "data fattura", "data documento", "invoice date", "issue date",
                  "date of issue", "emissione", "datum", "date", "data", "dated"],
    "due_on": ["fallig am", "falligkeit", "faellig", "zahlbar bis", "faelligkeitsdatum", "date d'echeance",
               "date d echeance", "echeance", "data di scadenza", "scadenza", "due date", "due by", "payment due",
               "due on", "pay by", "payable by", "payable until", "zahlbar bis", "bis", "scadenza"],
    "subtotal": ["total netto", "nettobetrag", "zwischentotal", "total ht", "montant net", "sous-total", "sous total",
                 "total hors", "totale imponibile", "imponibile", "subtotal", "net amount", "total excl", "net total",
                 "netto"],
    "total": ["zu bezahlen", "gesamtbetrag", "rechnungsbetrag", "total a payer", "total ttc", "montant total",
              "montant du", "totale fattura", "totale da pagare", "invoice total", "total due", "amount due",
              "total chf", "total eur", "totale", "total"],
    "vat_amount": ["mwst-betrag", "steuerbetrag", "mwst", "tva", "iva", "vat amount", "tax", "imposta"],
}

COUNTRY_WORDS = {
    "schweiz": "CH", "suisse": "CH", "svizzera": "CH", "switzerland": "CH", "liechtenstein": "LI",
    "deutschland": "DE", "germany": "DE", "allemagne": "DE", "germania": "DE",
    "osterreich": "AT", "oesterreich": "AT", "austria": "AT", "autriche": "AT",
    "france": "FR", "frankreich": "FR", "francia": "FR", "monaco": "MC",
    "belgique": "BE", "belgie": "BE", "belgium": "BE", "belgien": "BE", "belgio": "BE",
    "luxembourg": "LU", "luxemburg": "LU", "lussemburgo": "LU",
    "nederland": "NL", "netherlands": "NL", "niederlande": "NL", "pays-bas": "NL", "paesi bassi": "NL",
    "italia": "IT", "italy": "IT", "italien": "IT", "italie": "IT", "san marino": "SM",
    "ireland": "IE", "irland": "IE", "irlande": "IE", "eire": "IE",
    "espana": "ES", "spain": "ES", "spanien": "ES", "espagne": "ES", "spagna": "ES",
    "portugal": "PT", "portogallo": "PT", "suomi": "FI", "finland": "FI", "finnland": "FI",
    "malta": "MT", "greece": "GR", "griechenland": "GR", "grece": "GR", "grecia": "GR", "hellas": "GR",
}
ZIP_PREFIX = {"CH": "CH", "LI": "LI", "D": "DE", "A": "AT", "F": "FR", "I": "IT", "B": "BE", "L": "LU", "NL": "NL"}

LEGAL_FORMS = r"(AG|GmbH|SA|S\.A\.|Sàrl|Sarl|SARL|Sagl|SNC|S\.n\.c\.|S\.r\.l\.s?\.?|S\.p\.A\.|S\.a\.s\.|KG|e\.K\.|BV|B\.V\.|N\.V\.|NV|DAC|Ltd|Limited|Lda\.?|Oy|SASU|SAS|GbR|OHG|SE|Unipessoal Lda\.)"


def strip_accents(s: str) -> str:
    import unicodedata
    return "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn")


def all_lines(doc: dict) -> list[str]:
    return [l for p in doc.get("pages", []) for l in p.get("lines", [])]


# ---------------------------------------------------------------- amounts

AMOUNT_RE = re.compile(r"(?<![\d.,'’])(\d{1,3}(?:[ '’*.,]\d{3})+[.,]\d{2}|\d+[.,]\d{2})(?![\d%])")
RATE_RE = re.compile(r"\b\d{1,2}[.,]\s?\d{1,2}\s?%|\b(?:8[.,\s]1|2[.,\s]6|3[.,\s]8|7[.,\s]7)9?\s?%?(?=\s+(?:sur|auf|di|on|of|su)\b)", re.IGNORECASE)


def parse_amount(s: str) -> float | None:
    """'66'847.31', '7.500,75', '71 013.68', '24*625.00' -> float."""
    s = s.strip().replace("’", "'").replace("*", "'")
    m = re.fullmatch(r"(\d{1,3}(?:[ '.,]\d{3})*|\d+)[.,]\s?(\d{2})", s)
    if not m:
        return None
    whole = re.sub(r"[ '.,]", "", m[1])
    return float(f"{whole}.{m[2]}")


def clean_amount_text(line: str) -> str:
    line = line.replace("’", "'").replace("*", "'")
    line = re.sub(r"(\d)\s+([.,])\s*(\d{2})\b", r"\1\2\3", line)        # "760 .00" -> "760.00"
    line = re.sub(r"(\d)([.,])\s+(\d{2})\b", r"\1\2\3", line)            # "2108. 49" -> "2108.49"
    line = RATE_RE.sub(" ", line)                                          # drop VAT rates
    return line


def amounts_in(line: str) -> list[float]:
    out = []
    for m in AMOUNT_RE.finditer(clean_amount_text(line)):
        v = parse_amount(m[1])
        if v is not None:
            out.append(v)
    return out


def last_amount(line: str) -> list[float]:
    a = amounts_in(line)
    return a[-1:] if a else []


# ---------------------------------------------------------------- dates

def _mk(y: int, m: int, d: int) -> str | None:
    if y < 100:
        y += 2000
    try:
        return date(y, m, d).isoformat()
    except ValueError:
        return None


def dates_in(line: str) -> list[str]:
    out = []
    t = strip_accents(line).lower()
    for m in re.finditer(r"\b(\d{4})[-./](\d{1,2})[-./](\d{1,2})\b", t):
        out.append(_mk(int(m[1]), int(m[2]), int(m[3])))
    for m in re.finditer(r"\b(\d{1,2})\s?[-./]\s?(\d{1,2})\s?[-./]\s?(\d{4}|\d{2})\b", t):
        out.append(_mk(int(m[3]), int(m[2]), int(m[1])))
    for m in re.finditer(r"\b(\d{1,2})\.?\s+([a-z]{3,10})\.?\s+(\d{4})\b", t):
        if m[2] in MONTHS:
            out.append(_mk(int(m[3]), MONTHS[m[2]], int(m[1])))
    for m in re.finditer(r"\b([a-z]{3,10})\.?\s+(\d{1,2}),?\s+(\d{4})\b", t):
        if m[1] in MONTHS:
            out.append(_mk(int(m[3]), MONTHS[m[1]], int(m[2])))
    return [d for d in out if d and "2020" <= d[:4] <= "2030"]


def _labelled(lines: list[str], labels: list[str], finder, window: int = 1) -> list[tuple[str, object]]:
    """Values found on a line containing a label (after it), or on the next lines."""
    found = []
    for i, line in enumerate(lines):
        low = strip_accents(line).lower()
        for lab in labels:
            m = re.search(r"(?<![a-z])" + re.escape(lab) + r"(?![a-z])", low)
            if not m:
                continue
            pos = m.start()
            after = line[pos + len(lab):]
            vals = finder(after) or []
            if not vals:
                for j in range(1, window + 1):
                    if i + j < len(lines):
                        vals = finder(lines[i + j]) or []
                        if vals:
                            break
            for v in vals[:1]:
                found.append((lab, v))
            break
    return found


# ---------------------------------------------------------------- identifiers

def find_ibans(text: str) -> list[tuple[str, bool]]:
    out = []
    flat = re.sub(r"[^\w]", " ", text)
    # OCR writes "Ch65 3176 ..." in lower case
    flat = re.sub(r"\b([A-Za-z]{2})(?=\s?[0-9OIlSB]{2}\s?\d{4})", lambda m: m[1].upper(), flat)
    for m in re.finditer(r"\b([A-Z][A-Z0-9]\s?[0-9OIlSB]{2}(?:\s?[A-Z0-9]){10,30})", flat):
        raw = compact(m[1])
        cc = raw[:2].replace("0", "O").replace("1", "I")
        if cc not in IBAN_LENGTHS:
            continue
        n = IBAN_LENGTHS[cc]
        if len(raw) < n:
            continue
        iban, ok = clean_iban(raw[:n])
        out.append((iban, ok))
    return out


def find_uids(text: str) -> list[tuple[str, bool]]:
    out = []
    for m in re.finditer(r"CHE[\s\-.:]*([0-9OIlSB]{3})[\s.\-,]*([0-9OIlSB]{3})[\s.\-,]*([0-9OIlSB]{3})", text, re.IGNORECASE):
        uid, ok = clean_uid("".join(m.groups()))
        if uid and re.sub(r"\D", "", uid) != ELSINORE_UID_DIGITS:
            out.append((uid, ok))
    return out


def find_references(lines: list[str]) -> list[tuple[str, bool]]:
    out = []
    text = "\n".join(lines)
    for m in re.finditer(r"\bRF\s?[0-9SOIlB]{2}(?:\s?[A-Z0-9]{1,4}){1,6}", text):
        s = compact(m[0])
        s = "RF" + "".join(TO_DIGIT.get(c, c) for c in s[2:4]) + s[4:]  # "RFS1" -> "RF51"
        for cut in range(len(s), 5, -1):  # longest valid prefix (OCR may glue text)
            if rf_reference_ok(s[:cut]):
                out.append((s[:cut], True))
                break
    joined = re.sub(r"\n(?=\d{5}\b)", " ", text)  # reference split over two lines
    for m in re.finditer(r"(?<!\d)(\d{2}(?:\s?\d{5}){5})(?!\d)", joined):
        raw = compact(m[1])
        fixed = repair_qr_reference(raw)
        out.append((fixed or raw, fixed is not None))
    return out


# ---------------------------------------------------------------- vendor block

CONTACT_CUT = re.compile(r"\s+(?:E-?mail|E-?Mail|T[ée]l\b|Tel\b|Te\d|Phone|Courriel|Site\b|Web\b|W\s|www|Mail\b|Man\b|"
                         r"Fax\b|T\s?\+|\+\d|T\s?0\d|Telefono|Telephone|[\w.\-]+@)", re.IGNORECASE)


def cut_contact(line: str) -> str:
    return CONTACT_CUT.split(line, maxsplit=1)[0].strip(" ,;·|")


def vendor_block(lines: list[str]) -> dict:
    """Name and address of the issuer: the first address block that is not Elsinore's."""
    res = {"name": None, "street": None, "house_number": None, "zip": None, "city": None, "country": None}
    head = lines[:25]
    for i, line in enumerate(head):
        if any(w in line.upper() for w in ELSINORE_WORDS):
            continue
        part = cut_contact(line)
        m = re.search(r"^(.*?\b" + LEGAL_FORMS + r")(?=$|\s|,)", part)
        if m and len(m[1]) < 70:
            name = dedupe_logo(m[1].strip(" ,;"))
            res["name"] = name
            for nxt in head[i + 1:i + 6]:
                if any(w in nxt.upper() for w in ELSINORE_WORDS):
                    break
                parse_address_line(strip_prefix(cut_contact(nxt), name), res)
            break
    return res


def dedupe_logo(name: str) -> str:
    """'Minho Beverages Minho Beverages Lda.' -> 'Minho Beverages Lda.' (logo text before the name)."""
    words = name.split()
    for k in range(len(words) // 2, 0, -1):
        if words[:k] == words[k:2 * k] and len(words) > 2 * k:
            return " ".join(words[k:])
    return name


def strip_prefix(line: str, name: str | None) -> str:
    """Drop logo initials ('HC Zelgstrasse 5') or the company name glued before a street."""
    s = line.strip()
    if name:
        first = " ".join(name.split()[:2])
        if first and s.lower().startswith(first.lower() + " "):
            s = s[len(first):].strip()
        elif name.split() and s.split() and s.split()[0] == name.split()[0] and len(s.split()) > 2:
            s = " ".join(s.split()[1:])
    m = re.match(r"^(?:[A-Z]{1,3}|[a-z])\s+([A-ZÀ-Ý][a-zà-ÿ].*)$", s)
    if m and not re.match(r"^(?:CH|D|A|F|I|B|L|NL)\s*-?\s*\d", s):
        s = m[1]
    return s


def parse_address_line(line: str, res: dict) -> None:
    s = line.strip()
    low = strip_accents(s).lower().strip(" .,")
    if low in COUNTRY_WORDS and not res["country"]:
        res["country"] = COUNTRY_WORDS[low]
        return
    m = re.match(r"^(?:([A-Z]{1,2})\s?-\s?)?(\d{4,5}(?:-\d{3})?)\s+([A-Za-zÀ-ÿ'’ .\-]+?)\s*$", s)
    if m and not res["zip"]:
        if m[1] and m[1] in ZIP_PREFIX and not res["country"]:
            res["country"] = ZIP_PREFIX[m[1]]
        res["zip"], res["city"] = m[2], m[3].strip()
        return
    # street + number ("Rue du Nord 120", "Via Milano, 150", "13, Rue X", "Rua da Igreja, 13")
    m = re.match(r"^([A-Za-zÀ-ÿ'’ .\-]+?),?\s+(\d+[a-zA-Z]?(?:[-/]\d+[a-zA-Z]?)?)$", s)
    if m and not res["street"]:
        res["street"], res["house_number"] = m[1].strip(" ,"), m[2]
        return
    m = re.match(r"^(\d+[a-zA-Z]?),?\s+([A-Za-zÀ-ÿ'’ .\-]+)$", s)
    if m and not res["street"]:
        res["street"], res["house_number"] = m[2].strip(" ,"), m[1]


# ---------------------------------------------------------------- main

def extract(doc: dict) -> tuple[dict, dict]:
    """(extraction in the competition schema, extras with evidence and candidates)."""
    lines = all_lines(doc)
    text = "\n".join(lines)
    extras: dict = {"candidates": {}}

    # payment: IBAN and reference, preferring values that pass their check digits
    ibans = find_ibans(text)
    extras["candidates"]["iban"] = ibans
    iban = next((i for i, ok in ibans if ok), ibans[0][0] if ibans else None)

    refs = find_references(lines)
    extras["candidates"]["reference"] = refs
    reference = next((r for r, ok in refs if ok), None)

    uids = find_uids(text)
    extras["candidates"]["uid"] = uids
    uid = next((u for u, ok in uids if ok), uids[0][0] if uids else None)

    # amounts: the payment slip prints the amount in clean type; labels give the rest;
    # then pick the (subtotal, VAT, total) triple that adds up.
    slip_amounts = []
    for i, line in enumerate(lines):
        if re.search(r"(?i)(w.hrung|monn\w{2,3}\b|valuta|currency)", line):
            for nxt in lines[i:i + 3]:
                t = re.sub(r"(\d) (\d{3})\b", r"\1\2", nxt)
                # "CHF 326 82": the decimal point lost on the slip
                t = re.sub(r"(?i)\b(CHF|EUR|Che)\s+(\d+) (\d{2})\b(?![.,]\d)", r"\1 \2.\3", t)
                slip_amounts += [a for a in amounts_in(t) if a > 0]
    totals = [v for _, v in _labelled(lines, LABELS["total"], last_amount)]
    subtotals = [v for _, v in _labelled(lines, LABELS["subtotal"], last_amount)]
    vats = [v for _, v in _labelled(lines, LABELS["vat_amount"], last_amount)]
    extras["candidates"].update(total=totals, slip_amount=slip_amounts, subtotal=subtotals, vat_amount=vats)

    every = sorted({a for l in lines for a in amounts_in(l)} | set(slip_amounts), reverse=True)
    total_pref = slip_amounts[:1] + totals[::-1] + every
    subtotal, total, vat_amount, consistent = None, None, None, False
    for t in total_pref:
        best = None
        for s in subtotals + every:
            if s <= 0 or s > t:
                continue
            r = t / s - 1
            if r <= 0.0815 and (r >= 0.0005 or abs(t - s) < 0.005):
                v = round(t - s, 2)
                # evidence: subtotal labelled, VAT amount printed, total labelled or on the slip.
                # A zero-VAT pair (subtotal = total) only counts if the subtotal itself is labelled.
                score = (s in subtotals) * 2 + (v > 0 and v in every) * 2 + (t in totals or t in slip_amounts) * 2
                if v == 0 and s not in subtotals:
                    score = 0
                if best is None or score > best[0]:
                    best = (score, s, v)
        if best and best[0] >= 3:
            total, subtotal, vat_amount, consistent = t, best[1], best[2], True
            break
    if total is None:
        total = slip_amounts[0] if slip_amounts else (totals[-1] if totals else None)
        subtotal = subtotals[0] if subtotals else None
    extras["amounts_consistent"] = consistent
    # The printed VAT amount, for the invoice-arithmetic rule. Only trusted when read on a
    # line that also shows a VAT rate, i.e. a clear "VAT x% on base: amount" line.
    printed_vat = None
    for line in lines:
        low = strip_accents(line).lower()
        if re.search(r"\b(mwst|tva|iva|vat|steuerbetrag|imposta)\b", low) and re.search(r"\d\s?[.,]\s?\d\s?%", line):
            a = amounts_in(line)
            if a and subtotal and a[-1] < subtotal:
                printed_vat = a[-1]
                break
    extras["vat_amount"] = printed_vat
    rates = re.findall(r"(\d{1,2}[.,]\d)\s?%", text)
    extras["vat_rate"] = float(rates[0].replace(",", ".")) / 100 if rates else None

    # currency
    cur_hits = re.findall(r"\b(CHF|EUR|Fr\.|SFr\.|€)", text, re.IGNORECASE)
    norm_cur = ["EUR" if c.upper() in ("EUR", "€") else "CHF" for c in cur_hits]
    currency = max(set(norm_cur), key=norm_cur.count) if norm_cur else None
    if iban and not cur_hits:
        currency = "CHF" if iban.startswith(("CH", "LI")) else "EUR"

    # dates
    issued = _labelled(lines, LABELS["issued_on"], dates_in)
    due = _labelled(lines, LABELS["due_on"], dates_in)
    # labels printed after (or split around) their value: "DATA / 11 maggio 2025 / EMISSIONE"
    for i, line in enumerate(lines):
        low = strip_accents(line).lower().strip()
        if i and low in ("emissione", "data emissione", "date", "datum") and not dates_in(line):
            issued += [("(label below)", d) for d in dates_in(lines[i - 1])[:1]]
        if i and low in ("scadenza", "echeance", "faelligkeit", "falligkeit") and not dates_in(line):
            due += [("(label below)", d) for d in dates_in(lines[i - 1])[:1]]
    # "Lisboa, 10-10-2024" / "Basel, 3. Mai 2025": place and date heading the letter
    if not issued:
        for line in lines[:40]:
            m = re.match(r"^[A-ZÀ-Ý][\w\s.'’\-]{1,30},\s+(.*)$", line.strip())
            if m and (d := dates_in(m[1])) and len(m[1]) < 25:
                issued.append(("(place, date)", d[0]))
                break
    extras["candidates"].update(issued_on=issued, due_on=due)
    issued_on = issued[0][1] if issued else None
    due_on = next((d for _, d in due if not issued_on or d >= issued_on), None)

    # invoice number
    def number_finder(s: str):
        s = re.sub(r"^[\s:.#°'n]*", "", s, flags=re.IGNORECASE)
        m = re.match(r"([A-Z0-9][A-Z0-9/\-._]{1,20})", s, re.IGNORECASE)
        if not m:
            return []
        v = m[1].rstrip(".-_/")
        if not re.search(r"\d", v) or dates_in(v) or re.fullmatch(r"\d{1,2}[./]\d{1,2}[./]\d{2,4}", v):
            return []  # a date, not an invoice number
        if re.fullmatch(r"(19|20)\d{2}", v) or len(re.sub(r"\D", "", v)) < 2:
            return []
        return [v]
    nums = _labelled(lines, LABELS["number"], number_finder)
    extras["candidates"]["number"] = nums
    number = nums[0][1] if nums else None

    vb = vendor_block(lines)
    if not vb["country"] and iban:
        vb["country"] = iban[:2] if iban[:2] in COUNTRY_WORDS.values() else None

    extraction = {
        "number": number,
        "issued_on": issued_on,
        "due_on": due_on,
        "currency": currency,
        "issuer": {
            "name": vb["name"],
            "address": {k: vb[k] for k in ("street", "house_number", "zip", "city", "country")},
            "uid": uid,
        },
        "subtotal": subtotal,
        "total": total,
        "payment": {"iban": iban, "reference": reference},
    }
    return extraction, extras
