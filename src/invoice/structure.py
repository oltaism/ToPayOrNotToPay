"""Structured invoice: every value in its role, with evidence and validation.

Input: the OCR JSON of one invoice (ocr_output/<split>/<id>.json) and, if available, its PDF.
Output: one JSON object following schemas/structured_invoice.schema.json:
document, invoice, supplier, customer, line_items, tax_summary, totals, payment,
related_documents, notes, validation, evidence, diagnostics.

Principles
* Values are read, never invented: a value not found is null.
* Identifiers stay strings (leading zeros kept); money is a decimal string ("928.58")
  checked with Decimal arithmetic.
* Columns are separated before text is joined (invoice/layout.py).
* Repeated data (payment slip, QR code, footer) verifies the main value; a disagreement
  keeps both candidates and is reported, never silently resolved.
* A check that fails is reported with its type, severity and whether it looks like an
  OCR reading problem or an inconsistency printed on the invoice itself. A printed value
  is never changed to make a calculation come out right.

    uv run python -m invoice.structure --ocr ocr_output/train --pdfs data/train --ids docs/splits/dev_ids.txt --out structured/train
"""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from datetime import date
from decimal import Decimal, InvalidOperation
from pathlib import Path

from . import qrbill
from .checks import (
    IBAN_LENGTHS,
    TO_DIGIT,
    clean_iban,
    clean_uid,
    compact,
    iban_ok,
    reference_ok,
)
from .extract_rules import COUNTRY_WORDS, LEGAL_FORMS, ZIP_PREFIX, dates_in
from .layout import DPI, Page, Rereader, Segment, load_pages

ELSINORE = ("ELSINORE",)
ELSINORE_UID = "030006295"
CENT = Decimal("0.01")

# ------------------------------------------------------------------ text helpers


def plain(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn").lower()


MONEY_RE = re.compile(r"(?<![\d.,'’])-?(\d{1,3}(?:[ '’*.,]\d{3})+[.,]\d{2,5}|\d+[.,]\d{2,5})(?![\d%])")


def money(s: str) -> Decimal | None:
    """'66'847.31' / '7.500,75' / '71 013.68' / '0.00925' -> Decimal; None if not a clear amount."""
    s = s.strip().replace("’", "'").replace("*", "'")
    m = re.fullmatch(r"-?(\d{1,3}(?:[ '.,]\d{3})*|\d+)[.,](\d{2,5})", s)
    if not m:
        return None
    whole = re.sub(r"[ '.,]", "", m[1])
    try:
        v = Decimal(f"{whole}.{m[2]}")
    except InvalidOperation:
        return None
    return -v if s.startswith("-") else v


def money_tokens(text: str) -> list[tuple[Decimal, str, int]]:
    """(value, raw text, position) of every clear amount; VAT rates (with %) excluded."""
    t = text.replace("’", "'")
    t = re.sub(r"(\d)\s+([.,])\s*(\d{2})\b", r"\1\2\3", t)
    out = []
    for m in MONEY_RE.finditer(t):
        v = money(m[1])
        if v is not None:
            out.append((v, m[1], m.start()))
    return out


def fmt(d: Decimal | None) -> str | None:
    if d is None:
        return None
    q = d.quantize(CENT) if d == d.quantize(CENT) else d.normalize()
    s = format(q, "f")
    return s if "." in s else s + ".00"


def number_str(s: str) -> str | None:
    """Quantity: '36,00' -> '36.00', '87'500' -> '87500', '1.50' -> '1.50'."""
    s = s.strip().replace("’", "'")
    if re.fullmatch(r"\d{1,3}(?:'\d{3})+(?:[.,]\d+)?", s):
        s = s.replace("'", "")
    if re.fullmatch(r"\d+,\d+", s):
        s = s.replace(",", ".")
    return s if re.fullmatch(r"\d+(?:\.\d+)?", s) else None


def rate_in(text: str) -> Decimal | None:
    m = re.search(r"(\d{1,2})\s?[.,]\s?(\d{1,2})\s?%", text) or re.search(r"\b(\d{1,2})\s?%", text)
    if not m:
        return None
    return Decimal(f"{m[1]}.{m[2]}") if m.lastindex == 2 else Decimal(m[1])


def detect_language(text: str) -> str | None:
    t = plain(text)
    words = {
        "de": ["rechnung", "betrag", "zahlbar", "mwst", "datum", "menge", "besten dank", "bitte", "konto"],
        "fr": ["facture", "montant", "tva", "date de", "paiement", "quantite", "merci", "compte", "echeance"],
        "it": ["fattura", "importo", "iva", "scadenza", "pagamento", "quantita", "totale", "conto", "distinti"],
        "en": ["invoice", "amount", "vat", "due", "payment", "quantity", "total", "account", "thank you"],
    }
    scores = {k: sum(t.count(w) for w in v) for k, v in words.items()}
    best = max(scores, key=scores.get)
    return best if scores[best] > 0 else None


# ------------------------------------------------------------------ labels

LABELS = {
    "number": ["rechnungsnummer", "rechnungs-nr", "rechnung nr", "faktura-nr", "faktura nr", "beleg-nr",
               "n' facture", "n° facture", "no facture", "n facture", "facture n'", "facture n°", "facture no",
               "numero fattura", "fattura n.", "fattura n", "n. fattura", "invoice no", "invoice number",
               "invoice #", "document no", "rechnung", "facture", "fattura", "invoice"],
    "issue_date": ["rechnungsdatum", "date de facturation", "date de facture", "date facture", "date d'emission",
                   "date d emission", "data emissione", "data fattura", "data documento", "invoice date",
                   "issue date", "date of issue", "datum", "date", "data", "dated"],
    "due_date": ["fallig am", "falligkeit", "zahlbar bis", "date d'echeance", "date d echeance", "echeance",
                 "data di scadenza", "scadenza", "due date", "due by", "payment due", "pay by", "payable by", "bis"],
    "order_date": ["auftragsdatum", "bestelldatum", "date de commande", "commande du", "data ordine", "ordine del",
                   "order date", "ordered on"],
    "delivery_date": ["lieferdatum", "leistungsdatum", "date de livraison", "date de prestation", "data consegna",
                      "data prestazione", "delivery date", "date of supply", "service date"],
    "customer_account_number": ["kundennummer", "kunden-nr", "ihre kundennummer", "numero client", "n° client",
                                "ref. client", "codice cliente", "customer no", "customer number", "account no"],
    "handled_by": ["auskunft", "ihr ansprechpartner", "sachbearbeiter", "contact", "interlocuteur",
                   "pratica gestita da", "referente", "handled by", "your contact"],
    "order_number": ["auftrags-nr", "auftragsnummer", "bestellnummer", "bestell-nr", "bon de commande",
                     "n° de commande", "numero d'ordine", "ordine n", "purchase order", "order no", "po"],
    "delivery_note": ["lieferschein-nr", "lieferschein nr", "lieferschein", "n' de livraison", "n° de livraison",
                      "bon de livraison", "bolla n", "ddt n", "delivery note", "dispatch note"],
    "customer_reference": ["ihre referenz", "votre reference", "vs. riferimento", "vostro riferimento",
                           "your reference"],
    "subtotal": ["total netto", "nettobetrag", "zwischentotal", "total ht", "montant net", "sous-total", "sous total",
                 "totale imponibile", "imponibile", "subtotale", "subtotal", "net amount", "total excl", "net total",
                 "montant htva", "total htva", "montant hors tva", "total hors tva", "totale netto", "total net",
                 "netto"],
    "tax_amount": ["mwst-betrag", "steuerbetrag", "montant tva", "importo iva", "vat amount", "tax amount", "tax",
                   "mwst", "tva", "iva", "vat"],
    "total": ["gesamtbetrag", "rechnungsbetrag", "total ttc", "montant total", "importo totale", "totale fattura",
              "invoice total", "total incl", "total chf", "total eur", "totale", "total"],
    "amount_due": ["zu bezahlen", "zahlbetrag", "total a payer", "montant du", "totale da pagare", "importo da pagare",
                   "amount due", "total due", "balance due"],
    "amount_paid": ["bereits bezahlt", "anzahlung", "acompte", "deja paye", "gia pagato", "acconto", "amount paid",
                    "paid"],
    "discount": ["rabatt", "skonto", "remise", "rabais", "sconto", "discount"],
    "shipping": ["versandkosten", "versand", "fracht", "porto", "frais de port", "frais d'envoi", "spedizione",
                 "trasporto", "shipping", "freight"],
    "terms": ["zahlbar innert", "zahlungsfrist", "zahlungskonditionen", "zahlungsbedingungen", "delai de paiement",
              "paiement a", "conditions de paiement", "termini di pagamento", "condizioni di pagamento",
              "payment terms", "terms"],
}
TABLE_HEAD = {
    "qty": ["menge", "anzahl", "mng", "qte", "qty", "quantity", "quantite", "quantita", "qta"],
    "price": ["einzelpreis", "preis", "ansatz", "prix", "p.u", "prezzo", "rate", "unit price", "price"],
    "amount": ["betrag", "total", "gesamtpreis", "montant", "importo", "totale", "amount", "line total"],
    "desc": ["bezeichnung", "beschreibung", "artikel", "description", "libelle", "designation", "descrizione",
             "prestation", "particulars", "details", "leistung"],
}
UNITS = r"(?:stk|st|pc|pcs|pce|pz|pezzi|n\.|m²|m2|m3|m|km|kg|g|t|l|lt|h|std|hrs|hours|heures|ore|mt\.?|mese|mesi|month|months|mois|monat|monate|kwh|mwh|forf\.?|forfait|pausch\.?|psch|flat|lot|set|paket|unit|units|einheit|day|days|tag|tage|jour|jours|giorni|piece|pieces)"
DISPATCH_RE = re.compile(r"(bolla\s*n\.?|ddt\s*n?\.?|bon de livraison|n[°'] de livraison|delivery note|dispatch note|"
                         r"lieferschein(?:-nr\.?)?|ls\b|dn\b)\s*:?\s*([A-Z]{0,3}[\s-]?\d[\w\-]{2,})", re.IGNORECASE)
NOTE_CATEGORIES = [
    ("legal", r"gerichtsstand|for juridique|place of jurisdiction|foro competente|sede legale|registre du commerce|"
              r"handelsregister|rea\b|capitale sociale|registered office|amtsgericht"),
    ("payment_instruction", r"bitte (uberweisen|begleichen)|zahlbar|veuillez payer|payable|merci de (regler|payer)|"
                            r"si prega di pagare|pagabile|please (pay|transfer)|zahlungsfrist|delai de paiement"),
    ("delivery", r"lieferung|livraison|consegna|delivery|versand|spedizione"),
]


def match_label(text: str, labels: list[str]) -> tuple[str, int] | None:
    low = plain(text)
    for lab in labels:
        m = re.search(r"(?<![a-z])" + re.escape(lab) + r"(?![a-z])", low)
        if m:
            return lab, m.end()
    return None


# ------------------------------------------------------------------ the builder


class Builder:
    def __init__(self, doc_id: str, pages: list[Page], pdf: Path | None, ocr_file: str | None,
                 rereader: Rereader | None = None):
        self.id, self.pages, self.pdf, self.ocr_file = doc_id, pages, pdf, ocr_file
        self.rereader = rereader
        self.evidence: list[dict] = []
        self.issues: list[dict] = []
        self.rows = [(p.number, r) for p in pages for r in p.rows]  # reading order, all pages
        self.slip_start = self._find_slip()

    # ---- evidence and issues
    def ev(self, path: str, seg: Segment | list[Segment] | None, raw: str | None, value, method: str,
           conf: float | None = None):
        segs = [s for s in (seg if isinstance(seg, list) else [seg]) if s is not None]
        box = None
        if segs and all(s.box for s in segs):
            box = [min(s.box[0] for s in segs), min(s.box[1] for s in segs),
                   max(s.box[2] for s in segs), max(s.box[3] for s in segs)]
        confs = [s.conf for s in segs if s.conf is not None]
        self.evidence.append({
            "field_path": path,
            "page": segs[0].page if segs else None,
            "bbox": box,
            "raw_text": raw,
            "normalized_value": value,
            "confidence": conf if conf is not None else (round(min(confs), 3) if confs else None),
            "extraction_method": method,
        })

    def issue(self, field: str, kind: str, severity: str, origin: str, message: str, candidates=None):
        it = {"field": field, "type": kind, "severity": severity, "origin": origin, "message": message}
        if candidates is not None:
            it["candidates"] = candidates
        self.issues.append(it)

    # ---- regions
    def _find_slip(self) -> int:
        """Index in self.rows where the payment slip (Empfangsschein / Récépissé / Receipt) starts."""
        for i, (_, row) in enumerate(self.rows):
            t = plain(" ".join(s.text for s in row))
            if re.search(r"empfangsschein|recepisse|ricevuta|\breceipt\b|zahlteil|section paiement|"
                         r"sezione pagamento|payment part", t):
                return i
        return len(self.rows)

    def body_rows(self):
        return self.rows[:self.slip_start]

    def slip_rows(self):
        return self.rows[self.slip_start:]

    # ---- label/value lookup with columns respected
    def labelled(self, labels: list[str], parse, rows=None, first_only=True):
        """[(value, raw, [segments], label)] for each label found: value after the label in the
        same segment, else in the next segment to the right, else in the segment below."""
        rows = self.body_rows() if rows is None else rows
        found = []
        for ri, (_, row) in enumerate(rows):
            for si, seg in enumerate(row):
                hit = match_label(seg.text, labels)
                if not hit:
                    continue
                lab, end = hit
                # position in the original text roughly equals position in the plain text
                rest = seg.text[end:].lstrip(" :.#°'-")
                tries = [(rest, [seg])]
                if si + 1 < len(row):
                    tries.append((row[si + 1].text, [seg, row[si + 1]]))
                if ri + 1 < len(rows) and seg.box:
                    below = [s for s in rows[ri + 1][1] if s.box and s.box[0] < seg.box[2] and s.box[2] > seg.box[0]]
                    if below:
                        tries.append((below[0].text, [seg, below[0]]))
                for text, segs in tries:
                    v = parse(text) if text else None
                    if v is not None:
                        found.append((v, text, segs, lab))
                        break
                if found and first_only:
                    return found
        return found

    # ---------------------------------------------------------------- document
    def document(self) -> dict:
        text = " ".join(s.text for _, r in self.rows for s in r)
        t = plain(text)
        kind = None
        if re.search(r"gutschrift|avoir|nota di credito|credit note", t):
            kind = "credit_note"
        elif re.search(r"rechnung|facture|fattura|invoice|faktura", t):
            kind = "invoice"
        return {
            "id": self.id,
            "file": f"{self.id}.pdf",
            "type": kind,
            "page_count": len(self.pages),
            "language": detect_language(text),
            "coordinate_system": {
                "unit": "px", "dpi": DPI, "origin": "top-left", "bbox": "[x0, y0, x1, y1]",
                "pages": [{"page": p.number, "width": p.width, "height": p.height, "source": p.source}
                          for p in self.pages],
            },
        }

    # ---------------------------------------------------------------- parties
    def _address_lines(self, start_row: int, anchor: Segment, rows, max_rows: int = 6) -> list[Segment]:
        """Segments below `anchor` that line up with it (same column)."""
        out = []
        for _, row in rows[start_row + 1:start_row + 1 + max_rows]:
            cands = [s for s in row if s.box and anchor.box and abs(s.box[0] - anchor.box[0]) < 3 * max(anchor.h, 10)]
            if not cands:
                if out:
                    break
                continue
            out.append(cands[0])
        return out

    @staticmethod
    def parse_address(lines: list[str]) -> dict:
        a = {"street": None, "house_number": None, "postal_code": None, "city": None, "country": None}
        for raw in lines:
            s = re.sub(r"\s+", " ", raw).strip(" ,")
            low = plain(s).strip(" .")
            if low in COUNTRY_WORDS and not a["country"]:
                a["country"] = COUNTRY_WORDS[low]
                continue
            m = re.match(r"^(?:([A-Z]{1,2})\s?-\s?)?(\d{4,5}(?:-\d{3})?|[A-Z]\d{2}\s?[A-Z0-9]{4})\s+(.+)$", s)
            if m and not a["postal_code"] and not re.search(r"\d{3,}", m[3]):
                if m[1] in ZIP_PREFIX and not a["country"]:
                    a["country"] = ZIP_PREFIX[m[1]]
                a["postal_code"], a["city"] = m[2], m[3].strip()
                continue
            m = re.match(r"^(\D+?),?\s+(\d+[a-zA-Z]?(?:[-/]\d+[a-zA-Z]?)?)$", s) or None
            if m and not a["street"]:
                a["street"], a["house_number"] = m[1].strip(" ,"), m[2]
                continue
            m = re.match(r"^(\d+[a-zA-Z]?),?\s+(\D+)$", s)
            if m and not a["street"]:
                a["street"], a["house_number"] = m[2].strip(" ,"), m[1]
                continue
            if not a["street"] and re.search(r"(strasse|str\.|weg|gasse|platz|rue|route|chemin|avenue|via|viale|"
                                             r"piazza|corso|street|road|lane|rua|avenida|calle|odos|leoforos)", low):
                a["street"] = s
        return a

    def customer(self) -> dict:
        c = {"name": None, "department": None,
             "address": {"street": None, "postal_code": None, "city": None, "country": None},
             "vat_id": None, "customer_id": None}
        body = self.body_rows()
        for ri, (_, row) in enumerate(body):
            for seg in row:
                if "ELSINORE" in seg.text.upper() and not seg.used:
                    m = re.search(r"Elsinore\s+Re\w*\s+A\w", seg.text, re.IGNORECASE)
                    c["name"] = m[0] if m else seg.text
                    seg.used = True
                    self.ev("customer.name", seg, seg.text, c["name"], "block:recipient")
                    lines = self._address_lines(ri, seg, body)
                    texts = []
                    for s in lines:
                        if re.match(r"^(\d|CH|[A-Z]-?\d)", s.text) or plain(s.text).strip(". ") in COUNTRY_WORDS \
                                or re.search(r"strasse|rue|via|street", plain(s.text)):
                            texts.append(s)
                        elif c["department"] is None and not texts and not re.search(r"\d{3}", s.text):
                            c["department"] = s.text
                            s.used = True
                            self.ev("customer.department", s, s.text, s.text, "block:recipient")
                    a = self.parse_address([s.text for s in texts])
                    if a["house_number"] and a["street"]:
                        a["street"] = f"{a['street']} {a['house_number']}"
                    for k in ("street", "postal_code", "city", "country"):
                        c["address"][k] = a[k]
                    for s in texts:
                        s.used = True
                    for k in ("street", "postal_code", "city", "country"):
                        if a[k]:
                            src = next((s for s in texts if plain(a[k].split()[0]) in plain(s.text)), None)
                            self.ev(f"customer.address.{k}", src, src.text if src else None, a[k], "block:recipient")
                    break
            if c["name"]:
                break
        for _, row in self.rows:
            for seg in row:
                m = re.search(r"CHE[\s\-.:]*0[3O]0[\s.\-]*0[0O]6[\s.\-]*295", seg.text, re.IGNORECASE)
                if m:
                    c["vat_id"] = "CHE-030.006.295"
                    self.ev("customer.vat_id", seg, m[0], c["vat_id"], "regex:uid")
                    break
            if c["vat_id"]:
                break
        return c

    def supplier(self, qr: dict | None) -> dict:
        s = {"name": None, "address": {"street": None, "postal_code": None, "city": None, "country": None},
             "phone": None, "email": None, "website": None, "vat_id": None, "company_id": None}
        body = self.body_rows()
        head = [(i, r) for i, (pg, r) in enumerate(body) if pg == 1][:30]
        for ri, row in head:
            for seg in row:
                if "ELSINORE" in seg.text.upper():
                    continue
                part = re.split(r"\s+(?:E-?mail|T[ée]l|Tel|Phone|Telefono|Courriel|Web|Site|www)\b", seg.text)[0]
                m = re.search(r"^(.*?\b" + LEGAL_FORMS + r")(?=$|\s|,)", part)
                if m and len(m[1]) < 70:
                    name = m[1].strip(" ,;")
                    w = name.split()
                    for k in range(len(w) // 2, 0, -1):  # logo text repeated before the name
                        if w[:k] == w[k:2 * k] and len(w) > 2 * k:
                            name = " ".join(w[k:])
                            break
                    s["name"] = name
                    seg.used = True
                    self.ev("supplier.name", seg, seg.text, name, "block:letterhead")
                    lines = self._address_lines(ri, seg, body)
                    lines = [x for x in lines if "ELSINORE" not in x.text.upper()]
                    a = self.parse_address([x.text for x in lines])
                    if a["house_number"] and a["street"]:
                        a["street"] = f"{a['street']} {a['house_number']}"
                    for k in ("street", "postal_code", "city", "country"):
                        s["address"][k] = a[k]
                        if a[k]:
                            src = next((x for x in lines if plain(a[k].split()[0]) in plain(x.text)), None)
                            self.ev(f"supplier.address.{k}", src, src.text if src else None, a[k], "block:letterhead")
                    for x in lines:
                        x.used = True
                    break
            if s["name"]:
                break

        everything = [(seg, seg.text) for _, row in self.rows for seg in row]
        for seg, t in everything:
            if s["phone"] is None:
                m = re.search(r"(?:\bT[ée]l\.?|\bTel(?:efon[o]?)?\.?|\bPhone|\bT)\s*:?\s*(\+?\(?\d[\d\s()/.\-]{7,18}\d)", t)
                if m and "ELSINORE" not in t.upper():
                    s["phone"] = re.sub(r"\s+", " ", m[1]).strip()
                    self.ev("supplier.phone", seg, m[0], s["phone"], "regex:label_phone")
            if s["email"] is None:
                # 'E info@x.ch' / 'E-mail: info@x.ch': the label E is not part of the address
                m = re.search(r"(?:(?:E-?mail|Courriel|E)\s*:?\s*)?([A-Za-z0-9._%+\-]+@[A-Za-z0-9\-]+(?:\.[A-Za-z0-9\-]+)*\.[A-Za-z]{2,})", t)
                if m:
                    s["email"] = m[1]
                    self.ev("supplier.email", seg, m[0], s["email"], "regex:email")
            if s["website"] is None:
                m = re.search(r"\b(www\.[A-Za-z0-9\-]+(?:\.[A-Za-z0-9\-]+)*\.[A-Za-z]{2,})\b", t)
                if m:
                    s["website"] = m[1]
                    self.ev("supplier.website", seg, m[0], s["website"], "regex:website")
            if s["vat_id"] is None:
                m = re.search(r"CHE[\s\-.:]*([0-9OIlSB]{3})[\s.\-,]*([0-9OIlSB]{3})[\s.\-,]*([0-9OIlSB]{3})", t, re.IGNORECASE)
                if m:
                    uid, ok = clean_uid("".join(m.groups()))
                    if uid and re.sub(r"\D", "", uid) != ELSINORE_UID:
                        s["vat_id"] = uid
                        self.ev("supplier.vat_id", seg, m[0], uid, "regex:uid+check_digit" if ok else "regex:uid")
                        if not ok:
                            low_conf = seg.conf is not None and seg.conf < 0.9
                            self.issue("supplier.vat_id", "check_digit_invalid", "error",
                                       "possible_ocr_error" if low_conf else "document",
                                       f"UID {uid} fails its mod-11 check digit"
                                       + (" (low OCR confidence: re-read advised)" if low_conf else ""))
            if s["company_id"] is None:
                m = re.search(r"(?:P\.?\s?IVA|Partita IVA|NIF|USt-?Id(?:Nr)?\.?|TVA intracom\w*|BTW|KvK|RCS|"
                              r"N[°º]\s?TVA|VAT No\.?)\s*:?\s*([A-Z]{0,2}\s?[0-9A-Z][0-9A-Z .]{6,16}[0-9A-Z])", t)
                if m and not re.match(r"CHE", m[1], re.IGNORECASE):
                    s["company_id"] = re.sub(r"\s+", "", m[1])
                    self.ev("supplier.company_id", seg, m[0], s["company_id"], "regex:label_company_id")
        if s["email"] is None:
            for seg, t in everything:
                if re.search(r"(?i)e-?mail|courriel", t):
                    self.issue("supplier.email", "unreadable", "info", "possible_ocr_error",
                               "an e-mail label is printed but no valid address could be read", [t])
                    break

        # verification against the payment slip / QR code
        if qr and qr.get("creditor"):
            cr = qr["creditor"]
            if cr.get("name") and s["name"] and "�" not in cr["name"] and plain(cr["name"]) != plain(s["name"]):
                self.issue("supplier.name", "conflict", "warning",
                           "possible_ocr_error" if self._low_conf("supplier.name") else "document",
                           "the name on the letterhead differs from the QR code's creditor",
                           [s["name"], cr["name"]])
            if s["name"] is None and cr.get("name") and "�" not in cr["name"]:
                s["name"] = cr["name"]
                self.ev("supplier.name", None, None, cr["name"], "qr_code:creditor")
            qa = {"street": " ".join(x for x in (cr.get("street"), cr.get("house_number")) if x) or None,
                  "postal_code": cr.get("postal_code"), "city": cr.get("city"), "country": cr.get("country")}
            for k, qv in qa.items():
                if not qv or "�" in qv:  # OpenCV loses accented letters: not usable as text
                    continue
                cur = s["address"][k]
                if cur is None:
                    s["address"][k] = qv
                    self.ev(f"supplier.address.{k}", None, None, qv, "qr_code:creditor (letterhead unreadable)")
                elif plain(cur).replace(" ", "") != plain(qv).replace(" ", ""):
                    self.issue(f"supplier.address.{k}", "conflict", "warning",
                               "possible_ocr_error" if self._low_conf(f"supplier.address.{k}") else "document",
                               "the letterhead and the QR code's creditor address differ", [cur, qv])
        return s

    def _low_conf(self, path: str) -> bool:
        e = next((e for e in self.evidence if e["field_path"] == path), None)
        return bool(e and e["confidence"] is not None and e["confidence"] < 0.8)

    # ---------------------------------------------------------------- invoice header
    def invoice(self, qr: dict | None) -> tuple[dict, list[dict]]:
        inv = {"number": None, "issue_date": None, "due_date": None, "order_date": None, "delivery_date": None,
               "currency": None, "customer_account_number": None, "handled_by": None}

        def p_number(t):
            t = re.sub(r"^[\s:.#°'n]*", "", t, flags=re.IGNORECASE)
            m = re.match(r"([A-Z0-9][A-Z0-9/\-._]{1,20})", t, re.IGNORECASE)
            if not m:
                return None
            v = m[1].rstrip(".-_/")
            if not re.search(r"\d", v) or dates_in(v) or re.fullmatch(r"(19|20)\d{2}", v):
                return None
            return v

        def p_date(t):
            d = dates_in(t)
            return d[0] if d else None

        def p_id(t):
            m = re.match(r"\s*:?\s*([A-Z0-9][A-Z0-9/\-._]{2,20})", t, re.IGNORECASE)
            return m[1].rstrip(".") if m and re.search(r"\d", m[1]) else None

        def p_name(t):
            t = t.strip(" :")
            if not re.fullmatch(r"[A-ZÀ-Ý][\w.'’\- ]{1,40}", t) or re.search(r"\d", t):
                return None
            # the neighbour of a label may be another label ("Data emissione"), not a person
            if any(match_label(t, labs) for labs in LABELS.values()) or re.search(
                    r"\b(data|datum|date|nr|no|n°|numero|nummer|seite|page|pagina)\b", plain(t)):
                return None
            return t

        for key, parse, method in [("number", p_number, "label_value"), ("issue_date", p_date, "label_value:date_dmy"),
                                   ("due_date", p_date, "label_value:date_dmy"),
                                   ("order_date", p_date, "label_value:date_dmy"),
                                   ("delivery_date", p_date, "label_value:date_dmy"),
                                   ("customer_account_number", p_id, "label_value"),
                                   ("handled_by", p_name, "label_value")]:
            hits = self.labelled(LABELS[key], parse)
            if hits:
                v, raw, segs, lab = hits[0]
                inv[key] = v
                for sg in segs:
                    sg.used = True
                self.ev(f"invoice.{key}", segs, " ".join(s.text for s in segs), v, f"{method} ('{lab}')")
        if inv["issue_date"] is None:  # "Lisboa, 10-10-2024"
            for _, row in self.body_rows()[:40]:
                for seg in row:
                    m = re.match(r"^[A-ZÀ-Ý][\w\s.'’\-]{1,30},\s+(.{6,24})$", seg.text.strip())
                    if m and (d := dates_in(m[1])):
                        inv["issue_date"] = d[0]
                        self.ev("invoice.issue_date", seg, seg.text, d[0], "place_date_heading:date_dmy")
                        break
                if inv["issue_date"]:
                    break
        # a header date is checked: due on or after issue
        if inv["issue_date"] and inv["due_date"] and inv["due_date"] < inv["issue_date"]:
            self.issue("invoice.due_date", "date_order", "warning", "document",
                       f"due date {inv['due_date']} is before the issue date {inv['issue_date']}")

        # currency: printed codes, then the slip / QR
        text = " ".join(s.text for _, r in self.rows for s in r)
        hits = re.findall(r"\b(CHF|EUR|SFr\.|Fr\.|€)", text)
        norm = ["EUR" if h in ("EUR", "€") else "CHF" for h in hits]
        if norm:
            inv["currency"] = max(set(norm), key=norm.count)
            self.ev("invoice.currency", None, ", ".join(sorted(set(hits))), inv["currency"],
                    f"majority of {len(hits)} currency marks")
            if len(set(norm)) > 1:
                self.issue("invoice.currency", "conflict", "warning", "document",
                           "both CHF and EUR appear on the invoice", sorted(set(norm)))
        if qr and qr.get("currency"):
            if inv["currency"] and qr["currency"] != inv["currency"]:
                self.issue("invoice.currency", "conflict", "error", "document",
                           "the QR code's currency differs from the invoice", [inv["currency"], qr["currency"]])
            inv["currency"] = inv["currency"] or qr["currency"]
        if inv["customer_account_number"] is None:
            pass

        related = []
        for kind in ("order_number", "delivery_note", "customer_reference"):
            for v, raw, segs, lab in self.labelled(LABELS[kind], p_id, first_only=False)[:3]:
                if any(r["number"] == v for r in related):
                    continue  # repeated on another page: once only
                related.append({"type": {"order_number": "order", "delivery_note": "delivery_note",
                                         "customer_reference": "customer_reference"}[kind],
                                "number": v, "date": inv["order_date"] if kind == "order_number" else None})
                self.ev(f"related_documents[{len(related) - 1}].number", segs, raw, v, f"label_value ('{lab}')")
        return inv, related

    # ---------------------------------------------------------------- line items
    def _table_ranges(self):
        """Row index ranges of item tables (a header row with quantity and amount columns)."""
        body = self.body_rows()
        ranges, start = [], None
        for i, (_, row) in enumerate(body):
            t = plain(" ".join(s.text for s in row))
            heads = sum(any(re.search(r"(?<![a-z])" + re.escape(w) + r"(?![a-z])", t) for w in ws)
                        for ws in TABLE_HEAD.values())
            ends = re.search(r"(total|totale|netto|imponibile|subtotal|zwischentotal|montant net|recapitulatif|"
                             r"vat summary|mwst-satz|steuerbetrag|tax rate|riepilogo|net amount)", t)
            if heads >= 3 and len(row) >= 3:
                if start is not None:
                    ranges.append((start, i))
                start = i + 1
            elif start is not None and ends and not money_tokens(t)[:0] and i > start and \
                    not re.search(r"\d+\s*" + UNITS + r"\b", t):
                ranges.append((start, i))
                start = None
        if start is not None:
            ranges.append((start, len(body)))
        return ranges

    def line_items(self, currency: str | None) -> list[dict]:
        body = self.body_rows()
        items: list[dict] = []
        item_segs: list[list[Segment]] = []
        tax_codes = {}
        for _, row in body:  # legend "A = IVA 8,1%"
            t = " ".join(s.text for s in row)
            for m in re.finditer(r"\b([A-D])\s*=\s*(?:IVA|MWST|TVA|VAT)?\s*(\d{1,2}[.,]\d{1,2})\s*%", t):
                tax_codes[m[1]] = Decimal(m[2].replace(",", "."))
        for a, b in self._table_ranges():
            for _, row in body[a:b]:
                text = " ".join(s.text for s in row)
                dm = DISPATCH_RE.search(text)
                if dm and items and not self._looks_like_item(text):
                    d = dates_in(text)
                    note = {"number": re.sub(r"\s+", "", dm[2]), "date": d[0] if d else None}
                    if note not in items[-1]["dispatch_notes"]:
                        items[-1]["dispatch_notes"].append(note)
                        self.ev(f"line_items[{len(items) - 1}].dispatch_notes[{len(items[-1]['dispatch_notes']) - 1}]",
                                row, text, note, "table:dispatch_line")
                    for s in row:
                        s.used = True
                    continue
                item = self._parse_item(row, text, currency, tax_codes)
                if item:
                    items.append(item)
                    item_segs.append(row)
                    for s in row:
                        s.used = True
                elif items and not money_tokens(text) and len(text) < 60:
                    # continuation: description on the next line, or the article code below it
                    code = re.fullmatch(r"\s*([A-Z]{2,5}[- ]?\d{2,5})\s*", text)
                    if code and not items[-1]["product_code"]:
                        items[-1]["product_code"] = code[1]
                    elif not re.search(r"\d{2}[./-]\d{2}", text):
                        items[-1]["description"] = f"{items[-1]['description'] or ''} {text}".strip()
                    for s in row:
                        s.used = True
        for n, (it, segs) in enumerate(zip(items, item_segs)):
            for k in ("quantity", "unit_price", "net_amount", "description"):
                if it[k] is not None:
                    self.ev(f"line_items[{n}].{k}", segs, " ".join(s.text for s in segs), it[k], "table:row_parse")
            self._check_item(n, it, segs)
        return items

    @staticmethod
    def _looks_like_item(text: str) -> bool:
        return len(money_tokens(text)) >= 2

    def _parse_item(self, row, text, currency, tax_codes) -> dict | None:
        toks = money_tokens(text)
        if not toks:
            return None
        net_v, net_raw, net_pos = toks[-1]
        head = text[:net_pos]
        unit_price = None
        if len(toks) >= 2:
            unit_price = toks[-2][0]
            head = text[:toks[-2][2]]
        rate = rate_in(text)
        code_letter = re.search(r"\s([A-D])\s+[\d'.,]+\s*$", text[:net_pos + len(net_raw)])
        tax_code = code_letter[1] if code_letter else None
        if rate is None and tax_code in tax_codes:
            rate = tax_codes[tax_code]
        m_line = re.match(r"^\s*(\d{1,3})\s+(?=\D)", head)
        line_number = m_line[1] if m_line else None
        if m_line:
            head = head[m_line.end():]
        m_code = re.search(r"\b([A-Z]{2,5}-\s?\d{2,5}|[A-Z]{3}\d{3})\b", head)
        product_code = re.sub(r"\s", "", m_code[1]) if m_code else None
        if m_code:
            head = (head[:m_code.start()] + head[m_code.end():])
        m_qty = re.search(r"(\d{1,3}(?:'\d{3})+(?:[.,]\d+)?|\d+(?:[.,]\d+)?)\s*(" + UNITS + r")(?![a-z])", head, re.IGNORECASE)
        quantity = unit = None
        if m_qty:
            quantity, unit = number_str(m_qty[1]), m_qty[2]
            desc = (head[:m_qty.start()] + " " + head[m_qty.end():])
        else:
            m_q = re.search(r"(\d+(?:[.,]\d+)?)\s*$", head)
            if m_q:
                quantity = number_str(m_q[1])
                head = head[:m_q.start()]
            desc = head
        m_slash = re.search(r"/\s*(" + UNITS + r")\b", text[toks[-2][2]:] if len(toks) >= 2 else "", re.IGNORECASE)
        if m_slash and not unit:
            unit = m_slash[1]
        desc = re.sub(r"\s+[.,;:]\s*$", "", desc)
        desc = re.sub(r"\s{2,}", " ", re.sub(r"\b(CHF|EUR|Fr\.)\b|\b[A-D]\b(?=\s*$)|\d{1,2}[.,]\d{1,2}\s?%", " ", desc)).strip(" -·|")
        if not desc and not quantity:
            return None
        return {"line_number": line_number, "product_code": product_code, "description": desc or None,
                "quantity": quantity, "unit": unit, "unit_price": fmt(unit_price), "discount_amount": None,
                "tax_code": tax_code, "tax_rate_percent": fmt(rate) if rate is not None else None,
                "net_amount": fmt(net_v), "currency": currency, "dispatch_notes": []}

    def _check_item(self, n: int, it: dict, segs: list[Segment]):
        try:
            q, p, a = Decimal(it["quantity"]), Decimal(it["unit_price"]), Decimal(it["net_amount"])
        except (TypeError, InvalidOperation):
            return
        if abs(q * p - a) <= max(CENT, Decimal("0.005") * q):
            return
        # re-read the row at a higher resolution before reporting
        box = None
        if all(s.box for s in segs):
            box = [min(s.box[0] for s in segs), min(s.box[1] for s in segs),
                   max(s.box[2] for s in segs), max(s.box[3] for s in segs)]
        if self.rereader and box:
            text = " ".join(t for t, _ in self.rereader.read(segs[0].page, box))
            toks = money_tokens(text)
            if len(toks) >= 2:
                p2, a2 = toks[-2][0], toks[-1][0]
                if abs(q * p2 - a2) <= max(CENT, Decimal("0.005") * q):
                    it["unit_price"], it["net_amount"] = fmt(p2), fmt(a2)
                    self.ev(f"line_items[{n}].net_amount", segs, text, it["net_amount"], "reread_500dpi")
                    self.issue(f"line_items[{n}]", "ocr_corrected", "info", "ocr_error",
                               "quantity x price did not match the amount at 250 DPI; a 500 DPI re-read agrees",
                               [{"first_read": [fmt(p), fmt(a)], "reread": [fmt(p2), fmt(a2)]}])
                    return
        conf = min((s.conf for s in segs if s.conf is not None), default=None)
        origin = "possible_ocr_error" if (conf is not None and conf < 0.9) else "document"
        self.issue(f"line_items[{n}].net_amount", "arithmetic_mismatch", "warning", origin,
                   f"{it['quantity']} x {it['unit_price']} = {fmt(q * p)}, the line shows {it['net_amount']}",
                   [it["net_amount"], fmt(q * p)])

    # ---------------------------------------------------------------- tax and totals
    def tax_summary(self, items_rate_codes: dict) -> list[dict]:
        out = []
        vat_word = r"\b(mwst|tva|iva|vat|tax|steuer|imposta|ust)"
        prev = ""
        for _, row in self.body_rows():
            text = " ".join(s.text for s in row)
            t = plain(text)
            rate = rate_in(text)
            # the VAT keyword may be on the row itself or in the column header just above it
            has_word = re.search(vat_word, t) or re.search(vat_word, prev)
            prev = t
            if rate is None or not has_word:
                continue
            amounts = [v for v, _, _ in money_tokens(re.sub(r"\d{1,2}\s?[.,]\s?\d{1,2}\s?%", " ", text))]
            if len(amounts) < 2:
                continue
            # a summary row reads "rate  base  tax"; a neighbouring column (e.g. the totals block)
            # may repeat the tax on the same row, so take the first two amounts, not the last two
            base, tax = amounts[0], amounts[1]
            if tax > base:
                continue
            entry = {"tax_code": next((c for c, r in items_rate_codes.items() if r == rate), None),
                     "tax_rate_percent": fmt(rate), "taxable_amount": fmt(base), "tax_amount": fmt(tax)}
            if entry in out:  # repeated summary: once only
                continue
            out.append(entry)
            n = len(out) - 1
            self.ev(f"tax_summary[{n}]", row, text, entry, "row:rate+base+tax")
            expected = (base * rate / 100).quantize(CENT)
            if abs(expected - tax) > Decimal("0.05"):
                # read twice the same way (here and in the totals) -> printed that way
                seen_twice = sum(1 for _, r in self.body_rows()
                                 for v, _, _ in money_tokens(" ".join(s.text for s in r)) if v == tax) >= 2
                self.issue(f"tax_summary[{n}].tax_amount", "tax_mismatch", "error",
                           "document" if seen_twice else "possible_ocr_error",
                           f"{fmt(rate)}% of {fmt(base)} is {fmt(expected)}, the invoice shows {fmt(tax)}"
                           + (" (the same amount is printed elsewhere on the invoice)" if seen_twice else ""),
                           [fmt(tax), fmt(expected)])
        return out

    def totals(self, slip_amount: Decimal | None, qr_amount: Decimal | None) -> dict:
        tot = {k: None for k in ("subtotal_excluding_tax", "discount_amount", "shipping_amount", "other_charges",
                                 "tax_amount", "total_including_tax", "amount_paid", "amount_due")}
        ranges = self._table_ranges()
        start = ranges[-1][1] if ranges else 0
        area = self.body_rows()[start:]

        def last(text):
            t = re.sub(r"\d{1,2}\s?[.,]\s?\d{1,2}\s?%", " ", text)
            toks = money_tokens(t)
            if toks:
                return toks[-1][0]
            # whole amounts written the Swiss way next to a total label: "29'000.-", "29'000 ."
            m = re.search(r"(?<![\d.,'])(\d{1,3}(?:['’]\d{3})+|\d{2,})\s?\.\s?[-–]?\s*$", t.strip())
            return Decimal(re.sub(r"['’]", "", m[1])) if m else None

        for key, labels in [("subtotal_excluding_tax", "subtotal"), ("tax_amount", "tax_amount"),
                            ("total_including_tax", "total"), ("amount_due", "amount_due"),
                            ("amount_paid", "amount_paid"), ("discount_amount", "discount"),
                            ("shipping_amount", "shipping")]:
            # the totals block after the item table first; when the table swallowed it, the whole body
            for scope in (area, self.body_rows() if start else []):
                if tot[key] is not None:
                    break
                for ri, (_, row) in enumerate(scope):
                    text = " ".join(s.text for s in row)
                    for si, seg in enumerate(row):
                        hit = match_label(seg.text, LABELS[labels])
                        if not hit:
                            continue
                        if key == "total_including_tax" and match_label(seg.text, LABELS["subtotal"]):
                            continue
                        used = [seg]
                        if key == "tax_amount" and rate_in(text) and len(money_tokens(text)) >= 2:
                            v = last(text)
                        else:
                            v = last(seg.text[hit[1]:]) or (last(row[si + 1].text) if si + 1 < len(row) else None)
                            used += row[si + 1:si + 2]
                        if v is None and ri + 1 < len(scope) and seg.box:  # value printed under its label
                            below = [s for s in scope[ri + 1][1]
                                     if s.box and s.box[0] < seg.box[2] + seg.h and s.box[2] > seg.box[0] - seg.h]
                            if below and not rate_in(below[-1].text):
                                v = last(below[-1].text)
                                used = [seg, below[-1]]
                        if v is not None and tot[key] is None:
                            tot[key] = fmt(v)
                            self.ev(f"totals.{key}", used, " ".join(s.text for s in used), tot[key],
                                    f"label_value ('{hit[0]}')")
                            break
                        # a label without a value here (e.g. a column header): try the next segment
                    if tot[key] is not None:
                        break
        if tot["tax_amount"] is None and self._tax_rows:
            tot["tax_amount"] = fmt(sum(Decimal(t["tax_amount"]) for t in self._tax_rows))
            self.ev("totals.tax_amount", None, None, tot["tax_amount"], "sum of tax_summary")
        if tot["amount_due"] is None and slip_amount is not None:
            tot["amount_due"] = fmt(slip_amount)
            self.ev("totals.amount_due", None, None, tot["amount_due"], "payment_slip:amount")
        if tot["total_including_tax"] is None and tot["amount_due"] is not None and tot["amount_paid"] is None:
            tot["total_including_tax"] = tot["amount_due"]
            self.ev("totals.total_including_tax", None, None, tot["amount_due"], "from amount_due (nothing paid)")
        # several VAT rates: a labelled tax that equals one rate's amount only is a partial read;
        # the summary's sum is used when it makes subtotal + tax = total (both values are printed)
        if (len(self._tax_rows) > 1 and tot["tax_amount"] and tot["subtotal_excluding_tax"]
                and tot["total_including_tax"]):
            labelled = Decimal(tot["tax_amount"])
            summed = sum(Decimal(t["tax_amount"]) for t in self._tax_rows)
            sub_, total_ = Decimal(tot["subtotal_excluding_tax"]), Decimal(tot["total_including_tax"])
            if (labelled in {Decimal(t["tax_amount"]) for t in self._tax_rows} and summed != labelled
                    and abs(sub_ + summed - total_) <= CENT):
                tot["tax_amount"] = fmt(summed)
                self.ev("totals.tax_amount", None, None, tot["tax_amount"], "sum of tax_summary (several rates)")
                self.issue("totals.tax_amount", "candidate_replaced", "info", "ocr_error",
                           f"the value read next to the tax label ({fmt(labelled)}) is one rate only; "
                           f"the sum of all rates {fmt(summed)} makes subtotal + tax = total",
                           [fmt(labelled), fmt(summed)])
        # checks
        D = lambda k: Decimal(tot[k]) if tot[k] is not None else None
        sub, tax, total = D("subtotal_excluding_tax"), D("tax_amount"), D("total_including_tax")
        disc, ship, other = D("discount_amount") or 0, D("shipping_amount") or 0, D("other_charges") or 0
        if sub is not None and tax is not None and total is not None:
            exp = sub - disc + ship + other + tax
            if abs(exp - total) > CENT:
                # the total confirmed by the slip or the QR code and the tax printed the same way twice:
                # the numbers were read right, the document itself does not add up
                confirmed = total in {v for v in (slip_amount, qr_amount) if v is not None}
                tax_doc = any(i["field"].startswith("tax_summary") and i["origin"] == "document"
                              for i in self.issues)
                origin = ("document" if confirmed and (tax_doc or not self._low_conf("totals.tax_amount"))
                          else self._origin("totals.total_including_tax"))
                self.issue("totals.total_including_tax", "arithmetic_mismatch", "error", origin,
                           f"subtotal {fmt(sub)} + tax {fmt(tax)} = {fmt(exp)}, the invoice shows {fmt(total)}"
                           + (" (the total agrees with the payment slip / QR code)" if confirmed else ""),
                           [fmt(total), fmt(exp)])
        for name, v in (("payment slip", slip_amount), ("QR code", qr_amount)):
            due = D("amount_due")
            if v is not None and due is not None and v != due:
                self.issue("totals.amount_due", "conflict", "error", self._origin("totals.amount_due"),
                           f"the {name} amount {fmt(v)} differs from the amount due {fmt(due)}", [fmt(due), fmt(v)])
        return tot

    def _origin(self, path: str) -> str:
        return "possible_ocr_error" if self._low_conf(path) else "document"

    # ---------------------------------------------------------------- payment
    def payment(self, qr: dict | None, qr_box) -> tuple[dict, Decimal | None]:
        pay = {"terms": None, "iban": None, "bic": None, "bank_name": None, "payee": None, "reference": None,
               "additional_information": None, "qr_payload": None}
        everything = [(seg, seg.text) for _, row in self.rows for seg in row]
        # IBANs everywhere: body and slip
        found = []
        for seg, t in everything:
            flat = re.sub(r"\b([A-Za-z]{2})(?=\s?[0-9OIlSB]{2}\s?\d{4})", lambda m: m[1].upper(), t)
            for m in re.finditer(r"\b([A-Z]{2}\s?[0-9OIlSB]{2}(?:\s?[A-Z0-9]){10,30})", flat):
                raw_iban = compact(m[1])
                n = IBAN_LENGTHS.get(raw_iban[:2])
                if n is None:  # "RF..." references, words like "LE15TUNGSDATUM": not an IBAN
                    continue
                # the regex may run into the next word ("...9791U10", "...467CHE"): keep the IBAN's length
                raw_iban = raw_iban[:n]
                if len(raw_iban) < n:
                    continue
                iban, ok = clean_iban(raw_iban)
                if iban and len(iban) >= 15:
                    found.append((iban, ok, seg, m[0]))
        valid = [f for f in found if f[1]]
        if valid:
            iban, _, seg, raw = valid[0]
            pay["iban"] = iban
            self.ev("payment.iban", seg, raw, iban, "regex:iban+check_digits")
            others = sorted({f[0] for f in valid if f[0] != iban})
            if others:
                self.issue("payment.iban", "conflict", "error", "document",
                           "the invoice shows more than one valid IBAN", [iban] + others)
        elif found:
            iban, _, seg, raw = found[0]
            pay["iban"] = iban
            self.ev("payment.iban", seg, raw, iban, "regex:iban")
            self.issue("payment.iban", "check_digit_invalid", "error",
                       "possible_ocr_error" if (seg.conf is not None and seg.conf < 0.9) else "document",
                       f"IBAN {iban} fails its mod-97 check")
        # reference
        for seg, t in everything:
            m = re.search(r"\bRF\s?[0-9SOIlB]{2}(?:\s?[A-Z0-9]{1,4}){1,6}", t) or \
                re.search(r"(?<!\d)\d{2}(?:\s?\d{5}){5}(?!\d)", t)
            if m:
                s = compact(m[0])
                if s.startswith("RF"):
                    s = "RF" + "".join(TO_DIGIT.get(c, c) for c in s[2:4]) + s[4:]
                ok = reference_ok(s)
                pay["reference"] = s
                self.ev("payment.reference", seg, m[0], s, "regex:reference" + ("+check_digit" if ok else ""))
                if ok is False:
                    self.issue("payment.reference", "check_digit_invalid", "warning", "possible_ocr_error",
                               f"reference {s} fails its check digit")
                break
        # BIC, bank, terms, payee, additional information
        for seg, t in everything:
            if pay["bic"] is None:
                m = re.search(r"(?:BIC|SWIFT)[\s/A-Z]*:?\s*([A-Z]{4}[A-Z]{2}[A-Z0-9]{2}(?:[A-Z0-9]{3})?)\b", t)
                if m:
                    pay["bic"] = m[1]
                    self.ev("payment.bic", seg, m[0], m[1], "regex:label_bic")
            if pay["bank_name"] is None:
                m = re.search(r"\b((?:[A-Z][\w&.\-]*\s){0,3}(?:Bank|Banque|Banca|Banco|Kantonalbank|Raiffeisen|"
                              r"UBS|PostFinance|Sparkasse|Volksbank)(?:\s[\w&.\-]+){0,3})", t)
                if m and "ELSINORE" not in t.upper():
                    pay["bank_name"] = m[1].strip()
                    self.ev("payment.bank_name", seg, m[0], pay["bank_name"], "regex:bank_name")
            if pay["terms"] is None and match_label(t, LABELS["terms"]):
                pay["terms"] = t.strip()
                self.ev("payment.terms", seg, t, t.strip(), "label_line")
        slip = self.slip_rows()
        slip_amount = None
        for i, (_, row) in enumerate(slip):
            text = " ".join(s.text for s in row)
            t = plain(text)
            if pay["payee"] is None and re.search(r"(zahlbar an|payable a|pagabile a|payable to)", t):
                for _, nxt in slip[i + 1:i + 3]:
                    for s in nxt:
                        if not re.match(r"^[A-Z]{2}\d{2}", s.text) and re.search(LEGAL_FORMS, s.text):
                            pay["payee"] = s.text
                            self.ev("payment.payee", s, s.text, s.text, "payment_slip:creditor")
                            break
                    if pay["payee"]:
                        break
            if pay["additional_information"] is None and re.search(r"(zusatzliche informationen|informations "
                                                                   r"supplementaires|informazioni supplementari|"
                                                                   r"additional information)", t):
                for _, nxt in slip[i + 1:i + 2]:
                    if nxt:
                        pay["additional_information"] = nxt[-1].text
                        self.ev("payment.additional_information", nxt[-1], nxt[-1].text, nxt[-1].text,
                                "payment_slip:message")
            if slip_amount is None and re.search(r"(w.hrung|monn\w{2,3}\b|valuta|currency)", t):
                for _, nxt in slip[i:i + 3]:
                    tx = " ".join(s.text for s in nxt)
                    tx = re.sub(r"(\d) (\d{3})\b", r"\1\2", tx)
                    tx = re.sub(r"(?i)\b(CHF|EUR)\s+(\d+) (\d{2})\b(?![.,]\d)", r"\1 \2.\3", tx)
                    toks = money_tokens(tx)
                    if toks:
                        slip_amount = toks[0][0]
                        self.ev("payment_slip.amount", nxt, " ".join(s.text for s in nxt), fmt(slip_amount),
                                "payment_slip:amount")
                        break
        # the QR code: machine-readable copy of the payment data
        if qr:
            pay["qr_payload"] = qr
            self.evidence.append({"field_path": "payment.qr_payload", "page": qr.get("_page"), "bbox": qr_box,
                                  "raw_text": None, "normalized_value": {k: qr[k] for k in ("iban", "amount", "currency",
                                                                                            "reference")},
                                  "confidence": None, "extraction_method": "qr_code:opencv"})
            for key, qv in (("iban", qr.get("iban")), ("reference", qr.get("reference"))):
                if not qv:
                    continue
                if pay[key] is None:
                    pay[key] = qv
                    self.ev(f"payment.{key}", None, None, qv, "qr_code")
                elif compact(pay[key]) != compact(qv):
                    printed_ok = iban_ok(pay[key]) if key == "iban" else bool(reference_ok(pay[key]))
                    self.issue(f"payment.{key}", "conflict", "error",
                               "document" if printed_ok else "possible_ocr_error",
                               f"the printed {key} differs from the QR code" +
                               ("" if printed_ok else " (the printed reading fails its check digits)"),
                               [pay[key], qv])
            if pay["payee"] is None and qr.get("creditor", {}).get("name"):
                pay["payee"] = qr["creditor"]["name"]
                self.ev("payment.payee", None, None, pay["payee"], "qr_code:creditor")
            if pay["additional_information"] is None and qr.get("message"):
                pay["additional_information"] = qr["message"]
                self.ev("payment.additional_information", None, None, qr["message"], "qr_code:message")
        return pay, slip_amount

    # ---------------------------------------------------------------- notes
    def notes(self) -> list[dict]:
        out = []
        for _, row in self.body_rows():
            for seg in row:
                if seg.used or len(seg.text) < 12 or money_tokens(seg.text):
                    continue
                t = plain(seg.text)
                cat = next((c for c, rx in NOTE_CATEGORIES if re.search(rx, t)), None)
                if cat is None and len(seg.text.split()) >= 4:
                    cat = "other"
                if cat and not any(n["text"] == seg.text for n in out):
                    out.append({"category": cat, "text": seg.text, "page": seg.page, "bbox": seg.box})
        return out

    # ---------------------------------------------------------------- all
    def build(self) -> dict:
        qr, qr_box = None, None
        if self.pdf and self.pdf.exists():
            for p in reversed(self.pages):
                payload, box = qrbill.decode(self.pdf, p.number)
                if payload:
                    qr = qrbill.parse(payload)
                    if qr:
                        qr["_page"] = p.number
                        qr_box = box
                    break
        out = {"document": self.document()}
        cust = self.customer()  # first, so its block is not taken for the supplier
        inv, related = self.invoice(qr)
        out["invoice"] = inv
        out["supplier"] = self.supplier(qr)
        out["customer"] = cust
        items = self.line_items(inv["currency"])
        out["line_items"] = items
        codes = {it["tax_code"]: Decimal(it["tax_rate_percent"]) for it in items
                 if it["tax_code"] and it["tax_rate_percent"]}
        out["tax_summary"] = self.tax_summary(codes)
        self._tax_rows = out["tax_summary"]
        pay, slip_amount = self.payment(qr, qr_box)
        qr_amount = Decimal(qr["amount"]) if qr and qr.get("amount") else None
        out["totals"] = self.totals(slip_amount, qr_amount)
        out["payment"] = pay
        if inv["currency"] is None and pay["iban"] and iban_ok(pay["iban"]):
            # no currency mark could be read: the account's country decides (CH/LI accounts are CHF);
            # flagged so it is never mistaken for a printed value
            inv["currency"] = "CHF" if pay["iban"][:2] in ("CH", "LI") else "EUR"
            self.ev("invoice.currency", None, None, inv["currency"], "inferred_from_iban_country")
            self.issue("invoice.currency", "inferred", "info", "document",
                       f"no currency printed or read; {inv['currency']} inferred from the IBAN country "
                       f"{pay['iban'][:2]}")
        if qr:
            qr.pop("_page", None)
        out["related_documents"] = related
        out["notes"] = self.notes()
        self.cross_checks(out)
        errors = [i for i in self.issues if i["severity"] == "error"]
        out["validation"] = {"status": "failed" if errors else ("warnings" if self.issues else "passed"),
                             "issues": self.issues}
        out["evidence"] = self.evidence
        out["diagnostics"] = {"ocr_file": self.ocr_file,
                              "pages": [{"page": p.number, "source": p.source, "rows": len(p.rows)} for p in self.pages],
                              "unassigned_segments": sum(1 for _, r in self.body_rows() for s in r if not s.used)}
        return out

    def cross_checks(self, out: dict):
        items, tot = out["line_items"], out["totals"]
        nets = [Decimal(i["net_amount"]) for i in items if i["net_amount"]]
        if nets and tot["subtotal_excluding_tax"] and len(nets) == len(items):
            s, sub = sum(nets), Decimal(tot["subtotal_excluding_tax"])
            if abs(s - sub) > CENT:
                self.issue("totals.subtotal_excluding_tax", "arithmetic_mismatch", "warning",
                           "possible_ocr_error" if any(i["field"].startswith("line_items") for i in self.issues)
                           else "document",
                           f"the {len(items)} line amounts add up to {fmt(s)}, the subtotal shows {fmt(sub)}",
                           [fmt(sub), fmt(s)])
        ts = out["tax_summary"]
        if ts and tot["tax_amount"]:
            s = sum(Decimal(t["tax_amount"]) for t in ts)
            if abs(s - Decimal(tot["tax_amount"])) > CENT:
                self.issue("totals.tax_amount", "arithmetic_mismatch", "warning", self._origin("totals.tax_amount"),
                           f"the tax summary adds up to {fmt(s)}, the tax total shows {tot['tax_amount']}",
                           [tot["tax_amount"], fmt(s)])
        for k in ("issue_date", "due_date", "order_date", "delivery_date"):
            v = out["invoice"][k]
            if v:
                try:
                    date.fromisoformat(v)
                except ValueError:
                    self.issue(f"invoice.{k}", "date_invalid", "error", "possible_ocr_error", f"{v} is not a date")
        for k in ("name",):
            if out["supplier"][k] is None:
                self.issue(f"supplier.{k}", "missing", "warning", "possible_ocr_error", "supplier name not found")
        if out["invoice"]["number"] is None:
            self.issue("invoice.number", "missing", "warning", "possible_ocr_error",
                       "no invoice number found next to an invoice-number label")


def build(doc_id: str, ocr_path: Path, pdf_path: Path | None, reread: bool = False) -> dict:
    doc = json.loads(ocr_path.read_text(encoding="utf-8"))
    pages = load_pages(doc, pdf_path)
    rr = Rereader(pdf_path) if reread else None
    out = Builder(doc_id, pages, pdf_path, str(ocr_path), rr).build()
    out["raw_ocr"] = doc  # the untouched OCR output, for traceability
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ocr", type=Path, required=True)
    ap.add_argument("--pdfs", type=Path, default=None)
    ap.add_argument("--ids", type=Path, default=None, help="file with one id per line (default: all OCR files)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--reread", action="store_true", help="re-read rows that fail a check at 500 DPI (slow)")
    args = ap.parse_args()
    ids = ([l.strip() for l in args.ids.read_text().splitlines() if l.strip()] if args.ids
           else sorted(p.stem for p in args.ocr.glob("*.json")))
    args.out.mkdir(parents=True, exist_ok=True)
    from jsonschema import Draft202012Validator
    schema = json.loads((Path(__file__).parent / "structured_invoice.schema.json")
                        .read_text(encoding="utf-8"))
    validator = Draft202012Validator(schema)
    bad = 0
    for i in ids:
        ocr = args.ocr / f"{i}.json"
        if not ocr.exists():
            continue
        pdf = args.pdfs / f"{i}.pdf" if args.pdfs else None
        res = build(i, ocr, pdf, args.reread)
        errs = list(validator.iter_errors(res))
        if errs:
            bad += 1
            print(f"{i}: schema errors: {[e.message for e in errs[:3]]}")
        (args.out / f"{i}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(ids)} invoices -> {args.out}  ({bad} failing the schema)")


if __name__ == "__main__":
    main()
