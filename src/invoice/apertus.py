"""Apertus v1.5 reads the invoice; code checks and corrects what it returns.

Apertus receives, in one call per invoice:
  * the page images (Apertus 1.5 is multimodal),
  * the OCR text of the pages (open-weights EasyOCR, or the PDF's own text layer),
  * the candidates the deterministic extractor found, each marked with its evidence
    (check digits valid or not, which label it followed).
It returns the extraction JSON plus two extra fields for the arithmetic check.

Code then validates field by field. Only checks that cannot change a correctly printed
value are applied: an identifier that fails its check digits is replaced by an OCR
candidate that passes them, never "repaired" digit by digit.

Configuration (environment variables of the Hack Apertus template), for the event gateway
or an on-prem vLLM serving the open weights:
    LLM_NAME           name and version of the model, e.g. swiss-ai/Apertus-v1.5-70B
    LLM_BASE_URL       endpoint base URL, e.g. https://<gateway>/v1 or http://localhost:8000/v1
    LLM_API_KEY        the API key ("none" for a local server without one)
Optional:
    LLM_IMAGES         1 (default) to send page images, 0 for text only
    LLM_CACHE          folder for cached responses (default cache/apertus); a re-run with the
                       same inputs gives the same answers
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import re
from pathlib import Path

from .checks import clean_iban, clean_uid, compact, iban_ok, reference_ok, uid_ok

SYSTEM_PROMPT = """You extract data from vendor invoices received by Elsinore Research AG \
(Austrasse 39, 4052 Basel, Switzerland, VAT CHE-030.006.295). Elsinore is always the CUSTOMER: \
never return Elsinore's name, address or VAT number. The ISSUER is the vendor who sent the invoice.

Return ONLY one JSON object, nothing else, with exactly these keys:
{"number": str|null, "issued_on": "YYYY-MM-DD"|null, "due_on": "YYYY-MM-DD"|null,
 "currency": "CHF"|"EUR"|null,
 "issuer": {"name": str|null,
            "address": {"street": str|null, "house_number": str|null, "zip": str|null,
                        "city": str|null, "country": ISO-3166 alpha-2|null},
            "uid": str|null},
 "subtotal": number|null, "total": number|null,
 "payment": {"iban": str|null, "reference": str|null},
 "vat_amount": number|null, "vat_rate": number|null}

Rules:
- Copy every value EXACTLY as printed, character by character, INCLUDING spelling mistakes. \
Never correct a name, a street or a number. If the invoice prints a wrong total, return it.
- number: the invoice number (Rechnungsnummer / Faktura-Nr. / N° facture / Numero fattura / \
Invoice No / Document No). NOT the order number, delivery note, customer number or reference.
- Dates as YYYY-MM-DD. Numeric dates on these invoices are day-month-year ("19.07.24" = 2024-07-19).
- issued_on: invoice date. due_on: payment due date; if only a term is printed ("30 Tage netto"), null.
- Amounts as JSON numbers without separators: "66'847.31" -> 66847.31, "7.500,75" -> 7500.75.
- subtotal: net total before VAT. total: gross total to pay. vat_amount: VAT amount as printed. \
vat_rate: main VAT rate as a fraction (8.1% -> 0.081).
- currency: "Fr." / "SFr." = CHF.
- street WITHOUT the house number; zip and city separate; country as a 2-letter code (Schweiz/Suisse/Svizzera -> CH).
- uid: the vendor's Swiss company number as printed (CHE-xxx.xxx.xxx), without "MWST"/"TVA"/"IVA".
- iban and reference: the account to pay to and the payment reference, from the payment slip if there is one.
- Use null for a value that is not printed or that you cannot read. Do not guess.
- The OCR text and the candidates may contain reading errors; the page images are authoritative. \
Candidates marked "check digits valid" are almost certainly read correctly."""


def _render_pages(pdf_path: Path, dpi: int = 200, max_pages: int = 4) -> list[str]:
    import pypdfium2 as pdfium
    pdf = pdfium.PdfDocument(pdf_path)
    out = []
    for n, page in enumerate(pdf):
        if n >= max_pages:
            break
        img = page.render(scale=dpi / 72).to_pil().convert("RGB")
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=90)
        out.append(base64.b64encode(buf.getvalue()).decode())
        page.close()
    pdf.close()
    return out


def _candidates_text(extras: dict) -> str:
    c = extras.get("candidates", {})
    lines = []
    for key in ("iban", "reference", "uid"):
        for v, ok in c.get(key, []):
            lines.append(f"{key}: {v} ({'check digits valid' if ok else 'check digits INVALID'})")
    for key in ("number", "issued_on", "due_on"):
        for lab, v in c.get(key, []):
            lines.append(f"{key}: {v} (after label '{lab}')")
    for key in ("total", "slip_amount", "subtotal", "vat_amount"):
        if c.get(key):
            lines.append(f"{key} amounts seen: {', '.join(str(x) for x in c[key][:5])}")
    return "\n".join(lines) or "(none)"


def parse_json(text: str) -> dict | None:
    text = re.sub(r"<\|inner_prefix\|>.*?<\|inner_suffix\|>", "", text, flags=re.DOTALL)
    text = re.sub(r"```(?:json)?", "", text)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        return json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return None


def _num(v):
    if v is None or isinstance(v, (int, float)):
        return v
    s = str(v).strip().replace("'", "").replace("’", "").replace(" ", "")
    if re.fullmatch(r"\d{1,3}(\.\d{3})+,\d{1,2}", s):
        s = s.replace(".", "").replace(",", ".")
    s = s.replace(",", ".") if s.count(",") == 1 and "." not in s else s.replace(",", "")
    try:
        return float(s)
    except ValueError:
        return None


def _str(v):
    if v is None:
        return None
    s = str(v).strip()
    return None if s.lower() in ("", "null", "none", "n/a") else s


def normalise(raw: dict) -> tuple[dict, dict]:
    """Coerce Apertus' JSON into the schema; never invent values."""
    from .extract_rules import COUNTRY_WORDS, strip_accents
    issuer = raw.get("issuer") or {}
    addr = issuer.get("address") or {}
    pay = raw.get("payment") or {}
    country = _str(addr.get("country"))
    if country and len(country) != 2:
        country = COUNTRY_WORDS.get(strip_accents(country).lower())
    currency = _str(raw.get("currency"))
    if currency:
        currency = {"FR.": "CHF", "SFR.": "CHF", "€": "EUR"}.get(currency.upper(), currency.upper())
        currency = currency if currency in ("CHF", "EUR") else None
    uid = _str(issuer.get("uid"))
    if uid:
        uid = re.sub(r"\s*(MWST|TVA|IVA|VAT)\.?$", "", uid, flags=re.IGNORECASE).strip()

    def d(v):
        v = _str(v)
        return v if v and re.fullmatch(r"\d{4}-\d{2}-\d{2}", v) else None

    ex = {
        "number": _str(raw.get("number")),
        "issued_on": d(raw.get("issued_on")),
        "due_on": d(raw.get("due_on")),
        "currency": currency,
        "issuer": {
            "name": _str(issuer.get("name")),
            "address": {"street": _str(addr.get("street")), "house_number": _str(addr.get("house_number")),
                        "zip": _str(addr.get("zip")), "city": _str(addr.get("city")),
                        "country": country.upper() if country else None},
            "uid": uid,
        },
        "subtotal": _num(raw.get("subtotal")),
        "total": _num(raw.get("total")),
        "payment": {"iban": compact(_str(pay.get("iban"))) or None, "reference": _str(pay.get("reference"))},
    }
    rate = _num(raw.get("vat_rate"))
    if rate and rate > 1:
        rate = rate / 100
    return ex, {"vat_amount": _num(raw.get("vat_amount")), "vat_rate": rate}


def reconcile(ex: dict, extras: dict, rule_ex: dict, rule_extras: dict) -> tuple[dict, list[str]]:
    """Check Apertus' answer; replace a value only by one with stronger evidence."""
    notes = []
    cands = rule_extras.get("candidates", {})
    # IBAN: Apertus' value must pass its check digits, else take an OCR candidate that does.
    iban = ex["payment"]["iban"]
    if iban:
        fixed, ok = clean_iban(iban)
        if ok:
            ex["payment"]["iban"] = fixed
    if not iban_ok(ex["payment"]["iban"]):
        valid = [v for v, ok in cands.get("iban", []) if ok]
        if valid:
            notes.append(f"iban {ex['payment']['iban']} -> {valid[0]} (OCR candidate with valid check digits)")
            ex["payment"]["iban"] = valid[0]
    # Reference: all structured references on the training invoices are valid.
    ref = ex["payment"]["reference"]
    if ref and reference_ok(ref) is False:
        valid = [v for v, ok in cands.get("reference", []) if ok]
        if valid:
            notes.append(f"reference {ref} -> {valid[0]}")
            ex["payment"]["reference"] = valid[0]
    elif ref and reference_ok(ref):
        ex["payment"]["reference"] = compact(ref)
    # UID
    uid = ex["issuer"]["uid"]
    if uid:
        fixed, ok = clean_uid(uid)
        if fixed and re.sub(r"\D", "", fixed) == "030006295":
            notes.append("uid was Elsinore's own VAT number, dropped")
            ex["issuer"]["uid"] = None
        elif ok:
            ex["issuer"]["uid"] = fixed
    if not uid_ok(ex["issuer"]["uid"]):
        valid = [v for v, ok in cands.get("uid", []) if ok]
        if valid:
            notes.append(f"uid {ex['issuer']['uid']} -> {valid[0]}")
            ex["issuer"]["uid"] = valid[0]
    # Total: the payment slip prints it in clean type; prefer it when Apertus disagrees.
    slip = cands.get("slip_amount") or []
    if slip and ex["total"] is not None and abs(ex["total"] - slip[0]) > 0.005:
        notes.append(f"total {ex['total']} differs from payment slip amount {slip[0]}; kept Apertus")
    if ex["total"] is None and slip:
        ex["total"] = slip[0]
        notes.append("total from payment slip")
    # Fill only what Apertus left empty, from rule candidates that have strong evidence.
    for key in ("currency",):
        if ex[key] is None and rule_ex.get(key):
            ex[key] = rule_ex[key]
            notes.append(f"{key} from OCR")
    return ex, notes


class ApertusExtractor:
    def __init__(self, base_url: str, api_key: str, model: str, images: bool = True, cache: Path | None = None):
        from openai import OpenAI
        self.client = OpenAI(base_url=base_url, api_key=api_key)
        self.model, self.images = model, images
        self.cache = cache
        if cache:
            cache.mkdir(parents=True, exist_ok=True)

    @classmethod
    def from_env(cls) -> ApertusExtractor:
        return cls(
            base_url=os.environ["LLM_BASE_URL"],
            api_key=os.environ.get("LLM_API_KEY") or "none",
            model=os.environ.get("LLM_NAME") or "swiss-ai/Apertus-v1.5-70B",
            images=os.environ.get("LLM_IMAGES", "1") == "1",
            cache=Path(os.environ.get("LLM_CACHE", "cache/apertus")),
        )

    def _call(self, messages: list) -> str:
        key = hashlib.sha256(json.dumps([self.model, messages], sort_keys=True).encode()).hexdigest()[:24]
        path = self.cache / f"{key}.txt" if self.cache else None
        if path and path.exists():
            return path.read_text(encoding="utf-8")
        resp = self.client.chat.completions.create(model=self.model, messages=messages,
                                                   temperature=0, max_tokens=1200, seed=0)
        text = resp.choices[0].message.content or ""
        if path:
            path.write_text(text, encoding="utf-8")
        return text

    def extract(self, doc: dict, rule_ex: dict, rule_extras: dict, pdf: Path | None) -> tuple[dict, dict]:
        ocr_text = "\n\n".join(f"--- page {p['page']} ({p['source']}) ---\n" + "\n".join(p["lines"])
                               for p in doc.get("pages", []))
        content = []
        if self.images and pdf and pdf.exists():
            for b64 in _render_pages(pdf):
                content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
        content.append({"type": "text", "text":
                        f"OCR text of the invoice:\n{ocr_text}\n\n"
                        f"Candidates found by deterministic parsing:\n{_candidates_text(rule_extras)}\n\n"
                        "Return the JSON object."})
        messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": content}]
        raw_text = self._call(messages)
        raw = parse_json(raw_text)
        if raw is None:  # one retry with a reminder, still deterministic
            messages.append({"role": "assistant", "content": raw_text})
            messages.append({"role": "user", "content": "That was not valid JSON. Return only the JSON object."})
            raw = parse_json(self._call(messages))
        if raw is None:
            return rule_ex, {**rule_extras, "apertus": "failed: no JSON", "source": "rules_fallback"}
        ex, llm_extras = normalise(raw)
        ex, notes = reconcile(ex, llm_extras, rule_ex, rule_extras)
        extras = {**rule_extras, **{k: v for k, v in llm_extras.items() if v is not None},
                  "apertus_raw": raw, "reconcile": notes, "source": "apertus"}
        return ex, extras
