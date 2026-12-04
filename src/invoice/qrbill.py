"""Decode the Swiss QR-bill on a page and parse its payload (Swiss Payment Standards 2.x).

The QR code carries the payment data in machine-readable form: account, creditor,
amount, currency, debtor, reference and message. It is decoded with OpenCV (no model),
and used to verify what was read from the printed text, never instead of it.
"""

from __future__ import annotations

from pathlib import Path


def _fix_encoding(s: str) -> str:
    try:
        return s.encode("latin-1").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return s


def decode(pdf_path: Path, page_number: int, dpi: int = 250) -> tuple[str | None, list[int] | None]:
    """(payload, bbox in 250-DPI page pixels) or (None, None)."""
    import cv2

    from .layout import render_page
    img = render_page(pdf_path, page_number, dpi)
    det = cv2.QRCodeDetector()

    def detect(image):
        try:
            return det.detectAndDecode(image)
        except cv2.error:  # OpenCV fails on some noisy photos: treat as "no QR code found"
            return "", None, None

    text, pts, _ = detect(img)
    if not text:  # photos: try a sharper, larger image
        img2 = cv2.resize(img, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC)
        text, pts, _ = detect(img2)
        if pts is not None:
            pts = pts / 1.5
    if not text or not text.startswith("SPC"):
        return None, None
    box = None
    if pts is not None:
        f = 250 / dpi
        xs, ys = pts.reshape(-1, 2)[:, 0] * f, pts.reshape(-1, 2)[:, 1] * f
        box = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
    return _fix_encoding(text), box


def _address(f: list[str], i: int) -> dict:
    kind = f[i]
    if kind == "S":  # structured: street, number, zip, city, country
        return {"name": f[i + 1] or None, "street": f[i + 2] or None, "house_number": f[i + 3] or None,
                "postal_code": f[i + 4] or None, "city": f[i + 5] or None, "country": f[i + 6] or None}
    if kind == "K":  # combined: two address lines
        return {"name": f[i + 1] or None, "line1": f[i + 2] or None, "line2": f[i + 3] or None,
                "country": f[i + 6] or None}
    return {}


def parse(payload: str) -> dict | None:
    f = payload.replace("\r\n", "\n").split("\n")
    if len(f) < 31 or f[0] != "SPC":
        return None
    f += [""] * (34 - len(f))
    return {
        "version": f[1],
        "iban": f[3] or None,
        "creditor": _address(f, 4),
        "amount": f[18] or None,
        "currency": f[19] or None,
        "debtor": _address(f, 20),
        "reference_type": f[27] or None,
        "reference": f[28] or None,
        "message": f[29] or None,
        "billing_information": f[31] or None if len(f) > 31 else None,
    }
