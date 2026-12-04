"""Page layout: text segments with their position, grouped into rows, columns kept apart.

Coordinate system (used by every bbox in the structured output):
    unit   pixels of the page rendered at 250 DPI (the OCR resolution)
    origin top-left corner of the page, x to the right, y downwards
    bbox   [x0, y0, x1, y1]
Page width and height in the same pixels are given per page.

Sources:
    ocr         EasyOCR boxes and confidences from ocr_output/<split>/<id>.json
    text_layer  the PDF's own text runs and their rectangles (exact; no confidence exists)
Segments are words or phrases. Two neighbours on one row are merged only when the gap
between them is small, so text in different columns never ends up in the same segment.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass, field
from pathlib import Path

DPI = 250
SCALE = DPI / 72


@dataclass
class Segment:
    page: int
    text: str
    box: list[int] | None          # [x0, y0, x1, y1] in page pixels
    conf: float | None              # OCR confidence 0..1, None for the PDF text layer
    source: str                     # "ocr" | "text_layer"
    used: bool = field(default=False, compare=False)

    @property
    def h(self) -> float:
        return (self.box[3] - self.box[1]) if self.box else 0.0

    @property
    def yc(self) -> float:
        return (self.box[1] + self.box[3]) / 2 if self.box else 0.0


@dataclass
class Page:
    number: int
    source: str
    width: int | None
    height: int | None
    rows: list[list[Segment]]


def _merge_row(words: list[Segment], gap_factor: float = 1.1) -> list[Segment]:
    """Merge words of one row into segments; a wide gap starts a new segment (column)."""
    words = sorted(words, key=lambda w: w.box[0])
    out: list[Segment] = []
    for w in words:
        if out:
            last = out[-1]
            gap = w.box[0] - last.box[2]
            h = max(min(last.h, w.h), 1)
            if gap < gap_factor * h:
                last.text = f"{last.text} {w.text}"
                last.box = [min(last.box[0], w.box[0]), min(last.box[1], w.box[1]),
                            max(last.box[2], w.box[2]), max(last.box[3], w.box[3])]
                if last.conf is not None and w.conf is not None:
                    last.conf = min(last.conf, w.conf)
                continue
        out.append(Segment(w.page, w.text, list(w.box), w.conf, w.source))
    return out


def group_rows(words: list[Segment]) -> list[list[Segment]]:
    """Rows top to bottom: words whose vertical centres are within half a text height."""
    words = sorted(words, key=lambda w: (w.yc, w.box[0]))
    rows: list[list[Segment]] = []
    for w in words:
        if rows:
            row = rows[-1]
            yc = statistics.mean(x.yc for x in row)
            h = statistics.median([x.h for x in row] + [w.h])
            if abs(w.yc - yc) < 0.5 * h:
                row.append(w)
                continue
        rows.append([w])
    return [_merge_row(r) for r in rows]


def _text_layer_words(pdf_path: Path, page_index: int) -> tuple[list[Segment], int, int]:
    import pypdfium2 as pdfium
    pdf = pdfium.PdfDocument(pdf_path)
    try:
        page = pdf[page_index]
        w_pt, h_pt = page.get_size()
        tp = page.get_textpage()
        words = []
        for i in range(tp.count_rects()):
            left, bottom, right, top = tp.get_rect(i)
            text = tp.get_text_bounded(left, bottom, right, top).strip()
            if text:
                box = [int(left * SCALE), int((h_pt - top) * SCALE), int(right * SCALE), int((h_pt - bottom) * SCALE)]
                words.append(Segment(page_index + 1, " ".join(text.split()), box, None, "text_layer"))
        tp.close()
        page.close()
        return words, int(w_pt * SCALE), int(h_pt * SCALE)
    finally:
        pdf.close()


def page_size(pdf_path: Path | None, page_index: int) -> tuple[int | None, int | None]:
    if not pdf_path or not pdf_path.exists():
        return None, None
    import pypdfium2 as pdfium
    pdf = pdfium.PdfDocument(pdf_path)
    try:
        w, h = pdf[page_index].get_size()
        return int(w * SCALE), int(h * SCALE)
    finally:
        pdf.close()


def load_pages(ocr_doc: dict, pdf_path: Path | None) -> list[Page]:
    pages = []
    for p in ocr_doc.get("pages", []):
        idx = p["page"] - 1
        if p["source"] == "ocr" and p.get("words"):
            words = [Segment(p["page"], w["text"], w["box"], w.get("conf"), "ocr") for w in p["words"]]
            width, height = page_size(pdf_path, idx)
            pages.append(Page(p["page"], "ocr", width, height, group_rows(words)))
        elif p["source"] == "text_layer" and pdf_path and pdf_path.exists():
            words, width, height = _text_layer_words(pdf_path, idx)
            pages.append(Page(p["page"], "text_layer", width, height, group_rows(words)))
        else:  # no positions available: lines only, bbox unknown
            rows = [[Segment(p["page"], l, None, None, p["source"])] for l in p.get("lines", []) if l.strip()]
            pages.append(Page(p["page"], p["source"], None, None, rows))
    return pages


def render_page(pdf_path: Path, page_number: int, dpi: int = DPI):
    import numpy as np
    import pypdfium2 as pdfium
    pdf = pdfium.PdfDocument(pdf_path)
    try:
        img = pdf[page_number - 1].render(scale=dpi / 72).to_pil().convert("RGB")
        return np.asarray(img)
    finally:
        pdf.close()


class Rereader:
    """Read a region again at a higher resolution when a check fails."""

    def __init__(self, pdf_path: Path | None, dpi: int = 500):
        self.pdf_path, self.dpi = pdf_path, dpi
        self._reader = None
        self._pages: dict[int, object] = {}

    def read(self, page: int, box: list[int], pad: int = 6) -> list[tuple[str, float]]:
        if not self.pdf_path or not box:
            return []
        if self._reader is None:
            import easyocr
            self._reader = easyocr.Reader(["de", "fr", "it", "en"], gpu=False, verbose=False)
        if page not in self._pages:
            self._pages[page] = render_page(self.pdf_path, page, self.dpi)
        img = self._pages[page]
        f = self.dpi / DPI
        x0, y0, x1, y1 = [int(v * f) for v in box]
        p = int(pad * f)
        crop = img[max(0, y0 - p):y1 + p, max(0, x0 - p):x1 + p]
        return [(t, float(c)) for _, t, c in self._reader.readtext(crop, paragraph=False)]
