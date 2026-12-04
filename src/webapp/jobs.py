"""Processing jobs: one document, one or more attempts, explicit states, persisted in SQLite.

States (in order):  queued -> ocr_running -> structuring -> validating -> completed
                    any running state -> failed  (error kept; a retry starts a new attempt)

Rules that keep results honest:
  * every attempt writes into its own folder  <data>/docs/<document_id>/attempt_<n>/
  * final.json is written (atomically) only after validation passed, and the state becomes
    `completed` only after that file exists; it records document_id, attempt and the PDF's sha256
  * a worker only moves the state of the attempt it was started for: when a retry made a newer
    attempt current, the old worker's results are ignored
  * raw OCR is kept as its own file (raw_ocr.json) and never takes the place of final.json
  * on start-up, attempts that were interrupted (server stopped mid-way) are queued again
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sqlite3
import threading
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from jsonschema import Draft202012Validator

ROOT = Path(__file__).resolve().parents[2]  # the repository
STATES = ["queued", "ocr_running", "structuring", "validating", "completed", "failed"]
RUNNING = {"queued", "ocr_running", "structuring", "validating"}
# pdfium (PDF reading) is not thread-safe: two invoices read at once fail with "Failed to load page".
PDF_LOCK = threading.Lock()
REQUIRED = ["invoice", "supplier", "customer", "line_items", "tax_summary", "totals", "payment", "raw_ocr"]


def _load_ocr_module():
    from invoice import ocr
    return ocr


class Store:
    def __init__(self, data_dir: Path):
        self.dir = data_dir
        self.dir.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.db = sqlite3.connect(self.dir / "jobs.sqlite", check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.execute("""CREATE TABLE IF NOT EXISTS documents (
            id TEXT PRIMARY KEY, filename TEXT NOT NULL, sha256 TEXT NOT NULL, batch TEXT,
            attempt INTEGER NOT NULL, state TEXT NOT NULL, stage_detail TEXT, error TEXT,
            raw_ocr_ready INTEGER NOT NULL DEFAULT 0, fault TEXT,
            created_at REAL NOT NULL, updated_at REAL NOT NULL)""")
        self.db.execute("""CREATE TABLE IF NOT EXISTS history (
            document_id TEXT, attempt INTEGER, state TEXT, at REAL, detail TEXT)""")
        self.db.commit()

    def doc_dir(self, doc_id: str) -> Path:
        return self.dir / "docs" / doc_id

    def attempt_dir(self, doc_id: str, attempt: int) -> Path:
        return self.doc_dir(doc_id) / f"attempt_{attempt}"

    def create(self, filename: str, data: bytes, batch: str | None, fault: str | None,
               seed_ocr: dict | None = None) -> dict:
        doc_id = uuid.uuid4().hex[:12]
        d = self.doc_dir(doc_id)
        d.mkdir(parents=True)
        (d / "source.pdf").write_bytes(data)
        if seed_ocr is not None:  # OCR already made for this exact PDF (folder import): reused, not redone
            _atomic_json(d / "seed_ocr.json", seed_ocr)
        now = time.time()
        with self.lock:
            self.db.execute("INSERT INTO documents VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                            (doc_id, filename, hashlib.sha256(data).hexdigest(), batch, 1, "queued", None,
                             None, 0, fault, now, now))
            self.db.execute("INSERT INTO history VALUES (?,?,?,?,?)", (doc_id, 1, "queued", now, None))
            self.db.commit()
        return self.get(doc_id)

    def find_sha(self, sha: str) -> dict | None:
        with self.lock:
            r = self.db.execute("SELECT * FROM documents WHERE sha256=?", (sha,)).fetchone()
        return dict(r) if r else None

    def get(self, doc_id: str) -> dict | None:
        with self.lock:
            r = self.db.execute("SELECT * FROM documents WHERE id=?", (doc_id,)).fetchone()
        return dict(r) if r else None

    def all(self) -> list[dict]:
        with self.lock:
            rows = self.db.execute("SELECT * FROM documents ORDER BY created_at, id").fetchall()
        return [dict(r) for r in rows]

    def history(self, doc_id: str) -> list[dict]:
        with self.lock:
            rows = self.db.execute("SELECT attempt, state, at, detail FROM history WHERE document_id=? ORDER BY at",
                                   (doc_id,)).fetchall()
        return [dict(r) for r in rows]

    def move(self, doc_id: str, attempt: int, state: str, **fields) -> bool:
        """Set the state of `attempt`; refused (False) when it is no longer the current attempt."""
        assert state in STATES
        sets = ", ".join(f"{k}=?" for k in fields)
        with self.lock:
            cur = self.db.execute(
                f"UPDATE documents SET state=?, updated_at=?{', ' + sets if sets else ''} WHERE id=? AND attempt=?",
                (state, time.time(), *fields.values(), doc_id, attempt))
            if cur.rowcount:
                self.db.execute("INSERT INTO history VALUES (?,?,?,?,?)",
                                (doc_id, attempt, state, time.time(), fields.get("error") or fields.get("stage_detail")))
            self.db.commit()
            return bool(cur.rowcount)

    def new_attempt(self, doc_id: str) -> int | None:
        with self.lock:
            r = self.db.execute("SELECT attempt, state FROM documents WHERE id=?", (doc_id,)).fetchone()
            if not r or r["state"] in RUNNING:
                return None
            n = r["attempt"] + 1
            self.db.execute("UPDATE documents SET attempt=?, state='queued', error=NULL, stage_detail=NULL, "
                            "raw_ocr_ready=0, updated_at=? WHERE id=?", (n, time.time(), doc_id))
            self.db.execute("INSERT INTO history VALUES (?,?,?,?,?)", (doc_id, n, "queued", time.time(), "retry"))
            self.db.commit()
        return n

    def take_fault(self, doc_id: str) -> str | None:
        """Test hook: a fault injected at upload fires once (the first attempt only)."""
        with self.lock:
            r = self.db.execute("SELECT fault FROM documents WHERE id=?", (doc_id,)).fetchone()
            self.db.execute("UPDATE documents SET fault=NULL WHERE id=?", (doc_id,))
            self.db.commit()
        return r["fault"] if r else None


class Processor:
    def __init__(self, store: Store, workers: int = 2, stage_delay: float = 0.0):
        self.store = store
        self.pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="invoice")
        self.stage_delay = stage_delay  # seconds added per stage (testing: makes stages observable)
        self._ocr = _load_ocr_module()
        self._reader = None
        self._reader_lock = threading.Lock()  # EasyOCR is not thread-safe: one page at a time
        self._inflight: set[tuple[str, int]] = set()
        self._inflight_lock = threading.Lock()
        schema = json.loads((ROOT / "src" / "invoice" / "structured_invoice.schema.json").read_text(encoding="utf-8"))
        self.validator = Draft202012Validator(schema)

    def resume(self):
        """Queue again every attempt that was interrupted by a restart."""
        for d in self.store.all():
            if d["state"] in RUNNING:
                part = self.store.attempt_dir(d["id"], d["attempt"])
                shutil.rmtree(part, ignore_errors=True)
                self.store.move(d["id"], d["attempt"], "queued", stage_detail="resumed after restart",
                                raw_ocr_ready=0)
                self.submit(d["id"], d["attempt"])

    def submit(self, doc_id: str, attempt: int):
        with self._inflight_lock:
            if (doc_id, attempt) in self._inflight:
                return
            self._inflight.add((doc_id, attempt))
        self.pool.submit(self._run_tracked, doc_id, attempt)

    def _run_tracked(self, doc_id: str, attempt: int):
        try:
            self._run(doc_id, attempt)
        finally:
            with self._inflight_lock:
                self._inflight.discard((doc_id, attempt))

    def start_poller(self, every: float = 2.0):
        """Pick up documents queued by another process (the folder import) through the database."""
        def loop():
            while True:
                for d in self.store.all():
                    if d["state"] == "queued":
                        self.submit(d["id"], d["attempt"])
                time.sleep(every)
        threading.Thread(target=loop, name="queue-poller", daemon=True).start()

    # ---- the pipeline for one attempt
    def _reader_call(self, image):
        with self._reader_lock:
            if self._reader is None:
                import easyocr
                self._reader = easyocr.Reader(self._ocr.LANGS, gpu=False, verbose=False)
            return self._ocr.ocr_image(self._reader, image)

    def _run(self, doc_id: str, attempt: int):
        st = self.store
        out = st.attempt_dir(doc_id, attempt)
        out.mkdir(parents=True, exist_ok=True)
        pdf = st.doc_dir(doc_id) / "source.pdf"
        doc = st.get(doc_id)
        stage = "ocr_running"
        try:
            seed = st.doc_dir(doc_id) / "seed_ocr.json"
            detail = "using the OCR made earlier for this PDF" if seed.exists() else "reading the pages"
            if not st.move(doc_id, attempt, "ocr_running", stage_detail=detail):
                return  # superseded
            time.sleep(self.stage_delay)
            ocr = json.loads(seed.read_text(encoding="utf-8")) if seed.exists() else self._ocr_locked(pdf, doc_id)
            _atomic_json(out / "raw_ocr.json", ocr)
            if not st.move(doc_id, attempt, "structuring", stage_detail="categorizing fields", raw_ocr_ready=1):
                return
            stage = "structuring"
            time.sleep(self.stage_delay)
            if st.take_fault(doc_id) == "structuring":
                raise RuntimeError("injected test fault: categorization failed")
            from invoice.structure import build
            with PDF_LOCK:
                result = build(doc_id, out / "raw_ocr.json", pdf)
            result["raw_ocr"] = ocr
            if not st.move(doc_id, attempt, "validating", stage_detail="checking the result against the schema"):
                return
            stage = "validating"
            time.sleep(self.stage_delay)
            problems = self.validate(result)
            if problems:
                raise ValueError("output validation failed: " + "; ".join(problems[:5]))
            result["processing"] = {"document_id": doc_id, "attempt": attempt, "source_file": doc["filename"],
                                    "source_sha256": doc["sha256"], "completed_at": time.time(),
                                    "status": "completed"}
            _atomic_json(out / "final.json", result)
            st.move(doc_id, attempt, "completed", stage_detail=None)
        except Exception as e:  # noqa: BLE001 - every failure is shown to the user
            (out / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
            st.move(doc_id, attempt, "failed", error=f"{stage}: {e}", stage_detail=None)

    def _ocr_locked(self, pdf: Path, doc_id: str) -> dict:
        with PDF_LOCK:
            return self._ocr_pdf(pdf, doc_id)

    def _ocr_pdf(self, pdf: Path, doc_id: str) -> dict:
        m = self._ocr
        import pypdfium2 as pdfium
        doc = pdfium.PdfDocument(pdf)
        pages = []
        try:
            for n, page in enumerate(doc, start=1):
                text = m.page_text_layer(page)
                if len(text.strip()) >= m.MIN_TEXT_CHARS:
                    pages.append({"page": n, "source": "text_layer",
                                  "lines": [l for l in text.splitlines() if l.strip()], "words": []})
                else:
                    pages.append({"page": n, "source": "ocr", "dpi": m.DPI, **self._reader_call(m.render(page))})
                page.close()
        finally:
            doc.close()
        return {"id": doc_id, "file": pdf.name, "n_pages": len(pages), "pages": pages}

    def validate(self, result: dict) -> list[str]:
        problems = [f"missing section '{k}'" for k in REQUIRED if k not in result]
        problems += [f"{'/'.join(map(str, e.path)) or '(root)'}: {e.message}"
                     for e in self.validator.iter_errors(result)]
        if not isinstance(result.get("raw_ocr", {}).get("pages"), list):
            problems.append("raw_ocr has no pages")
        return problems


def _atomic_json(path: Path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)
