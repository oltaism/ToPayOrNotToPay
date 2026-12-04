"""Local invoice processing app: upload PDFs, follow each one's stage, download the validated result.

    uv run python -m webapp.server [--port 8765] [--data app_data] [--workers 2]

Endpoints
  GET  /                                   the page
  POST /api/upload?name=<file>&batch=<id>  body = the PDF bytes; one request per file
  GET  /api/documents                      every document, its current attempt and state
  GET  /api/documents/<id>                 one document with its state history
  GET  /api/documents/<id>/result?attempt=N   final categorized JSON; 409 unless that attempt is completed
  GET  /api/documents/<id>/raw_ocr?attempt=N  raw OCR only (not categorized), labelled as such
  POST /api/documents/<id>/retry           new attempt for a failed (or completed) document

Testing only (off unless --test-hooks): upload with &fail=structuring makes the first attempt's
categorization fail; --stage-delay N holds every stage N seconds so it can be watched.
"""

from __future__ import annotations

import argparse
import json
import re
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .jobs import ROOT, RUNNING, Processor, Store

STATIC = Path(__file__).parent / "static"
MAX_UPLOAD = 50 * 1024 * 1024


class App:
    store: Store
    proc: Processor
    test_hooks = False


def _public(d: dict) -> dict:
    return {"id": d["id"], "filename": d["filename"], "batch": d["batch"], "attempt": d["attempt"],
            "state": d["state"], "stage_detail": d["stage_detail"], "error": d["error"],
            "raw_ocr_ready": bool(d["raw_ocr_ready"]), "result_ready": d["state"] == "completed",
            "updated_at": d["updated_at"], "created_at": d["created_at"]}


class Handler(BaseHTTPRequestHandler):
    server_version = "InvoiceApp/1.0"

    def log_message(self, fmt, *args):  # quieter console
        pass

    # ---- helpers
    def _send(self, code: int, body: bytes, ctype: str, headers: dict | None = None):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        # no browser or proxy may keep an old answer: every download is read fresh from disk
        self.send_header("Cache-Control", "no-store, max-age=0")
        self.send_header("Pragma", "no-cache")
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code: int, obj):
        self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

    def _route(self):
        u = urllib.parse.urlparse(self.path)
        return u.path, urllib.parse.parse_qs(u.query)

    # ---- GET
    def do_GET(self):
        path, q = self._route()
        if path in ("/", "/index.html"):
            return self._send(200, (STATIC / "index.html").read_bytes(), "text/html; charset=utf-8")
        if path == "/api/documents":
            return self._json(200, {"documents": [_public(d) for d in App.store.all()]})
        m = re.fullmatch(r"/api/documents/([0-9a-f]{12})(?:/(result|raw_ocr))?", path)
        if not m:
            return self._json(404, {"error": "not found"})
        doc = App.store.get(m[1])
        if not doc:
            return self._json(404, {"error": "unknown document"})
        if m[2] is None:
            return self._json(200, {**_public(doc), "history": App.store.history(doc["id"])})
        try:
            want = int(q.get("attempt", [doc["attempt"]])[0])
        except ValueError:
            return self._json(400, {"error": "attempt must be a number"})
        if want != doc["attempt"]:
            return self._json(410, {"error": f"attempt {want} is out of date; the current attempt is "
                                             f"{doc['attempt']} ({doc['state']})", "state": doc["state"]})
        adir = App.store.attempt_dir(doc["id"], want)
        stem = Path(doc["filename"]).stem
        if m[2] == "result":
            if doc["state"] != "completed":
                return self._json(409, {"error": f"not ready: the document is '{doc['state']}'. The categorized "
                                                 "result can be downloaded once it is 'completed'.",
                                        "state": doc["state"]})
            f = adir / "final.json"
            body = f.read_bytes() if f.exists() else b""
            try:
                meta = json.loads(body)["processing"]
            except (ValueError, KeyError):
                meta = {}
            # the file must belong to this document, this attempt and this exact PDF
            if (meta.get("document_id"), meta.get("attempt"), meta.get("source_sha256")) != \
                    (doc["id"], want, doc["sha256"]):
                return self._json(500, {"error": "the stored result does not match this document/attempt; "
                                                 "it was not sent. Retry the document."})
            name = f"{stem}__{doc['id']}__attempt{want}__structured.json"
            return self._send(200, body, "application/json; charset=utf-8",
                              {"Content-Disposition": f'attachment; filename="{name}"',
                               "X-Document-Id": doc["id"], "X-Attempt": str(want), "X-Result-Kind": "structured"})
        # raw OCR: a separate, clearly named file; never the final result
        f = adir / "raw_ocr.json"
        if not doc["raw_ocr_ready"] or not f.exists():
            return self._json(409, {"error": "raw OCR is not available yet", "state": doc["state"]})
        body = json.dumps({"_notice": "RAW OCR ONLY - not categorized, not validated. "
                                      "Download the structured result for invoice data.",
                           "document_id": doc["id"], "attempt": want, "raw_ocr": json.loads(f.read_bytes())},
                          ensure_ascii=False, indent=1).encode("utf-8")
        name = f"{stem}__{doc['id']}__attempt{want}__RAW_OCR_not_categorized.json"
        return self._send(200, body, "application/json; charset=utf-8",
                          {"Content-Disposition": f'attachment; filename="{name}"',
                           "X-Document-Id": doc["id"], "X-Attempt": str(want), "X-Result-Kind": "raw_ocr"})

    # ---- POST
    def do_POST(self):
        path, q = self._route()
        if path == "/api/upload":
            n = int(self.headers.get("Content-Length") or 0)
            if n <= 0 or n > MAX_UPLOAD:
                return self._json(400, {"error": "empty or too large upload"})
            data = self.rfile.read(n)
            name = Path(q.get("name", ["invoice.pdf"])[0]).name
            if not data.startswith(b"%PDF"):
                return self._json(400, {"error": f"{name} is not a PDF"})
            fault = q.get("fail", [None])[0] if App.test_hooks else None
            doc = App.store.create(name, data, q.get("batch", [None])[0], fault)
            App.proc.submit(doc["id"], doc["attempt"])
            return self._json(201, _public(doc))
        m = re.fullmatch(r"/api/documents/([0-9a-f]{12})/retry", path)
        if m:
            doc = App.store.get(m[1])
            if not doc:
                return self._json(404, {"error": "unknown document"})
            if doc["state"] in RUNNING:
                return self._json(409, {"error": "the document is still processing"})
            n = App.store.new_attempt(doc["id"])
            if n is None:
                return self._json(409, {"error": "could not start a new attempt"})
            App.proc.submit(doc["id"], n)
            return self._json(202, _public(App.store.get(doc["id"])))
        return self._json(404, {"error": "not found"})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--data", type=Path, default=ROOT / "app_data")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--test-hooks", action="store_true", help="allow &fail=structuring on upload (testing)")
    ap.add_argument("--stage-delay", type=float, default=0.0, help="seconds per stage (testing)")
    args = ap.parse_args()
    App.store = Store(args.data)
    App.proc = Processor(App.store, args.workers, args.stage_delay)
    App.test_hooks = args.test_hooks
    App.proc.resume()
    App.proc.start_poller()
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"Invoice app on http://127.0.0.1:{args.port}  (data: {args.data})", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
