"""Local copy of the competition metric, so both scores can be seen apart.

Extraction: per invoice, the weight of the fields right over 26, field by field,
exact match after the normalisations the competition page allows. Mean over invoices.
Classification: balanced accuracy of pay / not_pay.
Leaderboard: extraction x classification.

Usage:
    uv run python -m invoice.score predictions.csv [--truth train.csv] [--details out.csv]
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from decimal import Decimal, InvalidOperation
from pathlib import Path

ADDRESS_PARTS = ["street", "house_number", "zip", "city", "country"]

# field -> (weight, comparison kind)
FIELDS = {
    "payment.iban": (3, "nospace"),
    "total": (3, "number"),
    "currency": (3, "case"),
    "payment.reference": (3, "nospace"),
    "issuer.name": (3, "text"),
    "number": (3, "text"),
    "due_on": (2, "exact"),
    "issuer.uid": (2, "uid"),
    "issued_on": (1, "exact"),
    "subtotal": (1, "number"),
}
ADDRESS_WEIGHT = 2
TOTAL_WEIGHT = sum(w for w, _ in FIELDS.values()) + ADDRESS_WEIGHT  # 26

ADDRESS_KIND = {"street": "text", "house_number": "text", "zip": "text", "city": "text", "country": "case"}
TAX_SUFFIX = re.compile(r"\s*(MWST|TVA|IVA|VAT|MWST\.|TVA\.|IVA\.)\s*$", re.IGNORECASE)


def get(obj: dict | None, path: str):
    for key in path.split("."):
        if not isinstance(obj, dict):
            return None
        obj = obj.get(key)
    return obj


def norm(value, kind: str):
    if value is None:
        return None
    if kind == "number":
        try:
            return Decimal(str(value)).normalize()
        except InvalidOperation:
            return str(value)
    s = str(value)
    if kind == "exact":
        return s
    if kind == "case":
        return s.strip().upper()
    if kind == "nospace":
        return re.sub(r"\s+", "", s).upper()
    if kind == "uid":
        s = TAX_SUFFIX.sub("", s.strip())
        return re.sub(r"\s+", " ", s).strip().upper()
    # text: capitals and extra spaces ignored
    return re.sub(r"\s+", " ", s).strip().upper()


def field_results(pred: dict | None, truth: dict) -> dict[str, float]:
    """1.0 / 0.0 per field (address parts separately)."""
    pred = pred or {}
    out = {}
    for path, (_, kind) in FIELDS.items():
        out[path] = float(norm(get(pred, path), kind) == norm(get(truth, path), kind))
    for part in ADDRESS_PARTS:
        p = get(pred, f"issuer.address.{part}")
        t = get(truth, f"issuer.address.{part}")
        out[f"issuer.address.{part}"] = float(norm(p, ADDRESS_KIND[part]) == norm(t, ADDRESS_KIND[part]))
    return out


def extraction_score(pred: dict | None, truth: dict) -> float:
    r = field_results(pred, truth)
    got = sum(FIELDS[p][0] * r[p] for p in FIELDS)
    got += sum(ADDRESS_WEIGHT / len(ADDRESS_PARTS) * r[f"issuer.address.{a}"] for a in ADDRESS_PARTS)
    return got / TOTAL_WEIGHT


def balanced_accuracy(pred: list[str], truth: list[str]) -> float:
    shares = []
    for label in ("pay", "not_pay"):
        idx = [i for i, t in enumerate(truth) if t == label]
        if idx:
            shares.append(sum(pred[i] == label for i in idx) / len(idx))
    return sum(shares) / len(shares) if shares else 0.0


def load(path: Path) -> dict[str, tuple[dict | None, str]]:
    out = {}
    with open(path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            try:
                ex = json.loads(row["extraction"]) if row["extraction"] else None
            except json.JSONDecodeError:
                ex = None
            out[row["id"]] = (ex, row["disposition"])
    return out


def evaluate(pred_path: Path, truth_path: Path, details: Path | None = None) -> dict:
    pred, truth = load(pred_path), load(truth_path)
    ids = [i for i in pred if i in truth]
    ex_scores, per_field = [], {}
    rows = []
    for i in ids:
        r = field_results(pred[i][0], truth[i][0])
        for k, v in r.items():
            per_field.setdefault(k, []).append(v)
        s = extraction_score(pred[i][0], truth[i][0])
        ex_scores.append(s)
        rows.append({"id": i, "extraction": round(s, 4), "pred": pred[i][1], "truth": truth[i][1],
                     **{k: int(v) for k, v in r.items()}})
    ext = sum(ex_scores) / len(ex_scores) if ex_scores else 0.0
    cls = balanced_accuracy([pred[i][1] for i in ids], [truth[i][1] for i in ids])
    if details:
        with open(details, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    return {
        "n": len(ids),
        "extraction": ext,
        "classification": cls,
        "leaderboard": ext * cls,
        "per_field": {k: sum(v) / len(v) for k, v in per_field.items()},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("predictions", type=Path)
    ap.add_argument("--truth", type=Path, default=Path("data/train.csv"))
    ap.add_argument("--details", type=Path, default=None)
    args = ap.parse_args()
    r = evaluate(args.predictions, args.truth, args.details)
    print(f"invoices       {r['n']}")
    print(f"extraction     {r['extraction']:.4f}")
    print(f"classification {r['classification']:.4f}")
    print(f"leaderboard    {r['leaderboard']:.4f}")
    print("per field accuracy:")
    for k, v in sorted(r["per_field"].items(), key=lambda kv: kv[1]):
        print(f"  {k:28s} {v:.3f}")


if __name__ == "__main__":
    main()
