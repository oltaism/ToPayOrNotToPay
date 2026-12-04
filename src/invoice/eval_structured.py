"""Map structured invoices to the competition fields and score them against train.csv.

    uv run python -m invoice.eval_structured structured/train docs/splits/dev_ids.txt [--compare out/x.csv]

Only a measurement of the reading: the competition answers themselves come from Apertus.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from .score import ADDRESS_PARTS, FIELDS, field_results, load


def split_street(street: str | None) -> tuple[str | None, str | None]:
    if not street:
        return None, None
    m = re.match(r"^(.*\D)\s+(\d+\s?[A-Za-z]?(?:[-/]\d+)?)$", street.strip())
    if m:  # "Breitenstrasse 135"
        return m[1].strip(" ,"), m[2].replace(" ", "")
    m = re.match(r"^(\d+\s?[A-Za-z]?),?\s+(.*)$", street.strip())
    if m:  # "120, rue du Nord"
        return m[2].strip(), m[1].replace(" ", "")
    return street.strip(), None


def to_competition(s: dict) -> dict:
    sup, inv, tot, pay = s["supplier"], s["invoice"], s["totals"], s["payment"]
    a = sup["address"]
    street, number = split_street(a["street"])
    num = lambda v: float(v) if v is not None else None
    return {
        "number": inv["number"], "issued_on": inv["issue_date"], "due_on": inv["due_date"],
        "currency": inv["currency"],
        "issuer": {"name": sup["name"], "uid": sup["vat_id"] or sup["company_id"],
                   "address": {"street": street, "house_number": number, "zip": a["postal_code"],
                               "city": a["city"], "country": a["country"]}},
        "subtotal": num(tot["subtotal_excluding_tax"]),
        "total": num(tot["total_including_tax"] or tot["amount_due"]),
        "payment": {"iban": pay["iban"], "reference": pay["reference"]},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("ids")
    ap.add_argument("--truth", default="data/train.csv")
    ap.add_argument("--compare", help="a submission-style CSV to score on the same invoices")
    args = ap.parse_args()
    truth = load(Path(args.truth))
    ids = [l.strip() for l in open(args.ids, encoding="utf-8") if l.strip()]
    keys = list(FIELDS) + [f"issuer.address.{p}" for p in ADDRESS_PARTS]
    runs = {"structured": {i: to_competition(json.load(open(Path(args.folder) / f"{i}.json", encoding="utf-8")))
                           for i in ids if (Path(args.folder) / f"{i}.json").exists()}}
    if args.compare:
        runs["compare"] = {i: ex for i, (ex, _) in load(Path(args.compare)).items() if i in ids}
    common = sorted(set.intersection(*(set(r) for r in runs.values())))
    print(f"{len(common)} invoices")
    print(f"{'field':28}" + "".join(f"{n:>12}" for n in runs))
    totals = {n: 0.0 for n in runs}
    for k in keys:
        row = []
        for n, r in runs.items():
            acc = sum(field_results(r[i], truth[i][0])[k] for i in common) / len(common)
            row.append(acc)
        print(f"{k:28}" + "".join(f"{v:12.3f}" for v in row))
    from .score import extraction_score
    print(f"{'extraction score':28}" + "".join(
        f"{sum(extraction_score(r[i], truth[i][0]) for i in common) / len(common):12.3f}" for r in runs.values()))


if __name__ == "__main__":
    main()
