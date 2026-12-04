"""Automated failure analysis: for each field, the wrong predictions next to the truth
and the decision errors with the reasons that caused them.

    uv run python -m invoice.failures out/dev_rules_v1.csv [--field issuer.name] [--max 15]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .score import ADDRESS_KIND, ADDRESS_PARTS, FIELDS, get, load, norm


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("predictions", type=Path)
    ap.add_argument("--truth", type=Path, default=Path("data/train.csv"))
    ap.add_argument("--field", default=None)
    ap.add_argument("--max", type=int, default=12)
    args = ap.parse_args()
    pred, truth = load(args.predictions), load(args.truth)
    trace_dir = args.predictions.parent / (args.predictions.stem + "_trace")
    kinds = {**{k: v[1] for k, v in FIELDS.items()}, **{f"issuer.address.{a}": ADDRESS_KIND[a] for a in ADDRESS_PARTS}}
    for field, kind in kinds.items():
        if args.field and field != args.field:
            continue
        wrong = [(i, get(p[0], field), get(truth[i][0], field)) for i, p in pred.items()
                 if i in truth and norm(get(p[0], field), kind) != norm(get(truth[i][0], field), kind)]
        if not wrong:
            continue
        print(f"\n### {field}: {len(wrong)} wrong")
        for i, p, t in wrong[: args.max]:
            print(f"  {i}  pred={p!r}  truth={t!r}")
    print("\n### decision errors")
    for i, p in pred.items():
        if i in truth and p[1] != truth[i][1]:
            tr = trace_dir / f"{i}.json"
            why = json.loads(tr.read_text(encoding="utf-8"))["reasons"] if tr.exists() else "?"
            print(f"  {i}  pred={p[1]}  truth={truth[i][1]}  reasons={why}")


if __name__ == "__main__":
    main()
