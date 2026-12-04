"""Write and check a submission with the organisers' own models (utils/), not a copy of them.

Every extraction goes through `utils.models.InvoiceExtraction` before it is written, so the CSV
holds exactly the types Kaggle reads. A value the model refuses is dropped (null) and reported,
the same way the scorer would drop it, instead of failing the whole row.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import pandas as pd
from pydantic import ValidationError

from utils.constants import Disposition, SubmissionColumn
from utils.metric import Scorer, SubmissionReader
from utils.models import InvoiceExtraction

logger = logging.getLogger(__name__)


def to_extraction(fields: dict, invoice_id: str = "") -> tuple[InvoiceExtraction, list[str]]:
    """The official extraction of a dict; values it refuses are removed and listed."""
    fields = {k: (dict(v) if isinstance(v, dict) else v) for k, v in fields.items()}
    for key in ("issuer", "payment"):
        if isinstance(fields.get(key), dict) and isinstance(fields[key].get("address"), dict):
            fields[key]["address"] = dict(fields[key]["address"])
    dropped: list[str] = []
    for _ in range(20):
        try:
            return InvoiceExtraction.model_validate(fields), dropped
        except ValidationError as error:
            for problem in error.errors():
                path = [str(k) for k in problem["loc"]]
                dropped.append(f"{'.'.join(path)}: {problem['msg']}")
                group = fields
                for k in path[:-1]:
                    group = group.get(k) if isinstance(group, dict) else None
                if isinstance(group, dict):
                    group.pop(path[-1], None)
    logger.warning("%s: extraction could not be validated", invoice_id)
    return InvoiceExtraction(), dropped


def write_submission(rows: list[tuple[str, dict, str]], path: Path) -> dict[str, list[str]]:
    """Write (id, extraction dict, disposition) rows; returns the values dropped per invoice."""
    out, dropped_all = [], {}
    for invoice_id, fields, disposition in rows:
        extraction, dropped = to_extraction(fields, invoice_id)
        if dropped:
            dropped_all[invoice_id] = dropped
        out.append({SubmissionColumn.ID.value: invoice_id,
                    SubmissionColumn.EXTRACTION.value: extraction.model_dump_json(),
                    SubmissionColumn.DISPOSITION.value: Disposition(disposition).value})
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(out, columns=[c.value for c in SubmissionColumn]).to_csv(path, index=False)
    return dropped_all


def check_submission(path: Path, template: Path = Path("data/submission.csv")) -> list[str]:
    """Problems that would make Kaggle refuse or under-score the file; empty when it is fine."""
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    expected = pd.read_csv(template, dtype=str, keep_default_na=False)[SubmissionColumn.ID.value]
    problems = []
    if list(table.columns) != [c.value for c in SubmissionColumn]:
        problems.append(f"columns are {list(table.columns)}")
    ids = table[SubmissionColumn.ID.value].tolist()
    if sorted(ids) != sorted(expected):
        problems.append(f"ids differ from {template}: {len(set(expected) - set(ids))} missing, "
                        f"{len(set(ids) - set(expected))} extra, {len(ids) - len(set(ids))} repeated")
    predictions = SubmissionReader.read_predictions(table)  # the organisers' reader
    problems += [f"{p.id}: extraction unreadable" for p in predictions if p.extraction is None]
    problems += [f"{p.id}: disposition unreadable" for p in predictions if p.disposition is None]
    return problems


def score(path: Path, truth: Path = Path("data/train.csv"), only_submitted: bool = True):
    """The organisers' scorer on train: extraction, classification and their product."""
    truths = SubmissionReader.read_ground_truths(pd.read_csv(truth, dtype=str, keep_default_na=False))
    predictions = SubmissionReader.read_predictions(pd.read_csv(path, dtype=str, keep_default_na=False))
    return Scorer.run(truths, predictions, only_submitted)


def main() -> int:
    """uv run python -m invoice.submission check out/submission.csv"""
    if len(sys.argv) < 3 or sys.argv[1] not in ("check", "score"):
        print("usage: python -m invoice.submission check|score <file.csv>")
        return 2
    path = Path(sys.argv[2])
    if sys.argv[1] == "score":
        r = score(path)
        print(f"{r.invoice_count} invoices: extraction {r.extraction_score:.4f}  classification "
              f"{r.classification_score:.4f}  leaderboard {r.leaderboard_score:.4f}")
        return 0
    problems = check_submission(path)
    rows = len(pd.read_csv(path, dtype=str))
    if problems:
        print(f"{rows} rows, {len(problems)} problem(s):")
        for p in problems[:30]:
            print("  " + p)
        return 1
    print(f"{rows} rows: OK, ready to upload")
    return 0


if __name__ == "__main__":
    sys.exit(main())
