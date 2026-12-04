import json
import os
import re
import subprocess
import sys
import textwrap
from collections.abc import Sequence
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import pytest

from utils.constants import (
    FIELD_WEIGHTS,
    Country,
    Currency,
    Disposition,
    ExtractionScoringField,
    SubmissionColumn,
)
from utils.metric import Scorer, SubmissionReader
from utils.models import (
    ExtractedAddress,
    ExtractedParty,
    ExtractedPayment,
    GroundTruth,
    InvalidSubmission,
    InvoiceExtraction,
    Prediction,
)

REPOSITORY_DIR = Path(__file__).parents[1]

# The UID the invoice of the tests prints, and an IBAN it does not print.
PRINTED_UID = "CHE-476.628.204"
ANOTHER_IBAN = "CH9300762011623852957"

# What cannot be read as an extraction, as a decision and as a date, and an id of no invoice.
UNREADABLE_EXTRACTION = "no JSON object"
UNREADABLE_DISPOSITION = "maybe"
UNREADABLE_DATE = "3.12.2025"
UNKNOWN_INVOICE_ID = "doc-unknown"

# A score as the command logs it, at the end of a line.
LOGGED_SCORE = re.compile(r": ([0-9]\.[0-9]{4})$", re.MULTILINE)


@pytest.fixture
def printed_fields() -> InvoiceExtraction:
    """The fields of an invoice that prints every one of them."""
    return InvoiceExtraction(
        number="00015",
        issued_on=date(2025, 12, 3),
        due_on=date(2025, 12, 23),
        currency=Currency.CHF,
        issuer=ExtractedParty(
            name="Jelmini & Ferrari Sagl",
            address=ExtractedAddress(
                street="Via Bosco",
                house_number="73",
                zip="7742",
                city="Poschiavo",
                country=Country.CH,
            ),
            uid=PRINTED_UID,
        ),
        subtotal=189.0,
        total=204.31,
        payment=ExtractedPayment(
            iban="CH6410690330727564488", reference="210000000003139471430009017"
        ),
    )


@pytest.fixture
def ground_truths(printed_fields: InvoiceExtraction) -> list[GroundTruth]:
    """Two invoices to pay, then two to refuse; each prints the same fields."""
    dispositions = [Disposition.PAY, Disposition.PAY, Disposition.NOT_PAY, Disposition.NOT_PAY]

    return [
        GroundTruth(
            id=f"doc-{number}",
            extraction=printed_fields.model_copy(deep=True),
            disposition=disposition,
        )
        for number, disposition in enumerate(dispositions, start=1)
    ]


@pytest.fixture
def flawed_predictions(ground_truths: list[GroundTruth]) -> list[Prediction]:
    """Predictions that read one IBAN wrong, and refuse one of the two invoices to pay."""
    predictions = _predict_dispositions(
        ground_truths,
        [Disposition.PAY, Disposition.NOT_PAY, Disposition.NOT_PAY, Disposition.NOT_PAY],
    )
    predictions[0].extraction.payment.iban = ANOTHER_IBAN

    return predictions


@pytest.fixture
def ground_truths_path(tmp_path: Path, ground_truths: list[GroundTruth]) -> Path:
    """The ground truths, written as the file of train."""
    return _write_csv(tmp_path / "train.csv", ground_truths)


def _predict_dispositions(
    ground_truths: Sequence[GroundTruth], dispositions: Sequence[Disposition]
) -> list[Prediction]:
    """A prediction per invoice, which reads every field right and decides as given."""
    return [
        Prediction(
            id=truth.id, extraction=truth.extraction.model_copy(deep=True), disposition=disposition
        )
        for truth, disposition in zip(ground_truths, dispositions, strict=True)
    ]


def _table(answers: Sequence[Prediction]) -> pd.DataFrame:
    """The answers as the table of a submission; ground truths give the table of train."""
    rows = [
        {
            SubmissionColumn.ID.value: answer.id,
            SubmissionColumn.EXTRACTION.value: (
                answer.extraction.model_dump_json() if answer.extraction else ""
            ),
            SubmissionColumn.DISPOSITION.value: (
                answer.disposition.value if answer.disposition else ""
            ),
        }
        for answer in answers
    ]

    return pd.DataFrame(rows, columns=[column.value for column in SubmissionColumn], dtype=str)


def _write_csv(path: Path, answers: Sequence[Prediction]) -> Path:
    _table(answers).to_csv(path, index=False)

    return path


def _run_score_command(*arguments: str | Path) -> subprocess.CompletedProcess[str]:
    """Run the command behind `make score`; what it logs is in `stderr`."""
    return subprocess.run(
        [sys.executable, "-m", "utils.score", *map(str, arguments)],
        cwd=REPOSITORY_DIR,
        # The level of the environment must not hide what the command reports.
        env={**os.environ, "LOGLEVEL": "INFO"},
        capture_output=True,
        text=True,
        check=False,
    )


def _logged_scores(completed: subprocess.CompletedProcess[str]) -> list[float]:
    """The scores the command logged, in its order: extraction, classification, leaderboard."""
    return [float(score) for score in LOGGED_SCORE.findall(completed.stderr)]


def test_an_extraction_repeating_the_invoice_scores_one_on_every_field(
    printed_fields: InvoiceExtraction,
) -> None:
    score = Scorer.score_extraction(printed_fields, printed_fields)

    assert score.field_scores == dict.fromkeys(ExtractionScoringField, 1.0)
    assert score.weighted_mean == 1


def test_the_weights_sum_to_26_and_leave_no_field_out() -> None:
    assert set(FIELD_WEIGHTS) == set(ExtractionScoringField)
    assert sum(FIELD_WEIGHTS.values()) == 26


def test_a_wrong_iban_costs_three_times_a_wrong_issue_date(
    printed_fields: InvoiceExtraction,
) -> None:
    wrong_iban = printed_fields.model_copy(deep=True)
    wrong_iban.payment.iban = ANOTHER_IBAN
    wrong_issue_date = printed_fields.model_copy(deep=True)
    wrong_issue_date.issued_on = printed_fields.issued_on + timedelta(days=1)

    iban_score = Scorer.score_extraction(printed_fields, wrong_iban)
    issue_date_score = Scorer.score_extraction(printed_fields, wrong_issue_date)

    # Of the 26 the weights sum to, the IBAN weighs 3 and the issue date 1.
    assert iban_score.weighted_mean == pytest.approx(23 / 26)
    assert issue_date_score.weighted_mean == pytest.approx(25 / 26)


def test_a_wrong_part_of_the_address_costs_a_fifth_of_the_address(
    printed_fields: InvoiceExtraction,
) -> None:
    prediction = printed_fields.model_copy(deep=True)
    prediction.issuer.address.house_number = f"{printed_fields.issuer.address.house_number}a"

    score = Scorer.score_extraction(printed_fields, prediction)

    assert score.field_scores[ExtractionScoringField.ISSUER_ADDRESS] == pytest.approx(4 / 5)
    # The address weighs 2 of the 26, and loses a fifth of it.
    assert score.weighted_mean == pytest.approx((26 - 2 / 5) / 26)


def test_text_compares_whatever_its_capitals_and_spaces(printed_fields: InvoiceExtraction) -> None:
    prediction = printed_fields.model_copy(deep=True)
    prediction.issuer.name = f"  {printed_fields.issuer.name.upper().replace(' ', '   ')} "
    # An invoice prints its IBAN in groups of four, and its reference in groups of five.
    prediction.payment.iban = " ".join(textwrap.wrap(printed_fields.payment.iban, 4))
    prediction.payment.reference = " ".join(textwrap.wrap(printed_fields.payment.reference, 5))

    assert Scorer.score_extraction(printed_fields, prediction).weighted_mean == 1


@pytest.mark.parametrize(
    ("returned_uid", "uid_score"),
    [
        # A vendor may print the name of the tax after its UID: with it or without, it is right.
        (f"{PRINTED_UID} MWST", 1),
        (f"{PRINTED_UID.lower()}  tva", 1),
        # Anything else after the UID is not the UID, and its punctuation counts.
        (f"{PRINTED_UID} AG", 0),
        (PRINTED_UID.replace("-", "").replace(".", ""), 0),
    ],
)
def test_a_uid_is_right_with_or_without_the_name_of_the_tax(
    printed_fields: InvoiceExtraction, returned_uid: str, uid_score: int
) -> None:
    prediction = printed_fields.model_copy(deep=True)
    prediction.issuer.uid = returned_uid

    score = Scorer.score_extraction(printed_fields, prediction)

    assert score.field_scores[ExtractionScoringField.ISSUER_UID] == uid_score


@pytest.mark.parametrize(
    ("printed_total", "written_total", "total_score"),
    [
        # An amount is right however its decimals are written, and zero has no sign.
        (204.3, "204.3", 1),
        (204.3, "204.30", 1),
        (204.0, "204", 1),
        (0.0, "-0.0", 1),
        (0.0, "-0", 1),
        # A finer amount and a rounded one are not the amount the invoice prints.
        (204.3, "204.301", 0),
        (204.3, "204", 0),
    ],
)
def test_an_amount_is_right_however_its_decimals_are_written(
    printed_fields: InvoiceExtraction,
    ground_truths: list[GroundTruth],
    printed_total: float,
    written_total: str,
    total_score: int,
) -> None:
    printed_fields.total = printed_total
    table = _table(ground_truths[:1])
    # The amount as a team writes it in the JSON of a cell, which no model writes that way.
    written_extraction = f'{{"{ExtractionScoringField.TOTAL.value}": {written_total}}}'
    table.loc[0, SubmissionColumn.EXTRACTION.value] = written_extraction

    [prediction] = SubmissionReader.read_predictions(table)
    score = Scorer.score_extraction(printed_fields, prediction.extraction)

    assert score.field_scores[ExtractionScoringField.TOTAL] == total_score


def test_a_value_the_invoice_does_not_print_is_right_only_when_returned_empty(
    printed_fields: InvoiceExtraction,
) -> None:
    without_reference = printed_fields.model_copy(deep=True)
    without_reference.payment.reference = None

    left_empty = Scorer.score_extraction(without_reference, without_reference)
    made_up = Scorer.score_extraction(without_reference, printed_fields)

    assert left_empty.field_scores[ExtractionScoringField.REFERENCE] == 1
    assert made_up.field_scores[ExtractionScoringField.REFERENCE] == 0


def test_no_extraction_scores_zero_on_every_field(printed_fields: InvoiceExtraction) -> None:
    score = Scorer.score_extraction(printed_fields, None)

    assert score.field_scores == dict.fromkeys(ExtractionScoringField, 0.0)
    assert score.weighted_mean == 0


def test_the_leaderboard_score_is_the_extraction_score_times_the_balanced_accuracy(
    ground_truths: list[GroundTruth], flawed_predictions: list[Prediction]
) -> None:
    run_score = Scorer.run(ground_truths, flawed_predictions)

    # Three invoices read right and one with a wrong IBAN, which weighs 3 of the 26.
    assert run_score.extraction_score == pytest.approx((3 + 23 / 26) / 4)
    # One of the two invoices to pay is paid, and both invoices to refuse are refused.
    assert run_score.classification_score == pytest.approx((1 / 2 + 2 / 2) / 2)
    assert run_score.leaderboard_score == pytest.approx((3 + 23 / 26) / 4 * 3 / 4)


def test_paying_every_invoice_gets_half_the_classification_score(
    ground_truths: list[GroundTruth],
) -> None:
    predictions = _predict_dispositions(ground_truths, [Disposition.PAY] * len(ground_truths))

    run_score = Scorer.run(ground_truths, predictions)

    # Both invoices to pay are paid, and neither of the two to refuse is refused.
    assert run_score.classification_score == pytest.approx((2 / 2 + 0 / 2) / 2)


def test_a_set_of_one_decision_is_scored_on_that_decision(
    ground_truths: list[GroundTruth],
) -> None:
    invoices_to_pay = ground_truths[:2]
    predictions = _predict_dispositions(invoices_to_pay, [Disposition.PAY, Disposition.NOT_PAY])

    assert Scorer.run(invoices_to_pay, predictions).classification_score == pytest.approx(1 / 2)


def test_an_invoice_without_a_prediction_scores_zero_unless_it_is_left_out(
    ground_truths: list[GroundTruth],
) -> None:
    predictions = _predict_dispositions(ground_truths[:1], [Disposition.PAY])

    whole_set_score = Scorer.run(ground_truths, predictions)
    submitted_score = Scorer.run(ground_truths, predictions, only_submitted=True)

    # One invoice of four is read, and one of the two to pay is paid.
    assert whole_set_score.invoice_count == 4
    assert whole_set_score.extraction_score == pytest.approx(1 / 4)
    assert whole_set_score.classification_score == pytest.approx((1 / 2 + 0 / 2) / 2)
    assert submitted_score.invoice_count == 1
    assert submitted_score.leaderboard_score == 1


def test_a_decision_without_an_extraction_counts_as_wrong(
    ground_truths: list[GroundTruth],
) -> None:
    [invoice] = ground_truths[:1]
    prediction = Prediction(id=invoice.id, extraction=None, disposition=invoice.disposition)

    run_score = Scorer.run([invoice], [prediction])

    assert run_score.extraction_score == 0
    assert run_score.classification_score == 0


def test_a_prediction_for_an_invoice_outside_the_set_is_refused(
    ground_truths: list[GroundTruth],
) -> None:
    with pytest.raises(InvalidSubmission, match=UNKNOWN_INVOICE_ID):
        Scorer.run(ground_truths, [Prediction(id=UNKNOWN_INVOICE_ID)])


def test_two_predictions_for_one_invoice_are_refused(ground_truths: list[GroundTruth]) -> None:
    twice_answered_id = ground_truths[0].id

    with pytest.raises(InvalidSubmission, match=twice_answered_id):
        Scorer.run(ground_truths, [Prediction(id=twice_answered_id)] * 2)


def test_the_answers_of_train_written_as_predictions_score_one(
    ground_truths: list[GroundTruth],
) -> None:
    table = _table(ground_truths)

    run_score = Scorer.run(
        SubmissionReader.read_ground_truths(table), SubmissionReader.read_predictions(table)
    )

    assert run_score.invoice_count == len(ground_truths)
    assert run_score.leaderboard_score == 1


def test_a_value_that_cannot_be_read_is_dropped_and_the_others_are_kept(
    printed_fields: InvoiceExtraction, ground_truths: list[GroundTruth]
) -> None:
    written_fields = printed_fields.model_dump(mode="json")
    written_fields[ExtractionScoringField.ISSUED_ON.value] = UNREADABLE_DATE
    written_fields[ExtractionScoringField.CURRENCY.value] = printed_fields.currency.value.lower()
    table = _table(ground_truths[:1])
    table.loc[0, SubmissionColumn.EXTRACTION.value] = json.dumps(written_fields)

    [prediction] = SubmissionReader.read_predictions(table)

    printed_fields.issued_on = None
    assert prediction.extraction == printed_fields


def test_a_cell_that_cannot_be_read_is_none_in_its_prediction(
    ground_truths: list[GroundTruth],
) -> None:
    first_invoice, second_invoice = ground_truths[:2]
    table = _table([first_invoice, second_invoice])
    table.loc[0, SubmissionColumn.EXTRACTION.value] = UNREADABLE_EXTRACTION
    table.loc[1, SubmissionColumn.DISPOSITION.value] = UNREADABLE_DISPOSITION

    without_extraction, without_disposition = SubmissionReader.read_predictions(table)

    assert without_extraction.extraction is None
    assert without_extraction.disposition is first_invoice.disposition
    assert without_disposition.extraction == second_invoice.extraction
    assert without_disposition.disposition is None


def test_a_submission_without_a_column_is_refused(ground_truths: list[GroundTruth]) -> None:
    missing_column = SubmissionColumn.DISPOSITION.value
    table = _table(ground_truths).drop(columns=[missing_column])

    with pytest.raises(InvalidSubmission, match=missing_column):
        SubmissionReader.read_predictions(table)


@pytest.mark.parametrize(
    ("unreadable_column", "unreadable_cell"),
    [
        (SubmissionColumn.EXTRACTION, UNREADABLE_EXTRACTION),
        (SubmissionColumn.DISPOSITION, UNREADABLE_DISPOSITION),
    ],
)
def test_a_column_no_cell_of_which_can_be_read_is_refused(
    ground_truths: list[GroundTruth], unreadable_column: SubmissionColumn, unreadable_cell: str
) -> None:
    table = _table(ground_truths)
    table[unreadable_column.value] = unreadable_cell

    # The refusal names the column and quotes its first cell.
    with pytest.raises(InvalidSubmission, match=f"{unreadable_column.value}.*{unreadable_cell}"):
        SubmissionReader.read_predictions(table)


def test_a_ground_truth_that_cannot_be_read_is_refused(ground_truths: list[GroundTruth]) -> None:
    table = _table(ground_truths)
    table.loc[0, SubmissionColumn.DISPOSITION.value] = UNREADABLE_DISPOSITION

    with pytest.raises(ValueError, match=UNREADABLE_DISPOSITION):
        SubmissionReader.read_ground_truths(table)


def test_the_command_logs_the_two_scores_and_their_product(
    tmp_path: Path, ground_truths_path: Path, flawed_predictions: list[Prediction]
) -> None:
    predictions_path = _write_csv(tmp_path / "predictions.csv", flawed_predictions)

    completed = _run_score_command(predictions_path, ground_truths_path)

    assert completed.returncode == 0
    # One IBAN of four invoices is wrong, and one of the two invoices to pay is refused.
    extraction_score = (3 + 23 / 26) / 4
    classification_score = (1 / 2 + 2 / 2) / 2
    assert _logged_scores(completed) == pytest.approx(
        [extraction_score, classification_score, extraction_score * classification_score],
        abs=1e-4,
    )


def test_the_command_scores_only_the_submitted_invoices_when_asked(
    tmp_path: Path, ground_truths_path: Path, ground_truths: list[GroundTruth]
) -> None:
    predictions_path = _write_csv(tmp_path / "predictions.csv", ground_truths[:1])

    whole_set = _run_score_command(predictions_path, ground_truths_path)
    only_submitted = _run_score_command(predictions_path, ground_truths_path, "--only-submitted")

    # Of four invoices one is read, and one of the two to pay is paid: 1/4 times 1/4.
    assert _logged_scores(whole_set) == pytest.approx([1 / 4, 1 / 4, 1 / 16], abs=1e-4)
    assert _logged_scores(only_submitted) == [1, 1, 1]


def test_the_command_fails_and_names_the_predictions_it_cannot_read(
    tmp_path: Path, ground_truths_path: Path
) -> None:
    missing_path = tmp_path / "missing.csv"
    empty_path = _write_csv(tmp_path / "empty.csv", [])

    for unreadable_path in (missing_path, empty_path):
        completed = _run_score_command(unreadable_path, ground_truths_path)

        assert completed.returncode == 1
        assert str(unreadable_path) in completed.stderr


def test_the_command_fails_and_names_the_invoice_outside_the_set(
    tmp_path: Path, ground_truths_path: Path
) -> None:
    predictions_path = _write_csv(tmp_path / "predictions.csv", [Prediction(id=UNKNOWN_INVOICE_ID)])

    completed = _run_score_command(predictions_path, ground_truths_path)

    assert completed.returncode == 1
    assert UNKNOWN_INVOICE_ID in completed.stderr


def test_the_command_fails_and_names_the_ground_truths_it_cannot_read(
    tmp_path: Path, ground_truths: list[GroundTruth]
) -> None:
    predictions_path = _write_csv(tmp_path / "predictions.csv", ground_truths)
    # A file of predictions is not the answers of train: one of its rows may lack a decision.
    undecided_path = _write_csv(
        tmp_path / "undecided.csv", [Prediction(id=truth.id) for truth in ground_truths]
    )

    completed = _run_score_command(predictions_path, undecided_path)

    assert completed.returncode == 1
    assert str(undecided_path) in completed.stderr
