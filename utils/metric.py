import json
import logging
from collections import Counter
from collections.abc import Sequence
from functools import reduce

import pandas as pd
from pydantic import BaseModel, ValidationError

from .constants import (
    MAX_CELL_CHARACTERS_IN_ERROR,
    MAX_IDS_IN_ERROR,
    UID_VAT_SUFFIX,
    Disposition,
    ExtractionScoringField,
    SubmissionColumn,
)
from .models import (
    ExtractionScore,
    GroundTruth,
    InvalidSubmission,
    InvoiceExtraction,
    Prediction,
    RunScore,
)

logger = logging.getLogger(__name__)


class Scorer:
    """Scores predictions against the ground truths, as the leaderboard does.

    The extraction score compares each field you read with the one the invoice prints. The
    classification score is the balanced accuracy of your decisions. To measure something
    else, add it here.
    """

    @classmethod
    def run(
        cls,
        ground_truths: Sequence[GroundTruth],
        predictions: Sequence[Prediction],
        only_submitted: bool = False,
    ) -> RunScore:
        """Score the predictions for a set of invoices.

        Args:
            ground_truths: The right answer of every invoice of the set.
            predictions: Your answers, at most one per invoice.
            only_submitted: Whether to score only the invoices that have a prediction, so
                that you can keep a part of the set aside. Otherwise every invoice of the
                set is scored, and one without a prediction scores 0 on the extraction and
                counts as a wrong decision.

        Returns:
            The extraction score, the classification score and their product.

        Raises:
            InvalidSubmission: If a prediction answers an invoice outside the set, or two
                predictions answer the same invoice.
        """
        cls._validate_ids(ground_truths, predictions)

        submitted_ids = {prediction.id for prediction in predictions}
        unsubmitted_count = sum(truth.id not in submitted_ids for truth in ground_truths)

        if only_submitted:
            ground_truths = [truth for truth in ground_truths if truth.id in submitted_ids]

        elif unsubmitted_count:
            logger.warning(
                "%d of %d invoices have no prediction: each scores 0 on the extraction and "
                "counts as a wrong decision. Score only the submitted ones to leave them out.",
                unsubmitted_count,
                len(ground_truths),
            )

        ground_truth_prediction_pairs = cls._pair_ground_truths_and_predictions(
            ground_truths, predictions
        )
        extraction_scores = [
            cls.score_extraction(truth.extraction, prediction.extraction)
            for truth, prediction in ground_truth_prediction_pairs
        ]

        return RunScore(
            invoice_count=len(ground_truths),
            extraction_score=cls._mean([score.weighted_mean for score in extraction_scores]),
            classification_score=cls._balanced_accuracy(ground_truth_prediction_pairs),
        )

    @classmethod
    def score_extraction(
        cls, true_extraction: InvoiceExtraction, predicted_extraction: InvoiceExtraction | None
    ) -> ExtractionScore:
        """Score the fields read off one invoice.

        Args:
            true_extraction: The fields the invoice prints.
            predicted_extraction: The fields you read; None if you returned no JSON object.

        Returns:
            The score of each field; all 0 without a predicted extraction.
        """
        if predicted_extraction is None:
            return ExtractionScore(field_scores=dict.fromkeys(ExtractionScoringField, 0.0))

        true_extraction = cls._normalize_extraction(true_extraction)
        predicted_extraction = cls._normalize_extraction(predicted_extraction)

        return ExtractionScore(
            field_scores={
                field: cls._match_values(
                    cls._read_field(true_extraction, field),
                    cls._read_field(predicted_extraction, field),
                )
                for field in ExtractionScoringField
            }
        )

    @staticmethod
    def _pair_ground_truths_and_predictions(
        ground_truths: Sequence[GroundTruth], predictions: Sequence[Prediction]
    ) -> list[tuple[GroundTruth, Prediction]]:
        """Pair each ground truth with its corresponding prediction.

        If a ground truth has no matching prediction, pair it with an empty prediction.
        """
        prediction_per_id = {prediction.id: prediction for prediction in predictions}

        return [
            (truth, prediction_per_id.get(truth.id, Prediction(id=truth.id)))
            for truth in ground_truths
        ]

    @staticmethod
    def _normalize_extraction(extraction: InvoiceExtraction) -> InvoiceExtraction:
        """A copy whose IBAN, reference and UID are written one way.

        An invoice prints an IBAN and a reference in groups, so their spaces are removed. A
        vendor may print the name of the tax after its UID, so that name is removed.
        """
        normalized_extraction = extraction.model_copy(deep=True)

        if normalized_extraction.payment.iban is not None:
            normalized_extraction.payment.iban = "".join(normalized_extraction.payment.iban.split())

        if normalized_extraction.payment.reference is not None:
            normalized_extraction.payment.reference = "".join(
                normalized_extraction.payment.reference.split()
            )

        if normalized_extraction.issuer.uid is not None:
            single_spaced_uid = " ".join(normalized_extraction.issuer.uid.split())
            normalized_extraction.issuer.uid = UID_VAT_SUFFIX.sub("", single_spaced_uid)

        return normalized_extraction

    @staticmethod
    def _read_field(extraction: InvoiceExtraction, field: ExtractionScoringField) -> object:
        """The value of a field in an extraction; for the address, the whole address."""
        return reduce(getattr, field.value.split("."), extraction)

    @classmethod
    def _match_values(cls, true_value: object, predicted_value: object) -> float:
        """1 when the two values are equal, otherwise 0; for the address, the mean of its parts."""
        if not isinstance(true_value, BaseModel):
            return float(
                cls._normalize_value_for_comparison(true_value)
                == cls._normalize_value_for_comparison(predicted_value)
            )

        return cls._mean(
            [
                cls._match_values(getattr(true_value, name), getattr(predicted_value, name))
                for name in type(true_value).model_fields
            ]
        )

    @staticmethod
    def _normalize_value_for_comparison(value: object) -> str:
        """A value as the text it is compared on, so that two ways of writing it are equal."""
        if value is None:
            return ""
        if isinstance(value, float):
            two_decimals = format(value or 0.0, ".2f")
            return two_decimals if float(two_decimals) == value else repr(value)

        # Text, a date or a code: capitals and repeated spaces do not count.
        return " ".join(str(value).lower().split())

    @classmethod
    def _balanced_accuracy(
        cls, truth_prediction_pairs: Sequence[tuple[GroundTruth, Prediction]]
    ) -> float:
        """The mean of the accuracy on the invoices to pay and on the invoices not to pay."""
        accuracies = [
            cls._accuracy_on(disposition, truth_prediction_pairs) for disposition in Disposition
        ]

        # A set that holds invoices of one kind only is scored on that kind.
        return cls._mean([accuracy for accuracy in accuracies if accuracy is not None])

    @staticmethod
    def _accuracy_on(
        disposition: Disposition,
        truth_prediction_pairs: Sequence[tuple[GroundTruth, Prediction]],
    ) -> float | None:
        """The share decided rightly among the invoices of one decision; None without any."""

        correctly_classified = [
            prediction.extraction is not None and prediction.disposition is disposition
            for truth, prediction in truth_prediction_pairs
            if truth.disposition is disposition
        ]

        return (
            sum(correctly_classified) / len(correctly_classified) if correctly_classified else None
        )

    @staticmethod
    def _validate_ids(
        ground_truths: Sequence[GroundTruth], predictions: Sequence[Prediction]
    ) -> None:
        """Refuse predictions for invoices outside the set, or several for one invoice."""
        known_ids = {truth.id for truth in ground_truths}
        prediction_count_per_id = Counter(prediction.id for prediction in predictions)
        unknown_ids = sorted(prediction_count_per_id.keys() - known_ids)
        repeated_ids = sorted(
            invoice_id for invoice_id, count in prediction_count_per_id.items() if count > 1
        )

        problems: list[str] = []
        if unknown_ids:
            problems.append(
                f"{len(unknown_ids)} ids name no invoice of the set, the first being "
                f"{', '.join(unknown_ids[:MAX_IDS_IN_ERROR])}"
            )

        if repeated_ids:
            problems.append(
                f"{len(repeated_ids)} ids are answered more than once, the first being "
                f"{', '.join(repeated_ids[:MAX_IDS_IN_ERROR])}"
            )

        if problems:
            raise InvalidSubmission("; ".join(problems) + ".")

    @staticmethod
    def _mean(values: Sequence[float]) -> float:
        """The mean of some scores; 0 when there is none."""
        return sum(values) / len(values) if values else 0.0


class SubmissionReader:
    """Reads `train.csv` and a submission, given as tables, into the models that are scored."""

    @classmethod
    def read_ground_truths(cls, table: pd.DataFrame) -> list[GroundTruth]:
        """Read the rows of `train.csv`.

        Args:
            table: The table, with the columns `id`, `extraction` and `disposition`.

        Returns:
            The right answer of each invoice.

        Raises:
            KeyError: If the table lacks a column.
            ValueError: If a cell cannot be read: a ground truth is always complete.
        """
        return [
            GroundTruth(
                id=row[SubmissionColumn.ID],
                extraction=InvoiceExtraction.model_validate_json(row[SubmissionColumn.EXTRACTION]),
                disposition=Disposition(row[SubmissionColumn.DISPOSITION]),
            )
            for row in cls._extract_rows_from_table(table)
        ]

    @classmethod
    def read_predictions(cls, table: pd.DataFrame) -> list[Prediction]:
        """Read the rows of a submission, keeping whatever of each row can be read.

        Args:
            table: The table, with the columns `id`, `extraction` and `disposition`.

        Returns:
            Your answer for each invoice. A cell that cannot be read is None in it, and a
            warning says how many there are.

        Raises:
            InvalidSubmission: If the table lacks a column, or fills a column with cells
                none of which can be read.
        """
        missing_columns = sorted(SubmissionColumn.names() - set(table.columns))

        if missing_columns:
            raise InvalidSubmission(f"The submission lacks the columns {missing_columns}.")

        rows = cls._extract_rows_from_table(table)
        predictions = [cls._extract_prediction_from_row(row) for row in rows]
        cls._validate_column_cells(
            rows,
            SubmissionColumn.EXTRACTION,
            parsed_values=[prediction.extraction for prediction in predictions],
            expected="a JSON object",
            consequence="scores 0 on the extraction and counts as a wrong decision",
        )
        cls._validate_column_cells(
            rows,
            SubmissionColumn.DISPOSITION,
            parsed_values=[prediction.disposition for prediction in predictions],
            expected=f"{Disposition.PAY.value!r} or {Disposition.NOT_PAY.value!r}",
            consequence="counts as a wrong decision",
        )

        return predictions

    @staticmethod
    def _validate_column_cells(
        rows: list[dict[str, str]],
        column: SubmissionColumn,
        parsed_values: Sequence[object],
        expected: str,
        consequence: str,
    ) -> None:
        """Refuse a column none of whose cells can be read, and warn of the cells that cannot.

        A column filled with cells that cannot be read scores 0 either way: refused, it
        comes back with the reason. A column left empty is not refused, and scores 0.
        """
        non_empty_cells = [row[column] for row in rows if row[column]]
        unparsed_count = sum(value is None for value in parsed_values)

        if non_empty_cells and unparsed_count == len(parsed_values):
            raise InvalidSubmission(
                f"None of the {len(non_empty_cells)} cells of the column {column.value!r} can "
                f"be read: each must be {expected}. The first one is "
                f"{non_empty_cells[0][:MAX_CELL_CHARACTERS_IN_ERROR]!r}."
            )

        if unparsed_count:
            logger.warning(
                "%d of %d rows hold no %s that can be read: each %s.",
                unparsed_count,
                len(rows),
                column.value,
                consequence,
            )

    @classmethod
    def _extract_prediction_from_row(cls, row: dict[str, str]) -> Prediction:
        """The prediction of one row; a cell that cannot be read is None in it."""
        disposition = row[SubmissionColumn.DISPOSITION]

        return Prediction(
            id=row[SubmissionColumn.ID],
            extraction=cls._parse_extraction(
                row[SubmissionColumn.EXTRACTION], row[SubmissionColumn.ID]
            ),
            disposition=Disposition(disposition) if disposition in Disposition else None,
        )

    @classmethod
    def _parse_extraction(cls, text: str, invoice_id: str) -> InvoiceExtraction | None:
        """The extraction in a cell; None if the cell holds no JSON object.

        A value that cannot be read as its type, such as a date written `3.12.2025`, is
        dropped and reads as not returned. The other values are kept.
        """
        try:
            fields = json.loads(text, parse_int=float)
        except (ValueError, RecursionError):
            fields = None

        if not isinstance(fields, dict):
            logger.debug("%s: the extraction is not a JSON object.", invoice_id)
            return None

        try:
            return InvoiceExtraction.model_validate(fields)
        except ValidationError as error:
            for unreadable in error.errors():
                logger.debug(
                    "%s: %s cannot be read and is dropped: %s",
                    invoice_id,
                    ".".join(str(key) for key in unreadable["loc"]),
                    unreadable["msg"],
                )
                cls._remove_value(fields, unreadable["loc"])

        return InvoiceExtraction.model_validate(fields)

    @staticmethod
    def _remove_value(fields: object, location: tuple[int | str, ...]) -> None:
        """Remove the value at a path of keys, such as `("issuer", "uid")`."""
        *group_keys, key = location
        group = fields

        for group_key in group_keys:
            group = group.get(group_key) if isinstance(group, dict) else None

        if isinstance(group, dict):
            group.pop(key, None)

    @staticmethod
    def _extract_rows_from_table(table: pd.DataFrame) -> list[dict[str, str]]:
        """The rows of a table as text by column, with an empty text for an empty cell."""
        rows = table.astype(object).where(table.notna(), "").astype(str).to_dict("records")

        return [{str(column): cell for column, cell in row.items()} for row in rows]
