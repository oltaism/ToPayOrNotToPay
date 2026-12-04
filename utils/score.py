"""Scores your predictions for invoices of train, as Kaggle scores a submission on test.

Kaggle returns one number, the leaderboard score. This reports what it is made of: the
extraction score and the classification score.

    uv run python -m utils.score train_submission.csv data/train.csv [--only-submitted]
"""

import argparse
import logging
import sys

import pandas as pd

from .logging_setup import setup_logger
from .metric import Scorer, SubmissionReader
from .models import InvalidSubmission

logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Score your predictions for invoices of train.")
    parser.add_argument("predictions", help="your file, with the columns of submission.csv")
    parser.add_argument("ground_truths", help="the answers of train: data/train.csv")
    parser.add_argument(
        "--only-submitted",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="score only the invoices the predictions hold, and leave the others of train out",
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true", help="name each value that cannot be read"
    )
    arguments = parser.parse_args()
    setup_logger(level=logging.getLevelName(logging.DEBUG) if arguments.verbose else None)

    try:
        prediction_table = pd.read_csv(arguments.predictions, dtype=str, keep_default_na=False)
    except (OSError, UnicodeDecodeError, pd.errors.ParserError, pd.errors.EmptyDataError) as error:
        logger.error("Predictions file cannot be read as a CSV file in UTF-8: %s", error)
        sys.exit(1)

    if prediction_table.empty:
        logger.error("%s holds no prediction.", arguments.predictions)
        sys.exit(1)

    try:
        ground_truth_table = pd.read_csv(arguments.ground_truths, dtype=str, keep_default_na=False)
    except (OSError, UnicodeDecodeError, pd.errors.ParserError, pd.errors.EmptyDataError) as error:
        logger.error("Ground truths file cannot be read as a CSV file in UTF-8: %s", error)
        sys.exit(1)

    try:
        ground_truths = SubmissionReader.read_ground_truths(ground_truth_table)
    except (KeyError, ValueError) as error:
        logger.error("%s does not hold the answers of train: %s", arguments.ground_truths, error)
        sys.exit(1)

    try:
        predictions = SubmissionReader.read_predictions(prediction_table)
        run_score = Scorer.run(ground_truths, predictions, arguments.only_submitted)
    except InvalidSubmission as error:
        logger.error("The predictions are refused: %s", error)
        sys.exit(1)

    logger.info(
        "Scored %d of the %d invoices of %s.",
        run_score.invoice_count,
        len(ground_truths),
        arguments.ground_truths,
    )
    logger.info("Extraction score: %.4f", run_score.extraction_score)
    logger.info("Classification score: %.4f", run_score.classification_score)
    logger.info("Leaderboard score (their product): %.4f", run_score.leaderboard_score)


if __name__ == "__main__":
    main()
