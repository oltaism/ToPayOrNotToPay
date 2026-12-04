from datetime import date

from pydantic import BaseModel, Field, computed_field, field_validator

from .constants import (
    DATE_PATTERN,
    FIELD_WEIGHTS,
    Country,
    Currency,
    Disposition,
    ExtractionScoringField,
)


class InvalidSubmission(Exception):
    """A submission that cannot be scored; its message says why."""


class ExtractedAddress(BaseModel):
    """The postal address of the vendor, as the invoice prints it."""

    street: str | None = Field(default=None, description="Street name, without house number.")
    house_number: str | None = Field(default=None, description="House number, as written.")
    zip: str | None = Field(default=None, description="Postal code.")
    city: str | None = Field(default=None, description="City or town name.")
    country: Country | None = Field(default=None, description="Country of the address.")

    @field_validator("country", mode="before")
    @classmethod
    def _normalize_country_code(cls, country: object) -> object:
        """Read the code in either case: `ch` is `CH`."""
        return country.upper() if isinstance(country, str) else country


class ExtractedParty(BaseModel):
    """The vendor: the company that issued the invoice."""

    name: str | None = Field(default=None, description="Legal name.")
    address: ExtractedAddress = Field(
        default_factory=ExtractedAddress, description="Postal address."
    )
    uid: str | None = Field(default=None, description="Company identifier (UID).")


class ExtractedPayment(BaseModel):
    """Where the invoice asks to be paid."""

    iban: str | None = Field(default=None, description="IBAN to pay to.")
    reference: str | None = Field(
        default=None,
        description=(
            "Reference the payment must quote, as printed with the payment details: the "
            "vendor matches the payment to the invoice with it."
        ),
    )


class InvoiceExtraction(BaseModel):
    """The fields to read off one invoice. A field the invoice does not show is null."""

    number: str | None = Field(default=None, description="Invoice number.")
    issued_on: date | None = Field(default=None, description="Issue date.")
    due_on: date | None = Field(default=None, description="Due date.")
    currency: Currency | None = Field(default=None, description="Billing currency.")
    issuer: ExtractedParty = Field(default_factory=ExtractedParty, description="The vendor.")
    subtotal: float | None = Field(default=None, allow_inf_nan=False, description="Net total.")
    total: float | None = Field(
        default=None, allow_inf_nan=False, description="Gross total to pay."
    )
    payment: ExtractedPayment = Field(default_factory=ExtractedPayment, description="Where to pay.")

    @field_validator("currency", mode="before")
    @classmethod
    def _normalize_currency_code(cls, currency: object) -> object:
        """Read the code in either case: `chf` is `CHF`."""
        return currency.upper() if isinstance(currency, str) else currency

    @field_validator("issued_on", "due_on", mode="before")
    @classmethod
    def _validate_date_string(cls, day: object) -> object:
        """Refuse a date written any other way than `2025-12-03`."""
        if isinstance(day, date | None) or (isinstance(day, str) and DATE_PATTERN.fullmatch(day)):
            return day

        raise ValueError("A properly formatted date is written as 2025-12-03.")


class Prediction(BaseModel, frozen=True):
    """Your answer for one invoice: a row of a submission.

    Either part may be missing. The extraction is None when the cell holds no JSON object,
    and the disposition is None when the cell is neither `pay` nor `not_pay`.
    """

    id: str = Field(description="Id of the invoice: the name of its file, without `.pdf`.")
    extraction: InvoiceExtraction | None = Field(
        default=None, description="The fields read off the invoice; None if unreadable."
    )
    disposition: Disposition | None = Field(
        default=None, description="Whether the invoice is to pay; None if not decided."
    )


class GroundTruth(Prediction, frozen=True):
    """Like Prediction, but with all fields required."""

    extraction: InvoiceExtraction = Field(description="The fields the invoice prints.")
    disposition: Disposition = Field(description="Whether the invoice is to pay.")


class ExtractionScore(BaseModel, frozen=True):
    """How well one invoice was read."""

    field_scores: dict[ExtractionScoringField, float] = Field(
        description="The score of each field: 1 or 0, and the mean of its parts for the address."
    )

    @property
    def weighted_mean(self) -> float:
        """The extraction score of the invoice: the mean of its field scores, by weight."""
        weighted_scores = [
            FIELD_WEIGHTS[field] * score for field, score in self.field_scores.items()
        ]

        return sum(weighted_scores) / sum(FIELD_WEIGHTS[field] for field in self.field_scores)


class RunScore(BaseModel, frozen=True):
    """The scores of a set of invoices; every invoice weighs the same."""

    invoice_count: int = Field(description="How many invoices were scored.")
    extraction_score: float = Field(
        description="The mean over the invoices of their extraction score."
    )
    classification_score: float = Field(
        description=(
            "The balanced accuracy of the decisions: the mean of the accuracy on the "
            "invoices to pay and of the accuracy on those not to pay."
        )
    )

    @computed_field
    @property
    def leaderboard_score(self) -> float:
        """The number that ranks teams: the extraction score times the classification score."""
        return self.extraction_score * self.classification_score
