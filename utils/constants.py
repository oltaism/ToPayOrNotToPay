import re
from enum import StrEnum

# Field patterns
DATE_PATTERN = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
UID_VAT_SUFFIX = re.compile(r"\s*(MWST|TVA|IVA|VAT)\s*$", re.IGNORECASE)

# How much of a refused submission an error message quotes
MAX_IDS_IN_ERROR = 5
MAX_CELL_CHARACTERS_IN_ERROR = 80


class SubmissionColumn(StrEnum):
    """The columns of a submission, which are also those of `train.csv`."""

    ID = "id"
    EXTRACTION = "extraction"
    DISPOSITION = "disposition"

    @classmethod
    def names(cls) -> set[str]:
        """The names of the columns."""
        return {column.value for column in cls}


class Country(StrEnum):
    """The countries of an address, as ISO 3166-1 alpha-2 codes."""

    CH = "CH"
    LI = "LI"
    DE = "DE"
    AT = "AT"
    FR = "FR"
    MC = "MC"
    BE = "BE"
    LU = "LU"
    NL = "NL"
    IT = "IT"
    SM = "SM"
    IE = "IE"
    ES = "ES"
    PT = "PT"
    FI = "FI"
    MT = "MT"
    GR = "GR"


class Currency(StrEnum):
    """The currencies of an invoice."""

    CHF = "CHF"
    EUR = "EUR"


class Disposition(StrEnum):
    """The decision on an invoice."""

    PAY = "pay"
    NOT_PAY = "not_pay"


class ExtractionScoringField(StrEnum):
    """A field the extraction is scored on, named by its path in `InvoiceExtraction`.

    The address is one field: its score is the mean over its five parts.
    """

    IBAN = "payment.iban"
    TOTAL = "total"
    CURRENCY = "currency"
    REFERENCE = "payment.reference"
    ISSUER_NAME = "issuer.name"
    NUMBER = "number"
    DUE_ON = "due_on"
    ISSUER_UID = "issuer.uid"
    ISSUED_ON = "issued_on"
    SUBTOTAL = "subtotal"
    ISSUER_ADDRESS = "issuer.address"


# How much each field weighs in the extraction score of an invoice. The weights sum to 26.
# They are keyed by the fields, so they come after them.
FIELD_WEIGHTS: dict[ExtractionScoringField, int] = {
    ExtractionScoringField.IBAN: 3,
    ExtractionScoringField.TOTAL: 3,
    ExtractionScoringField.CURRENCY: 3,
    ExtractionScoringField.REFERENCE: 3,
    ExtractionScoringField.ISSUER_NAME: 3,
    ExtractionScoringField.NUMBER: 3,
    ExtractionScoringField.DUE_ON: 2,
    ExtractionScoringField.ISSUER_UID: 2,
    ExtractionScoringField.ISSUER_ADDRESS: 2,
    ExtractionScoringField.ISSUED_ON: 1,
    ExtractionScoringField.SUBTOTAL: 1,
}
