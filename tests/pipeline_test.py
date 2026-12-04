"""Tests of our pipeline: the checks it trusts, and the rule that a printed value is never changed."""

from datetime import date

from invoice.checks import iban_ok, reference_ok, uid_ok
from invoice.decide import Records
from invoice.ocr_repair import repair_ocr_misreads
from invoice.structure import fmt, money, money_tokens
from invoice.submission import to_extraction


def test_check_digits() -> None:
    assert iban_ok("CH9300762011623852957")
    assert not iban_ok("CH9300762011623852958")
    assert uid_ok("CHE-476.628.204")
    assert reference_ok("210000000003139471430009017")


def test_amounts_are_read_as_printed() -> None:
    assert money("66'847.31") == money("66’847.31") == money("66 847.31")
    assert money("7.500,75") == money("7500.75")
    # a VAT row "rate base tax" keeps base and tax apart
    values = [v for v, _, _ in money_tokens("1950 .50 50.71")]
    assert [fmt(v) for v in values] == ["1950.50", "50.71"]


def _records() -> Records:
    return Records(vendors={"CHE-476.628.204": {"uid": "CHE-476.628.204", "iban": "CH9300762011623852957"}})


def test_a_printed_invalid_uid_is_kept_on_a_text_pdf() -> None:
    ex = {"issuer": {"uid": "CHE-476.628.205"}, "payment": {"iban": None}}
    doc = {"pages": [{"source": "text_layer"}]}
    assert repair_ocr_misreads(ex, _records(), doc) == []
    assert ex["issuer"]["uid"] == "CHE-476.628.205"


def test_an_ocr_misread_uid_is_undone_on_a_scan() -> None:
    ex = {"issuer": {"uid": "CHE-476.628.205"}, "payment": {"iban": "CH9300762011623852958"}}
    doc = {"pages": [{"source": "ocr"}]}
    changes = repair_ocr_misreads(ex, _records(), doc)
    assert ex["issuer"]["uid"] == "CHE-476.628.204"
    assert ex["payment"]["iban"] == "CH9300762011623852957"
    assert len(changes) == 2


def test_the_official_model_drops_only_the_unreadable_value() -> None:
    extraction, dropped = to_extraction({"number": "00015", "issued_on": "3.12.2025",
                                         "due_on": "2025-12-23", "currency": "chf", "total": 204.31})
    assert extraction.number == "00015"
    assert extraction.issued_on is None and extraction.due_on == date(2025, 12, 23)
    assert extraction.currency == "CHF" and extraction.total == 204.31
    assert dropped and dropped[0].startswith("issued_on")
