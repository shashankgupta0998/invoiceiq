import pytest

from invoiceiq.extract.normalize import field_valid, iban_ok, normalize_field, parse_amount, parse_date, values_match
from synth.generator import make_iban
import random


@pytest.mark.parametrize("raw,val", [("1,234.56", 1234.56), ("1.234,56", 1234.56), ("1234.56", 1234.56),
                                     ("EUR 3.994,44", 3994.44), ("RM 9.00", 9.0), ("-2,564.15", -2564.15),
                                     ("0,00", 0.0), ("DE811234567", None), ("abc", None)])
def test_parse_amount(raw, val):
    assert parse_amount(raw) == val


@pytest.mark.parametrize("raw,iso", [("2026-03-04", "2026-03-04"), ("04.03.2026", "2026-03-04"),
                                     ("04/03/2026", "2026-03-04"), ("15/01/2019", "2019-01-15"), ("nonsense", None)])
def test_parse_date(raw, iso):
    assert parse_date(raw) == iso


def test_generated_ibans_have_valid_checksums():
    rng = random.Random(0)
    for cc in ["DE", "FR", "NL", "IT", "ES", "AT", "BE", "IE", "GB"]:
        assert iban_ok(make_iban(rng, cc))
    assert not iban_ok("DE00123456781234567890")


def test_validators_reject_garbage():
    assert not field_valid("po_number", "NL82XPTU8584180677")
    assert field_valid("po_number", "PO-4500123")
    assert field_valid("vendor_vat_id", normalize_field("vendor_vat_id", "de 123456789"))
    assert values_match("total", "1.234,56", 1234.56)
