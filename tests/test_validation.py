import json

import httpx

from invoiceiq.validation.services import (FIXTURES, EcbFx, HttpLeiLookup, HttpVatChecker, RegistryVatChecker,
                                           parse_ecb, parse_gleif, vat_format_ok)


def test_ecb_fixture_parses_recorded_response():
    rates = parse_ecb(json.loads((FIXTURES / "ecb_latest.json").read_text()))
    assert {"USD", "GBP"} <= set(rates)
    assert all(0.3 < v < 3 for v in rates.values())
    fx = EcbFx(offline=True)
    assert fx.rate_to_eur("EUR") == 1.0
    assert abs(fx.rate_to_eur("USD") - 1 / rates["USD"]) < 1e-9


def test_gleif_fixture_parses_recorded_response():
    recs = parse_gleif(json.loads((FIXTURES / "gleif_siemens_ag.json").read_text()))
    assert recs and all(len(r["lei"]) == 20 for r in recs)


def test_vies_client_against_mock_transport():
    def handler(req: httpx.Request):
        body = json.loads(req.content)
        return httpx.Response(200, json={"countryCode": body["countryCode"], "vatNumber": body["vatNumber"],
                                         "valid": body["vatNumber"] == "123456789", "name": "ACME GMBH"})

    chk = HttpVatChecker(client=httpx.Client(transport=httpx.MockTransport(handler)))
    assert chk.check("DE123456789").valid is True
    assert chk.check("DE999999999").valid is False


def test_vies_recorded_invalid_number_offline():
    assert HttpVatChecker(offline=True).check("DE811234567").valid is False


def test_gleif_client_against_mock_transport():
    payload = json.loads((FIXTURES / "gleif_siemens_ag.json").read_text())
    lk = HttpLeiLookup(client=httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, json=payload))))
    assert lk.search("Some Name Not Cached 123")[0]["status"] == "ACTIVE"


def test_registry_vat_checker():
    reg = RegistryVatChecker({"DE123456789": "Acme GmbH"})
    assert reg.check("DE 123456789").valid
    assert not reg.check("DE111111111").valid
    assert not reg.check("XX1").valid
    assert vat_format_ok("ATU12345678") and not vat_format_ok("AT12345678")
