"""External validation services behind small interfaces.

  VatChecker  - EU VIES REST API     (POST /taxation_customs/vies/rest-api/check-vat-number)
  LeiLookup   - GLEIF API            (GET  api.gleif.org/api/v1/lei-records)
  FxProvider  - ECB Data Portal API  (GET  data-api.ecb.europa.eu/service/data/EXR/...)

Three modes (VALIDATION_MODE):
  live   - real HTTP calls, responses cached on disk under data/cache/validation
  cached - read the disk cache / bundled recorded fixtures only, never the network
  mock   - VAT and LEI answered from the ERP vendor master (simulates a registry);
           FX from the bundled recorded ECB fixture. Fully offline and deterministic.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import httpx

from invoiceiq.config import get_settings

FIXTURES = Path(__file__).parent / "fixtures"
VIES_URL = "https://ec.europa.eu/taxation_customs/vies/rest-api/check-vat-number"
GLEIF_URL = "https://api.gleif.org/api/v1/lei-records"
ECB_URL = "https://data-api.ecb.europa.eu/service/data/EXR/D.{cur}.EUR.SP00.A"

VAT_FORMAT = {
    "DE": r"^DE\d{9}$", "FR": r"^FR[0-9A-Z]{2}\d{9}$", "NL": r"^NL\d{9}B\d{2}$", "IT": r"^IT\d{11}$",
    "ES": r"^ES[0-9A-Z]\d{7}[0-9A-Z]$", "AT": r"^ATU\d{8}$", "BE": r"^BE[01]\d{9}$", "IE": r"^IE\d{7}[A-Z]{1,2}$",
    "GB": r"^GB\d{9}(\d{3})?$",
}


def vat_format_ok(vat: str | None) -> bool:
    if not vat:
        return False
    v = vat.replace(" ", "").upper()
    pat = VAT_FORMAT.get(v[:2])
    return bool(pat and re.match(pat, v))


@dataclass
class VatCheck:
    valid: bool | None
    name: str | None = None
    source: str = "mock"


class VatChecker(Protocol):
    def check(self, vat_id: str) -> VatCheck: ...


class LeiLookup(Protocol):
    def search(self, legal_name: str) -> list[dict]: ...


class FxProvider(Protocol):
    def rate_to_eur(self, currency: str) -> float | None: ...


class _DiskCache:
    def __init__(self):
        self.dir = get_settings().data_dir / "cache" / "validation"
        self.dir.mkdir(parents=True, exist_ok=True)

    def _p(self, key: str) -> Path:
        return self.dir / (hashlib.sha1(key.encode()).hexdigest() + ".json")

    def get(self, key: str):
        p = self._p(key)
        return json.loads(p.read_text()) if p.exists() else None

    def put(self, key: str, value) -> None:
        self._p(key).write_text(json.dumps(value))


# ------------------------------------------------------------------- VIES
class HttpVatChecker:
    def __init__(self, offline: bool = False, client: httpx.Client | None = None):
        self.offline, self.cache = offline, _DiskCache()
        self.http = client or httpx.Client(timeout=15)

    def check(self, vat_id: str) -> VatCheck:
        v = vat_id.replace(" ", "").upper()
        key = f"vies:{v}"
        data = self.cache.get(key)
        if data is None:
            fx = FIXTURES / f"vies_{v}.json"
            data = json.loads(fx.read_text()) if fx.exists() else None
        if data is None and not self.offline:
            r = self.http.post(VIES_URL, json={"countryCode": v[:2], "vatNumber": v[2:]})
            r.raise_for_status()
            data = r.json()
            self.cache.put(key, data)
        if data is None:
            return VatCheck(None, source="cache-miss")
        name = data.get("name")
        return VatCheck(bool(data.get("valid")), None if name in (None, "---") else name, "vies")


class RegistryVatChecker:
    """Mock VIES: a VAT ID is 'registered' iff it is well-formed and present in the given registry."""

    def __init__(self, registry: dict[str, str]):
        self.registry = registry

    def check(self, vat_id: str) -> VatCheck:
        v = vat_id.replace(" ", "").upper()
        if not vat_format_ok(v):
            return VatCheck(False, source="mock-format")
        name = self.registry.get(v)
        return VatCheck(name is not None, name, "mock-registry")


# ------------------------------------------------------------------- GLEIF
class HttpLeiLookup:
    def __init__(self, offline: bool = False, client: httpx.Client | None = None):
        self.offline, self.cache = offline, _DiskCache()
        self.http = client or httpx.Client(timeout=15)

    def search(self, legal_name: str) -> list[dict]:
        key = f"gleif:{legal_name.lower()}"
        data = self.cache.get(key)
        if data is None and not self.offline:
            r = self.http.get(GLEIF_URL, params={"filter[entity.legalName]": legal_name, "page[size]": 5})
            r.raise_for_status()
            data = r.json()
            self.cache.put(key, data)
        if data is None:
            return []
        return parse_gleif(data)


def parse_gleif(data: dict) -> list[dict]:
    out = []
    for rec in data.get("data", []):
        a = rec["attributes"]
        out.append({"lei": a["lei"], "legal_name": a["entity"]["legalName"]["name"],
                    "status": a["entity"].get("status"), "country": a["entity"].get("legalAddress", {}).get("country")})
    return out


class RegistryLeiLookup:
    def __init__(self, registry: dict[str, str]):  # legal name (lower) -> LEI
        self.registry = registry

    def search(self, legal_name: str) -> list[dict]:
        lei = self.registry.get(legal_name.lower())
        return [{"lei": lei, "legal_name": legal_name, "status": "ACTIVE"}] if lei else []


# ------------------------------------------------------------------- ECB FX
def parse_ecb(data: dict) -> dict[str, float]:
    """ECB SDMX-JSON -> {currency: units of currency per 1 EUR} (latest observation)."""
    cur_values = next(d for d in data["structure"]["dimensions"]["series"] if d["id"] == "CURRENCY")["values"]
    out = {}
    for key, series in data["dataSets"][0]["series"].items():
        cur = cur_values[int(key.split(":")[1])]["id"]
        obs = series["observations"]
        last = obs[max(obs, key=int)]
        out[cur] = float(last[0])
    return out


class EcbFx:
    def __init__(self, offline: bool = False, client: httpx.Client | None = None):
        self.offline, self.cache = offline, _DiskCache()
        self.http = client or httpx.Client(timeout=15)
        self._rates: dict[str, float] | None = None

    def _load(self) -> dict[str, float]:
        if self._rates is not None:
            return self._rates
        data = self.cache.get("ecb:latest")
        if data is None and not self.offline:
            try:
                r = self.http.get(ECB_URL.format(cur="USD+GBP+CHF"), params={"lastNObservations": 1, "format": "jsondata"})
                r.raise_for_status()
                data = r.json()
                self.cache.put("ecb:latest", data)
            except httpx.HTTPError:
                data = None
        if data is None:
            data = json.loads((FIXTURES / "ecb_latest.json").read_text())
        self._rates = parse_ecb(data)
        return self._rates

    def rate_to_eur(self, currency: str) -> float | None:
        if currency == "EUR":
            return 1.0
        per_eur = self._load().get(currency)
        return None if not per_eur else 1.0 / per_eur  # EUR per unit of `currency`


# ------------------------------------------------------------------- factory
@dataclass
class ValidationServices:
    vat: VatChecker
    lei: LeiLookup
    fx: FxProvider


def build_services(mode: str | None = None, vendors: list | None = None) -> ValidationServices:
    mode = mode or get_settings().validation_mode
    if mode == "mock":
        vendors = vendors if vendors is not None else _vendors_from_erp()
        vat_reg = {v.vat_id: v.name for v in vendors if v.vat_id}
        lei_reg = {v.name.lower(): v.lei for v in vendors if v.lei}
        return ValidationServices(RegistryVatChecker(vat_reg), RegistryLeiLookup(lei_reg), EcbFx(offline=True))
    offline = mode == "cached"
    return ValidationServices(HttpVatChecker(offline), HttpLeiLookup(offline), EcbFx(offline))


def _vendors_from_erp():
    from sqlalchemy import select

    from invoiceiq.db.models import VendorRow
    from invoiceiq.db.session import session_scope

    with session_scope() as s:
        return [r for r in s.scalars(select(VendorRow)).all()]
