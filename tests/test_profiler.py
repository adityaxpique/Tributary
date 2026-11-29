import pandas as pd
import pytest

from tributary.models import Table
from tributary.profile import patterns as P
from tributary.profile.profiler import detect_patterns, profile_table


def _table(**cols) -> Table:
    n = max(len(v) for v in cols.values())
    data = {k: v + [None] * (n - len(v)) for k, v in cols.items()}
    return Table(source_id="s", name="t", columns=list(cols), rows=pd.DataFrame(data, dtype=object))


@pytest.mark.parametrize(
    "value,kind",
    [
        ("+353 87 123 4567", "ie"),
        ("087 123 4567", "ie"),
        ("(01) 3818035", "ie"),
        ("00353 87 1234567", "ie"),
        ("+44 7700 900123", "uk"),
        ("0044 7700 900123", "uk"),
        ("+1 415 555 0100", "intl"),
        ("hello", None),
        ("12", None),
    ],
)
def test_phone_kind(value, kind):
    assert P.phone_kind(value) == kind


@pytest.mark.parametrize(
    "value,expected",
    [
        ("D02 X285", True),
        ("d02x285", True),
        ("T12 XFVP", True),
        ("D6W XY12", True),
        ("Z99 1234", False),
    ],
)
def test_eircode(value, expected):
    assert P.is_eircode(value) is expected


@pytest.mark.parametrize(
    "value,expected", [("SW1A 1AA", True), ("BT34 2QH", True), ("m1 1ae", True), ("12345", False)]
)
def test_uk_postcode(value, expected):
    assert P.is_uk_postcode(value) is expected


@pytest.mark.parametrize(
    "value,sym",
    [("€1,234.50", "€"), ("£5", "£"), ("12.00 EUR", "EUR"), ("12.5", None), ("abc", None)],
)
def test_currency(value, sym):
    assert P.currency_symbol(value) == sym


def test_ambiguous_dates_resolved_by_values_over_12():
    vals = ["01/02/2024", "03/04/2024", "25/12/2023", "05/06/2024"]
    pats, notes = detect_patterns(vals)
    assert "date:%d/%m/%Y" in pats and "date:%m/%d/%Y" not in pats
    assert any("resolved as dmy" in n for n in notes)
    us = ["01/02/2024", "12/25/2023"]
    pats, _ = detect_patterns(us)
    assert "date:%m/%d/%Y" in pats and "date:%d/%m/%Y" not in pats


def test_fully_ambiguous_dates_flagged():
    pats, notes = detect_patterns(["01/02/2024", "03/04/2024"])
    assert pats.get("date_ambiguous") == 1.0
    assert any("UNRESOLVED" in n for n in notes)


def test_mixed_date_formats_both_reported():
    pats, _ = detect_patterns(["25/12/2023", "2024-01-05", "13/01/2024", "14/02/2024"])
    assert pats["date:%d/%m/%Y"] == 0.75 and pats["date:%Y-%m-%d"] == 0.25


def test_profile_table_types():
    t = _table(
        id=[f"CUS-{i:04d}" for i in range(30)],
        email=[f"a{i}@x.ie" for i in range(30)],
        phone=["087 123 45%02d" % i for i in range(30)],
        eircode=["D02 X285"] * 30,
        amount=["€%d.50" % i for i in range(30)],
        cents=[str(1000 + i) for i in range(30)],
        when=["2024-01-%02d" % (i % 28 + 1) for i in range(30)],
        qty=[str(i % 3) for i in range(30)],
        name=["Murphy, Seán"] * 15 + [None] * 15,
    )
    t.rows = t.rows.rename(columns={"cents": "Amount Cents"})
    t.columns = list(t.rows.columns)
    prof = {c.column: c for c in profile_table(t).columns}
    assert prof["id"].inferred_type == "id"
    assert prof["email"].inferred_type == "email"
    assert prof["phone"].inferred_type == "phone"
    assert prof["eircode"].inferred_type == "postcode"
    assert prof["amount"].inferred_type == "currency"
    assert prof["Amount Cents"].inferred_type == "currency"
    assert "amount_cents" in prof["Amount Cents"].patterns
    assert prof["when"].inferred_type == "date"
    assert prof["qty"].inferred_type == "int"
    assert prof["name"].null_rate == 0.5
    assert prof["name"].patterns["name_last_first"] == 1.0
    assert profile_table(t).candidate_keys[0] == "id"


def test_vat_hint_from_header():
    pats, notes = detect_patterns(["100", "200"], column="Amount Incl VAT (Cents)")
    assert pats["vat_hint"] == 1.0 and pats["amount_cents"] == 1.0
