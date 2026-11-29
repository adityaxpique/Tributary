import pytest

from tributary.mapping.transforms import (
    REGISTRY,
    TransformError,
    apply_chain,
    parse_chain,
    try_chain,
    validate_steps,
)
from tributary.models import TransformStep as T


@pytest.mark.parametrize(
    "fn,args,value,expected",
    [
        ("strip_whitespace", {}, "  Seán   Murphy ", "Seán Murphy"),
        ("strip_whitespace", {}, "   ", None),
        ("lowercase", {}, "ABC", "abc"),
        ("uppercase", {}, "abc", "ABC"),
        ("title_case", {}, "seán o'brien", "Seán O'Brien"),
        ("fold_accents", {}, "Seán Ó Briain", "Sean O Briain"),
        ("replace", {"old": "-", "new": ""}, "a-b-c", "abc"),
        ("strip_prefix", {"prefix": "Co."}, "Co. Cork", "Cork"),
        ("strip_prefix", {"prefix": "Co."}, "Cork", "Cork"),
        ("map_values", {"mapping": {"Y": True, "N": False}}, "Y", True),
        ("map_values", {"mapping": {"Y": True}}, "maybe", "maybe"),
        ("default", {"value_if_missing": "n/a"}, None, "n/a"),
        ("default", {"value_if_missing": "n/a"}, "x", "x"),
        ("reorder_name", {"order": "last_first"}, "Murphy, Seán", "Seán Murphy"),
        ("reorder_name", {"order": "last_first"}, " Ó Briain ,  Aoife ", "Aoife Ó Briain"),
        ("reorder_name", {"order": "last_first"}, "Seán Murphy", "Seán Murphy"),
        ("split_name", {"order": "last_first"}, "Kelly, Ann", "Ann Kelly"),
        ("normalise_email", {}, "  Sean.Murphy@Gmail.COM ", "sean.murphy@gmail.com"),
        ("normalise_email", {}, "a+tag@x.ie", "a+tag@x.ie"),
        ("normalise_phone", {"region": "IE"}, "087 123 4567", "+353871234567"),
        ("normalise_phone", {"region": "IE"}, "(01) 3818035", "+35313818035"),
        ("normalise_phone", {"region": "IE"}, "+353 87 123 4567", "+353871234567"),
        ("normalise_phone", {"region": "IE"}, "00353 87 1234567", "+353871234567"),
        ("normalise_phone", {"region": "IE"}, "+44 7700 900123", "+447700900123"),
        ("normalise_phone", {"region": "GB"}, "07700 900123", "+447700900123"),
        ("normalise_postcode", {}, "d02x285", "D02 X285"),
        ("normalise_postcode", {}, " t12 xfvp ", "T12 XFVP"),
        ("normalise_postcode", {}, "sw1a1aa", "SW1A 1AA"),
        ("normalise_postcode", {}, "BT34 2QH", "BT34 2QH"),
        ("parse_date", {"formats": ["%d/%m/%Y", "%Y-%m-%d"]}, "25/12/2023", "2023-12-25"),
        ("parse_date", {"formats": ["%d/%m/%Y", "%Y-%m-%d"]}, "2024-01-05", "2024-01-05"),
        ("parse_date", {"format": "%m/%d/%Y"}, "12/25/2023", "2023-12-25"),
        (
            "parse_datetime",
            {"formats": ["%Y-%m-%d %H:%M:%S"]},
            "2024-03-05 14:22:10",
            "2024-03-05T14:22:10",
        ),
        ("strip_currency", {"symbol": "€"}, "€1,234.50", 1234.5),
        ("strip_currency", {"symbol": "£"}, "£ 12", 12.0),
        ("strip_currency", {"symbol": "€"}, "12.00 EUR", 12.0),
        ("cents_to_units", {}, "123456", 1234.56),
        ("cents_to_units", {}, 99, 0.99),
        ("remove_vat", {"rate": 0.23}, 123.0, 100.0),
        ("remove_vat", {"rate": 0.135}, "113.5", 100.0),
        ("to_int", {}, "3", 3),
        ("to_int", {}, "3.0", 3),
        ("to_float", {}, "1,000.5", 1000.5),
    ],
)
def test_transform_table(fn, args, value, expected):
    assert apply_chain(value, [T(fn=fn, args=args)]) == expected


@pytest.mark.parametrize(
    "fn,args,value",
    [
        ("parse_date", {"formats": ["%d/%m/%Y"]}, "2024-13-45"),
        ("strip_currency", {"symbol": "€"}, "free"),
        ("to_int", {}, "3.5"),
        ("normalise_phone", {"region": "IE"}, "12"),
        ("normalise_phone", {"region": "XX"}, "0871234567"),
    ],
)
def test_transform_errors(fn, args, value):
    with pytest.raises(TransformError):
        apply_chain(value, [T(fn=fn, args=args)])


def test_none_passes_through_every_transform():
    for name, spec in REGISTRY.items():
        if name == "default":
            continue
        assert spec.fn(None) is None, name


def test_chain_and_try_chain():
    chain = [T(fn="cents_to_units"), T(fn="remove_vat", args={"rate": 0.23})]
    assert apply_chain("12300", chain) == 100.0
    assert try_chain("abc", chain) == (None, "not a number: 'abc'")


def test_parse_chain_is_safe():
    steps = parse_chain("strip_currency(symbol='€') | to_float")
    assert [s.fn for s in steps] == ["strip_currency", "to_float"]
    assert steps[0].args == {"symbol": "€"}
    with pytest.raises(ValueError):
        parse_chain("__import__('os').system('echo hi')")
    with pytest.raises(ValueError):
        parse_chain("not_registered()")
    with pytest.raises(ValueError):
        parse_chain("to_int(x=open('f'))")


def test_validate_steps_rejects_unknown_args():
    with pytest.raises(ValueError):
        validate_steps([T(fn="to_int", args={"bogus": 1})])
