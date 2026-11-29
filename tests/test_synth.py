import hashlib
from collections import Counter

import pandas as pd
import pytest

from tributary.connectors import load_sources
from tributary.synth.company import generate_company
from tributary.synth.dirtifier import GOLDEN_FIELDS, dirtify, format_phone, vary_legal_form


@pytest.fixture(scope="module")
def small_company():
    return generate_company(seed=11, n_customers=150)


def _digest(df: pd.DataFrame) -> str:
    return hashlib.sha256(df.to_csv(index=False).encode()).hexdigest()


def test_company_is_deterministic(small_company):
    again = generate_company(seed=11, n_customers=150)
    for name, df in small_company.items():
        assert _digest(df) == _digest(again[name]), name
    other = generate_company(seed=12, n_customers=150)
    assert _digest(other["customers"]) != _digest(small_company["customers"])


def test_company_shape(small_company):
    c = small_company["customers"]
    assert c["customer_id"].is_unique and c["email"].is_unique
    assert c["phone"].str.match(r"^\+(353|44)\d{7,11}$").all()
    assert set(small_company["order_items"]["order_id"]) <= set(small_company["orders"]["order_id"])
    assert set(small_company["payments"]["order_id"]) <= set(small_company["orders"]["order_id"])
    assert (c["customer_type"] == "business").any()


def test_dirtifier_is_deterministic(small_company, tmp_path):
    a = dirtify(small_company, tmp_path / "a", seed=3)
    b = dirtify(small_company, tmp_path / "b", seed=3)
    assert a.model_dump() == b.model_dump()
    assert (tmp_path / "a" / "erp_orders.csv").read_bytes() == (
        tmp_path / "b" / "erp_orders.csv"
    ).read_bytes()


def test_ground_truth_consistent_with_sources(small_company, tmp_path):
    truth = dirtify(small_company, tmp_path, seed=3)
    tables = {t.qualified_name: t for t in load_sources(tmp_path)}
    # every source column has a truth entry and vice versa
    source_cols = {f"{t.source_id}:{t.name}:{c}" for t in tables.values() for c in t.columns}
    assert source_cols == set(truth.column_truth)
    # every customer record uid in the sources is in the entity truth
    crm_ids = set(tables["crm:customers"].rows["cust_no"])
    erp_ids = set(tables["erp_orders:erp_orders"].rows["cust_ref"])
    fin_ids = set(tables["finance:Customer Accounts"].rows["Account No"])
    uids = (
        {f"crm:customers:{i}" for i in crm_ids}
        | {f"erp_orders:erp_orders:{i}" for i in erp_ids}
        | {f"finance:Customer Accounts:{i}" for i in fin_ids}
    )
    ent = truth.entity_truth["customer"]
    assert uids == set(ent)
    # each true entity referenced has a golden truth row with canonical values
    gold = truth.golden_truth["customer"]
    assert set(ent.values()) == set(gold)
    some = next(iter(gold.values()))
    assert set(some) == set(GOLDEN_FIELDS)
    # payments reference finance accounts that exist
    pay_accts = set(tables["finance:Payments"].rows["Account No"])
    assert pay_accts <= fin_ids
    # mess was actually injected
    assert truth.mess_log.get("typo", 0) > 0 and truth.mess_log.get("whitespace", 0) > 0


def test_profiles_scale_mess(small_company, tmp_path):
    light = dirtify(small_company, tmp_path / "l", profile="light", seed=3)
    heavy = dirtify(small_company, tmp_path / "h", profile="heavy", seed=3)
    assert sum(heavy.mess_log.values()) > sum(light.mess_log.values())
    with pytest.raises(ValueError):
        dirtify(small_company, tmp_path / "x", profile="extreme")


def test_format_phone_and_legal_forms():
    import random

    rng = random.Random(0)
    formats = Counter(format_phone(rng, "+353871234567") for _ in range(100))
    assert len(formats) > 3
    assert all(
        f.replace(" ", "").replace("-", "").replace("(", "").replace(")", "")[-7:] == "1234567"
        for f in formats
    )
    variants = {vary_legal_form(rng, "Acme Engineering Limited") for _ in range(100)}
    assert "Acme Engineering Ltd" in variants or "Acme Engineering Ltd." in variants
    assert "Acme Engineering" in variants
