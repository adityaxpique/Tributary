import json
import sqlite3

import pytest
from openpyxl import Workbook

from tributary.connectors import load_sources
from tributary.llm import FakeLLM, LLMError, extract_json, register
from tributary.llm.cache import ResponseCache
from tributary.models import CanonicalModel, ColumnMapping, EntityDef, FieldDef, TransformStep


def _write_sources(tmp_path):
    (tmp_path / "orders.csv").write_text("id,amount\n1,€5.00\n2,\n", encoding="utf-8")
    wb = Workbook()
    ws = wb.active
    ws.title = "Payments"
    ws.append(["Payment ID", "Amount Cents"])
    ws.append(["P1", 500])
    ws.append(["P2", None])
    wb.save(tmp_path / "finance.xlsx")
    con = sqlite3.connect(tmp_path / "crm.sqlite")
    con.execute("CREATE TABLE customers (cust_no TEXT PRIMARY KEY, full_name TEXT)")
    con.execute("INSERT INTO customers VALUES ('C1', 'Seán Ó Murchú')")
    con.commit()
    con.close()
    (tmp_path / "extra.json").write_text(json.dumps({"things": [{"a": 1}, {"b": "x"}]}))
    (tmp_path / "ground_truth.json").write_text("{}")


def test_load_sources_all_formats(tmp_path):
    _write_sources(tmp_path)
    tables = {t.qualified_name: t for t in load_sources(tmp_path)}
    assert set(tables) == {"crm:customers", "extra:things", "finance:Payments", "orders:orders"}
    orders = tables["orders:orders"]
    assert orders.rows["amount"].tolist() == ["€5.00", None]
    pay = tables["finance:Payments"]
    assert pay.rows["Amount Cents"].tolist() == ["500", None]
    crm = tables["crm:customers"]
    assert crm.primary_key == "cust_no"
    assert crm.rows.iloc[0]["full_name"] == "Seán Ó Murchú"
    things = tables["extra:things"]
    assert things.columns == ["a", "b"]
    assert things.rows["a"].tolist() == ["1", None]


def test_extract_json_variants():
    assert extract_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert extract_json('Sure! {"b": [1, 2]} hope that helps') == {"b": [1, 2]}
    with pytest.raises(LLMError):
        extract_json("no json here")


def test_fake_llm_dispatch_and_unknown_task():
    @register("unit_echo")
    def _echo(payload):
        return {"echo": payload["x"]}

    llm = FakeLLM()
    assert llm.complete_json("unit_echo", "", "", {"x": 3}) == {"echo": 3}
    assert llm.calls == 1
    with pytest.raises(LLMError):
        llm.complete_json("no_such_task", "", "", {})


def test_response_cache_roundtrip(tmp_path):
    cache = ResponseCache(tmp_path / "c.sqlite")
    key = ResponseCache.make_key("m", "t", "s", "p")
    assert cache.get(key) is None
    cache.put(key, "m", "t", {"ok": True})
    assert cache.get(key) == {"ok": True}
    assert key != ResponseCache.make_key("m", "t", "s", "p2")
    cache.close()


def test_models_helpers():
    model = CanonicalModel(
        entities=[
            EntityDef(
                name="customer",
                key="customer_id",
                fields=[
                    FieldDef(name="customer_id", type="id"),
                    FieldDef(name="email", type="email"),
                ],
            )
        ]
    )
    assert model.targets() == ["customer.customer_id", "customer.email"]
    assert model.field_def("customer.email").type == "email"
    m = ColumnMapping(
        source_id="crm",
        table="customers",
        column="e_mail",
        target="customer.email",
        transforms=[
            TransformStep(fn="lowercase"),
            TransformStep(fn="strip_currency", args={"symbol": "€"}),
        ],
        status="approved",
    )
    assert m.is_active and m.key == "crm:customers:e_mail"
    assert str(m.transforms[1]) == "strip_currency(symbol='€')"
